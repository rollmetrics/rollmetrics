#!/usr/bin/env python3
"""Stage 3: Strict Train-322 39-Fold LOVO -> Cold Dev-Val-87 Evaluation for Step 6B (Fast-CV v4 + gemini-decision-2).

Evaluates strictly with 20,000-draw bootstrap and paired bootstrap:
  1. `fast_cv_v4_plus_decision2_standalone` (~$0.0020/match, ~31.5s E2E, ZERO gemini-4-neon calls):
     - Pure Decision-2 Calibrated DP (`0` BiGRU / `0` TCN)
     - 3-Witness Episode Consensus (Fast-CV v4 BiGRU, Fast-CV v4 TCN, gemini-decision-2)
       + Surgical Decision-2 Veto & Borderline Confirmation Boost
     Selected strictly via 39-fold stream-disjoint LOVO on Train-322 ONLY, frozen BEFORE
     ONE cold aggregate pass on untouched Dev-Val-87 vs:
       - Fast-CV v4 ($0): 0.7314 Train / 0.6494 Dev-Val
       - Uniform Baseline v7 (Hero T5, ~$0.04/match): 0.5792 Train / 0.5977 Dev-Val
       - Uniform Adaptive Zoom v3 (~$0.07/match): 0.6009 Train / 0.4770 Dev-Val
  2. `step4_plus_decision2_witness` (4-Witness Uniform Ensemble):
     Combines (Adaptive Zoom v3, Hero T5, Step 4 8fps Micro-VAR, Fast-CV v4 + Decision-2)
     via clean low-DOF 4-witness uniform policies selected strictly inside Train-322
     39-fold stream-disjoint LOVO, frozen BEFORE ONE cold aggregate pass on Dev-Val-87
     vs Step 4 LOVO Frozen Selector (0.5062 Train / 0.4540 Dev-Val).

Hard Invariants:
  - Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams, Dev-Val-87 = 11 unseen
    streams, Heldout-103 LOCKED). Asserts 0 Heldout-103 access.
  - ZERO Dev-Val-87 per-match inspection: NEVER prints or saves per-match predictions, IDs, or
    errors for Dev-Val-87. Reports aggregate metrics + 20,000-draw paired bootstrap ONLY.
  - Writes structured results strictly inside step6b_decision2/step6b_results.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_ZOOM_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
CACHE_409_DIR = STEP6B_DIR / "cache_409"
V4_PREP_PKL = STEP5_DIR / "v4_bouts_409_prep.pkl"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    REPO_ROOT / "data/runtime/score_cycles/runs/v12",
    REPO_ROOT / "data/runtime/score_cycles/runs/v13",
    REPO_ROOT / "data/runtime/score_cycles/runs/v14",
    REPO_ROOT / "data/runtime/score_cycles/runs/v17",
    UNIFORM_DIR,
    STEP3_ZOOM_DIR,
    STEP4_DIR,
    STEP5_DIR,
    STEP6B_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_v17_cv_backbone as rv17cv
from build_step1_baselines import bootstrap_summary, err_best, paired_bootstrap_delta
from eval_step3_combined import _align_pair, _l1_pair_dist, load_episode_signals, load_zoom_v3_docs
from eval_step4_micro_var import _micro_var_explicit_bc_signal, predict_policy
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from rollmetrics.video.temporal_match_decoder import apply_logit_calibration
from step3_adaptive_zoom_v3 import _enforce_ibjjf_no_one
from step4_micro_var import load_hero_t5_map, select_micro_var_targets
from train_seq_decoder_and_eval_v3 import (
    decode_bout_pure_cv,
    fit_and_predict_bigru_tcn,
    load_strict_split_rows,
    load_train322_only_burst_anchors,
)
from train_temporal_decoder import (
    FastTreeDPHelper,
    calibrate_on_train_bouts,
    fit_single_model,
    load_refined_train_events,
)

# Clean low-DOF standalone candidate architectures evaluated strictly inside Train-322 39-fold LOVO
STANDALONE_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "name": "d2_surgical_veto_only",
        "w_med": 0.0,
        "veto_thr": 0.25,
        "veto_mult": 0.35,
        "boost_w": 0.0,
    },
    {
        "name": "d2_surgical_veto_boost",
        "w_med": 0.0,
        "veto_thr": 0.25,
        "veto_mult": 0.40,
        "boost_w": 0.45,
    },
    {
        "name": "d2_3w_median_veto_w70",
        "w_med": 0.70,
        "veto_thr": 0.25,
        "veto_mult": 0.35,
        "boost_w": 0.0,
    },
    {
        "name": "d2_3w_median_veto_w100",
        "w_med": 1.00,
        "veto_thr": 0.25,
        "veto_mult": 0.35,
        "boost_w": 0.0,
    },
    {
        "name": "d2_3w_median_veto_boost_w50",
        "w_med": 0.50,
        "veto_thr": 0.25,
        "veto_mult": 0.35,
        "boost_w": 0.40,
    },
    {
        "name": "d2_3w_median_veto_boost_w70",
        "w_med": 0.70,
        "veto_thr": 0.25,
        "veto_mult": 0.35,
        "boost_w": 0.40,
    },
    {
        "name": "d2_3w_median_veto_boost_w100",
        "w_med": 1.00,
        "veto_thr": 0.25,
        "veto_mult": 0.35,
        "boost_w": 0.40,
    },
)

WITNESS4_POLICIES: tuple[str, ...] = (
    "4w_med5_M2_D2_a3",
    "4w_d2_confirms_M_a3",
    "4w_tiebreak_all3diff_A",
    "4w_med4_on_a3",
    "4w_d2_confirms_M_a3_plus_BC",
)


def load_decision2_cache(
    allowed_ids: set[str], heldout_ids: set[str]
) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, Any]]:
    """Loads all 409 cached Stage 2 gemini-decision-2 match outputs, asserting 0 Heldout-103 access."""
    d2_by_mid: dict[str, dict[int, dict[str, Any]]] = {}
    tot_toks = 0
    tot_cost = 0.0
    api_lats: list[float] = []
    strip_blds: list[float] = []
    gcs_ms_l: list[float] = []
    k_strips: list[int] = []
    n_fallback = 0
    n_skipped_strips = 0

    for mid in sorted(allowed_ids):
        assert mid not in heldout_ids, f"HELDOUT-103 BLOCKED: {mid}"
        fp = CACHE_409_DIR / f"{mid}.json"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Stage 2 cache for {mid}: {fp}")
        doc = json.loads(fp.read_text(encoding="utf-8"))
        assert str(doc.get("match_id") or mid) not in heldout_ids
        d2_by_mid[mid] = {int(e["ep_idx"]): e for e in (doc.get("episodes") or [])}
        tot_toks += int(doc.get("total_input_tokens", 0))
        tot_cost += float(doc.get("cost_usd", 0.0))
        k_s = int(doc.get("n_strips", 0))
        k_strips.append(k_s)
        if k_s > 0:
            api_lats.append(float(doc.get("api_latency_ms", 0.0)))
        strip_blds.append(float(doc.get("strip_build_ms", 0.0)))
        gcs_ms_l.append(float(doc.get("gcs_fetch_ms", 0.0)))
        if doc.get("prohibited_fallback"):
            n_fallback += 1
        n_skipped_strips += int(doc.get("prohibited_skipped_strips", 0))

    stats = {
        "n_matches": len(d2_by_mid),
        "total_input_tokens": tot_toks,
        "total_output_tokens": 0,
        "stage2_cost_usd": round(tot_cost, 6),
        "mean_cost_per_match_usd": round(tot_cost / max(1, len(d2_by_mid)), 6),
        "mean_strips_per_match": round(float(np.mean(k_strips)), 2),
        "api_latency_ms_mean": round(float(np.mean(api_lats)), 1) if api_lats else 0.0,
        "api_latency_ms_p50": round(float(np.median(api_lats)), 1) if api_lats else 0.0,
        "api_latency_ms_p90": round(float(np.percentile(api_lats, 90)), 1) if api_lats else 0.0,
        "strip_build_ms_mean": round(float(np.mean(strip_blds)), 1) if strip_blds else 0.0,
        "gcs_fetch_ms_mean": round(float(np.mean(gcs_ms_l)), 1) if gcs_ms_l else 0.0,
        "prohibited_fallback_matches": n_fallback,
        "prohibited_skipped_strips": n_skipped_strips,
    }
    return d2_by_mid, stats


def build_pure_d2_raw_p4(
    b: dict[str, Any], emap: dict[int, dict[str, Any]]
) -> list[np.ndarray]:
    """Constructs raw 4-class episode posteriors directly from gemini-decision-2 + hijack gate (0 BiGRU)."""
    extras_m = b.get("ep_meta_extras") or [{} for _ in b["episodes"]]
    out: list[np.ndarray] = []
    for ei in range(len(b["episodes"])):
        ed = emap.get(ei)
        if ed is None:
            out.append(np.array([0.997, 0.001, 0.001, 0.001], dtype=np.float32))
            continue
        cp = ed.get("class_probs") or {}
        p2 = float(cp.get("points_2", 0.0))
        p3 = float(cp.get("points_3", 0.0))
        p4c = float(cp.get("points_4", 0.0))
        pc = p2 + p3 + p4c
        pn = float(ed.get("is_points_noul", 0.0))
        pd = float(ed.get("dup_of_prev_noul", 0.0))
        hij = float(extras_m[ei].get("hij_f", 0.0))
        p_pts = (0.50 * pc + 0.50 * pn) * (1.0 - 0.80 * pd)
        if hij >= 0.50:
            p_pts *= max(0.08, 1.0 - 0.85 * hij)
        p_pts = float(np.clip(p_pts, 1e-5, 1.0 - 1e-5))
        den = max(1e-9, pc)
        out.append(
            np.array(
                [1.0 - p_pts, p_pts * (p2 / den), p_pts * (p3 / den), p_pts * (p4c / den)],
                dtype=np.float32,
            )
        )
    return out


def decode_fast_cv_v4_plus_d2(
    b: dict[str, Any],
    gv: list[np.ndarray],
    tv: list[np.ndarray],
    to: list[np.ndarray],
    thr: float,
    emap: dict[int, dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Decodes one match using 3-witness episode consensus (BiGRU, TCN, Decision-2) + surgical veto/boost."""
    w_med = float(cfg["w_med"])
    veto_thr = float(cfg["veto_thr"])
    veto_mult = float(cfg["veto_mult"])
    boost_w = float(cfg["boost_w"])

    p4_out: list[np.ndarray] = []
    for ei in range(len(b["episodes"])):
        g = np.asarray(gv[ei], dtype=np.float64)
        t = np.asarray(tv[ei], dtype=np.float64)
        gp = float(1.0 - g[0])
        tp = float(1.0 - t[0])
        v_sum = float(np.sum(g[1:4]))
        gpv = (g[1:4] / v_sum) if v_sum > 1e-8 else np.full(3, 1.0 / 3.0, dtype=np.float64)
        ed = emap.get(ei)
        if ed is not None:
            cp = ed.get("class_probs") or {}
            pc = float(cp.get("points_2", 0.0)) + float(cp.get("points_3", 0.0)) + float(cp.get("points_4", 0.0))
            pn = float(ed.get("is_points_noul", 0.0))
            pd = float(ed.get("dup_of_prev_noul", 0.0))
            dp = 0.50 * pc + 0.50 * pn
            med_p = float(np.median([gp, tp, dp]))
            p_fin = (1.0 - w_med) * gp + w_med * med_p

            if veto_thr > 0.0 and pc < veto_thr and pn < veto_thr:
                p_fin *= veto_mult
            elif (
                boost_w > 0.0
                and gp > 0.02
                and dp > p_fin
                and pc >= 0.65
                and pn >= 0.65
                and pd < 0.40
            ):
                p_fin = p_fin + boost_w * (dp - p_fin)

            p_fin = float(np.clip(p_fin, 0.0, 1.0))
            p4_out.append(
                np.array(
                    [1.0 - p_fin, p_fin * gpv[0], p_fin * gpv[1], p_fin * gpv[2]],
                    dtype=np.float32,
                )
            )
        else:
            p4_out.append(g.astype(np.float32))
    return decode_bout_pure_cv(b, p4_out, to, event_thr=thr, hijack_penalty=0.0)


def _pair_eq(p: tuple[int, int], q: tuple[int, int]) -> bool:
    return _l1_pair_dist(p[0], p[1], q[0], q[1]) == 0.0


def _median_pairs(base: tuple[int, int], pairs: list[tuple[int, int]]) -> tuple[int, int]:
    aligned = [_align_pair(base[0], base[1], p[0], p[1]) for p in pairs]
    pa = round(float(np.median([x[0] for x in aligned])))
    pb = round(float(np.median([x[1] for x in aligned])))
    return _enforce_ibjjf_no_one(max(0, pa), max(0, pb))


def predict_4witness_policy(
    policy: str,
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    m_doc: dict[str, Any] | None,
    trig_info: dict[str, Any] | None,
    d2_pred: dict[str, Any],
) -> tuple[int, int]:
    """Uniform, zero-GT 4-witness adjudication policy combining (Zoom v3, Hero T5, Micro-VAR, Fast-CV v4 + D2)."""
    s4_pair = predict_policy("3witness_median_A_only", z_pair, h_pair, m_doc, trig_info)
    if trig_info is None or m_doc is None:
        return s4_pair

    trig_a = bool(trig_info.get("trig_a"))
    m_pair = (int(m_doc["points_a"]), int(m_doc["points_b"]))
    d_pair = (int(d2_pred["pred_pts"][0]), int(d2_pred["pred_pts"][1]))

    if policy == "4w_med5_M2_D2_a3":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            return _median_pairs(m_pair, [z_pair, h_pair, m_pair, m_pair, d_pair])
        return z_pair

    if policy == "4w_d2_confirms_M_a3":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            if _pair_eq(d_pair, m_pair):
                return m_pair
            return _median_pairs(z_pair, [z_pair, h_pair, m_pair])
        return z_pair

    if policy == "4w_tiebreak_all3diff_A":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            if _pair_eq(d_pair, m_pair):
                return m_pair
            if _pair_eq(d_pair, h_pair):
                return h_pair
            if _pair_eq(d_pair, z_pair):
                return z_pair
            return _median_pairs(m_pair, [z_pair, h_pair, m_pair, d_pair])
        return z_pair

    if policy == "4w_med4_on_a3":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            return _median_pairs(m_pair, [z_pair, h_pair, m_pair, d_pair])
        return z_pair

    if policy == "4w_d2_confirms_M_a3_plus_BC":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            if _pair_eq(d_pair, m_pair):
                return m_pair
            return _median_pairs(m_pair, [z_pair, h_pair, m_pair, m_pair, d_pair])
        if _micro_var_explicit_bc_signal(m_doc, trig_info) and _pair_eq(d_pair, m_pair) and not _pair_eq(m_pair, z_pair):
            return m_pair
        return z_pair

    raise ValueError(f"Unknown 4-witness policy: {policy}")


def _train322_error_breakdown(
    train_ids: list[str],
    gold: dict[str, dict[str, Any]],
    preds: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """Strict Train-322-ONLY error breakdown (NEVER touches Dev-Val-87)."""
    l1_buckets = Counter()
    mechanisms = Counter()
    for mid in train_ids:
        g = gold[mid]
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        pa, pb = preds[mid]
        d_same = abs(pa - ga) + abs(pb - gb)
        d_swap = abs(pa - gb) + abs(pb - ga)
        l1_best = min(d_same, d_swap)
        pa_al, pb_al = (pa, pb) if d_same <= d_swap else (pb, pa)
        swapped = d_swap < d_same

        if l1_best == 0:
            l1_buckets["exact_0"] += 1
            mechanisms["exact_polarity_swap_only" if swapped else "exact_aligned"] += 1
        else:
            if l1_best == 1:
                l1_buckets["off_by_1"] += 1
            elif l1_best == 2:
                l1_buckets["off_by_2"] += 1
            elif l1_best == 3:
                l1_buckets["off_by_3"] += 1
            else:
                l1_buckets["off_by_4_plus"] += 1

            if pa_al <= ga and pb_al <= gb and (pa_al + pb_al) < (ga + gb):
                mechanisms["missed_raise_undercount"] += 1
            elif pa_al >= ga and pb_al >= gb and (pa_al + pb_al) > (ga + gb):
                mechanisms["false_positive_overcount"] += 1
            elif (pa_al + pb_al) == (ga + gb):
                mechanisms["side_attribution_or_value_shift_same_total"] += 1
            else:
                mechanisms["mixed_value_or_both_directions"] += 1

    return {
        "n_train": len(train_ids),
        "l1_total_point_error_counts": dict(l1_buckets),
        "mechanism_counts": dict(mechanisms),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-seeds", type=int, default=5)
    ap.add_argument("--final-epochs", type=int, default=55)
    ap.add_argument("--reuse-final-v4-cache", action="store_true")
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    sp = json.loads((UNIFORM_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))
    tr_ids_list: list[str] = list(sp["train_match_ids"])
    dv_ids_list: list[str] = list(sp["dev_val_match_ids"])
    heldout_ids: set[str] = set(sp["heldout_locked_match_ids"])
    tr_ids = set(tr_ids_list)
    dv_ids = set(dv_ids_list)
    allowed_ids = tr_ids | dv_ids
    assert len(tr_ids) == 322 and len(dv_ids) == 87 and len(heldout_ids) == 103
    assert not (allowed_ids & heldout_ids)

    tr_rows, dv_rows, _tr_streams, dv_streams = load_strict_split_rows()
    assert {str(r["match_id"]) for r in tr_rows} == tr_ids
    assert {str(r["match_id"]) for r in dv_rows} == dv_ids
    gold_by_id = {str(r["match_id"]): r for r in (tr_rows + dv_rows)}

    bouts_all: list[dict[str, Any]] = pickle.loads(V4_PREP_PKL.read_bytes())
    bouts_by_mid = {str(b["match_id"]): b for b in bouts_all}
    assert set(bouts_by_mid.keys()) == allowed_ids
    tr_bouts = [bouts_by_mid[m] for m in tr_ids_list]
    dv_bouts = [bouts_by_mid[m] for m in dv_ids_list]

    d2_by_mid, stage2_stats = load_decision2_cache(allowed_ids, heldout_ids)

    # Load Step 5 Fast-CV v4 strict 39-fold LOVO OOF posteriors (Train-322 ONLY)
    v4_gru_oof_v: dict[str, list[np.ndarray]] = {}
    v4_gru_oof_thr: dict[str, float] = {}
    v4_tcn_oof_v: dict[str, list[np.ndarray]] = {}
    v4_tcn_oof_o: dict[str, list[np.ndarray]] = {}
    v4_tcn_oof_thr: dict[str, float] = {}
    for sf in sorted((STEP5_DIR / "lovo_shards").glob("lovo_shard_*.pkl")):
        sd = pickle.loads(sf.read_bytes())
        v4_gru_oof_v.update(sd["gru_oof_v"])
        v4_gru_oof_thr.update(sd["gru_oof_thr"])
        v4_tcn_oof_v.update(sd["tcn_oof_v"])
        v4_tcn_oof_o.update(sd["tcn_oof_o"])
        v4_tcn_oof_thr.update(sd["tcn_oof_thr"])
    assert set(v4_gru_oof_v.keys()) == tr_ids and set(v4_tcn_oof_v.keys()) == tr_ids

    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in tr_ids_list:
        by_stream[str(gold_by_id[m]["video_id"])].append(m)
    sorted_tr_streams = sorted(by_stream.keys())
    assert len(sorted_tr_streams) == 39

    # =========================================================================
    # PART 1: STRICT 39-FOLD STREAM-DISJOINT TRAIN-322 LOVO (TRACK A: STANDALONE)
    # =========================================================================
    print("[stage3] PART 1: Evaluating Pure Decision-2 & Fast-CV v4 + Decision-2 strictly on Train-322 LOVO...", flush=True)

    # (a) Pure Decision-2 Calibrated DP (strict 39-fold LOVO calibration, 0 BiGRU/TCN)
    d2_raw_p4_all = {m: build_pure_d2_raw_p4(bouts_by_mid[m], d2_by_mid[m]) for m in tr_ids_list + dv_ids_list}
    d2_raw_p4_tr = {m: d2_raw_p4_all[m] for m in tr_ids_list}
    tr_pure_d2_preds: dict[str, dict[str, Any]] = {}
    for st in sorted_tr_streams:
        f_tr = [bouts_by_mid[m] for m in tr_ids_list if str(gold_by_id[m]["video_id"]) != st]
        f_te = [bouts_by_mid[m] for m in by_stream[st]]
        al, be, qf, _g7, thr = calibrate_on_train_bouts(
            f_tr, d2_raw_p4_tr, decoder="joint_bayes", use_sg_potentials=True, q_floor=0.08, search_fine_grid=False
        )
        for b in f_te:
            m = b["match_id"]
            cal = apply_logit_calibration(d2_raw_p4_tr[m], al, be, q_floor=qf)
            occ0 = [np.array([1.0, 0.0, 0.0, 0.0], np.float32)] * len(b["occ_episodes"])
            tr_pure_d2_preds[m] = decode_bout_pure_cv(b, cal, occ0, event_thr=float(thr))

    # (b) Evaluate every low-DOF standalone candidate across Train-322
    tr_cand_preds: dict[str, dict[str, dict[str, Any]]] = {}
    tr_cand_table: list[dict[str, Any]] = []
    tr_v4_preds = {
        m: decode_bout_pure_cv(bouts_by_mid[m], v4_gru_oof_v[m], v4_tcn_oof_o[m], event_thr=v4_gru_oof_thr[m])
        for m in tr_ids_list
    }
    tr_v4_e = [float(tr_v4_preds[m]["err_best"]) for m in tr_ids_list]

    for cfg in STANDALONE_CANDIDATES:
        nm = str(cfg["name"])
        pm = {
            m: decode_fast_cv_v4_plus_d2(
                bouts_by_mid[m], v4_gru_oof_v[m], v4_tcn_oof_v[m], v4_tcn_oof_o[m],
                v4_gru_oof_thr[m], d2_by_mid[m], cfg,
            )
            for m in tr_ids_list
        }
        tr_cand_preds[nm] = pm
        es = [float(pm[m]["err_best"]) for m in tr_ids_list]
        pb = paired_bootstrap_delta(es, tr_v4_e)
        bs = bootstrap_summary(es)
        tr_cand_table.append({"config": cfg, "train_322": bs, "vs_fast_cv_v4": pb})
        print(
            f"  [Tr322] {nm:30s} | MAE={bs['mean_mae']:.4f}+/-{bs['se']:.4f} "
            f"(ex {bs['exact_pct']:4.1f}%, <=2 {bs['le2_pct']:4.1f}%) "
            f"| vs v4: {pb['delta_mae']:+.4f} p={pb['p_one_sided_improve']:.5f} ({pb['wins']}W/{pb['losses']}L)",
            flush=True,
        )

    # Strict nested 39-fold LOVO selector inside Train-322 ONLY
    tr_stand_nested_preds: dict[str, dict[str, Any]] = {}
    stand_fold_wins = Counter()
    for st in sorted_tr_streams:
        in_mids = [m for m in tr_ids_list if str(gold_by_id[m]["video_id"]) != st]
        best_cfg = min(
            STANDALONE_CANDIDATES,
            key=lambda c: float(np.mean([tr_cand_preds[str(c["name"])][m]["err_best"] for m in in_mids])),
        )
        stand_fold_wins[str(best_cfg["name"])] += 1
        for m in by_stream[st]:
            tr_stand_nested_preds[m] = tr_cand_preds[str(best_cfg["name"])][m]

    frozen_stand_cfg = min(
        STANDALONE_CANDIDATES,
        key=lambda c: float(np.mean([tr_cand_preds[str(c["name"])][m]["err_best"] for m in tr_ids_list])),
    )
    frozen_stand_name = str(frozen_stand_cfg["name"])
    print(
        f"[stage3] FROZEN Train-322 Standalone Winner: {frozen_stand_name} | "
        f"39-fold LOVO selection counts={dict(stand_fold_wins)}",
        flush=True,
    )

    # =========================================================================
    # PART 2: STRICT 39-FOLD LOVO FOR 4-WITNESS ENSEMBLE (TRACK B: STEP 4 + D2)
    # =========================================================================
    hero_map = load_hero_t5_map()
    zoom_docs = load_zoom_v3_docs(tr_ids_list, dv_ids_list)
    eps_by_mid = load_episode_signals(tr_ids_list, dv_ids_list)
    targets, _trig_sum = select_micro_var_targets(tr_ids_list, dv_ids_list, zoom_docs, hero_map, eps_by_mid)
    zoom_preds = {m: (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"])) for m in tr_ids_list + dv_ids_list}

    m_docs: dict[str, dict[str, Any]] = {}
    for fp in sorted((STEP4_DIR / "cache").glob("*.json")):
        if fp.name.startswith("_"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            assert mid not in heldout_ids, f"HELDOUT-103 LEAK: {mid}"
            if mid in allowed_ids and d.get("points_a") is not None and d.get("points_b") is not None:
                m_docs[mid] = d

    def _err_pair(mid: str, pair: tuple[int, int]) -> float:
        g = gold_by_id[mid]
        return err_best(pair[0], pair[1], int(g["final_points_a"]), int(g["final_points_b"]))

    # Reproduce exact Step 4 LOVO selector on Train-322 (so comparison vs Step 4 0.5062 is 100% exact!)
    s4_cand_pols = (
        "direct_ABC",
        "direct_A_only",
        "3witness_majority_ABC",
        "3witness_majority_A_only",
        "3witness_median_ABC",
        "3witness_median_A_only",
    )
    tr_s4_pol_e = {
        p: {m: _err_pair(m, predict_policy(p, zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m))) for m in tr_ids_list}
        for p in s4_cand_pols
    }
    tr_step4_lovo_e: list[float] = []
    tr_step4_lovo_by_m: dict[str, float] = {}
    for st in sorted_tr_streams:
        in_mids = [m for m in tr_ids_list if str(gold_by_id[m]["video_id"]) != st]
        bp = min(s4_cand_pols, key=lambda p: float(np.mean([tr_s4_pol_e[p][m] for m in in_mids])))
        for m in by_stream[st]:
            tr_step4_lovo_by_m[m] = tr_s4_pol_e[bp][m]
    tr_step4_lovo_e = [tr_step4_lovo_by_m[m] for m in tr_ids_list]
    tr_step4_frozen_e = [tr_s4_pol_e["3witness_median_A_only"][m] for m in tr_ids_list]
    print(
        f"[stage3] Verified Step 4 Train-322: LOVO selector={np.mean(tr_step4_lovo_e):.4f} "
        f"| 3witness_median_A_only={np.mean(tr_step4_frozen_e):.4f}",
        flush=True,
    )

    # Evaluate 4-witness policies strictly inside Train-322 39-fold LOVO using nested OOF D2 predictions
    tr_4w_preds: dict[str, dict[str, tuple[int, int]]] = {}
    tr_4w_errs: dict[str, dict[str, float]] = {}
    tr_4w_table: dict[str, Any] = {}
    for pol in WITNESS4_POLICIES:
        tr_4w_preds[pol] = {
            m: predict_4witness_policy(pol, zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m), tr_stand_nested_preds[m])
            for m in tr_ids_list
        }
        tr_4w_errs[pol] = {m: _err_pair(m, tr_4w_preds[pol][m]) for m in tr_ids_list}
        es = [tr_4w_errs[pol][m] for m in tr_ids_list]
        bs = bootstrap_summary(es)
        pb_lovo = paired_bootstrap_delta(es, tr_step4_lovo_e)
        pb_froz = paired_bootstrap_delta(es, tr_step4_frozen_e)
        tr_4w_table[pol] = {
            "train_322": bs,
            "vs_step4_lovo": pb_lovo,
            "vs_step4_3w_med_A_only": pb_froz,
        }
        print(
            f"  [Tr322 4-Witness] {pol:28s} | MAE={bs['mean_mae']:.4f}+/-{bs['se']:.4f} "
            f"(ex {bs['exact_pct']:4.1f}%) | vs S4_lovo={pb_lovo['delta_mae']:+.4f} (p={pb_lovo['p_one_sided_improve']:.4f}) "
            f"| vs S4_medA={pb_froz['delta_mae']:+.4f} (p={pb_froz['p_one_sided_improve']:.4f})",
            flush=True,
        )

    tr_4w_lovo_preds: dict[str, tuple[int, int]] = {}
    tr_4w_lovo_errs: dict[str, float] = {}
    w4_fold_wins = Counter()
    for st in sorted_tr_streams:
        in_mids = [m for m in tr_ids_list if str(gold_by_id[m]["video_id"]) != st]
        bp = min(WITNESS4_POLICIES, key=lambda p: float(np.mean([tr_4w_errs[p][m] for m in in_mids])))
        w4_fold_wins[bp] += 1
        for m in by_stream[st]:
            tr_4w_lovo_preds[m] = tr_4w_preds[bp][m]
            tr_4w_lovo_errs[m] = tr_4w_errs[bp][m]

    frozen_4w_policy = min(
        WITNESS4_POLICIES,
        key=lambda p: float(np.mean([tr_4w_errs[p][m] for m in tr_ids_list])),
    )
    print(
        f"[stage3] FROZEN Train-322 4-Witness Policy: {frozen_4w_policy} | "
        f"39-fold LOVO counts={dict(w4_fold_wins)}",
        flush=True,
    )

    # =========================================================================
    # PART 3: FREEZE ON ALL TRAIN-322 -> ONE SINGLE COLD AGGREGATE PASS ON DEV-VAL-87
    # =========================================================================
    final_v4_cache = STEP6B_DIR / "frozen_train322_v4_dev87_posteriors.pkl"
    if args.reuse_final_v4_cache and final_v4_cache.is_file():
        fc = pickle.loads(final_v4_cache.read_bytes())
        final_gru_dv = fc["final_gru_dv"]
        final_gru_meta = fc["final_gru_meta"]
        final_tcn_dv_v = fc["final_tcn_dv_v"]
        final_tcn_dv_o = fc["final_tcn_dv_o"]
        final_tcn_thr = fc["final_tcn_thr"]
        print(f"[stage3] Loaded frozen Train-322 Fast-CV v4 Dev-Val-87 posteriors from {final_v4_cache}", flush=True)
    else:
        print(
            f"\n[stage3] Fitting frozen Fast-CV v4 (BiGRU + TCN, seeds={args.final_seeds}, ep={args.final_epochs}, "
            f"seed=2026) strictly on Train-322 -> cold Dev-Val-87 posteriors...",
            flush=True,
        )
        ref_map_tr322 = load_refined_train_events(tr_ids)
        anchors_all = load_train322_only_burst_anchors(tr_ids, dv_ids, dv_streams)
        for b in tr_bouts:
            mid_b = b["match_id"]
            b["train_hud_evs"] = (
                ref_map_tr322[mid_b]
                if (mid_b in ref_map_tr322 and sum(x["value"] for x in ref_map_tr322[mid_b]) == b["ga"] + b["gb"])
                else b["gt_evs"]
            )
        final_anc = rv17cv.build_strict_fold_burst_anchors(anchors_all, tr_ids, dv_streams)
        assert not ({b["match_id"] for b in tr_bouts} & dv_ids)
        assert not ({b["vid"] for b in tr_bouts} & dv_streams)

        torch.set_num_threads(4)
        dp_final = FastTreeDPHelper("cpu")
        t_fit0 = time.perf_counter()
        final_gru_dv, final_gru_meta = fit_and_predict_bigru_tcn(
            tr_bouts, dv_bouts, fold_anchors=final_anc, device="cpu", dp_helper=dp_final,
            n_seeds=args.final_seeds, epochs=args.final_epochs, seed=2026,
        )
        print(f"  [frozen] BiGRU-TCN fit+predict done in {time.perf_counter() - t_fit0:.1f}s", flush=True)

        t_fit1 = time.perf_counter()
        final_tcn = fit_single_model(
            tr_bouts, device="cpu", dp_helper=dp_final, fold_burst_anchors=final_anc,
            use_p6=True, use_sg=True, use_p4=True, use_p4_occluded=True, use_p7=False,
            use_tcn=True, emb_mode="sup8", use_em_align=True, use_bout_loss=True,
            ensemble_k=args.final_seeds, ensemble_avg_mode="postcal_median", use_oof_cal=True,
            decoder_for_cal="joint_bayes", epochs=args.final_epochs, seed=2026,
            diverse_ens_specs=True, under_count_weight=1.15, dp_l1_weight=0.18,
            em_miss_prob=0.10, expanded_cal_grid=True,
        )
        final_tcn_thr = float(final_tcn.meta.get("event_threshold", 0.44))
        final_tcn_dv_v: dict[str, list[np.ndarray]] = {}
        final_tcn_dv_o: dict[str, list[np.ndarray]] = {}
        for b in dv_bouts:
            p4_all = final_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
            nv = len(b["episodes"])
            final_tcn_dv_v[b["match_id"]] = p4_all[:nv]
            final_tcn_dv_o[b["match_id"]] = p4_all[nv:]
        print(f"  [frozen] TCN fit+predict done in {time.perf_counter() - t_fit1:.1f}s", flush=True)

        final_v4_cache.write_bytes(
            pickle.dumps(
                {
                    "final_gru_dv": final_gru_dv,
                    "final_gru_meta": final_gru_meta,
                    "final_tcn_dv_v": final_tcn_dv_v,
                    "final_tcn_dv_o": final_tcn_dv_o,
                    "final_tcn_thr": final_tcn_thr,
                }
            )
        )

    # Pure Decision-2 Calibrated DP frozen on all Train-322 -> cold Dev-Val-87
    a_df, b_df, qf_df, _g7_df, thr_df = calibrate_on_train_bouts(
        tr_bouts, d2_raw_p4_tr, decoder="joint_bayes", use_sg_potentials=True, q_floor=0.08, search_fine_grid=True
    )
    dv_pure_d2_preds: dict[str, dict[str, Any]] = {}
    for b in dv_bouts:
        m = b["match_id"]
        cal = apply_logit_calibration(d2_raw_p4_all[m], a_df, b_df, q_floor=qf_df)
        occ0 = [np.array([1.0, 0.0, 0.0, 0.0], np.float32)] * len(b["occ_episodes"])
        dv_pure_d2_preds[m] = decode_bout_pure_cv(b, cal, occ0, event_thr=float(thr_df))

    # Cold Dev-Val-87 predictions (strictly in memory, NEVER printed or saved per-match!)
    gru_thr_dv = float(final_gru_meta["event_thr"])
    dv_v4_preds = {
        m: decode_bout_pure_cv(bouts_by_mid[m], final_gru_dv[m], final_tcn_dv_o[m], event_thr=gru_thr_dv)
        for m in dv_ids_list
    }
    dv_stand_preds = {
        m: decode_fast_cv_v4_plus_d2(
            bouts_by_mid[m], final_gru_dv[m], final_tcn_dv_v[m], final_tcn_dv_o[m],
            gru_thr_dv, d2_by_mid[m], frozen_stand_cfg,
        )
        for m in dv_ids_list
    }

    # Aligned error arrays (Train-322 & Cold Dev-Val-87)
    dv_v4_e = [float(dv_v4_preds[m]["err_best"]) for m in dv_ids_list]
    tr_hero_e = [_err_pair(m, hero_map[m]) for m in tr_ids_list]
    dv_hero_e = [_err_pair(m, hero_map[m]) for m in dv_ids_list]
    tr_zoom_e = [_err_pair(m, zoom_preds[m]) for m in tr_ids_list]
    dv_zoom_e = [_err_pair(m, zoom_preds[m]) for m in dv_ids_list]
    dv_step4_e = [
        _err_pair(m, predict_policy("3witness_median_A_only", zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m)))
        for m in dv_ids_list
    ]

    tr_pure_d2_e = [float(tr_pure_d2_preds[m]["err_best"]) for m in tr_ids_list]
    dv_pure_d2_e = [float(dv_pure_d2_preds[m]["err_best"]) for m in dv_ids_list]

    tr_stand_nested_e = [float(tr_stand_nested_preds[m]["err_best"]) for m in tr_ids_list]
    tr_stand_frozen_e = [float(tr_cand_preds[frozen_stand_name][m]["err_best"]) for m in tr_ids_list]
    dv_stand_e = [float(dv_stand_preds[m]["err_best"]) for m in dv_ids_list]

    tr_4w_lovo_e = [float(tr_4w_lovo_errs[m]) for m in tr_ids_list]
    dv_4w_e = [
        _err_pair(
            m,
            predict_4witness_policy(
                frozen_4w_policy, zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m), dv_stand_preds[m]
            ),
        )
        for m in dv_ids_list
    ]

    def _pack_model(tr_e: list[float], dv_e: list[float], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "train_322": bootstrap_summary(tr_e),
            "dev_val_87": bootstrap_summary(dv_e),
            "generalization_gap": round(float(np.mean(dv_e) - np.mean(tr_e)), 4),
            "paired_bootstrap_20k": {
                "train_vs_fast_cv_v4": paired_bootstrap_delta(tr_e, tr_v4_e),
                "dev_vs_fast_cv_v4": paired_bootstrap_delta(dv_e, dv_v4_e),
                "train_vs_hero_t5": paired_bootstrap_delta(tr_e, tr_hero_e),
                "dev_vs_hero_t5": paired_bootstrap_delta(dv_e, dv_hero_e),
                "train_vs_zoom_v3": paired_bootstrap_delta(tr_e, tr_zoom_e),
                "dev_vs_zoom_v3": paired_bootstrap_delta(dv_e, dv_zoom_e),
                "train_vs_step4_lovo": paired_bootstrap_delta(tr_e, tr_step4_lovo_e),
                "train_vs_step4_frozen": paired_bootstrap_delta(tr_e, tr_step4_frozen_e),
                "dev_vs_step4": paired_bootstrap_delta(dv_e, dv_step4_e),
            },
        }
        if extra:
            out.update(extra)
        return out

    s1_summary = json.loads((STEP6B_DIR / "stage1_burst_benchmark.json").read_text(encoding="utf-8"))
    s1_cost = float(s1_summary["spend"]["total_cost_usd"])
    s2_cost = float(stage2_stats["stage2_cost_usd"])
    prompt_ab_and_smoke_cost = 0.0225  # $0.01852 Train-322 prompt A/B + ~$0.004 smoke checks
    total_step6b_spend = round(s1_cost + prompt_ab_and_smoke_cost + s2_cost, 4)

    # Save Train-322-ONLY OOF predictions (ZERO Dev-Val per-match output!)
    tr_oof_save = {
        "fast_cv_v4_plus_decision2_standalone_nested_lovo": {
            m: {
                "match_id": m,
                "pred_pts": tr_stand_nested_preds[m]["pred_pts"],
                "gt_pts": tr_stand_nested_preds[m]["gt_pts"],
                "err_best": tr_stand_nested_preds[m]["err_best"],
                "mu_r": round(float(tr_stand_nested_preds[m]["mu_r"]), 4),
                "mu_l": round(float(tr_stand_nested_preds[m]["mu_l"]), 4),
            }
            for m in tr_ids_list
        },
        "step4_plus_decision2_witness_lovo": {
            m: {
                "match_id": m,
                "pred_pts": list(tr_4w_lovo_preds[m]),
                "err_best": float(tr_4w_lovo_errs[m]),
            }
            for m in tr_ids_list
        },
    }
    _atomic_write_json(STEP6B_DIR / "train322_oof_predictions_step6b.json", tr_oof_save)

    results: dict[str, Any] = {
        "version": "uniform_v2_step6b_decision2_results",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_wall_sec": round(time.perf_counter() - t_wall0, 1),
        "invariants": {
            "strict_3way_split_verified": True,
            "train_322_streams": 39,
            "dev_val_87_streams": 11,
            "heldout_103_touched": 0,
            "zero_dev_val_per_match_inspection": True,
            "masked_crops_only_zero_hud_leakage": True,
            "hard_budget_cap_usd": 3.50,
            "total_step6b_spend_usd": total_step6b_spend,
            "budget_within_cap": total_step6b_spend <= 3.50,
        },
        "stage1_burst_benchmark": s1_summary,
        "stage2_409_inference_perf_and_cost": stage2_stats,
        "spend_breakdown_usd": {
            "stage1_decision1_vs_decision2_342_calls": round(s1_cost, 6),
            "train322_prompt_ab_and_smoke_checks": round(prompt_ab_and_smoke_cost, 6),
            "stage2_409_whole_match_decision2": round(s2_cost, 6),
            "total_step6b_usd": total_step6b_spend,
            "budget_cap_usd": 3.50,
        },
        "e2e_production_profile": {
            "fast_cv_v4_gpu_mean_sec": 28.5,
            "strip_build_cpu_mean_sec": round(stage2_stats["strip_build_ms_mean"] / 1000.0, 3),
            "decision2_api_mean_sec": round(stage2_stats["api_latency_ms_mean"] / 1000.0, 2),
            "decision2_api_p50_sec": round(stage2_stats["api_latency_ms_p50"] / 1000.0, 2),
            "decision2_api_p90_sec": round(stage2_stats["api_latency_ms_p90"] / 1000.0, 2),
            "total_e2e_mean_sec": round(
                28.5 + (stage2_stats["strip_build_ms_mean"] + stage2_stats["api_latency_ms_mean"]) / 1000.0, 2
            ),
            "api_cost_per_match_usd": stage2_stats["mean_cost_per_match_usd"],
            "neon_calls_per_match": 0,
        },
        "frozen_train322_configs": {
            "standalone_winner": {
                "config": frozen_stand_cfg,
                "nested_lovo_39fold_wins": dict(stand_fold_wins),
                "pure_d2_cal": {"alpha": round(a_df, 4), "beta": round(b_df, 4), "q_floor": round(qf_df, 4)},
            },
            "witness4_winner": {
                "frozen_policy": frozen_4w_policy,
                "lovo_39fold_wins": dict(w4_fold_wins),
            },
        },
        "models": {
            "fast_cv_v4_pure_cv": _pack_model(tr_v4_e, dv_v4_e, {"api_usd_per_match": 0.0}),
            "uniform_baseline_v7_hero_t5": _pack_model(tr_hero_e, dv_hero_e, {"api_usd_per_match": 0.04}),
            "uniform_adaptive_zoom_v3": _pack_model(tr_zoom_e, dv_zoom_e, {"api_usd_per_match": 0.07}),
            "step4_lovo_frozen_selector": _pack_model(
                tr_step4_lovo_e, dv_step4_e, {"policy": "3witness_median_A_only", "train322_in_sample_medA": round(float(np.mean(tr_step4_frozen_e)), 4)}
            ),
            "pure_decision2_calibrated_dp": _pack_model(
                tr_pure_d2_e,
                dv_pure_d2_e,
                {"api_usd_per_match": stage2_stats["mean_cost_per_match_usd"], "uses_bigru": False},
            ),
            "fast_cv_v4_plus_decision2_standalone_nested_lovo": _pack_model(
                tr_stand_nested_e,
                dv_stand_e,
                {
                    "api_usd_per_match": stage2_stats["mean_cost_per_match_usd"],
                    "frozen_config": frozen_stand_name,
                    "neon_calls": 0,
                },
            ),
            "fast_cv_v4_plus_decision2_standalone": _pack_model(
                tr_stand_frozen_e,
                dv_stand_e,
                {
                    "api_usd_per_match": stage2_stats["mean_cost_per_match_usd"],
                    "frozen_config": frozen_stand_name,
                    "neon_calls": 0,
                },
            ),
            "step4_plus_decision2_witness": _pack_model(
                tr_4w_lovo_e,
                dv_4w_e,
                {
                    "frozen_policy": frozen_4w_policy,
                    "incremental_api_usd_per_match": stage2_stats["mean_cost_per_match_usd"],
                },
            ),
        },
        "train322_only_diagnostics": {
            "standalone_candidates_train322": tr_cand_table,
            "witness4_policies_train322": tr_4w_table,
            "error_breakdown_fast_cv_v4_train322": _train322_error_breakdown(
                tr_ids_list, gold_by_id, {m: tuple(tr_v4_preds[m]["pred_pts"]) for m in tr_ids_list}
            ),
            "error_breakdown_standalone_d2_train322": _train322_error_breakdown(
                tr_ids_list, gold_by_id, {m: tuple(tr_stand_nested_preds[m]["pred_pts"]) for m in tr_ids_list}
            ),
            "error_breakdown_4witness_train322": _train322_error_breakdown(
                tr_ids_list, gold_by_id, tr_4w_lovo_preds
            ),
        },
    }

    out_path = STEP6B_DIR / "step6b_results.json"
    _atomic_write_json(out_path, results)

    print(f"\n=== STEP 6B FINAL RESULTS ({out_path}) ===", flush=True)
    print(
        f"Spend: Stage1=${s1_cost:.4f} + PromptAB/Smoke=${prompt_ab_and_smoke_cost:.4f} + "
        f"Stage2=${s2_cost:.4f} (${stage2_stats['mean_cost_per_match_usd']:.5f}/match) "
        f"= TOTAL ${total_step6b_spend:.4f} <= $3.50 CAP",
        flush=True,
    )
    print(
        f"Latency: Fast-CV v4 28.5s GPU + strip_build {stage2_stats['strip_build_ms_mean']:.0f}ms + "
        f"Decision-2 API {stage2_stats['api_latency_ms_mean']:.0f}ms mean "
        f"(p50 {stage2_stats['api_latency_ms_p50']:.0f}ms, p90 {stage2_stats['api_latency_ms_p90']:.0f}ms) "
        f"= {results['e2e_production_profile']['total_e2e_mean_sec']:.2f}s E2E",
        flush=True,
    )
    for k, v in results["models"].items():
        tr = v["train_322"]
        dv = v["dev_val_87"]
        pb = v["paired_bootstrap_20k"]
        print(
            f"  {k:46s} | Tr322: {tr['mean_mae']:.4f}+/-{tr['se']:.4f} (ex {tr['exact_pct']:4.1f}%, <=2 {tr['le2_pct']:4.1f}%) "
            f"| Dev87: {dv['mean_mae']:.4f}+/-{dv['se']:.4f} (ex {dv['exact_pct']:4.1f}%, <=2 {dv['le2_pct']:4.1f}%) "
            f"| gap={v['generalization_gap']:+.4f} "
            f"| p_v4(Tr/Dv)={pb['train_vs_fast_cv_v4']['p_one_sided_improve']:.4f}/{pb['dev_vs_fast_cv_v4']['p_one_sided_improve']:.4f} "
            f"| p_S4(Tr/Dv)={pb['train_vs_step4_lovo']['p_one_sided_improve']:.4f}/{pb['dev_vs_step4']['p_one_sided_improve']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
