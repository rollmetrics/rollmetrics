#!/usr/bin/env python3
"""Step 6 Evaluation: Strict Train-322 39-Fold LOVO 4-Witness -> Cold Dev-Val-87 Readout.

Evaluates Step 6 Fast-CV v4-Driven Direct HTTP-Range 8 fps Blind Micro-VAR & 4-Witness
Adjudicator using 20,000-draw bootstrap and paired bootstrap strictly against:
  - Uniform Baseline v7 (Hero T5)
  - Uniform Adaptive Zoom v3
  - Step 4 LOVO Champion (3witness_median_A_only)
  - Step 4 3-Witness Majority (3witness_majority_ABC)

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams,
     Dev-Val-87 = 11 unseen streams, Heldout-103 LOCKED). Asserts 0 Heldout-103 access.
  2. ZERO Dev-Val-87 per-match inspection: never prints or writes per-match predictions,
     IDs, errors, or breakdowns for Dev-Val-87. Reports aggregate bootstrap metrics ONLY.
  3. Fits the 1-parameter discrete policy selector strictly inside Train-322 39-fold
     stream-disjoint LOVO, freezes BEFORE touching Dev-Val-87, and evaluates COLD once.
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
CACHE_DIR = STEP6_DIR / "cache"
SMOKE_BENCH_JSON = STEP6_DIR / "smoke_speed_benchmark.json"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP6_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import bootstrap_summary, err_best, paired_bootstrap_delta
from eval_step3_combined import _align_pair, _l1_pair_dist, load_episode_signals, load_zoom_v3_docs
from eval_step4_micro_var import CANDIDATE_POLICIES as STEP4_CANDIDATE_POLICIES
from eval_step4_micro_var import _median_3, _pair_eq
from eval_step4_micro_var import predict_policy as predict_step4_policy
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from step3_adaptive_zoom_v3 import _enforce_ibjjf_no_one, load_strict_split_manifest
from step4_micro_var import load_hero_t5_map, select_micro_var_targets
from step6_micro_var_v4 import (
    HARD_MAX_BUDGET_USD,
    STEP4_FROZEN_CHAMPION_POLICY,
    load_step4_docs,
    load_v4_predictions,
    select_step6_v4_targets,
    sum_step6_spend_usd,
)

CANDIDATE_POLICIES: tuple[str, ...] = (
    "direct_AB",
    "direct_B_only",
    "4witness_consensus",
    "3witness_median_with_v4_var",
    "v4_var_if_agrees_v4",
)


def _median_4_aligned(
    anchor: tuple[int, int],
    w1: tuple[int, int],
    w2: tuple[int, int],
    w3: tuple[int, int],
) -> tuple[int, int]:
    """Order-aligned IBJJF-legal 4-witness median anchored on highest-res witness."""
    a1, b1 = _align_pair(anchor[0], anchor[1], w1[0], w1[1])
    a2, b2 = _align_pair(anchor[0], anchor[1], w2[0], w2[1])
    a3, b3 = _align_pair(anchor[0], anchor[1], w3[0], w3[1])
    pa = round(float(np.median([anchor[0], a1, a2, a3])))
    pb = round(float(np.median([anchor[1], b1, b2, b3])))
    return _enforce_ibjjf_no_one(max(0, pa), max(0, pb))


def _micro_var_v4_confirmed_new_raise(m6_doc: dict[str, Any]) -> bool:
    """Checks if Step 6 Micro-VAR v4 explicitly confirmed points on a LOCAL_ALARM-only clip."""
    clips = m6_doc.get("clips") or []
    alarm_only_cids = {
        int(c["clip_id"])
        for c in clips
        if bool(c.get("has_local_alarm")) and (not bool(c.get("has_zoom_event")))
    }
    if not alarm_only_cids:
        return False
    for ev in m6_doc.get("events") or []:
        if int(ev.get("clip_id", 0) or 0) in alarm_only_cids and int(ev.get("points", 0) or 0) > 0:
            return True
    for vd in m6_doc.get("clip_verdicts") or []:
        if (
            int(vd.get("clip_id", 0) or 0) in alarm_only_cids
            and str(vd.get("verdict") or "") == "confirmed_points"
        ):
            return True
    return False


def _4witness_dispute_vote(
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    var_pair: tuple[int, int],
    v4_pair: tuple[int, int],
) -> tuple[int, int]:
    """Combines {Hero, Zoom, Best Micro-VAR, Fast-CV v4} on disputed matches (Hero != Zoom)."""
    # If Micro-VAR agrees with ANY of {Hero, Zoom, Fast-CV v4}, adopt that confirmed majority
    if _pair_eq(var_pair, h_pair):
        return h_pair
    if _pair_eq(var_pair, z_pair):
        return z_pair
    if _pair_eq(var_pair, v4_pair):
        return var_pair
    # Otherwise if Fast-CV v4 breaks the tie between Hero and Zoom, adopt that 2-witness majority
    if _pair_eq(v4_pair, h_pair):
        return h_pair
    if _pair_eq(v4_pair, z_pair):
        return z_pair
    # All 4 differ: clean IBJJF-legal 4-witness median anchored on high-res Micro-VAR
    return _median_4_aligned(var_pair, h_pair, z_pair, v4_pair)


def predict_step6_policy(
    policy: str,
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    v4_pair: tuple[int, int],
    m4_doc: dict[str, Any] | None,
    t4_info: dict[str, Any] | None,
    m6_doc: dict[str, Any] | None,
    t6_info: dict[str, Any] | None,
) -> tuple[int, int]:
    """Applies a 100% uniform, zero-GT Step 6 4-witness policy to one match."""
    trig_a = _l1_pair_dist(h_pair[0], h_pair[1], z_pair[0], z_pair[1]) > 0.0
    m4_pair = (int(m4_doc["points_a"]), int(m4_doc["points_b"])) if m4_doc is not None else None
    m6_pair = (int(m6_doc["points_a"]), int(m6_doc["points_b"])) if m6_doc is not None else None
    s4_champ = predict_step4_policy(STEP4_FROZEN_CHAMPION_POLICY, z_pair, h_pair, m4_doc, t4_info)

    trig_v4a = bool(t6_info and t6_info.get("trig_v4a"))
    trig_v4b = bool(t6_info and t6_info.get("trig_v4b"))

    if policy == "direct_AB":
        if m6_pair is not None and (trig_v4a or trig_v4b):
            return m6_pair
        if trig_a and m4_pair is not None:
            return m4_pair
        return z_pair

    if policy == "direct_B_only":
        if m6_pair is not None and trig_v4b:
            return m6_pair
        if trig_a and m4_pair is not None:
            return m4_pair
        return z_pair

    if policy == "4witness_consensus":
        if trig_v4a and m6_doc is not None and m6_pair is not None:
            if _pair_eq(m6_pair, z_pair):
                return z_pair
            if _pair_eq(m6_pair, v4_pair) or _micro_var_v4_confirmed_new_raise(m6_doc):
                return m6_pair
            return z_pair
        if trig_v4b and m6_pair is not None:
            return _4witness_dispute_vote(z_pair, h_pair, m6_pair, v4_pair)
        if trig_a and m4_pair is not None:
            return _4witness_dispute_vote(z_pair, h_pair, m4_pair, v4_pair)
        return z_pair

    if policy == "3witness_median_with_v4_var":
        if trig_a:
            best_var = m6_pair if (trig_v4b and m6_pair is not None) else m4_pair
            if best_var is None:
                return z_pair
            if _pair_eq(best_var, h_pair):
                return h_pair
            if _pair_eq(best_var, z_pair):
                return z_pair
            return _median_3(z_pair, h_pair, best_var)
        return z_pair

    if policy == "v4_var_if_agrees_v4":
        if trig_v4a and m6_pair is not None:
            return m6_pair if _pair_eq(m6_pair, v4_pair) else z_pair
        if trig_v4b and m6_pair is not None:
            if _pair_eq(m6_pair, v4_pair) or _pair_eq(m6_pair, h_pair) or _pair_eq(m6_pair, z_pair):
                return m6_pair
            return s4_champ
        return s4_champ

    raise ValueError(f"Unknown Step 6 policy: {policy}")


def _train322_error_breakdown(
    train_ids: list[str],
    gold: dict[str, dict[str, Any]],
    preds: dict[str, tuple[int, int]],
    s4_champ_preds: dict[str, tuple[int, int]],
    zoom_preds: dict[str, tuple[int, int]],
    hero_map: dict[str, tuple[int, int]],
    v4_preds: dict[str, dict[str, Any]],
    targets6: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Strict Train-322-ONLY error breakdown (NEVER touches Dev-Val-87)."""
    l1_buckets = Counter()
    err_buckets = Counter()
    mechanisms = Counter()
    by_slice: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for mid in train_ids:
        g = gold[mid]
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        pa, pb = preds[mid]
        s4a, s4b = s4_champ_preds[mid]
        za, zb = zoom_preds[mid]
        ha, hb = hero_map[mid]
        v4a, v4b = int(v4_preds[mid]["pred_pts"][0]), int(v4_preds[mid]["pred_pts"][1])

        d_same = abs(pa - ga) + abs(pb - gb)
        d_swap = abs(pa - gb) + abs(pb - ga)
        l1_best = min(d_same, d_swap)
        eb = 0.5 * float(l1_best)
        es4 = err_best(s4a, s4b, ga, gb)
        ez = err_best(za, zb, ga, gb)
        eh = err_best(ha, hb, ga, gb)
        ev4 = err_best(v4a, v4b, ga, gb)

        pa_al, pb_al = (pa, pb) if d_same <= d_swap else (pb, pa)
        swapped = d_swap < d_same

        if l1_best == 0:
            l1_buckets["exact_0"] += 1
        elif l1_best == 1:
            l1_buckets["off_by_1"] += 1
        elif l1_best == 2:
            l1_buckets["off_by_2"] += 1
        elif l1_best == 3:
            l1_buckets["off_by_3"] += 1
        else:
            l1_buckets["off_by_4_plus"] += 1

        if eb == 0.0:
            err_buckets["exact_0.0"] += 1
        elif eb <= 1.0:
            err_buckets["err_0.5_to_1.0"] += 1
        elif eb <= 1.5:
            err_buckets["err_1.5"] += 1
        elif eb <= 2.0:
            err_buckets["err_2.0"] += 1
        else:
            err_buckets["err_gt_2.0"] += 1

        if l1_best == 0:
            mechanisms["exact_polarity_swap_only" if swapped else "exact_aligned"] += 1
        else:
            if swapped:
                mechanisms["nonexact_with_polarity_swap"] += 1
            if pa_al <= ga and pb_al <= gb and (pa_al + pb_al) < (ga + gb):
                mechanisms["missed_raise_undercount"] += 1
            elif pa_al >= ga and pb_al >= gb and (pa_al + pb_al) > (ga + gb):
                mechanisms["false_positive_overcount"] += 1
            elif (pa_al + pb_al) == (ga + gb):
                mechanisms["side_attribution_or_value_shift_same_total"] += 1
            else:
                mechanisms["mixed_value_or_both_directions"] += 1

        ti = targets6.get(mid)
        if ti is None:
            sl = "non_triggered_step6"
        elif ti["trig_v4a"]:
            sl = "trigger_V4A_agree_gap"
        else:
            sl = "trigger_V4B_disputed_s4_mismatch"

        for bucket in (sl, "all_triggered_step6") if ti is not None else (sl,):
            by_slice[bucket]["step6"].append(eb)
            by_slice[bucket]["step4_champ"].append(es4)
            by_slice[bucket]["zoom_v3"].append(ez)
            by_slice[bucket]["hero_t5"].append(eh)
            by_slice[bucket]["fast_cv_v4"].append(ev4)

    slice_summary = {}
    for sl, d in sorted(by_slice.items()):
        slice_summary[sl] = {
            "n": len(d["step6"]),
            "step6": bootstrap_summary(d["step6"]),
            "step4_champ": bootstrap_summary(d["step4_champ"]),
            "zoom_v3": bootstrap_summary(d["zoom_v3"]),
            "hero_t5": bootstrap_summary(d["hero_t5"]),
            "fast_cv_v4": bootstrap_summary(d["fast_cv_v4"]),
            "step6_vs_step4_champ": paired_bootstrap_delta(d["step6"], d["step4_champ"]),
            "step6_vs_zoom_v3": paired_bootstrap_delta(d["step6"], d["zoom_v3"]),
            "step6_vs_hero_t5": paired_bootstrap_delta(d["step6"], d["hero_t5"]),
        }

    return {
        "n_train": len(train_ids),
        "l1_total_point_error_counts": dict(l1_buckets),
        "err_best_half_l1_counts": dict(err_buckets),
        "mechanism_counts": dict(mechanisms),
        "by_trigger_slice_train322": slice_summary,
    }


def main() -> int:
    split_ctx = load_strict_split_manifest()
    train_ids: list[str] = split_ctx["train_ids"]
    dev_ids: list[str] = split_ctx["dev_ids"]
    heldout_ids: set[str] = split_ctx["heldout_ids"]
    allowed_ids: set[str] = split_ctx["allowed_ids"]
    gold: dict[str, dict[str, Any]] = split_ctx["gold_by_id"]

    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(heldout_ids) == 103
    assert not ((set(train_ids) | set(dev_ids)) & heldout_ids)

    hero_map = load_hero_t5_map()
    zoom_docs = load_zoom_v3_docs(train_ids, dev_ids)
    eps_by_mid = load_episode_signals(train_ids, dev_ids)
    s4_targets, _ = select_micro_var_targets(train_ids, dev_ids, zoom_docs, hero_map, eps_by_mid)
    s4_docs = load_step4_docs(allowed_ids, heldout_ids)
    v4_preds = load_v4_predictions(train_ids, dev_ids, heldout_ids)

    targets6, trig6_summary = select_step6_v4_targets(
        train_ids, dev_ids, zoom_docs, hero_map, s4_docs, s4_targets, v4_preds, max_combined=145
    )

    zoom_preds = {
        m: (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]))
        for m in train_ids + dev_ids
    }
    v4_pairs = {
        m: (int(v4_preds[m]["pred_pts"][0]), int(v4_preds[m]["pred_pts"][1]))
        for m in train_ids + dev_ids
    }

    # Load Step 6 Micro-VAR v4 caches & collect aggregate speed/IO/crop telemetry (zero Heldout access!)
    m6_docs: dict[str, dict[str, Any]] = {}
    tier_counts = Counter()
    io_mode_counts = Counter()
    thinking_counts = Counter()
    io_decode_secs: list[float] = []
    render_encode_secs: list[float] = []
    upload_secs: list[float] = []
    api_secs: list[float] = []
    total_secs: list[float] = []
    clips_list: list[int] = []
    frames_list: list[int] = []
    sec_list: list[float] = []
    kp_guided_pcts: list[float] = []
    fallback_pcts: list[float] = []
    glare_matches = 0

    if CACHE_DIR.is_dir():
        for fp in sorted(CACHE_DIR.glob("*.json")):
            if fp.name.startswith("_"):
                continue
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                d = json.loads(fp.read_text(encoding="utf-8"))
                mid = str(d.get("match_id") or fp.stem)
                assert mid not in heldout_ids, f"HELDOUT-103 LEAKAGE BLOCKED: {mid}"
                if mid not in allowed_ids:
                    continue
                if d.get("points_a") is None or d.get("points_b") is None:
                    continue
                m6_docs[mid] = d
                tier_counts[str(d.get("service_tier") or "unknown")] += 1
                thinking_counts[str(d.get("thinking_level") or "unknown")] += 1
                vm = d.get("video_meta") or {}
                io_mode_counts[str(vm.get("io_mode") or "unknown")] += 1
                if vm.get("io_decode_sec") is not None:
                    io_decode_secs.append(float(vm["io_decode_sec"]))
                if vm.get("render_encode_sec") is not None:
                    render_encode_secs.append(float(vm["render_encode_sec"]))
                if d.get("upload_sec") is not None:
                    upload_secs.append(float(d["upload_sec"]))
                if d.get("api_latency_ms") is not None:
                    api_secs.append(float(d["api_latency_ms"]) / 1000.0)
                if d.get("latency_ms") is not None:
                    total_secs.append(float(d["latency_ms"]) / 1000.0)
                if vm.get("n_clips"):
                    clips_list.append(int(vm["n_clips"]))
                if vm.get("n_frames"):
                    frames_list.append(int(vm["n_frames"]))
                if vm.get("active_footage_sec"):
                    sec_list.append(float(vm["active_footage_sec"]))
                if vm.get("n_active_frames"):
                    kp_guided_pcts.append(
                        100.0
                        * float(vm.get("n_kp_hand_guided_frames", 0))
                        / max(1.0, float(vm["n_active_frames"]))
                    )
                if vm.get("fallback_frame_pct") is not None:
                    fallback_pcts.append(float(vm["fallback_frame_pct"]))
                if int(vm.get("n_glare_recovered_frames", 0)) > 0:
                    glare_matches += 1

    tr_trig_ids = [m for m in train_ids if m in targets6]
    dv_trig_ids = [m for m in dev_ids if m in targets6]
    tr_cov = sum(1 for m in tr_trig_ids if m in m6_docs)
    dv_cov = sum(1 for m in dv_trig_ids if m in m6_docs)

    def _err(mid: str, pair: tuple[int, int]) -> float:
        g = gold[mid]
        return err_best(pair[0], pair[1], int(g["final_points_a"]), int(g["final_points_b"]))

    # Reconstruct all 4 reference baselines cleanly (verifying exact Step 4 LOVO reproduction!)
    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    assert len(streams) == 39

    tr_hero = [_err(m, hero_map[m]) for m in train_ids]
    dv_hero = [_err(m, hero_map[m]) for m in dev_ids]
    tr_zoom = [_err(m, zoom_preds[m]) for m in train_ids]
    dv_zoom = [_err(m, zoom_preds[m]) for m in dev_ids]

    # Exact Step 4 LOVO Champion OOF on Train-322 + frozen policy on Dev-Val-87
    s4_pol_preds_tr = {
        pol: {
            m: predict_step4_policy(pol, zoom_preds[m], hero_map[m], s4_docs.get(m), s4_targets.get(m))
            for m in train_ids
        }
        for pol in STEP4_CANDIDATE_POLICIES
    }
    s4_pol_errs_tr = {
        pol: {m: _err(m, s4_pol_preds_tr[pol][m]) for m in train_ids}
        for pol in STEP4_CANDIDATE_POLICIES
    }
    s4_lovo_preds_tr: dict[str, tuple[int, int]] = {}
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_s4 = min(
            STEP4_CANDIDATE_POLICIES,
            key=lambda p: float(np.mean([s4_pol_errs_tr[p][m] for m in in_mids])),
        )
        for m in by_stream[st]:
            s4_lovo_preds_tr[m] = s4_pol_preds_tr[best_s4][m]

    tr_s4_champ = [_err(m, s4_lovo_preds_tr[m]) for m in train_ids]
    dv_s4_champ = [
        _err(
            m,
            predict_step4_policy(
                STEP4_FROZEN_CHAMPION_POLICY,
                zoom_preds[m],
                hero_map[m],
                s4_docs.get(m),
                s4_targets.get(m),
            ),
        )
        for m in dev_ids
    ]
    tr_s4_maj = [s4_pol_errs_tr["3witness_majority_ABC"][m] for m in train_ids]
    dv_s4_maj = [
        _err(
            m,
            predict_step4_policy(
                "3witness_majority_ABC",
                zoom_preds[m],
                hero_map[m],
                s4_docs.get(m),
                s4_targets.get(m),
            ),
        )
        for m in dev_ids
    ]

    # Verify exact reproduction of published Step 4 numbers
    assert abs(float(np.mean(tr_s4_champ)) - 0.5062) < 0.001, np.mean(tr_s4_champ)
    assert abs(float(np.mean(dv_s4_champ)) - 0.4540) < 0.001, np.mean(dv_s4_champ)
    assert abs(float(np.mean(tr_s4_maj)) - 0.5357) < 0.001, np.mean(tr_s4_maj)
    assert abs(float(np.mean(dv_s4_maj)) - 0.4195) < 0.001, np.mean(dv_s4_maj)

    # Precompute Train-322 predictions & errors for every Step 6 candidate policy
    tr_pol_preds: dict[str, dict[str, tuple[int, int]]] = {}
    tr_pol_errs: dict[str, dict[str, float]] = {}
    for pol in CANDIDATE_POLICIES:
        tr_pol_preds[pol] = {
            m: predict_step6_policy(
                pol,
                zoom_preds[m],
                hero_map[m],
                v4_pairs[m],
                s4_docs.get(m),
                s4_targets.get(m),
                m6_docs.get(m),
                targets6.get(m),
            )
            for m in train_ids
        }
        tr_pol_errs[pol] = {m: _err(m, tr_pol_preds[pol][m]) for m in train_ids}

    # Strict 39-fold stream-disjoint LOVO selector on Train-322 ONLY
    tr_lovo_oof_preds: dict[str, tuple[int, int]] = {}
    tr_lovo_oof_errs: dict[str, float] = {}
    fold_wins = Counter()
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_pol = min(
            CANDIDATE_POLICIES,
            key=lambda p: float(np.mean([tr_pol_errs[p][m] for m in in_mids])),
        )
        fold_wins[best_pol] += 1
        for m in by_stream[st]:
            tr_lovo_oof_preds[m] = tr_pol_preds[best_pol][m]
            tr_lovo_oof_errs[m] = tr_pol_errs[best_pol][m]

    # Freeze winning Step 6 policy strictly on Train-322 BEFORE touching Cold Dev-Val-87
    frozen_policy = min(
        CANDIDATE_POLICIES,
        key=lambda p: float(np.mean([tr_pol_errs[p][m] for m in train_ids])),
    )

    def _eval_dev_policy(pol: str) -> list[float]:
        return [
            _err(
                m,
                predict_step6_policy(
                    pol,
                    zoom_preds[m],
                    hero_map[m],
                    v4_pairs[m],
                    s4_docs.get(m),
                    s4_targets.get(m),
                    m6_docs.get(m),
                    targets6.get(m),
                ),
            )
            for m in dev_ids
        ]

    # Evaluate primary Step 6 models on Train-322 and Cold Dev-Val-87 (aggregate ONLY on Dev-Val!)
    tr_direct = [tr_pol_errs["direct_AB"][m] for m in train_ids]
    dv_direct = _eval_dev_policy("direct_AB")

    tr_cons = [tr_pol_errs["4witness_consensus"][m] for m in train_ids]
    dv_cons = _eval_dev_policy("4witness_consensus")

    tr_lovo = [tr_lovo_oof_errs[m] for m in train_ids]
    dv_lovo = _eval_dev_policy(frozen_policy)

    def _pack(
        tr_e: list[float],
        dv_e: list[float],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "train_322": bootstrap_summary(tr_e),
            "dev_val_87": bootstrap_summary(dv_e),
            "generalization_gap": round(float(np.mean(dv_e) - np.mean(tr_e)), 4),
            "train_vs_hero_t5": paired_bootstrap_delta(tr_e, tr_hero),
            "dev_vs_hero_t5": paired_bootstrap_delta(dv_e, dv_hero),
            "train_vs_zoom_v3": paired_bootstrap_delta(tr_e, tr_zoom),
            "dev_vs_zoom_v3": paired_bootstrap_delta(dv_e, dv_zoom),
            "train_vs_step4_champion": paired_bootstrap_delta(tr_e, tr_s4_champ),
            "dev_vs_step4_champion": paired_bootstrap_delta(dv_e, dv_s4_champ),
            "train_vs_step4_3witness_majority": paired_bootstrap_delta(tr_e, tr_s4_maj),
            "dev_vs_step4_3witness_majority": paired_bootstrap_delta(dv_e, dv_s4_maj),
        }
        if extra:
            out.update(extra)
        return out

    tot_tbl, tot_cons, tot_calls = sum_step6_spend_usd()

    # Train-322-ONLY candidate policy table (never inspect unchosen policies on Dev-Val-87!)
    tr_policy_table = {}
    for pol in CANDIDATE_POLICIES:
        errs_p = [tr_pol_errs[pol][m] for m in train_ids]
        tr_policy_table[pol] = {
            "train_322": bootstrap_summary(errs_p),
            "train_vs_hero_t5": paired_bootstrap_delta(errs_p, tr_hero),
            "train_vs_zoom_v3": paired_bootstrap_delta(errs_p, tr_zoom),
            "train_vs_step4_champion": paired_bootstrap_delta(errs_p, tr_s4_champ),
            "train_vs_step4_3witness_majority": paired_bootstrap_delta(errs_p, tr_s4_maj),
        }

    # Aggregate 4-witness agreement diagnostics (counts only, zero Dev-Val per-match inspection)
    def _witness_agreement_counts(mids: list[str]) -> dict[str, Any]:
        v4a_n = v4a_eq_z = v4a_eq_v4 = v4a_new_raise = v4a_other = 0
        v4b_n = v4b_eq_v4 = v4b_eq_h = v4b_eq_z = v4b_all_diff = 0
        for m in mids:
            ti = targets6.get(m)
            if ti is None or m not in m6_docs:
                continue
            mp = (int(m6_docs[m]["points_a"]), int(m6_docs[m]["points_b"]))
            if ti["trig_v4a"]:
                v4a_n += 1
                if _pair_eq(mp, zoom_preds[m]):
                    v4a_eq_z += 1
                elif _pair_eq(mp, v4_pairs[m]):
                    v4a_eq_v4 += 1
                elif _micro_var_v4_confirmed_new_raise(m6_docs[m]):
                    v4a_new_raise += 1
                else:
                    v4a_other += 1
            else:
                v4b_n += 1
                if _pair_eq(mp, v4_pairs[m]):
                    v4b_eq_v4 += 1
                elif _pair_eq(mp, hero_map[m]):
                    v4b_eq_h += 1
                elif _pair_eq(mp, zoom_preds[m]):
                    v4b_eq_z += 1
                else:
                    v4b_all_diff += 1
        return {
            "v4a": {
                "n_cached": v4a_n,
                "m6_agrees_zoom_hero": v4a_eq_z,
                "m6_agrees_fast_cv_v4": v4a_eq_v4,
                "m6_confirmed_new_raise_other": v4a_new_raise,
                "m6_other_diff": v4a_other,
            },
            "v4b": {
                "n_cached": v4b_n,
                "m6_agrees_fast_cv_v4": v4b_eq_v4,
                "m6_agrees_hero": v4b_eq_h,
                "m6_agrees_zoom": v4b_eq_z,
                "all_differ": v4b_all_diff,
            },
        }

    smoke_bench = (
        json.loads(SMOKE_BENCH_JSON.read_text(encoding="utf-8"))
        if SMOKE_BENCH_JSON.is_file()
        else {}
    )
    mean_io_decode = float(np.mean(io_decode_secs)) if io_decode_secs else 0.0
    mean_render_encode = float(np.mean(render_encode_secs)) if render_encode_secs else 0.0
    mean_upload = float(np.mean(upload_secs)) if upload_secs else 0.0
    mean_api = float(np.mean(api_secs)) if api_secs else 0.0
    mean_total = float(np.mean(total_secs)) if total_secs else 0.0

    results: dict[str, Any] = {
        "version": "uniform_v2_step6_v4_driven_micro_var_4witness",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {
            "strict_3way_split_verified": True,
            "heldout_103_touched": 0,
            "zero_dev_val_per_match_inspection": True,
            "strict_39fold_lovo_train322_only": True,
            "masked_video_only_audio_stripped": True,
            "zero_anchoring_blind_prompt": True,
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
            "budget_within_cap": tot_tbl <= HARD_MAX_BUDGET_USD,
        },
        "trigger_summary": trig6_summary,
        "spend_and_coverage": {
            "train_322_triggered_cached": f"{tr_cov}/{len(tr_trig_ids)}",
            "dev_val_87_triggered_cached": f"{dv_cov}/{len(dv_trig_ids)}",
            "total_cached_matches": len(m6_docs),
            "pricing_table_cost_usd": tot_tbl,
            "conservative_cost_usd": tot_cons,
            "api_calls": tot_calls,
            "mean_cost_per_call_usd": round(tot_tbl / max(1, tot_calls), 5),
            "service_tier_counts": dict(tier_counts),
            "thinking_level_counts": dict(thinking_counts),
            "mean_clips_per_match": round(float(np.mean(clips_list)), 2) if clips_list else 0.0,
            "mean_active_sec_per_match": round(float(np.mean(sec_list)), 2) if sec_list else 0.0,
            "mean_frames_per_match": round(float(np.mean(frames_list)), 1) if frames_list else 0.0,
            "mean_kp_hand_guided_pct": round(float(np.mean(kp_guided_pcts)), 1)
            if kp_guided_pcts
            else 0.0,
            "mean_fallback_frame_pct": round(float(np.mean(fallback_pcts)), 1)
            if fallback_pcts
            else 0.0,
            "matches_with_glare_recovery": glare_matches,
        },
        "io_and_latency_telemetry": {
            "io_mode_counts": dict(io_mode_counts),
            "http_range_success_pct": round(
                100.0 * io_mode_counts.get("http_range", 0) / max(1, len(m6_docs)), 1
            ),
            "mean_io_decode_sec": round(mean_io_decode, 2),
            "p90_io_decode_sec": round(float(np.percentile(io_decode_secs, 90)), 2)
            if io_decode_secs
            else 0.0,
            "mean_render_encode_sec": round(mean_render_encode, 2),
            "p90_render_encode_sec": round(float(np.percentile(render_encode_secs, 90)), 2)
            if render_encode_secs
            else 0.0,
            "mean_upload_sec": round(mean_upload, 2),
            "mean_local_io_render_upload_sec": round(mean_render_encode + mean_upload, 2),
            "mean_api_latency_sec": round(mean_api, 2),
            "mean_e2e_wall_sec": round(mean_total, 2),
            "reference_step3a_triple_transcode_local_sec": 90.9,
            "reference_step4_full_dl_local_sec": 14.78,
            "speedup_render_vs_step3a_90p9s_x": round(
                90.9 / max(0.01, mean_render_encode), 2
            )
            if mean_render_encode > 0
            else 0.0,
            "speedup_io_decode_vs_step3a_90p9s_x": round(
                90.9 / max(0.01, mean_io_decode), 2
            )
            if mean_io_decode > 0
            else 0.0,
            "speedup_local_vs_step4_14p78s_x": round(
                14.78 / max(0.01, mean_render_encode + mean_upload), 2
            )
            if (mean_render_encode + mean_upload) > 0
            else 0.0,
        },
        "train322_smoke_and_speed_benchmark": smoke_bench,
        "witness_agreement_counts": {
            "train_322": _witness_agreement_counts(train_ids),
            "dev_val_87": _witness_agreement_counts(dev_ids),
        },
        "models": {
            "uniform_baseline_v7_hero_t5": _pack(tr_hero, dv_hero),
            "uniform_adaptive_zoom_v3": _pack(tr_zoom, dv_zoom),
            "step4_lovo_champion": _pack(
                tr_s4_champ,
                dv_s4_champ,
                {"frozen_policy": STEP4_FROZEN_CHAMPION_POLICY},
            ),
            "step4_3witness_majority": _pack(
                tr_s4_maj,
                dv_s4_maj,
                {"policy": "3witness_majority_ABC"},
            ),
            "step6_v4_micro_var_direct": _pack(
                tr_direct,
                dv_direct,
                {"fitted_params": 0, "policy": "direct_AB"},
            ),
            "step6_4witness_consensus": _pack(
                tr_cons,
                dv_cons,
                {"fitted_params": 0, "policy": "4witness_consensus"},
            ),
            "step6_lovo_frozen_champion": _pack(
                tr_lovo,
                dv_lovo,
                {
                    "fitted_params": 1,
                    "frozen_policy": frozen_policy,
                    "lovo_39fold_selection_counts": dict(fold_wins),
                },
            ),
        },
        "train322_only_diagnostics": {
            "candidate_policies_train322": tr_policy_table,
            "error_breakdown_lovo_oof": _train322_error_breakdown(
                train_ids,
                gold,
                tr_lovo_oof_preds,
                s4_lovo_preds_tr,
                zoom_preds,
                hero_map,
                v4_preds,
                targets6,
            ),
            "error_breakdown_4witness_consensus": _train322_error_breakdown(
                train_ids,
                gold,
                tr_pol_preds["4witness_consensus"],
                s4_lovo_preds_tr,
                zoom_preds,
                hero_map,
                v4_preds,
                targets6,
            ),
            "error_breakdown_direct_AB": _train322_error_breakdown(
                train_ids,
                gold,
                tr_pol_preds["direct_AB"],
                s4_lovo_preds_tr,
                zoom_preds,
                hero_map,
                v4_preds,
                targets6,
            ),
        },
    }

    out_path = STEP6_DIR / "step6_results.json"
    _atomic_write_json(out_path, results)

    print(f"Wrote {out_path}")
    io_t = results["io_and_latency_telemetry"]
    print(
        f"Coverage: Train-322 {tr_cov}/{len(tr_trig_ids)} | Dev-Val-87 {dv_cov}/{len(dv_trig_ids)} | "
        f"Spend: ${tot_tbl:.4f} pricing_table (${tot_cons:.4f} conservative, {tot_calls} calls, tiers={dict(tier_counts)})"
    )
    print(
        f"I/O Speed: io_decode={io_t['mean_io_decode_sec']:.2f}s render_encode={io_t['mean_render_encode_sec']:.2f}s "
        f"({io_t['speedup_render_vs_step3a_90p9s_x']:.2f}x vs Step 3A 90.9s) | "
        f"http_range={io_t['http_range_success_pct']:.1f}% | kp_guided={results['spend_and_coverage']['mean_kp_hand_guided_pct']:.1f}%"
    )
    print(f"4-Witness Votes: {json.dumps(results['witness_agreement_counts'])}")
    print("\n--- Train-322 Candidate Policies (39-fold LOVO input) ---")
    for pol, pd in tr_policy_table.items():
        t3 = pd["train_322"]
        d4 = pd["train_vs_step4_champion"]
        print(
            f"  {pol:30s} | Tr322: {t3['mean_mae']:.4f}+/-{t3['se']:.4f} "
            f"(ex {t3['exact_pct']:.1f}%, <=2 {t3['le2_pct']:.1f}%) "
            f"| vs S4Champ: {d4['delta_mae']:+.4f} (p={d4['p_one_sided_improve']:.4f}, W/T/L={d4['wins']}/{d4['ties']}/{d4['losses']})"
        )
    print("\n--- Final Model Comparison (Train-322 & Cold Dev-Val-87 Aggregate ONLY) ---")
    for k, v in results["models"].items():
        tr = v["train_322"]
        dv = v["dev_val_87"]
        p_tr_h = v["train_vs_hero_t5"]["p_one_sided_improve"]
        p_dv_h = v["dev_vs_hero_t5"]["p_one_sided_improve"]
        p_tr_z = v["train_vs_zoom_v3"]["p_one_sided_improve"]
        p_dv_z = v["dev_vs_zoom_v3"]["p_one_sided_improve"]
        p_tr_s4 = v["train_vs_step4_champion"]["p_one_sided_improve"]
        p_dv_s4 = v["dev_vs_step4_champion"]["p_one_sided_improve"]
        print(
            f"  {k:30s} | Tr322: {tr['mean_mae']:.4f}+/-{tr['se']:.4f} (ex {tr['exact_pct']:.1f}%, <=2 {tr['le2_pct']:.1f}%) "
            f"| Dev87: {dv['mean_mae']:.4f}+/-{dv['se']:.4f} (ex {dv['exact_pct']:.1f}%, <=2 {dv['le2_pct']:.1f}%) "
            f"| gap={v['generalization_gap']:+.4f} "
            f"| p_H={p_tr_h:.4f}/{p_dv_h:.4f} p_Z={p_tr_z:.4f}/{p_dv_z:.4f} p_S4={p_tr_s4:.4f}/{p_dv_s4:.4f}"
        )
        if "frozen_policy" in v and "lovo_39fold_selection_counts" in v:
            print(
                f"    frozen_policy={v['frozen_policy']} | lovo_39fold_counts={v['lovo_39fold_selection_counts']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
