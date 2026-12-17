#!/usr/bin/env python3
"""Step 3 Combined Cold Evaluation (Uniform-v2, $0.00 extra API spend).

Evaluates strictly Train-322 39-fold stream-disjoint LOVO combinations of:
  - Track 3A: Uniform Adaptive Zoom v3 (322/322 Train-322 parity, 87/87 Pure v3 Cold Dev-Val-87)
  - Track 3B: Qwen2.5-VL-3B-LoRA (strict Train-322 OOF + cold 3-fold Dev-Val-87 ensemble)
  - Step 2:   Hand Student v3 (15 fps glare-robust ViT-B/14 + armband polarity head)
  - Step 1:   Uniform Baseline v7 (Hero T5, 100% uniform production baseline)

Hard Invariants:
  1. Uses split_manifest_v2.json strictly (Train-322, Dev-Val-87, Heldout-103 LOCKED).
  2. Asserts 0 Heldout-103 overlap and 0 stream overlap between Train-322 and Dev-Val-87.
  3. Fits ALL scalar thresholds strictly inside Train-322 via 39-fold stream-disjoint LOVO,
     freezes them BEFORE touching Dev-Val-87, and evaluates COLD once on Dev-Val-87.
  4. ZERO per-match Dev-Val-87 printing or error inspection (aggregate metrics + 20k bootstrap ONLY).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
if str(UNIFORM_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFORM_DIR))

from build_step1_baselines import bootstrap_summary, err_best, paired_bootstrap_delta

SPLIT_MANIFEST = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
COMPLETE_410_READOUT = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_traincal410_complete/complete_410_readout.json"
FX2_V3_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2_student_v3_train322"
STEP3A_CACHE_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3/cache"
STEP3B_DIR = UNIFORM_DIR / "step3_vlm_lora"

LEGACY_ZOOM_DIRS: tuple[tuple[str, Path], ...] = (
    ("v9c", REPO_ROOT / "data/runtime/score_cycles/runs/v9/cache/v9c_wholematch_refzoom"),
    ("v10a", REPO_ROOT / "data/runtime/score_cycles/runs/v10/cache/v10a_zero_vlm_refzoom"),
    ("v12a", REPO_ROOT / "data/runtime/score_cycles/runs/v12/cache/v12a_unbroken_hijack_glare_zoom"),
)


def _ibjjf_legal(x: float) -> int:
    """Rounds non-negative float to nearest IBJJF-legal point total (never 1)."""
    n = max(0, round(x))
    if n == 1:
        return 2 if x >= 1.25 else 0
    return n


def _align_pair(pa: int, pb: int, qa: int, qb: int) -> tuple[int, int]:
    """Aligns (qa, qb) to (pa, pb) under minimal L1 order symmetry (no GT used)."""
    d_same = abs(pa - qa) + abs(pb - qb)
    d_swap = abs(pa - qb) + abs(pb - qa)
    return (qa, qb) if d_same <= d_swap else (qb, qa)


def _l1_pair_dist(pa: int, pb: int, qa: int, qb: int) -> float:
    return 0.5 * float(min(abs(pa - qa) + abs(pb - qb), abs(pa - qb) + abs(pb - qa)))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_zoom_v3_docs(train_ids: list[str], dev_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Loads Train-322 full-parity (v3 > v12a > v10a > v9c) and Dev-Val-87 pure v3 (87/87)."""
    docs: dict[str, dict[str, Any]] = {}
    train_set = set(train_ids)
    for src_name, src_dir in LEGACY_ZOOM_DIRS:
        if not src_dir.is_dir():
            continue
        for fp in src_dir.glob("*.json"):
            mid = fp.stem
            if mid not in train_set:
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            if d.get("points_a") is not None and d.get("points_b") is not None:
                d["_src"] = src_name
                docs[mid] = d

    for mid in train_ids + dev_ids:
        fp = STEP3A_CACHE_DIR / f"{mid}.json"
        if fp.is_file():
            d = json.loads(fp.read_text(encoding="utf-8"))
            if d.get("points_a") is not None and d.get("points_b") is not None:
                d["_src"] = "v3"
                docs[mid] = d

    for mid in train_ids:
        assert mid in docs, f"Missing Train-322 adaptive zoom doc: {mid}"
    for mid in dev_ids:
        assert mid in docs and docs[mid]["_src"] == "v3", f"Dev-Val-87 must be 100% pure v3: {mid}"
    return docs


def load_episode_signals(
    train_ids: list[str],
    dev_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Combines Hand Student v3 (15 fps npz) + strict OOF / cold 3-fold Qwen2.5-VL-3B-LoRA per episode."""
    bm = json.loads((STEP3B_DIR / "burst_manifest.json").read_text(encoding="utf-8"))
    fold_of_stream: dict[str, int] = bm["fold_of_stream"]
    preds_root = STEP3B_DIR / "preds"

    vlm_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    dev_accum: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    for k in range(3):
        fdir = preds_root / f"fold_{k}"
        for r in _load_jsonl(fdir / "oof_infer_preds.jsonl"):
            assert fold_of_stream.get(str(r["venue"]), -999) == k
            vlm_by_key[(str(r["match_id"]), int(r["ep_idx"]))] = r
        for r in _load_jsonl(fdir / "dev_infer_preds.jsonl"):
            assert str(r["venue"]) not in fold_of_stream
            dev_accum[(str(r["match_id"]), int(r["ep_idx"]))].append(r)

    for key, rows in dev_accum.items():
        assert len(rows) == 3
        ps = np.mean([r["ps"] for r in rows], axis=0)
        pv = np.mean([r["pv"] for r in rows], axis=0)
        phand = np.mean([r["phand"] for r in rows], axis=0)
        vlm_by_key[key] = {
            "ps": ps.tolist(),
            "pv": pv.tolist(),
            "phand": phand.tolist(),
            "p_armband_bin": float(np.mean([r["p_armband_bin"] for r in rows])),
        }

    # Pre-index Hand Student v3 episode features
    v3_cache: dict[str, dict[str, np.ndarray]] = {}
    for mid in train_ids + dev_ids:
        npz_p = FX2_V3_DIR / f"{mid}.npz"
        if npz_p.is_file():
            with np.load(npz_p, allow_pickle=True) as z:
                v3_cache[mid] = {
                    "dr_t": z["dr_t"].astype(np.float64),
                    "dr_ps": z["dr_ps"].astype(np.float32),
                    "dr_pv": z["dr_pv"].astype(np.float32),
                    "dr_phand": z["dr_phand"].astype(np.float32),
                }

    eps_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    allowed = set(train_ids) | set(dev_ids)
    for rec in bm["infer_records"]:
        mid = str(rec["match_id"])
        if mid not in allowed:
            continue
        ep_idx = int(rec["ep_idx"])
        t0 = float(rec["t0"])
        t1 = float(rec["t1"])
        vlm = vlm_by_key.get((mid, ep_idx))
        if vlm is None:
            continue

        # Hand Student v3 burst aggregation inside [t0 - 0.5, t1 + 0.5]
        s3_p_pts = float(rec.get("v3_p_pts_top3", 0.0) or 0.0)
        s3_pv = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
        s3_p_arm = 0.5
        z = v3_cache.get(mid)
        if z is not None and len(z["dr_t"]) > 0:
            m = (z["dr_t"] >= t0 - 0.5) & (z["dr_t"] <= t1 + 0.5)
            if np.any(m):
                ps_m = z["dr_ps"][m, 0]
                order = np.argsort(-ps_m)[: max(1, min(3, len(ps_m)))]
                s3_p_pts = float(np.mean(ps_m[order]))
                w = np.clip(ps_m[order], 1e-4, 1.0)
                w = w / np.sum(w)
                s3_pv = np.sum(z["dr_pv"][m][order] * w[:, None], axis=0)
                ph = np.sum(z["dr_phand"][m][order] * w[:, None], axis=0)
                s3_p_arm = float(ph[0] / max(1e-5, ph[0] + ph[1]))

        vlm_p_pts = float(vlm["ps"][0])
        vlm_pv = np.asarray(vlm["pv"], dtype=np.float32)
        val_choices = (2, 3, 4)
        s3_val = val_choices[int(np.argmax(s3_pv))]
        s3_val_conf = float(np.max(s3_pv))
        s3_eval = float(2.0 * s3_pv[0] + 3.0 * s3_pv[1] + 4.0 * s3_pv[2])
        vlm_eval = float(2.0 * vlm_pv[0] + 3.0 * vlm_pv[1] + 4.0 * vlm_pv[2])

        eps_by_mid[mid].append(
            {
                "ep_idx": ep_idx,
                "t0": t0,
                "t1": t1,
                "t_mid": 0.5 * (t0 + t1),
                "s3_p_pts": s3_p_pts,
                "s3_val": s3_val,
                "s3_val_conf": s3_val_conf,
                "s3_eval": s3_eval,
                "s3_p_arm": s3_p_arm,
                "vlm_p_pts": vlm_p_pts,
                "vlm_eval": vlm_eval,
            }
        )
    return eps_by_mid


def apply_missed_raise_rescue(
    doc: dict[str, Any],
    eps: list[dict[str, Any]],
    th_s3: float,
    th_vlm: float,
    th_val: float,
    gap_sec: float = 6.0,
) -> tuple[int, int]:
    """Adds high-confidence consensus missed raises (Hand Student v3 + Qwen2.5-VL-3B-LoRA)."""
    pa = int(doc["points_a"])
    pb = int(doc["points_b"])
    ev_times = [
        float(e.get("t_sec", e.get("timestamp_sec", -999.0)) or -999.0)
        for e in (doc.get("events") or [])
        if int(e.get("points", 0) or 0) > 0
    ]

    # Map armband polarity -> fighter side if existing events show consistent side dominance
    # Otherwise conservatively credit side A when armband >= 0.5 else side B (symmetry-invariant in total)
    side_arm_votes = {0: 0, 1: 0}
    for e in doc.get("events") or []:
        if int(e.get("points", 0) or 0) <= 0:
            continue
        side = str(e.get("fighter") or e.get("side") or "").upper()
        wb = str(e.get("wristband") or e.get("hand") or "").lower()
        if "no" not in wb and ("armband" in wb or "green" in wb or "yellow" in wb or "band" in wb):
            if "A" in side:
                side_arm_votes[0] += 1
            elif "B" in side:
                side_arm_votes[1] += 1
    armband_is_a = side_arm_votes[0] >= side_arm_votes[1]

    last_added = -999.0
    for ep in sorted(eps, key=lambda x: x["t_mid"]):
        if ep["s3_p_pts"] < th_s3 or ep["vlm_p_pts"] < th_vlm or ep["s3_val_conf"] < th_val:
            continue
        t_mid = float(ep["t_mid"])
        if any(abs(t_mid - et) <= gap_sec for et in ev_times):
            continue
        if (t_mid - last_added) <= gap_sec:
            continue
        pts = int(ep["s3_val"])
        is_arm = ep["s3_p_arm"] >= 0.5
        credit_a = is_arm if armband_is_a else (not is_arm)
        if pa == 0 and pb > 0 and abs(ep["s3_p_arm"] - 0.5) < 0.15:
            credit_a = False
        elif pb == 0 and pa > 0 and abs(ep["s3_p_arm"] - 0.5) < 0.15:
            credit_a = True
        if credit_a:
            pa += pts
        else:
            pb += pts
        last_added = t_mid
    return pa, pb


def blend_zoom_and_hero(
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    w_zoom: float,
) -> tuple[int, int]:
    """IBJJF-legal order-aligned weighted consensus between Adaptive Zoom v3 and Hero T5."""
    za, zb = z_pair
    ha, hb = _align_pair(za, zb, h_pair[0], h_pair[1])
    pa = _ibjjf_legal(w_zoom * za + (1.0 - w_zoom) * ha)
    pb = _ibjjf_legal(w_zoom * zb + (1.0 - w_zoom) * hb)
    return pa, pb


def witness_tiebreak_zoom_vs_hero(
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    witness_tot: float,
    margin: float,
    default_zoom: bool = True,
) -> tuple[int, int]:
    """3-Witness Tie-Breaker: when Zoom v3 and Hero T5 disagree, pick whichever is closer to $0 V3+LoRA witness."""
    if _l1_pair_dist(z_pair[0], z_pair[1], h_pair[0], h_pair[1]) == 0.0:
        return z_pair
    dz = abs(float(z_pair[0] + z_pair[1]) - witness_tot)
    dh = abs(float(h_pair[0] + h_pair[1]) - witness_tot)
    if dh + margin < dz:
        return h_pair
    if dz + margin < dh:
        return z_pair
    return z_pair if default_zoom else h_pair


def main() -> int:
    sp = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_ids = list(sp["train_match_ids"])
    dev_ids = list(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(held_ids) == 103
    assert not (set(train_ids) & set(dev_ids))
    assert not ((set(train_ids) | set(dev_ids)) & held_ids)

    gold: dict[str, dict[str, Any]] = {}
    for ln in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            gold[str(r["match_id"])] = r

    train_streams = {str(gold[m]["video_id"]) for m in train_ids}
    dev_streams = {str(gold[m]["video_id"]) for m in dev_ids}
    assert not (train_streams & dev_streams)

    comp = json.loads(COMPLETE_410_READOUT.read_text(encoding="utf-8"))
    hero_map = {str(r["match_id"]): (int(r["pred_pts"][0]), int(r["pred_pts"][1])) for r in comp["v7_hybrid_tier5_dual_var"]["per_match"]}
    zoom_docs = load_zoom_v3_docs(train_ids, dev_ids)
    eps_by_mid = load_episode_signals(train_ids, dev_ids)

    # Precompute independent $0 vision witness expected match total (Hand Student v3 + Qwen2.5-VL-3B-LoRA)
    witness_tot: dict[str, float] = {}
    for mid in train_ids + dev_ids:
        tot = 0.0
        for ep in eps_by_mid.get(mid, []):
            p_joint = 0.5 * (ep["s3_p_pts"] + ep["vlm_p_pts"])
            if p_joint >= 0.45:
                tot += p_joint * ep["s3_eval"]
        witness_tot[mid] = tot

    def _err(mid: str, pair: tuple[int, int]) -> float:
        g = gold[mid]
        return err_best(pair[0], pair[1], int(g["final_points_a"]), int(g["final_points_b"]))

    # Baselines
    tr_hero = [_err(m, hero_map[m]) for m in train_ids]
    dv_hero = [_err(m, hero_map[m]) for m in dev_ids]
    tr_zoom = [_err(m, (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]))) for m in train_ids]
    dv_zoom = [_err(m, (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]))) for m in dev_ids]

    # Group Train-322 by stream for strict 39-fold stream-disjoint LOVO
    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    assert len(streams) == 39

    # -------------------------------------------------------------------------
    # Combo 1: Missed-Raise Dual-Consensus Rescue (39-fold LOVO on Train-322)
    # -------------------------------------------------------------------------
    rescue_grid = [
        (th_s3, th_vlm, th_val)
        for th_s3 in (0.75, 0.85, 0.92, 0.999)
        for th_vlm in (0.75, 0.85, 0.92)
        for th_val in (0.75, 0.85)
    ]
    rescue_pre: dict[tuple[float, float, float], dict[str, float]] = {}
    for cfg in rescue_grid:
        rescue_pre[cfg] = {
            m: _err(m, apply_missed_raise_rescue(zoom_docs[m], eps_by_mid.get(m, []), *cfg))
            for m in train_ids
        }

    tr_rescue_oof_map: dict[str, float] = {}
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_cfg = min(rescue_grid, key=lambda c: float(np.mean([rescue_pre[c][m] for m in in_mids])))
        for m in by_stream[st]:
            tr_rescue_oof_map[m] = rescue_pre[best_cfg][m]
    frozen_rescue_cfg = min(rescue_grid, key=lambda c: float(np.mean([rescue_pre[c][m] for m in train_ids])))
    tr_rescue_oof = [tr_rescue_oof_map[m] for m in train_ids]
    dv_rescue_cold = [
        _err(m, apply_missed_raise_rescue(zoom_docs[m], eps_by_mid.get(m, []), *frozen_rescue_cfg))
        for m in dev_ids
    ]

    # -------------------------------------------------------------------------
    # Combo 2a: Uniform 2-Model IBJJF-Legal Consensus Blend (Zoom v3 + Hero T5)
    # -------------------------------------------------------------------------
    blend_grid = [0.35, 0.45, 0.50, 0.55, 0.65, 1.00]
    blend_pre: dict[float, dict[str, float]] = {
        w: {
            m: _err(m, blend_zoom_and_hero((int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"])), hero_map[m], w))
            for m in train_ids
        }
        for w in blend_grid
    }
    tr_blend_oof_map: dict[str, float] = {}
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_w = min(blend_grid, key=lambda w: float(np.mean([blend_pre[w][m] for m in in_mids])))
        for m in by_stream[st]:
            tr_blend_oof_map[m] = blend_pre[best_w][m]
    frozen_blend_w = min(blend_grid, key=lambda w: float(np.mean([blend_pre[w][m] for m in train_ids])))
    tr_blend_oof = [tr_blend_oof_map[m] for m in train_ids]
    dv_blend_cold = [
        _err(m, blend_zoom_and_hero((int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"])), hero_map[m], frozen_blend_w))
        for m in dev_ids
    ]

    # -------------------------------------------------------------------------
    # Combo 2b: 3-Witness Tie-Breaker (Zoom v3 + Hero T5 + $0 V3/Qwen-LoRA Witness)
    # -------------------------------------------------------------------------
    wit_grid = [(margin, dz) for margin in (0.0, 0.5, 1.0, 1.5, 2.5) for dz in (True, False)]
    wit_pre: dict[tuple[float, bool], dict[str, float]] = {
        cfg: {
            m: _err(
                m,
                witness_tiebreak_zoom_vs_hero(
                    (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"])),
                    hero_map[m],
                    witness_tot[m],
                    cfg[0],
                    cfg[1],
                ),
            )
            for m in train_ids
        }
        for cfg in wit_grid
    }
    tr_wit_oof_map: dict[str, float] = {}
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_cfg = min(wit_grid, key=lambda c: float(np.mean([wit_pre[c][m] for m in in_mids])))
        for m in by_stream[st]:
            tr_wit_oof_map[m] = wit_pre[best_cfg][m]
    frozen_wit_cfg = min(wit_grid, key=lambda c: float(np.mean([wit_pre[c][m] for m in train_ids])))
    tr_wit_oof = [tr_wit_oof_map[m] for m in train_ids]
    dv_wit_cold = [
        _err(
            m,
            witness_tiebreak_zoom_vs_hero(
                (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"])),
                hero_map[m],
                witness_tot[m],
                frozen_wit_cfg[0],
                frozen_wit_cfg[1],
            ),
        )
        for m in dev_ids
    ]

    def _pack(name: str, tr_e: list[float], dv_e: list[float], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "train_322": bootstrap_summary(tr_e),
            "dev_val_87": bootstrap_summary(dv_e),
            "generalization_gap": round(float(np.mean(dv_e) - np.mean(tr_e)), 4),
            "train_vs_hero_t5": paired_bootstrap_delta(tr_e, tr_hero),
            "dev_vs_hero_t5": paired_bootstrap_delta(dv_e, dv_hero),
            "train_vs_zoom_v3": paired_bootstrap_delta(tr_e, tr_zoom),
            "dev_vs_zoom_v3": paired_bootstrap_delta(dv_e, dv_zoom),
        }
        if extra:
            out.update(extra)
        return out

    # Agreement diagnostics (aggregate only!)
    tr_agree = sum(
        1
        for m in train_ids
        if _l1_pair_dist(int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]), hero_map[m][0], hero_map[m][1]) == 0.0
    )
    dv_agree = sum(
        1
        for m in dev_ids
        if _l1_pair_dist(int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]), hero_map[m][0], hero_map[m][1]) == 0.0
    )
    tr_agree_exact = sum(
        1
        for m in train_ids
        if _l1_pair_dist(int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]), hero_map[m][0], hero_map[m][1]) == 0.0
        and _err(m, hero_map[m]) == 0.0
    )
    dv_agree_exact = sum(
        1
        for m in dev_ids
        if _l1_pair_dist(int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]), hero_map[m][0], hero_map[m][1]) == 0.0
        and _err(m, hero_map[m]) == 0.0
    )

    results = {
        "version": "uniform_v2_step3_combined_eval",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {
            "heldout_103_locked": True,
            "zero_dev_val_per_match_inspection": True,
            "strict_39fold_lovo_train322_only": True,
            "extra_api_spend_usd": 0.0,
        },
        "agreement_diagnostics": {
            "train_322_agree_n": tr_agree,
            "train_322_agree_exact_pct": round(100.0 * tr_agree_exact / max(1, tr_agree), 2),
            "dev_val_87_agree_n": dv_agree,
            "dev_val_87_agree_exact_pct": round(100.0 * dv_agree_exact / max(1, dv_agree), 2),
        },
        "models": {
            "uniform_baseline_v7_hero_t5": _pack("hero_t5", tr_hero, dv_hero),
            "uniform_adaptive_zoom_v3": _pack("zoom_v3", tr_zoom, dv_zoom),
            "step3_missed_raise_consensus_rescue": _pack(
                "missed_raise_rescue",
                tr_rescue_oof,
                dv_rescue_cold,
                {"frozen_params": {"th_s3": frozen_rescue_cfg[0], "th_vlm": frozen_rescue_cfg[1], "th_val": frozen_rescue_cfg[2]}},
            ),
            "step3_uniform_2model_consensus_blend": _pack(
                "2model_blend",
                tr_blend_oof,
                dv_blend_cold,
                {"frozen_params": {"w_zoom": frozen_blend_w}},
            ),
            "step3_3witness_dispute_tiebreak": _pack(
                "3witness_tiebreak",
                tr_wit_oof,
                dv_wit_cold,
                {"frozen_params": {"margin": frozen_wit_cfg[0], "default_zoom": frozen_wit_cfg[1]}},
            ),
        },
    }

    out_path = UNIFORM_DIR / "step3_combined_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Agreement exactness: Train-322 {tr_agree_exact}/{tr_agree} ({results['agreement_diagnostics']['train_322_agree_exact_pct']:.1f}%) "
        f"| Cold Dev-Val-87 {dv_agree_exact}/{dv_agree} ({results['agreement_diagnostics']['dev_val_87_agree_exact_pct']:.1f}%)"
    )
    for k, v in results["models"].items():
        tr = v["train_322"]
        dv = v["dev_val_87"]
        p_tr_h = v["train_vs_hero_t5"]["p_one_sided_improve"]
        p_dv_h = v["dev_vs_hero_t5"]["p_one_sided_improve"]
        p_tr_z = v["train_vs_zoom_v3"]["p_one_sided_improve"]
        p_dv_z = v["dev_vs_zoom_v3"]["p_one_sided_improve"]
        print(
            f"  {k:38s} | Tr322: {tr['mean_mae']:.4f}+/-{tr['se']:.4f} (ex {tr['exact_pct']:.1f}%) "
            f"| Dev87: {dv['mean_mae']:.4f}+/-{dv['se']:.4f} (ex {dv['exact_pct']:.1f}%) "
            f"| gap={v['generalization_gap']:+.4f} | p_vs_H(Tr/Dv)={p_tr_h:.4f}/{p_dv_h:.4f} | p_vs_Z(Tr/Dv)={p_tr_z:.4f}/{p_dv_z:.4f}"
        )
        if "frozen_params" in v:
            print(f"    frozen_params: {v['frozen_params']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
