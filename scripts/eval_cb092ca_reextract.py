#!/usr/bin/env python3
"""Controlled A/B evaluation of Track C `cb092ca` Cloud Run L4 re-extraction on 216 clean v2.4 calibration bouts.

Strictly calibration-only ($0.00 API cost, zero heldout access, read-only against both caches).
Compares:
  - Baseline cache: `data/runtime/feature_cache/fx2-student-v2-6fps/`
  - Fresh cb092ca cache: `data/runtime/feature_cache/fx2-cb092ca-v2-6fps/`

Measures:
  1. Upstream perception deltas across all 216 bouts:
     - Referee track switches (total, per bout, and per broadcast family)
     - Oversized/blown-up hand crops (`r_tile_side > 3.5 * forearm` and `> 220 px`)
     - Referee visibility fraction and total `r_frame` count (crop ratio vs baseline)
     - Ground-truth scoring timestamp coverage (`[-25s, +3s]` around every GT scoring event)
  2. Pure-CV `v5` (`data/runtime/models/temporal_decoder_v1/temporal_decoder_v1.npz`) side-by-side
     scoring on both caches (zero retraining = exact apples-to-apples perception A/B):
     - Mean MAE (best-side and exact-side), Median, p75, p90, p95
     - Exact %, <= 1pt %, <= 2pts %, Side Consistency %, Event Arm-Side Consistency %
     - Per-broadcast family breakdown (`cbjj_hud`, `ibjjf_hud`, `smoothcomp_pbjjf`, `smoothcomp_sauevents`)
     - Top improved and top regressed matches for forensic traceability

Outputs:
  - `benchmarks/scoreboard_v2/cb092ca_reextract_eval.json`
  - `benchmarks/scoreboard_v2/cb092ca_reextract_eval.md`
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "backend", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.feature_extractor import mask_version_for_uri
from rollmetrics.video.temporal_match_decoder import (
    DEFAULT_TEMPORAL_MODEL_REL,
    NumpyTemporalEpisodeClassifier,
    score_bout_with_temporal_decoder,
)
from train_temporal_decoder import load_refined_train_events

DEFAULT_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
DEFAULT_OLD_CACHE = REPO / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_NEW_CACHE = REPO / "data/runtime/feature_cache/fx2-cb092ca-v2-6fps"
DEFAULT_MODEL = REPO / DEFAULT_TEMPORAL_MODEL_REL
DEFAULT_OUT_JSON = REPO / "benchmarks/scoreboard_v2/cb092ca_reextract_eval.json"
DEFAULT_OUT_MD = REPO / "benchmarks/scoreboard_v2/cb092ca_reextract_eval.md"

BROADCAST_FAMILIES: tuple[str, ...] = (
    "cbjj_hud",
    "ibjjf_hud",
    "smoothcomp_pbjjf",
    "smoothcomp_sauevents",
)


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile matching `cv_neon_hybrid._percentile`."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = k - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def load_clean_cal216(dataset_path: Path) -> list[dict[str, Any]]:
    """Loads and validates strictly the 216 clean calibration masked HD rows."""
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("gold_hd_singlecam_ocr_clean") is not True:
            continue
        split = str(rec.get("split") or "").strip().lower()
        if split != "calibration":
            raise ValueError(f"Non-calibration row at {dataset_path}:{line_no}: split={split!r}")
        uri = str(rec.get("gcs_masked_uri") or "")
        if "masked" not in uri or "raw.mp4" in uri:
            raise ValueError(f"Unsafe URI at {dataset_path}:{line_no}: {uri!r}")
        rows.append(rec)
    return rows


def resolve_cached_npz(cache_root: Path, match_id: str, gcs_masked_uri: str) -> Path:
    """Resolves `features.npz` for `match_id` under `hudmask_v2` or `hudmask_v1`."""
    mv = mask_version_for_uri(gcs_masked_uri)
    primary = cache_root / mv / match_id / "features.npz"
    if primary.is_file():
        return primary
    alt = cache_root / ("hudmask_v1" if mv == "hudmask_v2" else "hudmask_v2") / match_id / "features.npz"
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Missing features.npz for {match_id} under {cache_root} (tried {mv})")


def compute_bout_perception_stats(
    bf: BoutFeatures,
    gt_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Computes referee track switches, visibility, oversized hand crops, and GT timestamp coverage."""
    a = bf.arrays
    t = a["t"]
    n_frames = len(t)
    ref_tid = a["ref_tid"]

    vis_frames = int(np.sum(ref_tid >= 0))
    switches = 0
    prev_tid = -1
    for tid in ref_tid.tolist():
        if tid >= 0:
            if prev_tid >= 0 and tid != prev_tid:
                switches += 1
            prev_tid = tid

    r_frame = a["r_frame"]
    r_arm = a["r_arm"]
    r_tile_ok = a["r_tile_ok"]
    r_tile_side = a["r_tile_side"]
    r_ps = a["r_ps"]
    ref_kp = a["ref_kp"]

    n_raises = len(r_frame)
    n_tile_ok = 0
    n_gt_3_5x_fa = 0
    n_gt_220 = 0
    p_pts_vals: list[float] = []
    p_unu_vals: list[float] = []

    for ri in range(n_raises):
        if not bool(r_tile_ok[ri]):
            continue
        n_tile_ok += 1
        side = float(r_tile_side[ri]) if np.isfinite(r_tile_side[ri]) else 0.0
        if side > 220.0:
            n_gt_220 += 1
        k = int(r_frame[ri])
        wi, el = (10, 8) if int(r_arm[ri]) == 1 else (9, 7)
        fa = float(np.linalg.norm(ref_kp[k, wi] - ref_kp[k, el]))
        if fa > 5.0 and side / fa > 3.5:
            n_gt_3_5x_fa += 1
        if np.isfinite(r_ps[ri, 0]):
            p_pts_vals.append(float(r_ps[ri, 0]))
            p_unu_vals.append(float(r_ps[ri, 4]))

    r_t = t[r_frame] if n_raises > 0 else np.zeros(0, dtype=np.float64)
    gt_cov_any = 0
    gt_cov_ge40 = 0
    for ev in gt_events:
        ht = float(ev["t"])
        mask = (r_t >= ht - 25.0) & (r_t <= ht + 3.0)
        if np.any(mask):
            gt_cov_any += 1
            if np.any(r_ps[mask, 0] >= 0.40):
                gt_cov_ge40 += 1

    return {
        "n_frames": n_frames,
        "ref_visible_frames": vis_frames,
        "ref_visible_pct": round(100.0 * vis_frames / max(1, n_frames), 2),
        "ref_switches": switches,
        "n_raises": n_raises,
        "n_tile_ok": n_tile_ok,
        "n_side_gt_3_5x_forearm": n_gt_3_5x_fa,
        "n_side_gt_220px": n_gt_220,
        "mean_p_points": round(float(np.mean(p_pts_vals)), 4) if p_pts_vals else 0.0,
        "mean_p_unusable": round(float(np.mean(p_unu_vals)), 4) if p_unu_vals else 0.0,
        "n_gt_events": len(gt_events),
        "gt_covered_any": gt_cov_any,
        "gt_covered_p_ge40": gt_cov_ge40,
    }


def compute_match_score_metrics(
    gt_a: int,
    gt_b: int,
    pred_right: int,
    pred_left: int,
) -> dict[str, Any]:
    """Computes best-side MAE, exact-side MAE, and bout-level side consistency."""
    err_exact = 0.5 * (abs(pred_right - gt_a) + abs(pred_left - gt_b))
    err_swapped = 0.5 * (abs(pred_right - gt_b) + abs(pred_left - gt_a))
    err_best = min(err_exact, err_swapped)
    side_consistent = bool(err_exact <= err_swapped)
    return {
        "err_best": round(err_best, 4),
        "err_exact": round(err_exact, 4),
        "err_swapped": round(err_swapped, 4),
        "side_consistent": side_consistent,
        "exact_match_best": bool(err_best == 0.0),
    }


def compute_event_arm_side_consistency(
    pred_events: list[Any],
    gt_events: list[dict[str, Any]],
) -> tuple[int, int]:
    """Checks arm-to-athlete side consistency across matched events in a single bout.

    Returns `(consistent_pairs, total_matched_events)` for bouts with >= 2 matched scoring events.
    """
    pts_preds = [
        (float(e.t_start), str(e.arm))
        for e in pred_events
        if str(e.kind) in ("two_fingers_vertical", "three_fingers_vertical", "four_fingers_vertical")
        and str(e.arm) in ("right", "left")
    ]
    if not pts_preds or not gt_events:
        return 0, 0
    used: set[int] = set()
    pairs: list[tuple[str, str]] = []
    for ev in gt_events:
        ht = float(ev["t"])
        side = str(ev.get("side") or "")
        if side not in ("A", "B"):
            continue
        best_j = -1
        best_dt = 999.0
        for j, (pt, _arm) in enumerate(pts_preds):
            if j in used:
                continue
            if ht - 25.0 <= pt <= ht + 5.0:
                dt = abs(ht - pt)
                if dt < best_dt:
                    best_dt = dt
                    best_j = j
        if best_j >= 0:
            used.add(best_j)
            pairs.append((pts_preds[best_j][1], side))
    if len(pairs) < 2:
        return 0, 0
    # Best orientation (right->A, left->B) vs (right->B, left->A)
    o1 = sum(1 for arm, side in pairs if (arm == "right" and side == "A") or (arm == "left" and side == "B"))
    o2 = len(pairs) - o1
    return max(o1, o2), len(pairs)


def aggregate_score_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates full error distribution, accuracy bands, side consistency, and per-family splits."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    best_errs = sorted(float(r["err_best"]) for r in rows)
    exact_errs = sorted(float(r["err_exact"]) for r in rows)
    non_tied = [r for r in rows if float(r["err_exact"]) != float(r["err_swapped"])]
    side_cons_pct = (
        round(100.0 * sum(1 for r in non_tied if r["side_consistent"]) / len(non_tied), 2)
        if non_tied
        else 100.0
    )
    ev_ok = sum(int(r.get("arm_side_ok", 0)) for r in rows)
    ev_tot = sum(int(r.get("arm_side_n", 0)) for r in rows)
    arm_side_cons_pct = round(100.0 * ev_ok / ev_tot, 2) if ev_tot > 0 else 100.0

    out: dict[str, Any] = {
        "n": n,
        "mean_mae_best": round(sum(best_errs) / n, 4),
        "mean_mae_exact_side": round(sum(exact_errs) / n, 4),
        "median_err": round(percentile(best_errs, 50.0), 3),
        "p75_err": round(percentile(best_errs, 75.0), 3),
        "p90_err": round(percentile(best_errs, 90.0), 3),
        "p95_err": round(percentile(best_errs, 95.0), 3),
        "exact_match_pct": round(100.0 * sum(1 for e in best_errs if e == 0.0) / n, 2),
        "le_1pt_pct": round(100.0 * sum(1 for e in best_errs if e <= 1.0) / n, 2),
        "le_2pt_pct": round(100.0 * sum(1 for e in best_errs if e <= 2.0) / n, 2),
        "side_consistency_pct": side_cons_pct,
        "arm_side_consistency_pct": arm_side_cons_pct,
        "arm_side_matched_events": ev_tot,
    }

    by_fam: dict[str, Any] = {}
    for fam in BROADCAST_FAMILIES:
        sub = [r for r in rows if r.get("hud_template") == fam]
        if not sub:
            continue
        sb = sorted(float(r["err_best"]) for r in sub)
        se = sorted(float(r["err_exact"]) for r in sub)
        sub_nt = [r for r in sub if float(r["err_exact"]) != float(r["err_swapped"])]
        sub_sc = (
            round(100.0 * sum(1 for r in sub_nt if r["side_consistent"]) / len(sub_nt), 2)
            if sub_nt
            else 100.0
        )
        sub_ok = sum(int(r.get("arm_side_ok", 0)) for r in sub)
        sub_tot = sum(int(r.get("arm_side_n", 0)) for r in sub)
        by_fam[fam] = {
            "n": len(sub),
            "mean_mae_best": round(sum(sb) / len(sub), 4),
            "mean_mae_exact_side": round(sum(se) / len(sub), 4),
            "median_err": round(percentile(sb, 50.0), 3),
            "p75_err": round(percentile(sb, 75.0), 3),
            "p90_err": round(percentile(sb, 90.0), 3),
            "p95_err": round(percentile(sb, 95.0), 3),
            "exact_match_pct": round(100.0 * sum(1 for e in sb if e == 0.0) / len(sub), 2),
            "le_1pt_pct": round(100.0 * sum(1 for e in sb if e <= 1.0) / len(sub), 2),
            "le_2pt_pct": round(100.0 * sum(1 for e in sb if e <= 2.0) / len(sub), 2),
            "side_consistency_pct": sub_sc,
            "arm_side_consistency_pct": round(100.0 * sub_ok / sub_tot, 2) if sub_tot > 0 else 100.0,
        }
    out["by_family"] = by_fam
    return out


def aggregate_perception_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates upstream perception statistics across bouts and broadcast families."""
    n = len(rows)
    tot_frames = sum(r["n_frames"] for r in rows)
    tot_vis = sum(r["ref_visible_frames"] for r in rows)
    tot_sw = sum(r["ref_switches"] for r in rows)
    tot_r = sum(r["n_raises"] for r in rows)
    tot_ok = sum(r["n_tile_ok"] for r in rows)
    tot_gt35 = sum(r["n_side_gt_3_5x_forearm"] for r in rows)
    tot_gt220 = sum(r["n_side_gt_220px"] for r in rows)
    tot_gt = sum(r["n_gt_events"] for r in rows)
    tot_cov = sum(r["gt_covered_any"] for r in rows)
    tot_cov40 = sum(r["gt_covered_p_ge40"] for r in rows)

    by_fam: dict[str, Any] = {}
    for fam in BROADCAST_FAMILIES:
        sub = [r for r in rows if r["hud_template"] == fam]
        if not sub:
            continue
        sf = sum(r["n_frames"] for r in sub)
        sv = sum(r["ref_visible_frames"] for r in sub)
        ssw = sum(r["ref_switches"] for r in sub)
        sr = sum(r["n_raises"] for r in sub)
        sgt = sum(r["n_gt_events"] for r in sub)
        scov = sum(r["gt_covered_any"] for r in sub)
        scov40 = sum(r["gt_covered_p_ge40"] for r in sub)
        by_fam[fam] = {
            "n": len(sub),
            "ref_visible_pct": round(100.0 * sv / max(1, sf), 2),
            "ref_switches_total": ssw,
            "ref_switches_per_bout": round(ssw / len(sub), 2),
            "n_raises": sr,
            "n_side_gt_3_5x_forearm": sum(r["n_side_gt_3_5x_forearm"] for r in sub),
            "gt_covered_any_pct": round(100.0 * scov / max(1, sgt), 2),
            "gt_covered_p_ge40_pct": round(100.0 * scov40 / max(1, sgt), 2),
        }

    return {
        "n_bouts": n,
        "total_frames": tot_frames,
        "ref_visible_pct": round(100.0 * tot_vis / max(1, tot_frames), 2),
        "ref_switches_total": tot_sw,
        "ref_switches_per_bout": round(tot_sw / max(1, n), 2),
        "total_r_frames": tot_r,
        "r_frames_per_bout": round(tot_r / max(1, n), 2),
        "total_tile_ok": tot_ok,
        "n_side_gt_3_5x_forearm": tot_gt35,
        "n_side_gt_220px": tot_gt220,
        "total_gt_events": tot_gt,
        "gt_covered_any": tot_cov,
        "gt_covered_any_pct": round(100.0 * tot_cov / max(1, tot_gt), 2),
        "gt_covered_p_ge40": tot_cov40,
        "gt_covered_p_ge40_pct": round(100.0 * tot_cov40 / max(1, tot_gt), 2),
        "by_family": by_fam,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Formats the controlled A/B report with zero em-dashes and zero contrast cliches."""
    p_old = payload["perception"]["baseline_fx2_student_v2"]
    p_new = payload["perception"]["fresh_cb092ca_v2"]
    s_old = payload["pure_cv_v5_ab"]["baseline_fx2_student_v2"]
    s_new = payload["pure_cv_v5_ab"]["fresh_cb092ca_v2"]
    run_meta = payload.get("cloud_run_metadata", {})

    sw_delta_pct = round(
        100.0 * (p_new["ref_switches_total"] - p_old["ref_switches_total"]) / max(1, p_old["ref_switches_total"]),
        1,
    )
    crop_ratio = round(p_new["total_r_frames"] / max(1, p_old["total_r_frames"]), 4)

    lines = [
        "# Track C: Cloud Run L4 Re-Extraction (`cb092ca`) Controlled A/B Eval (Clean Calibration n=216)",
        "",
        f"- **Protocol**: `{payload['protocol']}`",
        f"- **Baseline Cache (untouched)**: `{payload['old_cache']}`",
        f"- **Fresh `cb092ca` Cache**: `{payload['new_cache']}` (`gs://rollmetrics-ibjjf-vault/feature_cache/fx2-cb092ca-v2-6fps/`)",
        f"- **Pure-CV Checkpoint (zero retraining)**: `{payload['model_path']}` (`{payload['model_ablation']}`)",
        f"- **Matches Evaluated**: `{s_new['n']} / 216` (`$0.00` API spend)",
    ]
    if run_meta:
        lines.append(
            f"- **Cloud Run L4 Execution**: `{run_meta.get('extract_execution', 'n/a')}` + `{run_meta.get('rescore_execution', 'n/a')}` "
            f"(wall: `{run_meta.get('total_wall_min', 'n/a')} min`, estimated GPU cost: `{run_meta.get('estimated_gpu_cost_usd', 'n/a')}`, "
            f"local disk: `{run_meta.get('local_cache_size', 'n/a')}`)"
        )

    lines.extend([
        "",
        "## 1. Upstream Perception Deltas (216 Clean Calibration Bouts)",
        "",
        "| Perception Metric | Baseline (`fx2-student-v2-6fps`) | Fresh `cb092ca` (`fx2-cb092ca-v2-6fps`) | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Referee visible frames | {p_old['ref_visible_pct']:.2f}% | {p_new['ref_visible_pct']:.2f}% | {p_new['ref_visible_pct'] - p_old['ref_visible_pct']:+.2f}% |",
        f"| Referee track switches (total) | {p_old['ref_switches_total']} | {p_new['ref_switches_total']} | **{sw_delta_pct:+.1f}%** |",
        f"| Referee track switches / bout | {p_old['ref_switches_per_bout']:.2f} | {p_new['ref_switches_per_bout']:.2f} | {p_new['ref_switches_per_bout'] - p_old['ref_switches_per_bout']:+.2f} |",
        f"| Total `r_frame` hand crops | {p_old['total_r_frames']} | {p_new['total_r_frames']} | {crop_ratio:.3f}x |",
        f"| Blown-up crops (`side > 3.5 * forearm`) | {p_old['n_side_gt_3_5x_forearm']} | {p_new['n_side_gt_3_5x_forearm']} | **{p_new['n_side_gt_3_5x_forearm'] - p_old['n_side_gt_3_5x_forearm']:+d}** |",
        f"| Oversized crops (`side > 220 px`) | {p_old['n_side_gt_220px']} | {p_new['n_side_gt_220px']} | {p_new['n_side_gt_220px'] - p_old['n_side_gt_220px']:+d} |",
        f"| GT event coverage (`>= 1 r_frame` in `[-25s,+3s]`) | {p_old['gt_covered_any']}/{p_old['total_gt_events']} ({p_old['gt_covered_any_pct']:.1f}%) | {p_new['gt_covered_any']}/{p_new['total_gt_events']} ({p_new['gt_covered_any_pct']:.1f}%) | {p_new['gt_covered_any'] - p_old['gt_covered_any']:+d} ({p_new['gt_covered_any_pct'] - p_old['gt_covered_any_pct']:+.1f}%) |",
        f"| GT event high-conf coverage (`p_points >= 0.40`) | {p_old['gt_covered_p_ge40']}/{p_old['total_gt_events']} ({p_old['gt_covered_p_ge40_pct']:.1f}%) | {p_new['gt_covered_p_ge40']}/{p_new['total_gt_events']} ({p_new['gt_covered_p_ge40_pct']:.1f}%) | {p_new['gt_covered_p_ge40'] - p_old['gt_covered_p_ge40']:+d} ({p_new['gt_covered_p_ge40_pct'] - p_old['gt_covered_p_ge40_pct']:+.1f}%) |",
        "",
        "## 2. Controlled Pure-CV `v5` Apples-to-Apples A/B (Zero Retraining, n=216)",
        "",
        "| Variant | Mean MAE | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | `<= 1pt` % | `<= 2pts` % | Side Cons % | Arm-Side Cons % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Baseline (`fx2-student-v2-6fps`) | {s_old['mean_mae_best']:.4f} | {s_old['mean_mae_exact_side']:.4f} | {s_old['median_err']:.2f} | {s_old['p75_err']:.2f} | {s_old['p90_err']:.2f} | {s_old['p95_err']:.2f} | {s_old['exact_match_pct']:.1f}% | {s_old['le_1pt_pct']:.1f}% | {s_old['le_2pt_pct']:.1f}% | {s_old['side_consistency_pct']:.1f}% | {s_old['arm_side_consistency_pct']:.1f}% |",
        f"| **Fresh `cb092ca` (`fx2-cb092ca-v2-6fps`)** | **{s_new['mean_mae_best']:.4f}** | **{s_new['mean_mae_exact_side']:.4f}** | **{s_new['median_err']:.2f}** | **{s_new['p75_err']:.2f}** | **{s_new['p90_err']:.2f}** | **{s_new['p95_err']:.2f}** | **{s_new['exact_match_pct']:.1f}%** | **{s_new['le_1pt_pct']:.1f}%** | **{s_new['le_2pt_pct']:.1f}%** | **{s_new['side_consistency_pct']:.1f}%** | **{s_new['arm_side_consistency_pct']:.1f}%** |",
        f"| **Delta (Fresh minus Baseline)** | **{s_new['mean_mae_best'] - s_old['mean_mae_best']:+.4f}** | {s_new['mean_mae_exact_side'] - s_old['mean_mae_exact_side']:+.4f} | {s_new['median_err'] - s_old['median_err']:+.2f} | {s_new['p75_err'] - s_old['p75_err']:+.2f} | {s_new['p90_err'] - s_old['p90_err']:+.2f} | {s_new['p95_err'] - s_old['p95_err']:+.2f} | {s_new['exact_match_pct'] - s_old['exact_match_pct']:+.1f}% | {s_new['le_1pt_pct'] - s_old['le_1pt_pct']:+.1f}% | {s_new['le_2pt_pct'] - s_old['le_2pt_pct']:+.1f}% | {s_new['side_consistency_pct'] - s_old['side_consistency_pct']:+.1f}% | {s_new['arm_side_consistency_pct'] - s_old['arm_side_consistency_pct']:+.1f}% |",
        "",
        "## 3. Per-Broadcast Family Breakdown (Pure-CV `v5`, n=216)",
        "",
        "| Broadcast Family | N | Old MAE | New MAE | Delta MAE | Old Exact % | New Exact % | Old `<= 2pt` % | New `<= 2pt` % | Ref Switches Delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for fam in BROADCAST_FAMILIES:
        fo = s_old["by_family"].get(fam)
        fn = s_new["by_family"].get(fam)
        po = p_old["by_family"].get(fam)
        pn = p_new["by_family"].get(fam)
        if not fo or not fn:
            continue
        fsw = round(100.0 * (pn["ref_switches_total"] - po["ref_switches_total"]) / max(1, po["ref_switches_total"]), 1)
        lines.append(
            f"| `{fam}` | {fn['n']} | {fo['mean_mae_best']:.4f} | **{fn['mean_mae_best']:.4f}** | "
            f"{fn['mean_mae_best'] - fo['mean_mae_best']:+.4f} | {fo['exact_match_pct']:.1f}% | {fn['exact_match_pct']:.1f}% | "
            f"{fo['le_2pt_pct']:.1f}% | {fn['le_2pt_pct']:.1f}% | {fsw:+.1f}% |"
        )

    lines.extend([
        "",
        "## 4. Largest Per-Match Changes (Pure-CV `v5` Best-Side MAE)",
        "",
        "### Top Improved Bouts",
        "",
        "| Match | Family | GT `[A,B]` | Old Pred | New Pred | Old MAE | New MAE | Delta |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for r in payload["top_improved"][:10]:
        lines.append(
            f"| `{r['match_id']}` | `{r['hud_template']}` | `{r['gt_pts']}` | `{r['old_pred']}` | `{r['new_pred']}` | "
            f"{r['old_mae']:.2f} | {r['new_mae']:.2f} | **{r['delta_mae']:+.2f}** |"
        )

    lines.extend([
        "",
        "### Top Regressed Bouts",
        "",
        "| Match | Family | GT `[A,B]` | Old Pred | New Pred | Old MAE | New MAE | Delta |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ])
    for r in payload["top_regressed"][:10]:
        lines.append(
            f"| `{r['match_id']}` | `{r['hud_template']}` | `{r['gt_pts']}` | `{r['old_pred']}` | `{r['new_pred']}` | "
            f"{r['old_mae']:.2f} | {r['new_mae']:.2f} | {r['delta_mae']:+.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Track C cb092ca re-extraction vs baseline fx2 cache.")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--old-cache", type=Path, default=DEFAULT_OLD_CACHE)
    ap.add_argument("--new-cache", type=Path, default=DEFAULT_NEW_CACHE)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--extract-execution", default="")
    ap.add_argument("--rescore-execution", default="")
    ap.add_argument("--total-wall-min", default="")
    ap.add_argument("--estimated-gpu-cost-usd", default="")
    ap.add_argument("--local-cache-size", default="")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    clean_recs = load_clean_cal216(args.dataset)
    allowed = {str(r["match_id"]) for r in clean_recs}
    refined = load_refined_train_events(allowed)
    clf = NumpyTemporalEpisodeClassifier.load(args.model)

    old_perc_rows: list[dict[str, Any]] = []
    new_perc_rows: list[dict[str, Any]] = []
    old_score_rows: list[dict[str, Any]] = []
    new_score_rows: list[dict[str, Any]] = []
    per_match: list[dict[str, Any]] = []

    for rec in clean_recs:
        mid = str(rec["match_id"])
        fam = str(rec["hud_template"])
        uri = str(rec["gcs_masked_uri"])
        gt_a = int(rec["in_clip_verified_points_a"])
        gt_b = int(rec["in_clip_verified_points_b"])

        evs = refined.get(mid)
        if not evs:
            ss = float(rec.get("start_sec", 0.0))
            evs = [
                {
                    "t": float(ev["video_sec"]) - ss,
                    "side": str(ev.get("side") or ev.get("athlete") or ""),
                    "value": int(ev.get("pts_delta") or ev.get("point_delta") or 0),
                }
                for ev in rec["ground_truth"]["timeline_events"]
                if int(ev.get("pts_delta") or ev.get("point_delta") or 0) > 0
            ]

        bf_old = BoutFeatures.load(resolve_cached_npz(args.old_cache, mid, uri))
        bf_new = BoutFeatures.load(resolve_cached_npz(args.new_cache, mid, uri))

        po = compute_bout_perception_stats(bf_old, evs)
        pn = compute_bout_perception_stats(bf_new, evs)
        po["match_id"] = mid
        po["hud_template"] = fam
        pn["match_id"] = mid
        pn["hud_template"] = fam
        old_perc_rows.append(po)
        new_perc_rows.append(pn)

        to, _ = score_bout_with_temporal_decoder(bf_old, clf)
        tn, _ = score_bout_with_temporal_decoder(bf_new, clf)

        mo = compute_match_score_metrics(gt_a, gt_b, to.pts_right, to.pts_left)
        mn = compute_match_score_metrics(gt_a, gt_b, tn.pts_right, tn.pts_left)
        ao_ok, ao_n = compute_event_arm_side_consistency(to.events, evs)
        an_ok, an_n = compute_event_arm_side_consistency(tn.events, evs)

        old_score_rows.append({
            "match_id": mid,
            "hud_template": fam,
            "arm_side_ok": ao_ok,
            "arm_side_n": ao_n,
            **mo,
        })
        new_score_rows.append({
            "match_id": mid,
            "hud_template": fam,
            "arm_side_ok": an_ok,
            "arm_side_n": an_n,
            **mn,
        })
        per_match.append({
            "match_id": mid,
            "hud_template": fam,
            "gt_pts": [gt_a, gt_b],
            "old_pred": [int(to.pts_right), int(to.pts_left)],
            "new_pred": [int(tn.pts_right), int(tn.pts_left)],
            "old_mae": mo["err_best"],
            "new_mae": mn["err_best"],
            "delta_mae": round(mn["err_best"] - mo["err_best"], 4),
            "old_ref_switches": po["ref_switches"],
            "new_ref_switches": pn["ref_switches"],
            "old_blowups": po["n_side_gt_3_5x_forearm"],
            "new_blowups": pn["n_side_gt_3_5x_forearm"],
        })

    top_improved = sorted([m for m in per_match if m["delta_mae"] < 0], key=lambda x: (x["delta_mae"], -x["old_mae"]))
    top_regressed = sorted([m for m in per_match if m["delta_mae"] > 0], key=lambda x: (-x["delta_mae"], -x["new_mae"]))

    cloud_meta: dict[str, Any] = {}
    if args.extract_execution:
        cloud_meta["extract_execution"] = args.extract_execution
    if args.rescore_execution:
        cloud_meta["rescore_execution"] = args.rescore_execution
    if args.total_wall_min:
        cloud_meta["total_wall_min"] = args.total_wall_min
    if args.estimated_gpu_cost_usd:
        cloud_meta["estimated_gpu_cost_usd"] = args.estimated_gpu_cost_usd
    if args.local_cache_size:
        cloud_meta["local_cache_size"] = args.local_cache_size

    payload: dict[str, Any] = {
        "protocol": "strict_calibration_only_v24_gold_clean_zero_retraining_ab (zero heldout access, $0.00 API cost)",
        "dataset": str(args.dataset),
        "old_cache": str(args.old_cache),
        "new_cache": str(args.new_cache),
        "model_path": str(args.model),
        "model_ablation": str(clf.meta.get("selected_ablation", "temporal_decoder_v1")),
        "eval_wall_sec": round(time.perf_counter() - t0, 2),
        "cloud_run_metadata": cloud_meta,
        "perception": {
            "baseline_fx2_student_v2": aggregate_perception_stats(old_perc_rows),
            "fresh_cb092ca_v2": aggregate_perception_stats(new_perc_rows),
        },
        "pure_cv_v5_ab": {
            "baseline_fx2_student_v2": aggregate_score_metrics(old_score_rows),
            "fresh_cb092ca_v2": aggregate_score_metrics(new_score_rows),
        },
        "bouts_improved_count": len(top_improved),
        "bouts_regressed_count": len(top_regressed),
        "bouts_unchanged_count": len(per_match) - len(top_improved) - len(top_regressed),
        "top_improved": top_improved[:20],
        "top_regressed": top_regressed[:20],
        "per_match": per_match,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown_report(payload), encoding="utf-8")

    s_old = payload["pure_cv_v5_ab"]["baseline_fx2_student_v2"]
    s_new = payload["pure_cv_v5_ab"]["fresh_cb092ca_v2"]
    p_old = payload["perception"]["baseline_fx2_student_v2"]
    p_new = payload["perception"]["fresh_cb092ca_v2"]
    print(f"Evaluated {s_new['n']} bouts in {payload['eval_wall_sec']}s -> {args.out_md}")
    print(
        f"Perception: switches {p_old['ref_switches_total']} -> {p_new['ref_switches_total']} "
        f"| blowups {p_old['n_side_gt_3_5x_forearm']} -> {p_new['n_side_gt_3_5x_forearm']} "
        f"| raises {p_old['total_r_frames']} -> {p_new['total_r_frames']}"
    )
    print(
        f"Pure-CV v5 MAE: {s_old['mean_mae_best']:.4f} -> {s_new['mean_mae_best']:.4f} "
        f"(Exact {s_old['exact_match_pct']:.1f}% -> {s_new['exact_match_pct']:.1f}%, "
        f"<=2pt {s_old['le_2pt_pct']:.1f}% -> {s_new['le_2pt_pct']:.1f}%, "
        f"improved={len(top_improved)}, regressed={len(top_regressed)}, unchanged={payload['bouts_unchanged_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
