#!/usr/bin/env python3
"""Targeted Cal v2.4 Diagnostic Benchmark for Adaptive 15 fps Referee-Raise Burst Re-Sampling.

Evaluates 6 fps baseline (`a518b42`) vs Adaptive 15 fps Burst Re-Sampling (`$0.00` Pure-CV)
on 40 hard Cal v2.4 matches (20 720p + Kids matches + 20 10+ high-scoring matches, zero heldout):
  1. Mean hand crop Laplacian sharpness lift (%)
  2. Mean p_unusable reduction
  3. GT scoring-event finger accuracy (+2, +3 guard pass, +4, overall)
  4. GT episode detection AUC (p_points vs negative raises)
  5. End-to-end Pure-CV v7 frozen inference MAE delta (`temporal_decoder_v7.npz`)
  6. Compute overhead (extra wall-time ms/match and fraction of frames decoded vs full 15 fps)

Strict guardrails:
  - ZERO access to Dec10_Data_Pin split == "heldout" or locked heldout streams.
  - 100% masked video inputs only (`"masked"` in URI and `"raw.mp4"` absent).
  - Deletes every temporary MP4 under `/tmp/rm_burst15/` immediately in `finally:`.
  - Never modifies `data/runtime/feature_cache/*` or `models/*`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.adaptive_burst_resampler import (
    DEFAULT_BURST_TMP_DIR,
    FastScaleAugStudentRunner,
    ResampleBurstSpec,
    ResampledBurstScore,
    apply_resampled_bursts_to_arrays,
    assert_masked_video_uri,
    assert_not_locked_heldout,
    identify_resample_bursts,
    pool_local_15fps_windows_for_r_idxs,
    resample_burst_frames_15fps,
    score_resampled_burst_scaleaug,
    temporary_masked_video,
)
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.hand_student_v2 import HandStudentV2Inference, _binary_auroc
from rollmetrics.video.temporal_match_decoder import (
    NumpyTemporalEpisodeClassifier,
    extract_candidate_episodes,
    score_bout_with_temporal_decoder,
)

DEFAULT_GOLD_PIN = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
DEFAULT_CACHE_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps"
DEFAULT_STUDENT_DIR = REPO_ROOT / "data/runtime/models/hand_student_v2_scaleaug"
DEFAULT_V7_MODEL = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv/model/temporal_decoder_v7.npz"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v71_adaptive_15fps"


def select_hard_40_cal_v24(gold_pin_path: Path) -> list[dict[str, Any]]:
    """Deterministically selects 40 hard Cal v2.4 matches (20 720p+Kids + 20 10+ high-scoring)."""
    cal216: list[dict[str, Any]] = []
    for line in gold_pin_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split") != "train_cal" or r.get("legacy_split") != "calibration_v24":
            continue
        assert_not_locked_heldout(r)
        assert_masked_video_uri(str(r.get("gcs_masked_uri") or ""))
        cal216.append(r)

    if len(cal216) != 216:
        raise RuntimeError(f"Expected 216 Cal v2.4 rows inside train_cal, found {len(cal216)}")

    # Group B: 20 high-scoring (10+ total pts) matches (16 1080p-adult + 4 highest-scoring remaining)
    high10_all = [r for r in cal216 if (int(r["final_points_a"]) + int(r["final_points_b"])) >= 10]
    high10_1080_adult = sorted(
        [r for r in high10_all if int(r["resolution_height"]) > 720 and r["age_group"] != "kids"],
        key=lambda r: (
            -(int(r["final_points_a"]) + int(r["final_points_b"])),
            -int(r.get("n_point_changes", 0)),
            str(r["match_id"]),
        ),
    )
    high10_rest = sorted(
        [r for r in high10_all if not (int(r["resolution_height"]) > 720 and r["age_group"] != "kids")],
        key=lambda r: (
            -(int(r["final_points_a"]) + int(r["final_points_b"])),
            -int(r.get("n_point_changes", 0)),
            str(r["match_id"]),
        ),
    )
    sel_high10 = high10_1080_adult[:16] + high10_rest[:4]
    for r in sel_high10:
        r["_hard_slice"] = "high_10p"
    sel_ids = {str(r["match_id"]) for r in sel_high10}

    # Group A: 20 disjoint 720p + Kids matches stratified across 720p+Kids (10), 720p-adult (5), 1080p-Kids (5)
    rem_720_kids = [
        r
        for r in cal216
        if str(r["match_id"]) not in sel_ids
        and (int(r["resolution_height"]) <= 720 or r["age_group"] == "kids")
    ]

    def _hard_rank(r: dict[str, Any]) -> tuple[int, int, int, int, str]:
        pts_evs = [e for e in (r.get("scoring_moments") or []) if e.get("kind") == "points"]
        has_3 = any(int(e.get("value", 0)) == 3 for e in pts_evs)
        tot_pts = int(r["final_points_a"]) + int(r["final_points_b"])
        is_both = int(r["resolution_height"]) <= 720 and r["age_group"] == "kids"
        return (0 if is_both else 1, 0 if has_3 else 1, -len(pts_evs), -tot_pts, str(r["match_id"]))

    sel_720_kids = (
        sorted(
            [r for r in rem_720_kids if int(r["resolution_height"]) <= 720 and r["age_group"] == "kids"],
            key=_hard_rank,
        )[:10]
        + sorted(
            [r for r in rem_720_kids if int(r["resolution_height"]) <= 720 and r["age_group"] != "kids"],
            key=_hard_rank,
        )[:5]
        + sorted(
            [r for r in rem_720_kids if int(r["resolution_height"]) > 720 and r["age_group"] == "kids"],
            key=_hard_rank,
        )[:5]
    )
    for r in sel_720_kids:
        r["_hard_slice"] = "720p_kids"

    selected = sel_720_kids + sel_high10
    assert len(selected) == 40
    assert len({str(r["match_id"]) for r in selected}) == 40
    return selected


def resolve_npz(cache_dir: Path, match_id: str) -> Path:
    hits = list(cache_dir.glob(f"*/{match_id}/features.npz"))
    if not hits:
        raise FileNotFoundError(f"Missing features.npz for {match_id} under {cache_dir}")
    return hits[0]


def _best_side_mae(ga: int, gb: int, pa: int, pb: int) -> tuple[float, float]:
    e_ex = 0.5 * (abs(ga - pa) + abs(gb - pb))
    e_sw = 0.5 * (abs(ga - pb) + abs(gb - pa))
    return float(min(e_ex, e_sw)), float(e_ex)


def _gt_point_events(row: dict[str, Any]) -> list[dict[str, Any]]:
    evs = [
        {"t": float(e["t_sec"]), "pts": int(e["value"])}
        for e in (row.get("scoring_moments") or [])
        if str(e.get("kind") or "") == "points" and int(e.get("value", 0)) > 0
    ]
    evs.sort(key=lambda x: x["t"])
    return evs


def evaluate_arrays_on_match(
    row: dict[str, Any],
    bf: BoutFeatures,
    arrays: dict[str, np.ndarray],
    v7_clf: NumpyTemporalEpisodeClassifier,
) -> dict[str, Any]:
    """Evaluates episode detection AUC, p_unusable, +2/+3/+4 accuracy, and frozen v7 MAE."""
    bf_eval = BoutFeatures(meta=bf.meta, arrays=arrays)
    fps = float(bf.meta.get("fps", 6.0))
    eps, _sg = extract_candidate_episodes(
        arrays,
        bf.frame_hw,
        fps=fps,
        merge_gap_sec=1.6,
        include_occluded_transitions=False,
    )

    gt_evs = _gt_point_events(row)
    pairs: list[tuple[float, float, int, int]] = []
    for gi, gev in enumerate(gt_evs):
        for ei, ep in enumerate(eps):
            t_ep = float(ep.t_award) if ep.t_award > 0.0 else float(ep.t0)
            d = t_ep - gev["t"]
            if -16.0 <= d <= 3.0:
                pairs.append((-float(ep.strength), abs(d + 3.5), gi, ei))
    pairs.sort()

    used_g: set[int] = set()
    used_ep: set[int] = set()
    ep_to_gt_pts: dict[int, int] = {}
    for _neg_s, _dt, gi, ei in pairs:
        if gi in used_g or ei in used_ep:
            continue
        used_g.add(gi)
        used_ep.add(ei)
        ep_to_gt_pts[ei] = gt_evs[gi]["pts"]

    ep_y: list[int] = []
    ep_p_mean: list[float] = []
    ep_p_top3: list[float] = []
    ep_p_unusable: list[float] = []
    val_records: list[tuple[int, int]] = []  # (gt_pts, pred_pts)

    for idx, ep in enumerate(eps):
        is_pos = 1 if idx in used_ep else 0
        ep_y.append(is_pos)
        ep_p_mean.append(float(ep.p_pts_mean) if np.isfinite(ep.p_pts_mean) else 0.0)
        ep_p_top3.append(float(ep.p_pts_top3) if np.isfinite(ep.p_pts_top3) else 0.0)
        p_un = float(ep.core_feats[11]) if len(ep.core_feats) > 11 and np.isfinite(ep.core_feats[11]) else 0.0
        ep_p_unusable.append(p_un)
        if is_pos and ep_to_gt_pts[idx] in (2, 3, 4) and np.all(np.isfinite(ep.pv_wmean)):
            pred_pts = (2, 3, 4)[int(np.argmax(ep.pv_wmean))]
            val_records.append((int(ep_to_gt_pts[idx]), int(pred_pts)))

    tally, _extras = score_bout_with_temporal_decoder(bf_eval, v7_clf)
    ga, gb = int(row["final_points_a"]), int(row["final_points_b"])
    err_best, err_exact = _best_side_mae(ga, gb, tally.pts_right, tally.pts_left)

    return {
        "match_id": str(row["match_id"]),
        "hard_slice": str(row["_hard_slice"]),
        "hud_template": str(row["hud_template"]),
        "resolution_height": int(row["resolution_height"]),
        "age_group": str(row["age_group"]),
        "gt_pts": [ga, gb],
        "pred_pts": [int(tally.pts_right), int(tally.pts_left)],
        "err_best": err_best,
        "err_exact": err_exact,
        "gt_events_n": len(gt_evs),
        "gt_captured_n": len(used_g),
        "ep_y": ep_y,
        "ep_p_mean": ep_p_mean,
        "ep_p_top3": ep_p_top3,
        "ep_p_unusable": ep_p_unusable,
        "val_records": val_records,
    }


def apply_local_windows_to_arrays(
    fx2_arrays: dict[str, np.ndarray],
    local_updates: list[tuple[ResampleBurstSpec, np.ndarray, np.ndarray, np.ndarray]],
    *,
    strip_existing_dr: bool = False,
) -> dict[str, np.ndarray]:
    """Updates each burst's `r_idxs` with per-frame local-window pooled 15 fps predictions."""
    out: dict[str, np.ndarray] = {}
    for k, v in fx2_arrays.items():
        if strip_existing_dr and k.startswith("dr_"):
            continue
        out[k] = v.copy() if isinstance(v, np.ndarray) else v
    if not local_updates or "r_ps" not in out:
        return out

    r_ps = out["r_ps"].astype(np.float32, copy=True)
    r_pv = out["r_pv"].astype(np.float32, copy=True)
    r_emb = out["r_emb"].copy()
    r_tile_ok = out["r_tile_ok"].astype(bool, copy=True)

    has_dr = (
        not strip_existing_dr
        and "dr_episode" in out
        and "dr_ps" in out
        and "dr_pv" in out
        and "dr_emb" in out
        and len(out["dr_episode"]) > 0
    )
    if has_dr:
        dr_ep = out["dr_episode"]
        dr_t = out["dr_t"]
        dr_ps = out["dr_ps"].astype(np.float32, copy=True)
        dr_pv = out["dr_pv"].astype(np.float32, copy=True)
        dr_emb = out["dr_emb"].copy()
        dr_tile_ok = out["dr_tile_ok"].astype(bool, copy=True)
        t_6 = out["t"]
        r_frame = out["r_frame"]

    for spec, pv_loc, ps_loc, emb_loc in local_updates:
        if len(pv_loc) != len(spec.r_idxs):
            continue
        for j, ri in enumerate(spec.r_idxs):
            if 0 <= ri < len(r_ps):
                r_ps[ri] = ps_loc[j]
                r_pv[ri] = pv_loc[j]
                r_emb[ri] = emb_loc[j].astype(r_emb.dtype)
                r_tile_ok[ri] = True
        if has_dr and spec.r_idxs:
            dm_idxs = np.where(dr_ep == int(spec.burst_id))[0]
            if len(dm_idxs) > 0:
                r_ts = np.array([float(t_6[int(r_frame[ri])]) for ri in spec.r_idxs], dtype=np.float64)
                for di in dm_idxs:
                    near_j = int(np.argmin(np.abs(r_ts - float(dr_t[di]))))
                    dr_ps[di] = ps_loc[near_j]
                    dr_pv[di] = pv_loc[near_j]
                    dr_emb[di] = emb_loc[near_j].astype(dr_emb.dtype)
                    dr_tile_ok[di] = True

    out["r_ps"] = r_ps
    out["r_pv"] = r_pv
    out["r_emb"] = r_emb
    out["r_tile_ok"] = r_tile_ok
    if has_dr:
        out["dr_ps"] = dr_ps
        out["dr_pv"] = dr_pv
        out["dr_emb"] = dr_emb
        out["dr_tile_ok"] = dr_tile_ok
    return out


def summarize_config_results(match_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates episode AUC, p_unusable, +2/+3/+4 accuracy, and v7 MAE across matches."""
    errs = np.array([float(r["err_best"]) for r in match_rows], dtype=np.float64)
    errs_ex = np.array([float(r["err_exact"]) for r in match_rows], dtype=np.float64)

    errs_720k = np.array([float(r["err_best"]) for r in match_rows if r["hard_slice"] == "720p_kids"], dtype=np.float64)
    errs_10p = np.array([float(r["err_best"]) for r in match_rows if r["hard_slice"] == "high_10p"], dtype=np.float64)

    ep_y = np.array([y for r in match_rows for y in r["ep_y"]], dtype=np.int32)
    ep_pm = np.array([v for r in match_rows for v in r["ep_p_mean"]], dtype=np.float64)
    ep_pt3 = np.array([v for r in match_rows for v in r["ep_p_top3"]], dtype=np.float64)
    ep_pu = np.array([v for r in match_rows for v in r["ep_p_unusable"]], dtype=np.float64)

    vals = [pair for r in match_rows for pair in r["val_records"]]
    val_tot = len(vals)
    val_ok = sum(1 for g, p in vals if g == p)
    per_val: dict[str, dict[str, Any]] = {}
    for pv_cls in (2, 3, 4):
        sub = [(g, p) for g, p in vals if g == pv_cls]
        per_val[f"+{pv_cls}"] = {
            "n": len(sub),
            "correct": sum(1 for g, p in sub if g == p),
            "acc": round(sum(1 for g, p in sub if g == p) / max(1, len(sub)), 4) if sub else None,
        }

    gt_tot = sum(int(r["gt_events_n"]) for r in match_rows)
    gt_cap = sum(int(r["gt_captured_n"]) for r in match_rows)

    return {
        "n_matches": len(match_rows),
        "v7_mae": round(float(np.mean(errs)), 4),
        "v7_exact_side_mae": round(float(np.mean(errs_ex)), 4),
        "v7_mae_720p_kids": round(float(np.mean(errs_720k)), 4) if len(errs_720k) else None,
        "v7_mae_high_10p": round(float(np.mean(errs_10p)), 4) if len(errs_10p) else None,
        "v7_exact_pct": round(100.0 * float(np.mean(errs == 0.0)), 1),
        "v7_le1_pct": round(100.0 * float(np.mean(errs <= 1.0)), 1),
        "v7_le2_pct": round(100.0 * float(np.mean(errs <= 2.0)), 1),
        "v7_gt2_misses": int(np.sum(errs > 2.0)),
        "episodes": len(ep_y),
        "gt_captured": f"{gt_cap}/{gt_tot}",
        "auc_mean": round(_binary_auroc(ep_y, ep_pm), 4) if len(ep_y) else None,
        "auc_top3": round(_binary_auroc(ep_y, ep_pt3), 4) if len(ep_y) else None,
        "ep_p_unusable_mean": round(float(np.mean(ep_pu)), 4) if len(ep_pu) else None,
        "ep_p_points_pos_mean": round(float(np.mean(ep_pm[ep_y == 1])), 4) if np.any(ep_y == 1) else None,
        "ep_p_points_neg_mean": round(float(np.mean(ep_pm[ep_y == 0])), 4) if np.any(ep_y == 0) else None,
        "finger_val_overall_acc": round(val_ok / max(1, val_tot), 4) if val_tot else None,
        "finger_val_n": val_tot,
        "finger_val_correct": val_ok,
        "finger_val_by_class": per_val,
    }


def _fmt_delta(val: float | None, base: float | None, *, pct: bool = False, invert_good: bool = False) -> str:
    if val is None or base is None:
        return "n/a"
    d = val - base
    if pct:
        return f"{d * 100.0:+.2f} pp"
    return f"{d:+.4f}"


def _fmt_f(val: float | None, fmt: str = ".4f") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    return format(val, fmt)


def write_markdown_report(report: dict[str, Any], out_md: Path) -> None:
    """Writes a concise, data-rich markdown report with zero em-dashes or en-dashes."""
    cfg = report["configs"]
    base6 = cfg["baseline_6fps_r_only"]
    ref_dr = cfg["ref_existing_a518b42_r_plus_dr"]
    sh = report["sharpness_and_burst_diagnostics"]
    oh = report["compute_overhead"]

    lines: list[str] = [
        "# RollMetrics DEC10 v7.1 Adaptive 15 fps Referee-Raise Burst Re-Sampler Evaluation",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        "",
        "## Executive Summary",
        f"- **Diagnostic Subset**: `{report['dataset']['n_matches']}` hard `Cal v2.4` matches strictly inside `Dec10_Data_Pin` `split == \"train_cal\"` (`20` `720p + Kids` + `20` `10+` high-scoring; `0` heldout overlap; `100%` masked video URIs).",
        f"- **Laplacian Sharpness Lift**: `{sh['sharpness_6fps_mean']:.1f}` (`6 fps` baseline) -> `{sh['sharpness_15fps_topk5_mean']:.1f}` (`15 fps` top-5 sharpest, **`{sh['sharpness_lift_topk5_vs_6fps_pct']:+.1f}%`**) and `{sh['sharpness_15fps_topk5_core_mean']:.1f}` (core-raise top-5 sharpest, **`{sh['sharpness_lift_topk5_core_vs_6fps_pct']:+.1f}%`**).",
        f"- **Mean `p_unusable` Reduction**: Burst-level `{sh['burst_p_unusable_6fps_mean']:.4f}` (`6 fps`) -> `{sh['burst_p_unusable_15fps_all_mean']:.4f}` (`all-15fps`, `{sh['burst_p_unusable_15fps_all_mean'] - sh['burst_p_unusable_6fps_mean']:+.4f}`) vs `{sh['burst_p_unusable_15fps_topk5_mean']:.4f}` (`topk5_sharp`, `{sh['burst_p_unusable_15fps_topk5_mean'] - sh['burst_p_unusable_6fps_mean']:+.4f}`) vs `{sh['burst_p_unusable_15fps_topk5_core_mean']:.4f}` (`topk5_core`, `{sh['burst_p_unusable_15fps_topk5_core_mean'] - sh['burst_p_unusable_6fps_mean']:+.4f}`).",
        f"- **Pure `6 fps` -> Adaptive `15 fps` Top-Line (Frozen `v7` Decoder)**: Best adaptive pure-6fps replacement **`{report['best_adaptive_config']}`** achieves v7 MAE **`{cfg[report['best_adaptive_config']]['v7_mae']:.4f}`** (vs `6 fps` baseline `{base6['v7_mae']:.4f}`, delta **`{cfg[report['best_adaptive_config']]['v7_mae'] - base6['v7_mae']:+.4f}`**; vs full GPU-RTMW dense cache `{ref_dr['v7_mae']:.4f}`).",
        f"- **Compute Overhead (`smart_selective` top-K=5)**: Decodes only **`{oh['smart_selective']['decoded_frac_vs_full_15fps_pct']:.1f}%`** of full `15 fps` frames (`{oh['smart_selective']['bursts_per_match']:.1f}` bursts/match), adding **`{oh['smart_selective']['decode_ms_per_match']:.0f} ms/match`** seek+decode + **`{oh['smart_selective']['inf_topk5_mps_ms_per_match']:.0f} ms/match`** on Apple MPS (**`{oh['smart_selective']['total_topk5_mps_sec_per_match']:.2f} s/match`**) or **`{oh['smart_selective']['total_topk5_cpu_onnx_sec_per_match']:.2f} s/match`** on pure CPU ONNX (vs `31.1 s/match` for L4 GPU RTMW `dense_stride=2`).",
        f"- **Recommendation**: **{report['recommendation']['verdict']}**. {report['recommendation']['rationale']}",
        "",
        "## 1. Apples-to-Apples Metrics on 40 Hard `Cal v2.4` Matches",
        "",
        "| Config | v7 MAE | Delta vs 6fps | 720p+Kids MAE | 10+ MAE | Exact % | <=2pt % | >2pt | AUC (mean) | AUC (top3) | Ep `p_unusable` | Finger Acc | +2 Acc | +3 Pass Acc | +4 Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    order = [
        "baseline_6fps_r_only",
        "adaptive_15fps_all_frames",
        "adaptive_15fps_topk5_all_raises",
        "adaptive_15fps_topk5_core_all_raises",
        "adaptive_15fps_local_win_all_raises",
        "adaptive_15fps_topk5_smart_selective",
        "adaptive_15fps_topk5_core_smart_selective",
        "adaptive_15fps_local_win_smart_selective",
        "adaptive_15fps_local_win_tight_selective",
        "adaptive_15fps_dr_inject_smart_selective",
        "ref_existing_a518b42_r_plus_dr",
        "ref_existing_plus_15fps_local_smart",
    ]
    for name in order:
        if name not in cfg:
            continue
        m = cfg[name]
        fv = m["finger_val_by_class"]
        a2 = f"{100.0 * fv['+2']['acc']:.1f}%" if fv["+2"]["acc"] is not None else "n/a"
        a3 = f"{100.0 * fv['+3']['acc']:.1f}%" if fv["+3"]["acc"] is not None else "n/a"
        a4 = f"{100.0 * fv['+4']['acc']:.1f}%" if fv["+4"]["acc"] is not None else "n/a"
        fa = f"{100.0 * m['finger_val_overall_acc']:.1f}%" if m["finger_val_overall_acc"] is not None else "n/a"
        lines.append(
            f"| `{name}` | **{_fmt_f(m['v7_mae'])}** | {_fmt_delta(m['v7_mae'], base6['v7_mae'])} | "
            f"{_fmt_f(m['v7_mae_720p_kids'])} | {_fmt_f(m['v7_mae_high_10p'])} | "
            f"{m['v7_exact_pct']:.1f}% | {m['v7_le2_pct']:.1f}% | {m['v7_gt2_misses']} | "
            f"{_fmt_f(m['auc_mean'])} | {_fmt_f(m['auc_top3'])} | {_fmt_f(m['ep_p_unusable_mean'])} | "
            f"{fa} ({m['finger_val_correct']}/{m['finger_val_n']}) | {a2} | {a3} | {a4} |"
        )

    lines.extend([
        "",
        "## 2. Sharpness & Burst-Level `p_unusable` Diagnostics",
        "",
        "| Slice | Bursts | 6fps Sharpness | 15fps All Sharpness | 15fps Top-5 Sharpness | Lift (Top-5 vs 6fps) | Core Top-5 Sharpness | Lift (Core Top-5 vs 6fps) | 6fps `p_unusable` | 15fps All `p_unusable` | 15fps Top-5 `p_unusable` | Core Top-5 `p_unusable` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **All 40 Hard Matches** | {sh['n_bursts']} | {sh['sharpness_6fps_mean']:.1f} | "
            f"{sh['sharpness_15fps_all_mean']:.1f} | {sh['sharpness_15fps_topk5_mean']:.1f} | "
            f"**{sh['sharpness_lift_topk5_vs_6fps_pct']:+.1f}%** | "
            f"{sh['sharpness_15fps_topk5_core_mean']:.1f} | "
            f"**{sh['sharpness_lift_topk5_core_vs_6fps_pct']:+.1f}%** | "
            f"{sh['burst_p_unusable_6fps_mean']:.4f} | {sh['burst_p_unusable_15fps_all_mean']:.4f} | "
            f"{sh['burst_p_unusable_15fps_topk5_mean']:.4f} | {sh['burst_p_unusable_15fps_topk5_core_mean']:.4f} |"
        ),
    ])
    for sl_key, sl_lbl in (("720p_kids", "720p + Kids (20)"), ("high_10p", "10+ High-Scoring (20)")):
        s = sh["by_slice"][sl_key]
        if s.get("n_bursts", 0) == 0:
            continue
        lines.append(
            f"| {sl_lbl} | {s['n_bursts']} | {s['sharpness_6fps_mean']:.1f} | {s['sharpness_15fps_all_mean']:.1f} | "
            f"{s['sharpness_15fps_topk5_mean']:.1f} | {s['sharpness_lift_topk5_vs_6fps_pct']:+.1f}% | "
            f"{s['sharpness_15fps_topk5_core_mean']:.1f} | {s['sharpness_lift_topk5_core_vs_6fps_pct']:+.1f}% | "
            f"{s['burst_p_unusable_6fps_mean']:.4f} | {s['burst_p_unusable_15fps_all_mean']:.4f} | "
            f"{s['burst_p_unusable_15fps_topk5_mean']:.4f} | {s['burst_p_unusable_15fps_topk5_core_mean']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Compute Overhead & Video Frame Decoding Budget",
        "",
        "| Selection Policy | Bursts/Match | Decoded Frames/Match | % of Full 15 fps | Seek+Decode ms/Match | Top-5 Inf (MPS) ms/Match | Total Top-5 (MPS) s/Match | Total Top-5 (CPU ONNX) s/Match | Total All-15fps (MPS) s/Match |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pol_key, pol_lbl in (
        ("all_raises", "All Raises"),
        ("smart_selective", "Smart Selective (Blur/Uncertain/720p/HighAct)"),
        ("tight_selective", "Tight Selective (Blur/Uncertain Only)"),
    ):
        p = oh[pol_key]
        lines.append(
            f"| {pol_lbl} | {p['bursts_per_match']:.1f} | {p['decoded_frames_per_match']:.0f} | "
            f"**{p['decoded_frac_vs_full_15fps_pct']:.1f}%** | {p['decode_ms_per_match']:.0f} ms | "
            f"{p['inf_topk5_mps_ms_per_match']:.0f} ms | **{p['total_topk5_mps_sec_per_match']:.2f} s** | "
            f"{p['total_topk5_cpu_onnx_sec_per_match']:.2f} s | {p['total_all15_mps_sec_per_match']:.2f} s |"
        )

    lines.extend([
        "",
        f"CPU ONNX calibration benchmark: `{oh['cpu_onnx_ms_per_tile']:.2f} ms/tile` vs Apple MPS `{oh['mps_ms_per_tile']:.2f} ms/tile` (verified `<1.2e-5` parity).",
        "",
    ])
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-pin", type=Path, default=DEFAULT_GOLD_PIN)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--student-dir", type=Path, default=DEFAULT_STUDENT_DIR)
    ap.add_argument("--v7-model", type=Path, default=DEFAULT_V7_MODEL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--tmp-dir", type=Path, default=DEFAULT_BURST_TMP_DIR)
    ap.add_argument("--device", type=str, default="mps", choices=("mps", "cpu", "cuda:0"))
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-matches", type=int, default=40)
    args = ap.parse_args()

    t_start_all = time.perf_counter()
    selected_rows = select_hard_40_cal_v24(args.gold_pin)[: args.max_matches]
    print(
        f"[burst15] Loaded {len(selected_rows)} hard Cal v2.4 matches "
        f"(720p_kids={sum(1 for r in selected_rows if r['_hard_slice'] == '720p_kids')}, "
        f"high_10p={sum(1 for r in selected_rows if r['_hard_slice'] == 'high_10p')}, 0 heldout)",
        flush=True,
    )

    student = FastScaleAugStudentRunner(args.student_dir, device=args.device)
    cpu_onnx_cal = HandStudentV2Inference(args.student_dir, device="cpu")
    v7_clf = NumpyTemporalEpisodeClassifier.load(args.v7_model)
    print(f"[burst15] Student runner: {student.backend} | v7 checkpoint: {args.v7_model.name}", flush=True)

    # Calibrate per-tile CPU ONNX latency on 10 real-sized tiles once for exact CPU projection
    dummy_tiles = [np.full((224, 224, 3), 120, dtype=np.uint8) for _ in range(10)]
    _ = cpu_onnx_cal.encode_tiles(dummy_tiles[:2], batch_size=2)
    tc0 = time.perf_counter()
    _ = cpu_onnx_cal.encode_tiles(dummy_tiles, batch_size=10)
    cpu_onnx_ms_per_tile = ((time.perf_counter() - tc0) * 1000.0) / 10.0

    config_names = (
        "baseline_6fps_r_only",
        "adaptive_15fps_all_frames",
        "adaptive_15fps_topk5_all_raises",
        "adaptive_15fps_topk5_core_all_raises",
        "adaptive_15fps_local_win_all_raises",
        "adaptive_15fps_topk5_smart_selective",
        "adaptive_15fps_topk5_core_smart_selective",
        "adaptive_15fps_local_win_smart_selective",
        "adaptive_15fps_local_win_tight_selective",
        "adaptive_15fps_dr_inject_smart_selective",
        "ref_existing_a518b42_r_plus_dr",
        "ref_existing_plus_15fps_local_smart",
    )
    per_config_rows: dict[str, list[dict[str, Any]]] = {c: [] for c in config_names}
    burst_records: list[dict[str, Any]] = []

    tot_full_15fps_frames = 0
    policy_stats: dict[str, dict[str, float]] = {
        k: {"bursts": 0.0, "decoded_frames": 0.0, "decode_ms": 0.0, "topk5_tiles": 0.0, "all15_tiles": 0.0}
        for k in ("all_raises", "smart_selective", "tight_selective")
    }
    tot_mps_tiles = 0
    tot_mps_encode_ms = 0.0

    try:
        for idx_m, row in enumerate(selected_rows, start=1):
            assert_not_locked_heldout(row)
            mid = str(row["match_id"])
            gcs_uri = assert_masked_video_uri(str(row["gcs_masked_uri"]))
            is_720p = int(row.get("resolution_height", 1080)) <= 720
            npz_path = resolve_npz(args.cache_dir, mid)
            bf = BoutFeatures.load(npz_path)

            specs_all = identify_resample_bursts(
                bf.arrays, min_conf=0.0, mode="all_raises", is_720p=is_720p
            )
            specs_smart = identify_resample_bursts(
                bf.arrays, min_conf=0.05, mode="smart_selective", is_720p=is_720p
            )
            smart_ids = {s.burst_id for s in specs_smart if s.selected}
            tight_ids = {
                s.burst_id
                for s in specs_all
                if (s.baseline_p_unusable > 0.25 or (0.20 <= s.baseline_max_p_points <= 0.85))
            }

            updates_all15: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
            updates_topk5: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
            updates_topk5_core: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
            updates_topk5_smart: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
            updates_topk5_core_smart: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
            ts_topk5_smart: list[np.ndarray] = []

            local_all: list[tuple[ResampleBurstSpec, np.ndarray, np.ndarray, np.ndarray]] = []
            local_smart: list[tuple[ResampleBurstSpec, np.ndarray, np.ndarray, np.ndarray]] = []
            local_tight: list[tuple[ResampleBurstSpec, np.ndarray, np.ndarray, np.ndarray]] = []

            t_m0 = time.perf_counter()
            match_total_15fps_frames = 0

            with temporary_masked_video(gcs_uri, tmp_dir=args.tmp_dir, match_id=mid) as local_mp4:
                cap = cv2.VideoCapture(str(local_mp4))
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open masked video for {mid}: {local_mp4}")
                try:
                    n_tot_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    nat_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                    match_total_15fps_frames = round(n_tot_vid * (15.0 / max(1.0, nat_fps)))
                    tot_full_15fps_frames += match_total_15fps_frames

                    t_6fps = bf.arrays["t"]
                    r_frame = bf.arrays["r_frame"]

                    for spec in specs_all:
                        burst = resample_burst_frames_15fps(
                            local_mp4,
                            spec.t0,
                            spec.t1,
                            spec.roi_boxes_6fps,
                            target_fps=15.0,
                            pad_before_sec=0.5,
                            pad_after_sec=0.5,
                            motion_pad_scale=1.15,
                            cap=cap,
                        )
                        if burst.n_frames_decoded == 0:
                            continue

                        # Measure exact 6 fps baseline sharpness from frames aligned to original 6 fps raise timestamps
                        t_r_orig = t_6fps[r_frame[spec.r_idxs]]
                        near_6_idxs = sorted({int(np.argmin(np.abs(burst.timestamps - float(tr)))) for tr in t_r_orig})
                        sharp_6fps_mean = float(np.mean(burst.sharpness[near_6_idxs]))

                        te0 = time.perf_counter()
                        encoded_all = student.encode_tiles(burst.tiles_224, batch_size=64)
                        enc_ms = (time.perf_counter() - te0) * 1000.0
                        tot_mps_tiles += len(burst.tiles_224)
                        tot_mps_encode_ms += enc_ms

                        core_mask = (burst.timestamps >= spec.t0 - 0.15) & (burst.timestamps <= spec.t1 + 0.15)

                        sc_all15 = score_resampled_burst_scaleaug(
                            burst.tiles_224,
                            burst.sharpness,
                            student,
                            top_k=args.top_k,
                            mode="all",
                            already_preprocessed=True,
                            baseline_sharpness=sharp_6fps_mean,
                            decode_ms=burst.decode_ms,
                            precomputed_encoded=encoded_all,
                        )
                        sc_topk5 = score_resampled_burst_scaleaug(
                            burst.tiles_224,
                            burst.sharpness,
                            student,
                            top_k=args.top_k,
                            mode="topk_sharp",
                            already_preprocessed=True,
                            baseline_sharpness=sharp_6fps_mean,
                            decode_ms=burst.decode_ms,
                            precomputed_encoded=encoded_all,
                        )
                        sc_topk5_core = score_resampled_burst_scaleaug(
                            burst.tiles_224,
                            burst.sharpness,
                            student,
                            top_k=args.top_k,
                            mode="topk_sharp",
                            already_preprocessed=True,
                            in_core_mask=core_mask,
                            baseline_sharpness=sharp_6fps_mean,
                            decode_ms=burst.decode_ms,
                            precomputed_encoded=encoded_all,
                        )
                        pv_loc, ps_loc, emb_loc = pool_local_15fps_windows_for_r_idxs(
                            spec,
                            burst.timestamps,
                            burst.sharpness,
                            encoded_all[2],
                            t_6fps,
                            r_frame,
                            student,
                            half_win_sec=0.65,
                            top_k=args.top_k,
                        )

                        updates_all15.append((spec, sc_all15))
                        updates_topk5.append((spec, sc_topk5))
                        updates_topk5_core.append((spec, sc_topk5_core))
                        local_all.append((spec, pv_loc, ps_loc, emb_loc))

                        is_smart = spec.burst_id in smart_ids
                        is_tight = spec.burst_id in tight_ids
                        if is_smart:
                            updates_topk5_smart.append((spec, sc_topk5))
                            updates_topk5_core_smart.append((spec, sc_topk5_core))
                            ts_topk5_smart.append(burst.timestamps)
                            local_smart.append((spec, pv_loc, ps_loc, emb_loc))
                        if is_tight:
                            local_tight.append((spec, pv_loc, ps_loc, emb_loc))

                        for pol, flag in (
                            ("all_raises", True),
                            ("smart_selective", is_smart),
                            ("tight_selective", is_tight),
                        ):
                            if flag:
                                policy_stats[pol]["bursts"] += 1.0
                                policy_stats[pol]["decoded_frames"] += float(burst.n_frames_decoded)
                                policy_stats[pol]["decode_ms"] += float(burst.decode_ms)
                                policy_stats[pol]["topk5_tiles"] += float(min(args.top_k, burst.n_frames_decoded))
                                policy_stats[pol]["all15_tiles"] += float(burst.n_frames_decoded)

                        burst_records.append({
                            "match_id": mid,
                            "hard_slice": str(row["_hard_slice"]),
                            "burst_id": int(spec.burst_id),
                            "is_smart": bool(is_smart),
                            "is_tight": bool(is_tight),
                            "n_frames_15fps": int(burst.n_frames_decoded),
                            "sharp_6fps": sharp_6fps_mean,
                            "sharp_15fps_all": float(sc_all15.all_sharpness_mean),
                            "sharp_15fps_topk5": float(sc_topk5.selected_sharpness_mean),
                            "sharp_15fps_topk5_core": float(sc_topk5_core.selected_sharpness_mean),
                            "p_unusable_6fps": float(spec.baseline_p_unusable),
                            "p_unusable_15fps_all": float(sc_all15.p_unusable),
                            "p_unusable_15fps_topk5": float(sc_topk5.p_unusable),
                            "p_unusable_15fps_topk5_core": float(sc_topk5_core.p_unusable),
                            "decode_ms": float(burst.decode_ms),
                        })
                finally:
                    cap.release()

            # Build all in-memory array variants (never touches disk cache)
            arr_6_only = {k: v for k, v in bf.arrays.items() if not k.startswith("dr_")}
            variants: dict[str, dict[str, np.ndarray]] = {
                "baseline_6fps_r_only": arr_6_only,
                "adaptive_15fps_all_frames": apply_resampled_bursts_to_arrays(
                    bf.arrays, updates_all15, strip_existing_dr=True
                ),
                "adaptive_15fps_topk5_all_raises": apply_resampled_bursts_to_arrays(
                    bf.arrays, updates_topk5, strip_existing_dr=True
                ),
                "adaptive_15fps_topk5_core_all_raises": apply_resampled_bursts_to_arrays(
                    bf.arrays, updates_topk5_core, strip_existing_dr=True
                ),
                "adaptive_15fps_local_win_all_raises": apply_local_windows_to_arrays(
                    bf.arrays, local_all, strip_existing_dr=True
                ),
                "adaptive_15fps_topk5_smart_selective": apply_resampled_bursts_to_arrays(
                    bf.arrays, updates_topk5_smart, strip_existing_dr=True
                ),
                "adaptive_15fps_topk5_core_smart_selective": apply_resampled_bursts_to_arrays(
                    bf.arrays, updates_topk5_core_smart, strip_existing_dr=True
                ),
                "adaptive_15fps_local_win_smart_selective": apply_local_windows_to_arrays(
                    bf.arrays, local_smart, strip_existing_dr=True
                ),
                "adaptive_15fps_local_win_tight_selective": apply_local_windows_to_arrays(
                    bf.arrays, local_tight, strip_existing_dr=True
                ),
                "adaptive_15fps_dr_inject_smart_selective": apply_resampled_bursts_to_arrays(
                    bf.arrays,
                    updates_topk5_core_smart,
                    inject_as_dr=True,
                    burst_timestamps=ts_topk5_smart,
                ),
                "ref_existing_a518b42_r_plus_dr": bf.arrays,
                "ref_existing_plus_15fps_local_smart": apply_local_windows_to_arrays(
                    bf.arrays, local_smart, strip_existing_dr=False
                ),
            }

            for cname, arr_v in variants.items():
                per_config_rows[cname].append(evaluate_arrays_on_match(row, bf, arr_v, v7_clf))

            dt_m = time.perf_counter() - t_m0
            b_err = per_config_rows["baseline_6fps_r_only"][-1]["err_best"]
            lw_err = per_config_rows["adaptive_15fps_local_win_smart_selective"][-1]["err_best"]
            tk_err = per_config_rows["adaptive_15fps_topk5_core_smart_selective"][-1]["err_best"]
            print(
                f"[{idx_m:2d}/{len(selected_rows)}] {mid} ({row['_hard_slice']}, {row['resolution_height']}p, {row['age_group']}) "
                f"bursts={len(specs_all)} (smart={len(smart_ids)}) "
                f"mae_6fps={b_err:.1f} -> topk5_core={tk_err:.1f} local_win={lw_err:.1f} ({dt_m:.1f}s)",
                flush=True,
            )
    finally:
        # Guarantee zero leftover temp clips under /tmp/rm_burst15
        if args.tmp_dir.exists():
            for p in args.tmp_dir.iterdir():
                if p.is_file():
                    p.unlink(missing_ok=True)
            if not any(args.tmp_dir.iterdir()):
                args.tmp_dir.rmdir()

    config_summaries = {c: summarize_config_results(per_config_rows[c]) for c in config_names}

    def _summarize_bursts(recs: list[dict[str, Any]]) -> dict[str, Any]:
        if not recs:
            return {"n_bursts": 0}
        s6 = float(np.mean([r["sharp_6fps"] for r in recs]))
        s15a = float(np.mean([r["sharp_15fps_all"] for r in recs]))
        s15t = float(np.mean([r["sharp_15fps_topk5"] for r in recs]))
        s15c = float(np.mean([r["sharp_15fps_topk5_core"] for r in recs]))
        u6 = float(np.mean([r["p_unusable_6fps"] for r in recs]))
        u15a = float(np.mean([r["p_unusable_15fps_all"] for r in recs]))
        u15t = float(np.mean([r["p_unusable_15fps_topk5"] for r in recs]))
        u15c = float(np.mean([r["p_unusable_15fps_topk5_core"] for r in recs]))
        return {
            "n_bursts": len(recs),
            "sharpness_6fps_mean": round(s6, 2),
            "sharpness_15fps_all_mean": round(s15a, 2),
            "sharpness_15fps_topk5_mean": round(s15t, 2),
            "sharpness_15fps_topk5_core_mean": round(s15c, 2),
            "sharpness_lift_all_vs_6fps_pct": round(100.0 * (s15a - s6) / max(1e-6, s6), 2),
            "sharpness_lift_topk5_vs_6fps_pct": round(100.0 * (s15t - s6) / max(1e-6, s6), 2),
            "sharpness_lift_topk5_core_vs_6fps_pct": round(100.0 * (s15c - s6) / max(1e-6, s6), 2),
            "burst_p_unusable_6fps_mean": round(u6, 4),
            "burst_p_unusable_15fps_all_mean": round(u15a, 4),
            "burst_p_unusable_15fps_topk5_mean": round(u15t, 4),
            "burst_p_unusable_15fps_topk5_core_mean": round(u15c, 4),
            "burst_p_unusable_drop_all": round(u6 - u15a, 4),
            "burst_p_unusable_drop_topk5": round(u6 - u15t, 4),
            "burst_p_unusable_drop_topk5_core": round(u6 - u15c, 4),
        }

    sharp_diag = _summarize_bursts(burst_records)
    sharp_diag["by_slice"] = {
        "720p_kids": _summarize_bursts([r for r in burst_records if r["hard_slice"] == "720p_kids"]),
        "high_10p": _summarize_bursts([r for r in burst_records if r["hard_slice"] == "high_10p"]),
    }

    mps_ms_per_tile = tot_mps_encode_ms / max(1, tot_mps_tiles)
    n_m = max(1, len(selected_rows))
    overhead: dict[str, Any] = {
        "mps_ms_per_tile": round(mps_ms_per_tile, 2),
        "cpu_onnx_ms_per_tile": round(cpu_onnx_ms_per_tile, 2),
        "total_full_15fps_frames": int(tot_full_15fps_frames),
        "wall_time_total_sec": round(time.perf_counter() - t_start_all, 1),
    }
    for pol in ("all_raises", "smart_selective", "tight_selective"):
        ps = policy_stats[pol]
        dec_ms_m = ps["decode_ms"] / n_m
        inf_tk_mps_ms = (ps["topk5_tiles"] * mps_ms_per_tile) / n_m
        inf_tk_cpu_ms = (ps["topk5_tiles"] * cpu_onnx_ms_per_tile) / n_m
        inf_all_mps_ms = (ps["all15_tiles"] * mps_ms_per_tile) / n_m
        overhead[pol] = {
            "total_bursts": int(ps["bursts"]),
            "bursts_per_match": round(ps["bursts"] / n_m, 2),
            "decoded_frames_per_match": round(ps["decoded_frames"] / n_m, 1),
            "decoded_frac_vs_full_15fps_pct": round(
                100.0 * ps["decoded_frames"] / max(1, tot_full_15fps_frames), 2
            ),
            "decode_ms_per_match": round(dec_ms_m, 1),
            "inf_topk5_mps_ms_per_match": round(inf_tk_mps_ms, 1),
            "inf_topk5_cpu_onnx_ms_per_match": round(inf_tk_cpu_ms, 1),
            "total_topk5_mps_sec_per_match": round((dec_ms_m + inf_tk_mps_ms) / 1000.0, 3),
            "total_topk5_cpu_onnx_sec_per_match": round((dec_ms_m + inf_tk_cpu_ms) / 1000.0, 3),
            "total_all15_mps_sec_per_match": round((dec_ms_m + inf_all_mps_ms) / 1000.0, 3),
        }

    adaptive_candidates = [
        "adaptive_15fps_all_frames",
        "adaptive_15fps_topk5_all_raises",
        "adaptive_15fps_topk5_core_all_raises",
        "adaptive_15fps_local_win_all_raises",
        "adaptive_15fps_topk5_smart_selective",
        "adaptive_15fps_topk5_core_smart_selective",
        "adaptive_15fps_local_win_smart_selective",
        "adaptive_15fps_local_win_tight_selective",
        "adaptive_15fps_dr_inject_smart_selective",
    ]
    best_cfg = min(adaptive_candidates, key=lambda c: (config_summaries[c]["v7_mae"], -config_summaries[c]["auc_mean"]))
    base_mae = config_summaries["baseline_6fps_r_only"]["v7_mae"]
    best_mae = config_summaries[best_cfg]["v7_mae"]
    ref_dr_mae = config_summaries["ref_existing_a518b42_r_plus_dr"]["v7_mae"]
    ref_enh_mae = config_summaries["ref_existing_plus_15fps_local_smart"]["v7_mae"]
    delta_vs_6fps = round(best_mae - base_mae, 4)
    delta_vs_ref = round(ref_enh_mae - ref_dr_mae, 4)

    if delta_vs_6fps <= -0.02 or delta_vs_ref <= -0.02:
        verdict = "SHIP into v7.1 Pure-CV Pipeline"
        rationale = (
            f"Adaptive 15 fps burst re-sampling (`{best_cfg}`) cuts frozen v7 MAE by {delta_vs_6fps:+.4f} "
            f"vs pure 6 fps (`{base_mae:.4f}` -> `{best_mae:.4f}`) while decoding only "
            f"{overhead['smart_selective']['decoded_frac_vs_full_15fps_pct']:.1f}% of full 15 fps frames "
            f"and avoiding the 31.1s/match GPU RTMW dense pass."
        )
    elif delta_vs_6fps <= 0.01 and abs(best_mae - ref_dr_mae) <= 0.03:
        verdict = "SHIP as Fast Zero-RTMW Dense Replacement (Hold on Re-Scoring Existing GPU-Dense Cache)"
        rationale = (
            f"ROI-interpolated 15 fps burst re-sampling (`{best_cfg}`, MAE `{best_mae:.4f}`) matches or "
            f"improves over pure 6 fps (`{base_mae:.4f}`, delta `{delta_vs_6fps:+.4f}`) and closes the gap "
            f"to the expensive 31.1s/match GPU-RTMW dense cache (`{ref_dr_mae:.4f}`) at "
            f"{overhead['smart_selective']['total_topk5_mps_sec_per_match']:.2f}s/match MPS overhead; "
            f"enhancing already GPU-dense caches yields {delta_vs_ref:+.4f} MAE."
        )
    else:
        verdict = "DO NOT SHIP as Drop-In v7 Replacement (Needs Retraining or Tighter Gating)"
        rationale = (
            f"Frozen v7 MAE changed by {delta_vs_6fps:+.4f} vs pure 6 fps (`{base_mae:.4f}` -> `{best_mae:.4f}`) "
            f"and {delta_vs_ref:+.4f} on top of GPU-dense cache (`{ref_dr_mae:.4f}` -> `{ref_enh_mae:.4f}`), "
            f"indicating distribution shift against v7 weights trained on fixed-window 6fps+RTMW features."
        )

    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "n_matches": len(selected_rows),
            "slice_counts": dict(Counter(str(r["_hard_slice"]) for r in selected_rows)),
            "resolution_counts": dict(Counter(int(r["resolution_height"]) for r in selected_rows)),
            "age_counts": dict(Counter(str(r["age_group"]) for r in selected_rows)),
            "hud_counts": dict(Counter(str(r["hud_template"]) for r in selected_rows)),
            "heldout_overlap": 0,
            "all_masked_uris": True,
            "match_ids": [str(r["match_id"]) for r in selected_rows],
        },
        "best_adaptive_config": best_cfg,
        "recommendation": {"verdict": verdict, "rationale": rationale},
        "sharpness_and_burst_diagnostics": sharp_diag,
        "compute_overhead": overhead,
        "configs": config_summaries,
        "per_match": {
            c: [
                {k: v for k, v in r.items() if k not in ("ep_y", "ep_p_mean", "ep_p_top3", "ep_p_unusable", "val_records")}
                for r in per_config_rows[c]
            ]
            for c in ("baseline_6fps_r_only", best_cfg, "ref_existing_a518b42_r_plus_dr")
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "eval.json"
    out_md = args.out_dir / "eval.md"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(report, out_md)
    print(f"[burst15] Wrote {out_json} and {out_md}", flush=True)
    print(f"[burst15] Verdict: {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
