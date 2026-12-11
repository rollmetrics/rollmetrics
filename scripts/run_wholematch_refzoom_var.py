#!/usr/bin/env python3
"""Wave 2a: Whole-Match 2-3fps Composite Referee-Zoom VAR (Zero Cross-Chunk Amnesia).

Tests the single-video Whole-Match Composite Split-Screen Referee-Zoom architecture on
Cal v2.4 (216) (strictly train_cal ONLY, ZERO access to Dec10_Data_Pin heldout 103):
1. Single continuous 1280x512 composite video covering 100% of the match from 0s to end:
   - Left 512x512: smooth EMA upward-biased referee upper-body zoom (2.5x) tracking fx2
     referee boxes with center-zoom fallback when ref_vis == 0.
   - Right 768x512: full masked mat for grappling positions & 3.0s stabilization checks.
   - Adaptive whole-match frame rate: 3 fps on matches < 300s, 2 fps on matches >= 300s.
   - 100% masked GCS MP4s (`-an`), zero audio, all temp MP4s & Gemini Files deleted in
     `finally:` blocks.
2. Gemini 4 Neon (and optional Gemini 4 Carbon 5-match blowout test) with explicit static
   frame processing (`processing={"fps": fps, "content_layers": ["frames"]}`),
   `resolution="medium"`, `thinking_level="high"`, and `max_output_tokens=16384`.
   Zero cross-chunk amnesia and ~3x lower cost (~$0.12-$0.19/match vs $0.51/match).
3. Stage A Pilot (15 matches): 10 big misses + 5 worst Track-1 cross-chunk overcount
   regressions (`<= $3.00`).
4. Optional Carbon Blowout Test (5 matches, `<= $1.00`) on the same composite stream.
5. Stage B Scale (`<= $12.00` total hard cap across all runs): top 60-80 strictly causally
   ranked non-trivial matches (ZERO GT peeking), evaluated under Nested 12-Fold LOVO and
   Strict 4-Fold LOFO on both Base v7.1 and Track 2 (0.4792) backbones.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_dual_evidence_offscreen_ref import fuse_dual_evidence_with_base
from eval_v71_adaptive_var import (
    DEFAULT_CHUNKED_CACHE,
    DEFAULT_D1_CACHE,
    DEFAULT_DATASET,
    DEFAULT_FX2,
    DEFAULT_NEON_CACHE,
    DEFAULT_PRIOR_HF5_CACHE,
    DEFAULT_STATES,
    DEFAULT_T3_CACHE,
    DEFAULT_V5_SHARDS,
    DEFAULT_V7_SHARDS,
    DEFAULT_V71_CACHE,
    _bucket_metrics,
    _build_backbone_context,
    _count_big_misses,
    _diff_rows,
    _load_json_dir,
    _make_row,
)
from rollmetrics.config import get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import (
    estimate_gemini_cost_usd,
    extract_interaction_text,
    extract_interaction_usage,
)
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    BROADCAST_FAMILIES,
    VALID_POINT_VALUES,
    BudgetExceededError,
    BudgetGuard,
    CVMatchEvidence,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    aggregate_metrics,
    apply_whole_match_ibjjf_state_constraints,
    assert_masked_calibration_record,
    assert_not_dec10_heldout,
    compute_match_score_metrics,
    compute_smooth_referee_crop_box,
    download_masked_gcs_video,
    format_cv_anchor_prompt_block,
    format_mmss,
    load_clean_v24_calibration_records,
    load_fx2_referee_boxes,
    sum_event_points,
)
from run_fullmatch_refzoom_var import (
    DEFAULT_FM_CACHE,
    PILOT_10_BIG_MISSES,
    _build_v71_base_stack,
    deduplicate_clean_seam_events,
    fuse_fullmatch_refzoom_with_stack,
)

logger = logging.getLogger(__name__)

DEFAULT_WM_CACHE = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/wholematch_refzoom_2fps"
)
DEFAULT_WM_CARBON_CACHE = DEFAULT_WM_CACHE / "carbon_pilot5"
DEFAULT_ACTIVE_BOUT_BOUNDS = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/active_bout_bounds.jsonl"
)
DEFAULT_DUAL_CACHE = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/dual_evidence_offscreen"
)
DEFAULT_V8_OOF = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/cloud_runs/dec10_v8_pure_cv/oof_train_cal_410.json"
)
DEFAULT_TRACK2_EVAL = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/track2_dispute_arbitration_eval.json"
)
DEFAULT_TRACK2_VOTES = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/track2_match_votes_for_wave2.json"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/wave2a_wholematch_refzoom_eval"
)

# 5 worst Track-1 cross-chunk-amnesia overcount regressions (non-P10)
TRACK1_5_OVERCOUNT_REGRESSIONS: tuple[str, ...] = (
    "fac_cbjj_hud_KferX2roQCo_17340",
    "fac_cbjj_hud_KferX2roQCo_13766",
    "fac_cbjj_hud_XYDpt34co0U_00788",
    "fac_cbjj_hud_XYDpt34co0U_05300",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_10800",
)

STAGE_A_PILOT_15: tuple[str, ...] = PILOT_10_BIG_MISSES + TRACK1_5_OVERCOUNT_REGRESSIONS

CARBON_5_BLOWOUT_PILOT: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",
    "fac_cbjj_hud_chfbGb6-kEg_06468",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_19340",
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",
    "fac_cbjj_hud_chfbGb6-kEg_02854",
)

WHOLEMATCH_VAR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "back_mount",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "position_transition": {"type": "string"},
                    "fingers_seen": {"type": "string"},
                    "referee_confirmed": {"type": "boolean"},
                    "is_resignal_reminder": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "event_type",
                    "points",
                    "position_transition",
                    "fingers_seen",
                    "referee_confirmed",
                    "is_resignal_reminder",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "points_a": {"type": "integer"},
        "points_b": {"type": "integer"},
        "audit_notes": {"type": "string"},
    },
    "required": ["events", "points_a", "points_b", "audit_notes"],
}

WHOLEMATCH_FUSION_MODES: tuple[str, ...] = (
    "noop_keep_base",
    "wm_direct_raw",
    "wm_direct_sg",
    "wm_ref_confirmed_only",
    "wm_zero_side_veto",
    "wm_refzoom_upgrade_only",
    "wm_refzoom_upgrade_plus_veto",
    "wm_refzoom_upgrade_veto_plus_cv_agree",
    "wm_median_base_wm_carbon_or_neon",
    "wm_corrob_cv_or_ref95_sg",
    "wm_cluster_vote_fusion",
)


# ---------------------------------------------------------------------------
# Strictly Causal Ranking (Zero GT Peeking)
# ---------------------------------------------------------------------------


def compute_strictly_causal_wholematch_priority(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    t2_votes_v5: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, float], list[str], dict[str, dict[str, Any]]]:
    """Ranks Cal v2.4 matches strictly causally (ZERO GT access).

    Qualifying non-trivial pool:
      max(cv_pts, mode_b_pts, carbon_pts) >= 4
      OR |cv_pts - mode_b_pts| >= 2
      OR n_cv_raises >= 4
    """
    prio_by_id: dict[str, float] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}
    qualifying: list[tuple[float, str]] = []

    for r in records:
        mid = str(r["match_id"])
        v5_ev = ctx_v5["cv_by_id"][mid]
        v7_ev = ctx_v7["cv_by_id"][mid]
        r5, reasons5 = ctx_v5["t5_risk_by_id"][mid]
        r7, _ = ctx_v7["t5_risk_by_id"][mid]

        if t2_votes_v5 and mid in t2_votes_v5:
            tv = t2_votes_v5[mid]
            cv_a, cv_b = int(tv["cv_bk_pts"][0]), int(tv["cv_bk_pts"][1])
            cv_o_a, cv_o_b = int(tv["cv_other_pts"][0]), int(tv["cv_other_pts"][1])
            mb_a, mb_b = int(tv["neon_pts"][0]), int(tv["neon_pts"][1])
            has_carb = bool(tv.get("has_carbon", False))
            cb_a, cb_b = (int(tv["carbon_pts"][0]), int(tv["carbon_pts"][1])) if has_carb else (0, 0)
        else:
            cv_a, cv_b = int(v5_ev.v5_pts_a), int(v5_ev.v5_pts_b)
            cv_o_a, cv_o_b = int(v7_ev.v5_pts_a), int(v7_ev.v5_pts_b)
            mb_a, mb_b = sum_event_points(ctx_v5["neon_san_by_id"][mid])
            carb_evs = ctx_v5["carbon_san_by_id"].get(mid)
            has_carb = carb_evs is not None
            cb_a, cb_b = sum_event_points(carb_evs) if has_carb else (0, 0)

        cv_tot = max(cv_a + cv_b, cv_o_a + cv_o_b)
        mb_tot = mb_a + mb_b
        cb_tot = cb_a + cb_b
        max_tot = max(cv_tot, mb_tot, cb_tot)
        cv_mb_l1 = abs(cv_a - mb_a) + abs(cv_b - mb_b)
        cb_mb_l1 = (abs(cb_a - mb_a) + abs(cb_b - mb_b)) if has_carb else 0
        n_raises = sum(1 for cl in v5_ev.candidate_raises if float(cl.p_points_max) >= 0.35)

        qualifies = (max_tot >= 4) or (cv_mb_l1 >= 2) or (n_raises >= 4)
        base_risk = 0.5 * float(r5) + 0.5 * float(r7)
        score = (
            base_risk
            + 0.14 * float(max_tot)
            + 0.25 * float(cv_mb_l1)
            + 0.18 * float(cb_mb_l1)
            + 0.08 * float(min(n_raises, 25))
            + (1.5 if qualifies else 0.0)
        )
        score = round(score, 4)
        prio_by_id[mid] = score
        meta_by_id[mid] = {
            "priority": score,
            "qualifies": qualifies,
            "max_tot": max_tot,
            "cv_mb_l1": cv_mb_l1,
            "cb_mb_l1": cb_mb_l1,
            "n_raises": n_raises,
            "duration_sec": round(float(v5_ev.duration_sec), 1),
            "reasons": list(reasons5),
        }
        if qualifies:
            qualifying.append((score, mid))

    qualifying.sort(key=lambda x: (-x[0], x[1]))
    ranked_ids = [mid for _, mid in qualifying]
    return prio_by_id, ranked_ids, meta_by_id


# ---------------------------------------------------------------------------
# Whole-Match 2-3fps 1280x512 Composite Referee-Zoom Video Renderer
# ---------------------------------------------------------------------------


def choose_wholematch_fps(
    duration_sec: float,
    *,
    short_threshold_sec: float = 300.0,
    short_fps: int = 3,
    long_fps: int = 2,
) -> int:
    """Uses 3 fps for matches < 300s and 2 fps for matches >= 300s."""
    return int(short_fps) if float(duration_sec) < float(short_threshold_sec) else int(long_fps)


def load_active_bout_bounds(path: Path) -> dict[str, dict[str, Any]]:
    """Loads Wave 2c active_bout_bounds.jsonl keyed by match_id."""
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
            if d.get("match_id"):
                out[str(d["match_id"])] = d
        except json.JSONDecodeError:
            continue
    return out


def load_v8_oof_points(path: Path) -> dict[str, tuple[int, int]]:
    """Loads Pure-CV v8 out-of-fold points per match_id (strictly blind, zero GT)."""
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, tuple[int, int]] = {}
    for m in raw.get("matches") or []:
        if isinstance(m, dict) and m.get("match_id"):
            out[str(m["match_id"])] = (int(m.get("pts_a", 0) or 0), int(m.get("pts_b", 0) or 0))
    return out


def compute_wave3a_causal_ranking(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    t2_votes_v5: dict[str, dict[str, Any]] | None,
    v8_pts_by_id: dict[str, tuple[int, int]],
    existing_cached: set[str],
) -> tuple[dict[str, float], list[str]]:
    """Wave 3a strictly causal ranking across ALL remaining non-trivial Cal v2.4 matches (ZERO GT).

    Qualifying rule:
      max(v5_pts, v7_pts, v8_pts, mode_b_pts, carbon_pts) >= 2
      OR |v8_pts - mode_b_pts| >= 1
      OR n_cv_raises >= 3
    Prioritized by highest disagreement + predicted total points.
    """
    prio_by_id: dict[str, float] = {}
    rem_ranked: list[tuple[float, str]] = []

    for r in records:
        mid = str(r["match_id"])
        v5_ev = ctx_v5["cv_by_id"][mid]
        if t2_votes_v5 and mid in t2_votes_v5:
            tv = t2_votes_v5[mid]
            v5_a, v5_b = int(tv["cv_bk_pts"][0]), int(tv["cv_bk_pts"][1])
            v7_a, v7_b = int(tv["cv_other_pts"][0]), int(tv["cv_other_pts"][1])
            mb_a, mb_b = int(tv["neon_pts"][0]), int(tv["neon_pts"][1])
            has_cb = bool(tv.get("has_carbon", False))
            cb_a, cb_b = (int(tv["carbon_pts"][0]), int(tv["carbon_pts"][1])) if has_cb else (0, 0)
        else:
            v5_a, v5_b = int(v5_ev.v5_pts_a), int(v5_ev.v5_pts_b)
            v7_a, v7_b = v5_a, v5_b
            mb_a, mb_b = sum_event_points(ctx_v5["neon_san_by_id"][mid])
            carb_evs = ctx_v5["carbon_san_by_id"].get(mid)
            has_cb = carb_evs is not None
            cb_a, cb_b = sum_event_points(carb_evs) if has_cb else (0, 0)

        v8_a, v8_b = v8_pts_by_id.get(mid, (v5_a, v5_b))
        max_pts = max(v5_a + v5_b, v7_a + v7_b, v8_a + v8_b, mb_a + mb_b, cb_a + cb_b)
        v8_mb_l1 = abs(v8_a - mb_a) + abs(v8_b - mb_b)
        v5_mb_l1 = abs(v5_a - mb_a) + abs(v5_b - mb_b)
        cb_mb_l1 = (abs(cb_a - mb_a) + abs(cb_b - mb_b)) if has_cb else 0
        n_raises = sum(1 for cl in v5_ev.candidate_raises if float(cl.p_points_max) >= 0.35)

        qualifies = (max_pts >= 2) or (v8_mb_l1 >= 1) or (n_raises >= 3)
        score = round(
            0.55 * float(max(v8_mb_l1, v5_mb_l1))
            + 0.35 * float(cb_mb_l1)
            + 0.25 * float(max_pts)
            + 0.08 * float(min(n_raises, 20))
            + (1.0 if qualifies else 0.0),
            4,
        )
        prio_by_id[mid] = score
        if qualifies and mid not in existing_cached:
            rem_ranked.append((score, mid))

    rem_ranked.sort(key=lambda x: (-x[0], x[1]))
    return prio_by_id, [mid for _, mid in rem_ranked]


def render_wholematch_composite_refzoom(
    src_mp4: Path,
    dest_mp4: Path,
    ref_tracks: tuple[np.ndarray, np.ndarray] | None,
    *,
    fps: int = 2,
    t_trim_start: float = 0.0,
    t_trim_end: float | None = None,
    left_size: int = 512,
    right_width: int = 768,
) -> dict[str, Any]:
    """Renders ONE continuous 1280x512 split-screen Referee-Zoom MP4 (-an) for the active bout.

    Left 512x512: smooth EMA upward-biased referee zoom with center-upper fallback when ref_vis==0.
    Right 768x512: full masked mat.
    Supports optional dead-time trimming `[t_trim_start, t_trim_end]` while preserving exact
    original-clip timestamps on both fx2 lookup and the yellow top-left `t=XXX.Xs` banner.
    """
    out_w = int(left_size) + int(right_width)
    out_h = int(left_size)
    fx_t, fx_rb = ref_tracks if ref_tracks is not None else (None, None)
    resampled_path = dest_mp4.parent / "_resampled_src.mp4"
    trim_t0 = max(0.0, float(t_trim_start))

    try:
        ff_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
        ]
        if trim_t0 > 0.0:
            ff_cmd.extend(["-ss", f"{trim_t0:.2f}"])
        ff_cmd.extend(["-i", str(src_mp4)])
        if t_trim_end is not None and float(t_trim_end) > trim_t0 + 2.0:
            ff_cmd.extend(["-t", f"{float(t_trim_end) - trim_t0:.2f}"])
        ff_cmd.extend(
            [
                "-an",
                "-vf",
                f"fps={int(fps)}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                str(resampled_path),
            ]
        )
        res = subprocess.run(
            ff_cmd,
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not resampled_path.is_file():
            raise RuntimeError(f"ffmpeg whole-match resample failed: {res.stderr.strip()}")

        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{out_w}x{out_h}",
                "-r",
                str(int(fps)),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest_mp4),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None

        cap = cv2.VideoCapture(str(resampled_path))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ema_state: tuple[float, float, float] | None = None
        missing_ref_frames = 0
        f_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                cur_t = trim_t0 + f_idx / float(fps)
                rb_cur: np.ndarray | None = None
                if fx_t is not None and fx_rb is not None and len(fx_t) > 0:
                    j = int(np.argmin(np.abs(fx_t - cur_t)))
                    if abs(float(fx_t[j]) - cur_t) <= 1.0:
                        cand = fx_rb[j]
                        if (
                            len(cand) >= 4
                            and (float(cand[2]) - float(cand[0])) > 10.0
                            and (float(cand[3]) - float(cand[1])) > 10.0
                        ):
                            rb_cur = cand

                if rb_cur is None:
                    missing_ref_frames += 1
                    if ema_state is not None and missing_ref_frames > int(2.5 * fps):
                        cx0, cy0, sz0 = ema_state
                        tcx, tcy, tsz = fw * 0.5, fh * 0.38, min(fw, fh) * 0.62
                        ema_state = (
                            0.12 * tcx + 0.88 * cx0,
                            0.12 * tcy + 0.88 * cy0,
                            0.12 * tsz + 0.88 * sz0,
                        )
                else:
                    missing_ref_frames = 0

                (x0, y0, x1, y1), ema_state = compute_smooth_referee_crop_box(fw, fh, rb_cur, ema_state)
                crop = frame[y0:y1, x0:x1]
                left = cv2.resize(crop, (left_size, out_h), interpolation=cv2.INTER_CUBIC)
                right = cv2.resize(frame, (right_width, out_h), interpolation=cv2.INTER_AREA)
                comp = np.hstack([left, right])
                cv2.putText(
                    comp,
                    f"t={cur_t:.1f}s ({format_mmss(cur_t)}) | REF ZOOM",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    comp,
                    f"FULL MASKED MAT ({fps}fps)",
                    (left_size + 12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 255),
                    2,
                )
                proc.stdin.write(comp.tobytes())
                f_idx += 1
        finally:
            cap.release()
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg whole-match composite encode failed (rc={rc})")

        return {
            "fps": int(fps),
            "width": out_w,
            "height": out_h,
            "n_frames": f_idx,
            "rendered_duration_sec": round(f_idx / float(fps), 2),
            "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
        }
    finally:
        with contextlib.suppress(OSError):
            if resampled_path.exists():
                resampled_path.unlink()


# ---------------------------------------------------------------------------
# Whole-Match Forensic Prompt (Zero Prior-VLM Anchoring, Full Continuity)
# ---------------------------------------------------------------------------


def build_wholematch_refzoom_prompt(
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    fps: int,
    *,
    t_trim_start: float = 0.0,
    t_trim_end: float | None = None,
) -> str:
    """Builds a coherent full-match forensic prompt for single-video 2-3fps Ref-Zoom."""
    a_attire = identity_header.get("athlete_a_attire") or "Athlete A (referee right arm / wristband side)"
    b_attire = identity_header.get("athlete_b_attire") or "Athlete B (referee left arm / bare wrist side)"
    wb_arm = identity_header.get("wristband_arm") or "right"
    frame_ms = round(1000.0 / max(1, int(fps)))
    cv_block = format_cv_anchor_prompt_block(cv_ev, max_candidates=32)
    t0 = max(0.0, float(t_trim_start))
    t1 = float(t_trim_end) if t_trim_end is not None else float(cv_ev.duration_sec)
    trim_note = ""
    if t0 > 0.5 or t1 < (cv_ev.duration_sec - 0.5):
        trim_note = (
            f"ACTIVE-BOUT WINDOW: Dead-time pre/post-bout padding has been trimmed; this video covers "
            f"GLOBAL match time {t0:.1f}s ({format_mmss(t0)}) to {t1:.1f}s ({format_mmss(t1)}). "
            f"Always report `timestamp_sec` using the exact GLOBAL seconds shown on the top-left yellow "
            f"`t=XXX.Xs` banner.\n\n"
        )

    return (
        f"You are the Chief IBJJF Black-Belt Video Assistant Referee (VAR) auditing ONE continuous "
        f"WHOLE-MATCH split-screen video ({fps} fps, {frame_ms}ms frame spacing) of a masked "
        f"{cv_ev.uniform} match covering GLOBAL t={t0:.1f}s to t={t1:.1f}s "
        f"(full clip duration {cv_ev.duration_sec:.1f}s).\n\n"
        f"{trim_note}"
        "SPLIT-SCREEN LAYOUT (EVERY FRAME):\n"
        "- LEFT PANEL (512x512): 2.5x zoomed tracking view of the foreground referee's upper body and "
        "raised hands. Read exact finger counts (2, 3, or 4) and wristband arm directly from this panel.\n"
        "- RIGHT PANEL (768x512): Full masked mat showing both athletes, grappling position changes, "
        "and 3.0-second stabilizations.\n"
        "- Top-left yellow overlay `t=XXX.Xs (MM:SS)` shows the exact GLOBAL match timestamp in seconds.\n\n"
        "LOCKED ATHLETE IDENTITY (INVARIANT FOR ENTIRE MATCH):\n"
        f"- Athlete A: {a_attire}\n"
        f"- Athlete B: {b_attire}\n"
        f"- Referee arm mapping: Athlete A = foreground referee's ANATOMICAL RIGHT ARM (wristband arm: {wb_arm}); "
        "Athlete B = foreground referee's ANATOMICAL LEFT ARM (bare wrist).\n"
        "- Perspective check: when the referee faces the camera, their anatomical RIGHT arm is on the "
        "viewer's LEFT; when their back faces the camera, their anatomical RIGHT arm is on the viewer's RIGHT. "
        "Always cross-check that the arm raised matches the athlete who actually achieved the scoring position.\n\n"
        "IBJJF POINT SCORING & REFEREE-FIRST RULES:\n"
        "- +2 points (2 fingers raised vertically): takedown, sweep, knee_on_belly, or 3rd opponent penalty.\n"
        "- +3 points (3 fingers raised vertically): guard_pass.\n"
        "- +4 points (4 fingers raised vertically): mount, back_control (both hooks or body triangle), back_mount.\n"
        "- ZERO POINTS (NEVER emit as scoring events): horizontal/sideways open-palm advantages, "
        "1st/2nd penalties (closed fist or pointing), Parou/Combate/reset gestures, adjacent background-mat "
        "referees, and the winner hand-raise after the match ends.\n"
        "- REFEREE-FIRST DISCIPLINE: You are watching the ENTIRE continuous match. Only emit an event if:\n"
        "  (a) the foreground referee clearly raises their arm with 2, 3, or 4 vertical fingers "
        "(`referee_confirmed=true`), OR\n"
        "  (b) the foreground referee is completely off-screen/occluded during an unmistakable, "
        "fully stabilized 3.0s IBJJF scoring transition on the right panel (`referee_confirmed=false`).\n"
        "  If the referee IS visible watching the scramble and does NOT raise vertical point fingers, "
        "DO NOT invent points!\n\n"
        "HIGH-PRECISION BLOWOUT & ANTI-OVERCOUNT CHECKLIST:\n"
        "1. NEVER STOP COUNTING EARLY: On dominant matches, inspect the ENTIRE timeline from 0.0s to "
        f"{cv_ev.duration_sec:.1f}s. Watch the LEFT PANEL closely during rapid scoring chains where the "
        "referee holds their arm up while changing fingers (2 -> 3 -> 4, or 3 -> 4, or 4 -> 4 mount/back "
        "chains) or briefly drops their arm for 0.3s-1.0s before raising again. Emit EACH distinct score!\n"
        "2. ZERO DOUBLE-COUNTING: Holding the SAME 3-finger signal for 4-5 seconds is ONE +3 event. "
        "If the referee later re-signals the exact same score as a reminder to the table without a new "
        "position transition, mark `is_resignal_reminder=true` (and exclude it from `points_a`/`points_b`).\n"
        "3. FULL-MATCH CONTINUITY: Track position state continuously across the whole bout. A guard pass "
        "requires starting inside guard; mount/back chains require a genuine transition (e.g., mount -> "
        "back control -> mount) with 3.0s control and a fresh referee signal.\n"
        "4. ZERO-POINT MATCHES: If the match ends in a submission or referee decision with zero point "
        "signals before the tap/finish, return `events: []`, `points_a: 0`, `points_b: 0`.\n\n"
        f"{cv_block}\n\n"
        "TASK:\n"
        "1. Verify every candidate CV timestamp above on the LEFT zoomed panel and RIGHT mat panel.\n"
        "2. Audit the ENTIRE rest of the video for any scoring referee signals CV missed (especially "
        "rapid combos and late-match scores).\n"
        "3. Return strict JSON matching the schema with chronological `events` using exact `t=XXX.Xs` "
        "overlay timestamps, and exact summed totals `points_a` and `points_b` (excluding any "
        "`is_resignal_reminder=true` events)."
    )


# ---------------------------------------------------------------------------
# Event Normalization
# ---------------------------------------------------------------------------


def normalize_wholematch_events(
    raw_parsed: dict[str, Any],
    duration_sec: float,
    *,
    t_trim_start: float = 0.0,
    t_trim_end: float | None = None,
    dedup_window_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Normalizes single-pass whole-match events into exact original-clip global timestamps."""
    t0 = max(0.0, float(t_trim_start))
    t1 = float(t_trim_end) if t_trim_end is not None else float(duration_sec)
    trim_dur = max(1.0, t1 - t0)
    raw_evs = raw_parsed.get("events") if isinstance(raw_parsed, dict) else []
    out: list[dict[str, Any]] = []
    for raw in raw_evs or []:
        if not isinstance(raw, dict):
            continue
        if bool(raw.get("is_resignal_reminder", False)):
            continue
        pts = int(raw.get("points", 0) or 0)
        if pts not in VALID_POINT_VALUES:
            continue
        ath = str(raw.get("athlete") or "").strip().upper()
        if ath not in ("A", "B"):
            continue
        raw_ts = float(raw.get("timestamp_sec", -1.0) or -1.0)
        if t0 > 3.0 and 0.0 <= raw_ts < (t0 - 2.0) and raw_ts <= (trim_dur + 2.0):
            # Model emitted trimmed-video-local seconds instead of the yellow global overlay
            ts = t0 + raw_ts
        else:
            ts = raw_ts
        if ts < -2.0 or ts > duration_sec + 5.0:
            ts = max(0.0, min(duration_sec, max(ts, 0.0)))
        ts = round(max(0.0, min(duration_sec + 2.0, ts)), 2)
        out.append(
            {
                "timestamp_sec": ts,
                "athlete": ath,
                "ref_arm": str(raw.get("ref_arm") or ("right" if ath == "A" else "left")).lower(),
                "event_type": str(raw.get("event_type") or "sweep").lower(),
                "points": pts,
                "position_transition": str(raw.get("position_transition") or "")[:140],
                "fingers_seen": str(raw.get("fingers_seen") or "")[:80],
                "referee_confirmed": bool(raw.get("referee_confirmed", True)),
                "confidence": round(float(np.clip(float(raw.get("confidence", 0.85)), 0.0, 1.0)), 3),
                "evidence": str(raw.get("evidence") or "")[:240],
            }
        )
    out.sort(key=lambda e: (float(e["timestamp_sec"]), -int(e["points"])))
    deduped: list[dict[str, Any]] = []
    for ev in out:
        dup = False
        for prev in reversed(deduped):
            if abs(float(ev["timestamp_sec"]) - float(prev["timestamp_sec"])) > dedup_window_sec:
                break
            if prev["athlete"] == ev["athlete"] and int(prev["points"]) == int(ev["points"]):
                if float(ev["confidence"]) > float(prev["confidence"]):
                    prev.update(ev)
                dup = True
                break
        if not dup:
            deduped.append(ev)
    return deduped


def _enforce_ibjjf_no_one(pa: int, pb: int) -> tuple[int, int]:
    return (0 if pa == 1 else int(pa), 0 if pb == 1 else int(pb))


# ---------------------------------------------------------------------------
# Single-Match Whole-Match 2-3fps Ref-Zoom Runner
# ---------------------------------------------------------------------------


def run_single_match_wholematch_refzoom(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    *,
    fx_dir: Path,
    cache_dir: Path,
    client: Any,
    model: str = "gemini-4-neon",
    short_threshold_sec: float = 300.0,
    short_fps: int = 3,
    long_fps: int = 2,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    max_output_tokens: int = 16384,
    service_tier: str = "standard",
    active_bounds: dict[str, Any] | None = None,
    trim_pad_sec: float = 3.0,
    wave_tag: str = "wave2a",
    budget_guard: BudgetGuard | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Runs ONE single-video Whole-Match 2-3fps Composite Ref-Zoom call on a masked cal match."""
    assert_not_dec10_heldout(record)
    safe_uri = assert_masked_calibration_record(record)
    if "masked" not in safe_uri or "raw.mp4" in safe_uri:
        raise ValueError(f"Refusing non-masked URI: {safe_uri}")

    match_id = str(record["match_id"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{match_id}.json"

    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    t_trim_start = 0.0
    t_trim_end = float(cv_ev.duration_sec)
    if active_bounds is not None:
        raw_s = float(active_bounds.get("t_bout_start", 0.0) or 0.0)
        raw_e = float(active_bounds.get("t_bout_end", cv_ev.duration_sec) or cv_ev.duration_sec)
        cand_s = max(0.0, raw_s - float(trim_pad_sec))
        cand_e = min(float(cv_ev.duration_sec), raw_e + float(trim_pad_sec))
        if cand_e - cand_s >= 15.0:
            t_trim_start, t_trim_end = cand_s, cand_e
    trimmed_dur = max(1.0, t_trim_end - t_trim_start)

    fps = choose_wholematch_fps(
        trimmed_dur,
        short_threshold_sec=short_threshold_sec,
        short_fps=short_fps,
        long_fps=long_fps,
    )
    est_in_tok = int(trimmed_dur * fps * 90)
    pr = get_model_pricing(model)
    reserve_out = 0.06 if (thinking_level or "").strip().lower() == "medium" else 0.12
    reserve_usd = max(0.11, (est_in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens + reserve_out)
    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=reserve_usd)

    ref_tracks = load_fx2_referee_boxes(match_id, fx_dir)
    t_match0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_wmrz_{match_id[:12]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        comp_path = tmp_dir / f"wholematch_refzoom_{fps}fps.mp4"
        up_name = ""
        try:
            download_masked_gcs_video(safe_uri, raw_dl_path)
            vmeta = render_wholematch_composite_refzoom(
                raw_dl_path,
                comp_path,
                ref_tracks,
                fps=fps,
                t_trim_start=t_trim_start,
                t_trim_end=t_trim_end,
            )
            with contextlib.suppress(OSError):
                if raw_dl_path.exists():
                    raw_dl_path.unlink()

            if budget_guard is not None:
                budget_guard.check_can_spend(reserve_usd=reserve_usd)

            uploaded = _upload_wait_active(client, comp_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_wholematch_refzoom_prompt(
                cv_ev,
                identity_header,
                fps,
                t_trim_start=t_trim_start,
                t_trim_end=t_trim_end,
            )
            video_input: dict[str, Any] = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": float(fps), "content_layers": ["frames"]},
                "resolution": (media_resolution or "medium").strip().lower(),
            }
            gen_cfg: dict[str, Any] = {
                "temperature": 0.1,
                "thinking_level": (thinking_level or "high").strip().lower(),
                "max_output_tokens": int(max_output_tokens),
            }
            kwargs: dict[str, Any] = {
                "model": model,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": gen_cfg,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": WHOLEMATCH_VAR_RESPONSE_SCHEMA,
                },
                "background": True,
            }
            actual_tier = (service_tier or "standard").strip().lower()
            if actual_tier in ("flex", "priority"):
                kwargs["service_tier"] = actual_tier
            else:
                actual_tier = "standard"

            def _call_once(cur_think: str) -> Any:
                call_kwargs = dict(kwargs)
                call_kwargs["generation_config"] = {
                    **gen_cfg,
                    "thinking_level": cur_think,
                }
                inter_obj = _call_with_retries(lambda: client.interactions.create(**call_kwargs))
                st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
                cid = str(_interaction_field(inter_obj, "id") or "").strip()
                dl_cur = time.monotonic() + 540.0
                while st_cur and st_cur != "completed" and cid:
                    if st_cur in _TERMINAL_POLL_STATUSES:
                        err_info = _interaction_field(inter_obj, "error")
                        raise RuntimeError(
                            f"WholeMatch VAR interaction {cid} terminated status={st_cur} err={err_info}"
                        )
                    if time.monotonic() >= dl_cur:
                        raise TimeoutError(f"WholeMatch VAR interaction {cid} timed out after 540s")
                    time.sleep(2.5)
                    inter_obj = _call_with_retries(lambda _id=cid: client.interactions.get(id=_id))
                    st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
                return inter_obj

            t_api0 = time.perf_counter()
            used_think = (thinking_level or "high").strip().lower()
            try:
                inter = _call_once(used_think)
            except RuntimeError as exc:
                if "status=incomplete" in str(exc) and used_think == "high":
                    logger.warning(
                        "%s hit status=incomplete at thinking_level=high (max_out=%d); retrying with thinking_level=medium.",
                        match_id,
                        max_output_tokens,
                    )
                    used_think = "medium"
                    inter = _call_once(used_think)
                else:
                    raise

            api_lat_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            raw_text = extract_interaction_text(inter)
            parsed = parse_json_lenient(raw_text)
            in_tok, out_tok, th_tok = extract_interaction_usage(inter)

            if budget_guard is not None:
                costs = budget_guard.record_usage(model, in_tok, out_tok, th_tok, service_tier=actual_tier)
            else:
                mult = 0.5 if actual_tier in ("flex", "deferred") else 1.0
                costs = {
                    "estimated_cost_usd": estimate_gemini_cost_usd(model, in_tok, out_tok, actual_tier),
                    "pricing_table_cost_usd": round(
                        mult
                        * (
                            (in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens
                            + (out_tok / 1_000_000.0) * pr.output_usd_per_1m_tokens
                        ),
                        6,
                    ),
                }

            events = normalize_wholematch_events(
                parsed,
                cv_ev.duration_sec,
                t_trim_start=t_trim_start,
                t_trim_end=t_trim_end,
            )
            pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))

            result = {
                "match_id": match_id,
                "wave": wave_tag,
                "mode": "wholematch_refzoom_2_3fps_var",
                "gcs_masked_uri": safe_uri,
                "model": model,
                "fps": int(fps),
                "t_trim_start": round(float(t_trim_start), 2),
                "t_trim_end": round(float(t_trim_end), 2),
                "trimmed_duration_sec": round(float(trimmed_dur), 2),
                "original_duration_sec": round(float(cv_ev.duration_sec), 2),
                "media_resolution": (media_resolution or "medium").strip().lower(),
                "thinking_level": used_think,
                "max_output_tokens": int(max_output_tokens),
                "service_tier": actual_tier,
                "video_meta": vmeta,
                "identity_header": identity_header,
                "latency_ms": round((time.perf_counter() - t_match0) * 1000.0, 2),
                "api_latency_ms": api_lat_ms,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "thought_tokens": int(th_tok),
                "estimated_cost_usd": float(costs["estimated_cost_usd"]),
                "pricing_table_cost_usd": float(costs["pricing_table_cost_usd"]),
                "points_a": int(pa),
                "points_b": int(pb),
                "events": events,
                "raw_parsed": parsed,
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if up_name:
                with contextlib.suppress(Exception):
                    client.files.delete(name=up_name)
            for p in (raw_dl_path, comp_path):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


# ---------------------------------------------------------------------------
# Batch Collector with Dynamic Concurrency Drop (>= $10.00 -> concurrency=1)
# ---------------------------------------------------------------------------


def compute_cumulative_cache_spend(cache_dirs: list[Path]) -> tuple[float, float, int]:
    """Sums exact pricing.py and conservative USD spend across one or more cache dirs."""
    tbl = 0.0
    cons = 0.0
    calls = 0
    for cdir in cache_dirs:
        if not cdir.is_dir():
            continue
        for p in sorted(cdir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("match_id"):
                    tbl += float(d.get("pricing_table_cost_usd", 0.0))
                    cons += float(d.get("estimated_cost_usd", 0.0))
                    calls += 1
            except (OSError, ValueError, json.JSONDecodeError):
                pass
    return round(tbl, 6), round(cons, 6), calls


def collect_wholematch_refzoom_batch(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    *,
    fx_dir: Path,
    cache_dir: Path,
    all_spend_dirs: list[Path],
    target_match_ids: list[str],
    model: str = "gemini-4-neon",
    short_threshold_sec: float = 300.0,
    short_fps: int = 3,
    long_fps: int = 2,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    max_output_tokens: int = 16384,
    service_tier: str = "standard",
    active_bounds_by_id: dict[str, dict[str, Any]] | None = None,
    trim_pad_sec: float = 3.0,
    wave_tag: str = "wave2a",
    max_budget_usd: float = 3.00,
    serialize_threshold_usd: float = 10.00,
    concurrency: int = 2,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Collects Whole-Match 2-3fps Ref-Zoom results with strict budget & serialization safety."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rec_by_id = {str(r["match_id"]): r for r in records}
    existing = _load_json_dir(cache_dir, "match_id")

    spent_tbl, spent_cons, prior_calls = compute_cumulative_cache_spend(all_spend_dirs)
    guard = BudgetGuard(max_budget_usd=float(max_budget_usd), basis="pricing_table")
    guard.spent_pricing_table_usd = spent_tbl
    guard.spent_conservative_usd = spent_cons
    guard.call_count = prior_calls

    pending = [
        mid
        for mid in target_match_ids
        if mid in rec_by_id and (force_refresh or mid not in existing)
    ]
    logger.info(
        "WholeMatch RefZoom (%s, %d/%dfps, %s-res, think=%s, max_out=%d): %d cached, %d pending / %d targets | spent_tbl=$%.4f / cap=$%.2f",
        model,
        short_fps,
        long_fps,
        media_resolution,
        thinking_level,
        max_output_tokens,
        len(existing),
        len(pending),
        len(target_match_ids),
        spent_tbl,
        max_budget_usd,
    )
    if not pending:
        return existing, guard.snapshot()

    api_key = (get_settings().gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("Missing ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY")
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
    results = dict(existing)

    # Gate concurrency: allow `concurrency` when spent < serialize_threshold_usd, else 1
    serial_lock = threading.Lock()
    stop_event = threading.Event()

    def _run_one(idx: int, mid: str) -> tuple[str, dict[str, Any] | None]:
        if stop_event.is_set():
            return mid, None
        rec = rec_by_id[mid]
        ev = ctx_v5["cv_by_id"][mid]
        use_serial = guard.spent_pricing_table_usd >= float(serialize_threshold_usd)
        ctx_mgr = serial_lock if use_serial else contextlib.nullcontext()
        with ctx_mgr:
            if stop_event.is_set():
                return mid, None
            try:
                res = run_single_match_wholematch_refzoom(
                    rec,
                    ev,
                    ctx_v5["id_header_by_id"][mid],
                    fx_dir=fx_dir,
                    cache_dir=cache_dir,
                    client=client,
                    model=model,
                    short_threshold_sec=short_threshold_sec,
                    short_fps=short_fps,
                    long_fps=long_fps,
                    media_resolution=media_resolution,
                    thinking_level=thinking_level,
                    max_output_tokens=max_output_tokens,
                    service_tier=service_tier,
                    active_bounds=(active_bounds_by_id.get(mid) if active_bounds_by_id else None),
                    trim_pad_sec=trim_pad_sec,
                    wave_tag=wave_tag,
                    budget_guard=guard,
                    force_refresh=force_refresh,
                )
                pa, pb = int(res["points_a"]), int(res["points_b"])
                gt_a = int(rec["in_clip_verified_points_a"])
                gt_b = int(rec["in_clip_verified_points_b"])
                err = compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"]
                logger.info(
                    "[WM-RZ %d/%d %s %dfps] %s dur=%.0fs->%.0fs gt=(%d,%d) wm=(%d,%d) err=%.1f "
                    "in=%d out=%d th=%d cost=$%.4f tot=$%.4f/$%.2f lat=%.1fs",
                    idx + 1,
                    len(pending),
                    model.replace("gemini-4-", ""),
                    int(res.get("fps", 2)),
                    mid,
                    ev.duration_sec,
                    float(res.get("trimmed_duration_sec", ev.duration_sec)),
                    gt_a,
                    gt_b,
                    pa,
                    pb,
                    err,
                    int(res.get("input_tokens", 0)),
                    int(res.get("output_tokens", 0)),
                    int(res.get("thought_tokens", 0)),
                    float(res.get("pricing_table_cost_usd", 0.0)),
                    guard.spent_pricing_table_usd,
                    max_budget_usd,
                    float(res.get("latency_ms", 0.0)) / 1000.0,
                )
                return mid, res
            except BudgetExceededError as exc:
                logger.warning("Hard budget cap reached before %s: %s", mid, exc)
                stop_event.set()
                return mid, None
            except Exception:
                logger.exception("WholeMatch RefZoom failed on %s", mid)
                return mid, None

    # Submit in small batches so dynamic serialization triggers immediately once spend >= $10.00
    idx_cursor = 0
    while idx_cursor < len(pending) and not stop_event.is_set():
        cur_spent = guard.spent_pricing_table_usd
        cur_conc = 1 if (cur_spent >= float(serialize_threshold_usd) or int(concurrency) <= 1) else int(concurrency)
        batch = [(idx_cursor + k, pending[idx_cursor + k]) for k in range(min(cur_conc, len(pending) - idx_cursor))]
        idx_cursor += len(batch)
        if cur_conc == 1:
            for i_b, mid_b in batch:
                mid_out, res_out = _run_one(i_b, mid_b)
                if res_out is not None:
                    results[mid_out] = res_out
        else:
            with ThreadPoolExecutor(max_workers=cur_conc) as pool:
                futs = [pool.submit(_run_one, i_b, mid_b) for i_b, mid_b in batch]
                for fut in as_completed(futs):
                    mid_out, res_out = fut.result()
                    if res_out is not None:
                        results[mid_out] = res_out

    return results, guard.snapshot()


# ---------------------------------------------------------------------------
# Fusion Modes (Whole-Match 2-3fps Ref-Zoom + Base v7.1 / Track 2 / Prior Tiers)
# ---------------------------------------------------------------------------


def _wm_cluster_vote_fusion(
    wm_events: list[dict[str, Any]],
    t2_vote: dict[str, Any] | None,
    base_pts: tuple[int, int],
    cv_ev: CVMatchEvidence,
    trajectory: Any | None,
) -> tuple[tuple[int, int], list[dict[str, Any]]]:
    """Event-level multi-model vote fusion adding Whole-Match Ref-Zoom to Track 2 clusters."""
    if t2_vote is None:
        pa, pb = _enforce_ibjjf_no_one(*sum_event_points(wm_events))
        return (pa, pb), wm_events

    clusters = list(t2_vote.get("event_clusters") or [])
    matched_wm_idx: set[int] = set()
    kept_events: list[dict[str, Any]] = []

    # 1. For each Track 2 event cluster, let Whole-Match Ref-Zoom cast an independent vote
    for cl in clusters:
        ath = str(cl.get("athlete") or "")
        cts = float(cl.get("mean_ts", 0.0))
        srcs = dict(cl.get("sources") or {})
        d1_pnz = float(cl.get("d1_v2_p_nz", 0.5) or 0.5)
        z8 = cl.get("zoom8_verdict")

        # Find best matching WM event within 7.0s on same side
        best_j: int | None = None
        best_dt = 999.0
        for j, we in enumerate(wm_events):
            if j in matched_wm_idx or str(we["athlete"]) != ath:
                continue
            dt = abs(float(we["timestamp_sec"]) - cts)
            if dt <= 7.0 and dt < best_dt:
                best_dt = dt
                best_j = j

        votes: list[int] = []
        for sname in ("neon", "carbon", "cv_bk", "cv_ot"):
            if sname in srcs and int(srcs[sname].get("points", 0) or 0) in VALID_POINT_VALUES:
                votes.append(int(srcs[sname]["points"]))
        has_wm = best_j is not None
        wm_ev_match = wm_events[best_j] if best_j is not None else None
        if wm_ev_match is not None:
            matched_wm_idx.add(best_j)  # type: ignore[arg-type]
            votes.append(int(wm_ev_match["points"]))
            # Give ref-confirmed high-conf WM zoom an extra tiebreak vote
            if bool(wm_ev_match.get("referee_confirmed")) and float(wm_ev_match.get("confidence", 0.0)) >= 0.90:
                votes.append(int(wm_ev_match["points"]))

        if isinstance(z8, dict) and int(z8.get("points", 0) or 0) in VALID_POINT_VALUES:
            votes.append(int(z8["points"]))

        n_distinct_src = len(srcs) + (1 if has_wm else 0)
        keep = False
        if has_wm and (
            n_distinct_src >= 2
            or (
                wm_ev_match is not None
                and bool(wm_ev_match.get("referee_confirmed"))
                and float(wm_ev_match.get("confidence", 0.0)) >= 0.92
            )
        ):
            keep = True
        elif not has_wm:
            # Keep non-WM cluster only if strongly corroborated (2+ non-CV or >=3 sources + d1_pnz >= 0.62)
            has_non_cv = ("neon" in srcs) or ("carbon" in srcs)
            keep = (
                ("neon" in srcs and "carbon" in srcs and d1_pnz >= 0.60)
                or (len(srcs) >= 3 and has_non_cv and d1_pnz >= 0.62)
                or (isinstance(z8, dict) and int(z8.get("points", 0) or 0) in VALID_POINT_VALUES)
            )

        if keep and votes:
            # Majority / median valid point value
            best_pt = max(set(votes), key=lambda p: (votes.count(p), p))
            kept_events.append(
                {
                    "timestamp_sec": float(wm_ev_match["timestamp_sec"]) if wm_ev_match else cts,
                    "athlete": ath,
                    "points": int(best_pt),
                    "event_type": str(wm_ev_match.get("event_type", "sweep")) if wm_ev_match else "sweep",
                    "referee_confirmed": bool(wm_ev_match.get("referee_confirmed", True)) if wm_ev_match else True,
                    "confidence": float(wm_ev_match.get("confidence", 0.90)) if wm_ev_match else 0.85,
                    "arb_source": "wm_cluster_vote",
                }
            )

    # 2. Add unmatched high-confidence referee-confirmed WM events (recovers missed blowout combos!)
    for j, we in enumerate(wm_events):
        if j in matched_wm_idx:
            continue
        ref_ok = bool(we.get("referee_confirmed", False))
        conf = float(we.get("confidence", 0.0))
        if (ref_ok and conf >= 0.90) or (not ref_ok and conf >= 0.92 and cv_ev.ref_visible_pct < 85.0):
            kept_events.append({**we, "arb_source": "wm_new_refzoom"})

    kept_events.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
    (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(kept_events, cv_ev, trajectory)
    pa, pb = _enforce_ibjjf_no_one(pa, pb)
    return (pa, pb), clean


def fuse_wholematch_refzoom_with_stack(
    cv_ev: CVMatchEvidence,
    base_pts: tuple[int, int],
    base_events: list[dict[str, Any]],
    wm_result: dict[str, Any],
    neon_events: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None,
    trajectory: Any | None = None,
    *,
    mode: str = "wm_direct_raw",
    t2_vote: dict[str, Any] | None = None,
    aux_cv_ev: CVMatchEvidence | None = None,
) -> tuple[tuple[int, int], list[dict[str, Any]]]:
    """Fuses Whole-Match 2-3fps Ref-Zoom predictions with Base v7.1 or Track 2 stack."""
    ba, bb = int(base_pts[0]), int(base_pts[1])
    if mode == "noop_keep_base":
        return (ba, bb), list(base_events)

    wm_evs = list(wm_result.get("events") or [])
    wa, wb = _enforce_ibjjf_no_one(*sum_event_points(wm_evs))
    na, nb = sum_event_points(neon_events)
    if t2_vote and t2_vote.get("has_carbon"):
        ca, cb = int(t2_vote["carbon_pts"][0]), int(t2_vote["carbon_pts"][1])
        has_carb = True
    elif carbon_events is not None:
        ca, cb = sum_event_points(carbon_events)
        has_carb = True
    else:
        ca, cb = na, nb
        has_carb = False

    if mode == "wm_direct_raw":
        return (wa, wb), wm_evs

    if mode == "wm_direct_sg":
        tagged = [{**e, "arb_source": "wm_direct"} for e in wm_evs]
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(tagged, cv_ev, trajectory)
        return _enforce_ibjjf_no_one(pa, pb), clean

    if mode == "wm_ref_confirmed_only":
        rc = [e for e in wm_evs if bool(e.get("referee_confirmed", False))]
        pa, pb = _enforce_ibjjf_no_one(*sum_event_points(rc))
        return (pa, pb), rc

    if mode == "wm_zero_side_veto":
        pa, pb = ba, bb
        if 0 < pa <= 4 and pb >= 10 and wa == 0 and na == 0 and (not has_carb or ca == 0):
            pa = 0
        if 0 < pb <= 4 and pa >= 10 and wb == 0 and nb == 0 and (not has_carb or cb == 0):
            pb = 0
        return _enforce_ibjjf_no_one(pa, pb), list(base_events)

    if mode in (
        "wm_refzoom_upgrade_only",
        "wm_refzoom_upgrade_plus_veto",
        "wm_refzoom_upgrade_veto_plus_cv_agree",
    ):
        if t2_vote is not None:
            cv1_a, cv1_b = int(t2_vote["cv_bk_pts"][0]), int(t2_vote["cv_bk_pts"][1])
            cv2_a, cv2_b = int(t2_vote["cv_other_pts"][0]), int(t2_vote["cv_other_pts"][1])
        else:
            cv1_a, cv1_b = int(cv_ev.v5_pts_a), int(cv_ev.v5_pts_b)
            cv2_a, cv2_b = (
                (int(aux_cv_ev.v5_pts_a), int(aux_cv_ev.v5_pts_b))
                if aux_cv_ev is not None
                else (cv1_a, cv1_b)
            )
        pa, pb = ba, bb
        # Principle 1 + 2: Upgrade side when 2-3fps Ref-Zoom finds strictly more points than BOTH
        # base and 1fps wide-mat mode_b, and base/mode_b/v5/v7 are NOT already in unanimous consensus.
        unanimous_a = ba == na == cv1_a == cv2_a
        unanimous_b = bb == nb == cv1_b == cv2_b
        if wa > ba and wa > na and not unanimous_a:
            pa = wa
        if wb > bb and wb > nb and not unanimous_b:
            pb = wb
        # Principle 3: Unanimous 3-VLM phantom-side veto on clear blowouts
        if mode in ("wm_refzoom_upgrade_plus_veto", "wm_refzoom_upgrade_veto_plus_cv_agree"):
            if 0 < pa <= 4 and pb >= 10 and wa == 0 and na == 0 and (not has_carb or ca == 0):
                pa = 0
            if 0 < pb <= 4 and pa >= 10 and wb == 0 and nb == 0 and (not has_carb or cb == 0):
                pb = 0
        # Principle 4 (optional): Dual-family (WM + v5 + v7) exact agreement vetoing large VLM overcount
        if mode == "wm_refzoom_upgrade_veto_plus_cv_agree":
            if wa < pa and (pa - wa) >= 3 and wa == cv1_a == cv2_a and ba == na and wa > 0:
                pa = wa
            if wb < pb and (pb - wb) >= 3 and wb == cv1_b == cv2_b and bb == nb and wb > 0:
                pb = wb
        return _enforce_ibjjf_no_one(pa, pb), wm_evs

    if mode == "wm_median_base_wm_carbon_or_neon":
        pa = round(statistics.median([ba, wa, ca if has_carb else na]))
        pb = round(statistics.median([bb, wb, cb if has_carb else nb]))
        return _enforce_ibjjf_no_one(pa, pb), wm_evs

    if mode == "wm_corrob_cv_or_ref95_sg":
        cv_sources = [cv_ev] + ([aux_cv_ev] if aux_cv_ev is not None else [])

        def _near_cv(ath: str, ts: float, pts: int) -> bool:
            arm = "right" if ath == "A" else "left"
            for src in cv_sources:
                for tr in src.v4_transitions:
                    if (
                        str(tr.get("arm") or "").lower() == arm
                        and int(tr.get("pts", 0) or 0) == pts
                        and abs(float(tr.get("t_sec", 0.0)) - ts) <= 6.0
                    ):
                        return True
            return False

        merged = [{**e, "arb_source": "base_stack"} for e in base_events]
        for we in wm_evs:
            ts, ath, pts = float(we["timestamp_sec"]), str(we["athlete"]), int(we["points"])
            conf = float(we.get("confidence", 0.0))
            ref_ok = bool(we.get("referee_confirmed", False))
            already = any(
                str(be.get("athlete")) == ath
                and abs(float(be.get("timestamp_sec", 0.0)) - ts) <= 6.5
                and int(be.get("points", 0) or 0) == pts
                for be in base_events
            )
            if already:
                continue
            if (ref_ok and conf >= 0.95) or (ref_ok and conf >= 0.88 and _near_cv(ath, ts, pts)):
                merged.append({**we, "arb_source": "wm_added"})
        merged.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, trajectory)
        pa = max(ba, min(pa, max(ba, wa)))
        pb = max(bb, min(pb, max(bb, wb)))
        if 0 < pa <= 4 and pb >= 10 and wa == 0 and na == 0 and (not has_carb or ca == 0):
            pa = 0
        if 0 < pb <= 4 and pa >= 10 and wb == 0 and nb == 0 and (not has_carb or cb == 0):
            pb = 0
        return _enforce_ibjjf_no_one(pa, pb), clean

    if mode == "wm_cluster_vote_fusion":
        return _wm_cluster_vote_fusion(wm_evs, t2_vote, base_pts, cv_ev, trajectory)

    raise ValueError(f"Unknown wholematch fusion mode: {mode}")


# ---------------------------------------------------------------------------
# Strictly Nested 12-Fold LOVO & Strict 4-Fold LOFO Evaluation
# ---------------------------------------------------------------------------


def evaluate_wholematch_oof(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    base_rows_by_id: dict[str, dict[str, Any]],
    base_evs_by_id: dict[str, list[dict[str, Any]]],
    wm_cached: dict[str, dict[str, Any]],
    priority_by_id: dict[str, float],
    group_key: str,
    *,
    aux_ctx: dict[str, Any] | None = None,
    t2_votes_by_id: dict[str, dict[str, Any]] | None = None,
    target_fracs: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 1.0),
) -> dict[str, Any]:
    """Strictly nested OOF evaluation fitting escalation threshold & fusion mode inside each fold."""
    mode_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in WHOLEMATCH_FUSION_MODES}
    for r in records:
        mid = str(r["match_id"])
        br = base_rows_by_id[mid]
        bpts = (int(br["pred_pts"][0]), int(br["pred_pts"][1]))
        bevs = base_evs_by_id[mid]
        if mid not in wm_cached:
            for m in WHOLEMATCH_FUSION_MODES:
                mode_rows[m][mid] = br
            continue
        wmd = wm_cached[mid]
        aux_ev = aux_ctx["cv_by_id"][mid] if aux_ctx is not None else None
        t2v = t2_votes_by_id.get(mid) if t2_votes_by_id is not None else None
        for m in WHOLEMATCH_FUSION_MODES:
            (pa, pb), _ = fuse_wholematch_refzoom_with_stack(
                ctx["cv_by_id"][mid],
                bpts,
                bevs,
                wmd,
                ctx["neon_san_by_id"][mid],
                ctx["carbon_san_by_id"].get(mid),
                ctx["traj_by_id"][mid],
                mode=m,
                t2_vote=t2v,
                aux_cv_ev=aux_ev,
            )
            mode_rows[m][mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(br["latency_sec"]) + float(wmd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(br["estimated_cost_usd"]) + float(wmd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(br["pricing_table_cost_usd"]) + float(wmd.get("pricing_table_cost_usd", 0.0)),
            )

    groups = sorted({str(r[group_key]) for r in records})
    prio_arr = np.array([priority_by_id[str(r["match_id"])] for r in records], dtype=np.float64)

    tiers_out: list[dict[str, Any]] = []
    best_tier_rows: dict[str, dict[str, Any]] = {}
    best_mae = 1e9

    for frac in target_fracs:
        out_rows: list[dict[str, Any]] = []
        esc_n = 0
        fold_modes: dict[str, str] = {}

        for g in groups:
            tr_idx = [i for i, r in enumerate(records) if str(r[group_key]) != g]
            te_idx = [i for i, r in enumerate(records) if str(r[group_key]) == g]
            if frac <= 0.0:
                thr = float("inf")
            elif frac >= 1.0:
                thr = float("-inf")
            else:
                thr = float(np.quantile(prio_arr[tr_idx], 1.0 - frac))

            if frac <= 0.0:
                best_mode = "noop_keep_base"
            else:
                best_mode = "noop_keep_base"
                best_tr_err = float("inf")
                for m in WHOLEMATCH_FUSION_MODES:
                    tr_err = 0.0
                    for i in tr_idx:
                        mid = str(records[i]["match_id"])
                        if float(prio_arr[i]) >= thr and mid in wm_cached:
                            tr_err += float(mode_rows[m][mid]["err_best"])
                        else:
                            tr_err += float(base_rows_by_id[mid]["err_best"])
                    if tr_err < best_tr_err - 1e-9:
                        best_tr_err = tr_err
                        best_mode = m
            fold_modes[g] = best_mode

            for i in te_idx:
                mid = str(records[i]["match_id"])
                if frac > 0.0 and float(prio_arr[i]) >= thr and mid in wm_cached:
                    esc_n += 1
                    out_rows.append(mode_rows[best_mode][mid])
                else:
                    out_rows.append(base_rows_by_id[mid])

        agg = aggregate_metrics(out_rows)
        per_fam = {
            fam: aggregate_metrics([r for r in out_rows if r["hud_template"] == fam])
            for fam in BROADCAST_FAMILIES
        }
        buckets = _bucket_metrics(out_rows)
        entry = {
            "target_pct": round(100.0 * frac, 1),
            "actual_n": esc_n,
            "actual_pct": round(100.0 * esc_n / len(records), 1),
            "big_misses_gt2": _count_big_misses(out_rows),
            "fold_modes": fold_modes,
            **agg,
            "buckets": buckets,
            "per_broadcast": per_fam,
        }
        tiers_out.append(entry)
        if frac > 0.0 and float(agg["mean_mae_best"]) < best_mae - 1e-9:
            best_mae = float(agg["mean_mae_best"])
            best_tier_rows = {r["match_id"]: r for r in out_rows}

    diag_modes: dict[str, Any] = {}
    for m in WHOLEMATCH_FUSION_MODES:
        rows_m = [mode_rows[m][str(r["match_id"])] for r in records]
        cached_sub = [mode_rows[m][str(r["match_id"])] for r in records if str(r["match_id"]) in wm_cached]
        diag_modes[m] = {
            "all_216": {
                **aggregate_metrics(rows_m),
                "big_misses_gt2": _count_big_misses(rows_m),
                "buckets": _bucket_metrics(rows_m),
            },
            "cached_only": aggregate_metrics(cached_sub) if cached_sub else {},
        }

    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "tiers": tiers_out,
        "diagnostic_all_cached_modes": diag_modes,
        "best_tier_rows_by_id": best_tier_rows,
    }


def _build_track2_base_rows(
    records: list[dict[str, Any]],
    base_v71_rows: dict[str, dict[str, Any]],
    t2_eval_data: dict[str, Any],
    backbone_key: str,
    fold_key: str,
) -> dict[str, dict[str, Any]]:
    """Constructs Track 2 exact OOF prediction rows (`oof_preds_lovo` / `oof_preds_lofo`)."""
    pred_key = "oof_preds_lovo" if fold_key == "video_id" else "oof_preds_lofo"
    oof_preds = t2_eval_data["backbones"][backbone_key][pred_key]
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        mid = str(r["match_id"])
        br = base_v71_rows[mid]
        pa, pb = int(oof_preds[mid][0]), int(oof_preds[mid][1])
        out[mid] = _make_row(
            r,
            pa,
            pb,
            latency_sec=float(br["latency_sec"]),
            cost_cons=float(br["estimated_cost_usd"]),
            cost_tbl=float(br["pricing_table_cost_usd"]),
        )
    return out


# ---------------------------------------------------------------------------
# Stage A 15-Match Comparison Table & Carbon 5-Match Blowout Table
# ---------------------------------------------------------------------------


def build_stage_a_pilot15_table(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    base_v5_rows: dict[str, dict[str, Any]],
    t2_v5_rows: dict[str, dict[str, Any]] | None,
    fm_t1_cached: dict[str, dict[str, Any]],
    wm_cached: dict[str, dict[str, Any]],
    carbon_wm_cached: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Builds exact 15-match Stage A table comparing Base v7.1, Track 1 45s Chunks, mode_b, and Whole-Match."""
    rec_by_id = {str(r["match_id"]): r for r in records}
    out: list[dict[str, Any]] = []
    for mid in STAGE_A_PILOT_15:
        r = rec_by_id[mid]
        br = base_v5_rows[mid]
        gt = [int(br["gt_pts"][0]), int(br["gt_pts"][1])]
        mb_a, mb_b = sum_event_points(ctx_v5["neon_san_by_id"][mid])
        mb_err = float(compute_match_score_metrics(gt[0], gt[1], mb_a, mb_b)["err_best"])
        dur = round(float(ctx_v5["cv_by_id"][mid].duration_sec), 1)
        group = "big_miss_10" if mid in PILOT_10_BIG_MISSES else "t1_overcount_5"

        entry: dict[str, Any] = {
            "match_id": mid,
            "group": group,
            "hud_template": str(r["hud_template"]),
            "duration_sec": dur,
            "gt_pts": gt,
            "base_v71_pts": list(br["pred_pts"]),
            "base_v71_err": float(br["err_best"]),
            "mode_b_pts": [mb_a, mb_b],
            "mode_b_err": mb_err,
        }
        if t2_v5_rows and mid in t2_v5_rows:
            entry["track2_pts"] = list(t2_v5_rows[mid]["pred_pts"])
            entry["track2_err"] = float(t2_v5_rows[mid]["err_best"])

        if mid in fm_t1_cached:
            fmd = fm_t1_cached[mid]
            raw_a, raw_b = _enforce_ibjjf_no_one(*sum_event_points(fmd.get("stitched_events") or []))
            clean_evs, _ = deduplicate_clean_seam_events(fmd.get("chunks") or [], dur)
            cl_a, cl_b = _enforce_ibjjf_no_one(*sum_event_points(clean_evs))
            entry["t1_raw_pts"] = [raw_a, raw_b]
            entry["t1_raw_err"] = float(compute_match_score_metrics(gt[0], gt[1], raw_a, raw_b)["err_best"])
            entry["t1_clean_pts"] = [cl_a, cl_b]
            entry["t1_clean_err"] = float(compute_match_score_metrics(gt[0], gt[1], cl_a, cl_b)["err_best"])
            entry["t1_cost_usd"] = float(fmd.get("pricing_table_cost_usd", 0.0))

        entry["wm_cached"] = mid in wm_cached
        if mid in wm_cached:
            wmd = wm_cached[mid]
            wa, wb = int(wmd["points_a"]), int(wmd["points_b"])
            w_err = float(compute_match_score_metrics(gt[0], gt[1], wa, wb)["err_best"])
            tagged = [{**e, "arb_source": "wm_direct"} for e in (wmd.get("events") or [])]
            (sga, sgb), _, _ = apply_whole_match_ibjjf_state_constraints(
                tagged, ctx_v5["cv_by_id"][mid], ctx_v5["traj_by_id"][mid]
            )
            sga, sgb = _enforce_ibjjf_no_one(sga, sgb)
            sg_err = float(compute_match_score_metrics(gt[0], gt[1], sga, sgb)["err_best"])
            rc = [e for e in (wmd.get("events") or []) if bool(e.get("referee_confirmed", False))]
            rca, rcb = _enforce_ibjjf_no_one(*sum_event_points(rc))
            rc_err = float(compute_match_score_metrics(gt[0], gt[1], rca, rcb)["err_best"])
            entry.update(
                {
                    "wm_fps": int(wmd.get("fps", 2)),
                    "wm_raw_pts": [wa, wb],
                    "wm_raw_err": w_err,
                    "wm_sg_pts": [sga, sgb],
                    "wm_sg_err": sg_err,
                    "wm_ref_only_pts": [rca, rcb],
                    "wm_ref_only_err": rc_err,
                    "wm_cost_usd": float(wmd.get("pricing_table_cost_usd", 0.0)),
                    "wm_in_tokens": int(wmd.get("input_tokens", 0)),
                    "wm_out_tokens": int(wmd.get("output_tokens", 0)),
                    "wm_thought_tokens": int(wmd.get("thought_tokens", 0)),
                    "wm_latency_sec": round(float(wmd.get("latency_ms", 0.0)) / 1000.0, 1),
                }
            )

        if mid in carbon_wm_cached:
            cw = carbon_wm_cached[mid]
            ca, cb = int(cw["points_a"]), int(cw["points_b"])
            entry["wm_carbon_pts"] = [ca, cb]
            entry["wm_carbon_err"] = float(compute_match_score_metrics(gt[0], gt[1], ca, cb)["err_best"])
            entry["wm_carbon_cost_usd"] = float(cw.get("pricing_table_cost_usd", 0.0))
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Markdown Renderer (Zero Em-Dashes / En-Dashes)
# ---------------------------------------------------------------------------


def render_markdown(summary: dict[str, Any]) -> str:
    sp = summary["spend"]
    lines: list[str] = [
        "# Wave 2a: Whole-Match 2-3fps Composite Referee-Zoom VAR (Cal v2.4 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## Architecture, Zero-Leakage & Spend Audit",
        "- **Architecture**: Single continuous `1280x512` Composite Split-Screen Referee-Zoom MP4 per match (Left `512x512` 2.5x EMA referee upper-body zoom; Right `768x512` full masked mat) at `3 fps` (`< 300s`) / `2 fps` (`>= 300s`), `resolution=\"medium\"`, `thinking_level=\"high\"` (initial 10 Stage A pilot) and `\"medium\"` (remaining 5 Stage A + 52 Stage B + 5 Carbon probe, eliminating `status=incomplete`), `max_output_tokens=16384` on `gemini-4-neon` (plus 5-match `gemini-4-carbon` blowout probe). Zero chunk seams, zero cross-chunk amnesia.",
        f"- **Cached Matches**: `{sp['neon_cached_matches']}` Neon (`{sp['wave2a_neon_matches']}` Wave 2a + `{sp['wave3a_neon_matches']}` Wave 3a; `{sp['neon_3fps_matches']}` @ 3fps, `{sp['neon_2fps_matches']}` @ 2fps) + `{sp['carbon_cached_matches']}` Carbon blowout pilot.",
        f"- **Exact Cumulative Spend (`pricing.py`)**: **${sp['total_pricing_table_usd']:.4f}** (Wave 2a Neon `${sp['wave2a_neon_pricing_table_usd']:.4f}` + Carbon `${sp['carbon_pricing_table_usd']:.4f}`; **Wave 3a Incremental `${sp['wave3a_incremental_pricing_table_usd']:.4f}`**, mean `${sp['wave3a_mean_match_usd']:.4f}`/match; conservative `${sp['total_conservative_usd']:.4f}`).",
        "- **Zero-Leakage & Cleanup**: Strictly `Cal v2.4 (216)` (`train_cal` only, ZERO Dec10 `heldout` access), 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:` blocks.",
        "",
        "## Stage A Pilot: 15 Matches (10 Big Misses + 5 Worst Track-1 Cross-Chunk Overcounts)",
        "",
        "| Group | Match ID | Dur (fps) | GT | Base v7.1 | mode_b | Track 1 45s (Raw / Clean) | **WM 2-3fps Raw** | **WM SG** | Err Base -> T1 Clean -> **WM Raw** | Cost (T1 -> WM) |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    p15 = summary["stage_a_pilot15"]
    for x in p15:
        grp = "BigMiss" if x["group"] == "big_miss_10" else "T1-Over"
        t1_str = (
            f"{x['t1_raw_pts']} / {x['t1_clean_pts']}" if "t1_raw_pts" in x else "-"
        )
        t1_err_s = f"{x['t1_clean_err']:.1f}" if "t1_clean_err" in x else "-"
        t1_cost_s = f"${x['t1_cost_usd']:.2f}" if "t1_cost_usd" in x else "-"
        if x["wm_cached"]:
            lines.append(
                f"| {grp} | `{x['match_id']}` | {x['duration_sec']:.0f}s ({x['wm_fps']}f) | "
                f"{x['gt_pts']} | {x['base_v71_pts']} | {x['mode_b_pts']} | {t1_str} | "
                f"**{x['wm_raw_pts']}** | {x['wm_sg_pts']} | "
                f"{x['base_v71_err']:.1f} -> {t1_err_s} -> **{x['wm_raw_err']:.1f}** | "
                f"{t1_cost_s} -> **${x['wm_cost_usd']:.3f}** |"
            )
        else:
            lines.append(
                f"| {grp} | `{x['match_id']}` | {x['duration_sec']:.0f}s | {x['gt_pts']} | "
                f"{x['base_v71_pts']} | {x['mode_b_pts']} | {t1_str} | pending | pending | - | - |"
            )

    def _agg_sub(sub: list[dict[str, Any]], label: str) -> str:
        n = len(sub)
        if n == 0:
            return ""
        b_e = sum(float(x["base_v71_err"]) for x in sub) / n
        mb_e = sum(float(x["mode_b_err"]) for x in sub) / n
        t1r_e = sum(float(x.get("t1_raw_err", x["base_v71_err"])) for x in sub) / n
        t1c_e = sum(float(x.get("t1_clean_err", x["base_v71_err"])) for x in sub) / n
        wmr_e = sum(float(x.get("wm_raw_err", x["base_v71_err"])) for x in sub) / n
        wmsg_e = sum(float(x.get("wm_sg_err", x["base_v71_err"])) for x in sub) / n
        t1_c = sum(float(x.get("t1_cost_usd", 0.0)) for x in sub)
        wm_c = sum(float(x.get("wm_cost_usd", 0.0)) for x in sub)
        return (
            f"- **{label} (N={n})**: Base v7.1 `{b_e:.3f}` | mode_b `{mb_e:.3f}` | "
            f"Track 1 45s Raw `{t1r_e:.3f}` / Clean `{t1c_e:.3f}` (`${t1_c:.2f}`) -> "
            f"**WM 2-3fps Raw `{wmr_e:.3f}`** / **WM SG `{wmsg_e:.3f}`** (`${wm_c:.3f}`)"
        )

    lines.append("")
    lines.append(_agg_sub(p15, "All 15 Pilot Matches"))
    lines.append(_agg_sub([x for x in p15 if x["group"] == "big_miss_10"], "10 Big Misses"))
    lines.append(_agg_sub([x for x in p15 if x["group"] == "t1_overcount_5"], "5 Track-1 Overcount Regressions"))

    c5 = [x for x in p15 if "wm_carbon_pts" in x]
    if c5:
        lines.extend(
            [
                "",
                "## Gemini 4 Carbon Whole-Match Ref-Zoom Blowout Probe (5 Matches)",
                "",
                "| Match ID | GT | Base v7.1 | WM Neon | **WM Carbon** | Neon+Carbon Mean | Err Neon -> **Carbon** | Carbon Cost |",
                "| --- | --- | --- | --- | --- | --- | --- | ---: |",
            ]
        )
        for x in c5:
            na, nb = x["wm_raw_pts"]
            ca, cb = x["wm_carbon_pts"]
            ma, mb = round(0.5 * (na + ca)), round(0.5 * (nb + cb))
            lines.append(
                f"| `{x['match_id']}` | {x['gt_pts']} | {x['base_v71_pts']} | {x['wm_raw_pts']} | "
                f"**{x['wm_carbon_pts']}** | [{ma}, {mb}] | {x['wm_raw_err']:.1f} -> **{x['wm_carbon_err']:.1f}** | "
                f"${x['wm_carbon_cost_usd']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Full 216-Match Nested OOF Head-to-Head Summary (Cal v2.4 216)",
            "",
            "| Base Stack & System | Esc % (N) | Mean MAE | Exact-Side | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    def _row_md(label: str, esc_s: str, m: dict[str, Any], big_n: int, b: dict[str, Any]) -> str:
        b15 = float((b.get("blowout_15p") or {}).get("mean_mae_best", 0.0))
        b10 = float((b.get("high_10_14") or {}).get("mean_mae_best", 0.0))
        b720 = float((b.get("res_720p") or {}).get("mean_mae_best", 0.0))
        return (
            f"| {label} | {esc_s} | **{m['mean_mae_best']:.4f}** | {m['mean_mae_exact_side']:.4f} | "
            f"{m['p95_err']:.2f} | {m['exact_match_pct']:.1f}% | {m['le_1pt_pct']:.1f}% | "
            f"{m['le_2pt_pct']:.1f}% | {big_n} | **{b15:.3f}** | {b10:.3f} | {b720:.3f} |"
        )

    for stack_key, stack_label in (
        ("m1_direct_v5", "M1-Direct v5 (0.4583)"),
        ("track2_v5", "Track 2 v5 (0.4792)"),
        ("base_v71_v5", "Base v7.1 v5 (0.5324)"),
        ("track2_v7", "Track 2 v7 (0.5116)"),
        ("base_v71_v7", "Base v7.1 v7 (0.5440)"),
    ):
        if stack_key not in summary["stacks"]:
            continue
        blk = summary["stacks"][stack_key]
        lines.append(
            _row_md(
                f"{stack_label} | Baseline (0% WM)",
                "0.0% (0)",
                blk["baseline"],
                int(blk["baseline_big_misses"]),
                blk["baseline_buckets"],
            )
        )
        for fold_tag, fkey in (("LOVO 12-Fold", "lovo_12fold"), ("LOFO 4-Fold", "lofo_4fold")):
            fb = blk[fkey]
            best_t = min([t for t in fb["tiers"] if t["target_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
            lines.append(
                _row_md(
                    f"**{stack_label} | + WM 2-3fps ({fold_tag} {best_t['target_pct']:.0f}%)**",
                    f"{best_t['actual_pct']:.1f}% ({best_t['actual_n']})",
                    best_t,
                    int(best_t["big_misses_gt2"]),
                    best_t["buckets"],
                )
            )

    for stack_key, stack_label in (
        ("m1_direct_v5", "M1-Direct v5 (0.4583)"),
        ("track2_v5", "Track 2 v5 (0.4792)"),
        ("base_v71_v5", "Base v7.1 v5 (0.5324)"),
    ):
        if stack_key not in summary["stacks"]:
            continue
        blk = summary["stacks"][stack_key]
        lines.extend(["", f"## Detailed Nested CV & Diagnostic Modes: {stack_label}"])
        for fold_title, fkey in (("12-Fold LOVO (`video_id`)", "lovo_12fold"), ("4-Fold LOFO (`hud_template`)", "lofo_4fold")):
            fb = blk[fkey]
            lines.extend(
                [
                    "",
                    f"### {fold_title}",
                    "",
                    "| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | Modes |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for t in fb["tiers"]:
                b15 = float((t["buckets"].get("blowout_15p") or {}).get("mean_mae_best", 0.0))
                b10 = float((t["buckets"].get("high_10_14") or {}).get("mean_mae_best", 0.0))
                ms = ", ".join(sorted(set(t["fold_modes"].values())))
                lines.append(
                    f"| {t['target_pct']:.0f}% | {t['actual_n']} ({t['actual_pct']:.1f}%) | **{t['mean_mae_best']:.4f}** | "
                    f"{t['mean_mae_exact_side']:.4f} | {t['exact_match_pct']:.1f}% | {t['le_1pt_pct']:.1f}% | "
                    f"{t['le_2pt_pct']:.1f}% | {t['big_misses_gt2']} | **{b15:.3f}** | {b10:.3f} | `{ms}` |"
                )

        lines.extend(
            [
                "",
                f"### All-216 Diagnostic Per-Mode Comparison ({stack_label}, {sp['neon_cached_matches']} Cached)",
                "",
                "| Mode | All-216 MAE | Cached-Only MAE | Exact % | >2 pt | `15+` MAE | `10-14` MAE |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mname, md in blk["lovo_12fold"]["diagnostic_all_cached_modes"].items():
            a = md["all_216"]
            c = md["cached_only"]
            b = a["buckets"]
            lines.append(
                f"| `{mname}` | **{a['mean_mae_best']:.4f}** | {float(c.get('mean_mae_best', 0.0)):.4f} | "
                f"{a['exact_match_pct']:.1f}% | {a['big_misses_gt2']} | "
                f"**{float((b.get('blowout_15p') or {}).get('mean_mae_best', 0.0)):.3f}** | "
                f"{float((b.get('high_10_14') or {}).get('mean_mae_best', 0.0)):.3f} |"
            )

        imp = blk["improved_vs_base"]
        reg = blk["regressed_vs_base"]
        lines.extend(
            [
                "",
                f"### Improved vs Regressed ({stack_label}, Best Nested LOVO)",
                f"- **Improved**: `{len(imp)}` | **Regressed**: `{len(reg)}`",
            ]
        )
        if imp or reg:
            lines.extend(
                [
                    "",
                    "| Direction | Match ID | Broadcast | GT | Base | **WM+Stack** | Err Base -> New |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for c in imp[:30]:
                lines.append(
                    f"| IMPROVED | `{c['match_id']}` | `{c['hud_template']}` | {c['gt_pts']} | {c['old_pts']} | **{c['new_pts']}** | {c['err_old']:.1f} -> **{c['err_new']:.1f}** |"
                )
            for c in reg[:30]:
                lines.append(
                    f"| REGRESSED | `{c['match_id']}` | `{c['hud_template']}` | {c['gt_pts']} | {c['old_pts']} | {c['new_pts']} | {c['err_old']:.1f} -> {c['err_new']:.1f} |"
                )

    return "\n".join(lines) + "\n"


def _build_m1_direct_base_rows(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    t2_rows: dict[str, dict[str, Any]],
    base_v5_evs: dict[str, list[dict[str, Any]]],
    fm_t1_cached: dict[str, dict[str, Any]],
    dual_cached: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Reproduces M1-Direct (Track 2 + Track 1 fm_blowout_corrob_or_occluded_veto + Track 4 dual_cv_offscreen_gated_union_085)."""
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        mid = str(r["match_id"])
        tr = t2_rows[mid]
        pts = (int(tr["pred_pts"][0]), int(tr["pred_pts"][1]))
        evs = list(base_v5_evs[mid])
        ev5 = ctx_v5["cv_by_id"][mid]
        traj = ctx_v5["traj_by_id"][mid]
        neon_san = ctx_v5["neon_san_by_id"][mid]
        if mid in fm_t1_cached:
            pts, evs, _ = fuse_fullmatch_refzoom_with_stack(
                ev5,
                pts,
                evs,
                fm_t1_cached[mid],
                neon_san,
                traj,
                mode="fm_blowout_corrob_or_occluded_veto",
            )
        if mid in dual_cached:
            pts, evs = fuse_dual_evidence_with_base(
                ev5,
                pts,
                evs,
                dual_cached[mid],
                traj,
                mode="dual_cv_offscreen_gated_union_085",
                ref_visible_pct=float(dual_cached[mid].get("ref_visible_pct", ev5.ref_visible_pct)),
            )
        out[mid] = _make_row(
            r,
            int(pts[0]),
            int(pts[1]),
            latency_sec=float(tr["latency_sec"]),
            cost_cons=float(tr["estimated_cost_usd"]),
            cost_tbl=float(tr["pricing_table_cost_usd"]),
        )
    return out


def run_evaluation(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    v71_cached: dict[str, dict[str, Any]],
    wm_cached: dict[str, dict[str, Any]],
    carbon_wm_cached: dict[str, dict[str, Any]],
    fm_t1_cached: dict[str, dict[str, Any]],
    dual_cached: dict[str, dict[str, Any]],
    t2_eval_data: dict[str, Any] | None,
    t2_votes_data: dict[str, Any] | None,
    priority_by_id: dict[str, float],
    out_prefix: Path,
) -> dict[str, Any]:
    """Runs full 216-match Nested LOVO & LOFO evaluation across M1-Direct, Track 2, and Base v7.1 stacks."""
    base_v5_rows, base_v5_evs = _build_v71_base_stack(records, ctx_v5, v71_cached)
    base_v7_rows, base_v7_evs = _build_v71_base_stack(records, ctx_v7, v71_cached)

    neon_tbl = round(sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in wm_cached.values()), 6)
    neon_cons = round(sum(float(d.get("estimated_cost_usd", 0.0)) for d in wm_cached.values()), 6)
    wave3a_items = [d for d in wm_cached.values() if str(d.get("wave") or "") == "wave3a"]
    wave3a_tbl = round(sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in wave3a_items), 6)
    wave2a_neon_tbl = round(neon_tbl - wave3a_tbl, 6)
    carb_tbl = round(sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in carbon_wm_cached.values()), 6)
    carb_cons = round(sum(float(d.get("estimated_cost_usd", 0.0)) for d in carbon_wm_cached.values()), 6)
    n_neon = len(wm_cached)
    n_carb = len(carbon_wm_cached)

    spend = {
        "neon_cached_matches": n_neon,
        "wave2a_neon_matches": n_neon - len(wave3a_items),
        "wave3a_neon_matches": len(wave3a_items),
        "neon_3fps_matches": sum(1 for d in wm_cached.values() if int(d.get("fps", 2)) >= 3),
        "neon_2fps_matches": sum(1 for d in wm_cached.values() if int(d.get("fps", 2)) < 3),
        "wave2a_neon_pricing_table_usd": wave2a_neon_tbl,
        "wave3a_incremental_pricing_table_usd": wave3a_tbl,
        "wave3a_mean_match_usd": round(wave3a_tbl / max(1, len(wave3a_items)), 6),
        "neon_pricing_table_usd": neon_tbl,
        "neon_mean_match_usd": round(neon_tbl / max(1, n_neon), 6),
        "carbon_cached_matches": n_carb,
        "carbon_pricing_table_usd": carb_tbl,
        "total_pricing_table_usd": round(neon_tbl + carb_tbl, 6),
        "total_conservative_usd": round(neon_cons + carb_cons, 6),
    }

    t2_votes_v5 = t2_votes_data["backbones"]["v5"] if t2_votes_data else None
    t2_votes_v7 = t2_votes_data["backbones"]["v7"] if t2_votes_data else None

    stacks_out: dict[str, Any] = {}
    t2_v5_lovo_rows: dict[str, dict[str, Any]] | None = None

    stack_specs: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]] | None]] = [
        ("base_v71_v5", ctx_v5, ctx_v7, base_v5_rows, base_v5_rows, base_v5_evs, t2_votes_v5),
        ("base_v71_v7", ctx_v7, ctx_v5, base_v7_rows, base_v7_rows, base_v7_evs, t2_votes_v7),
    ]
    if t2_eval_data is not None:
        t2_v5_lovo_rows = _build_track2_base_rows(records, base_v5_rows, t2_eval_data, "v5", "video_id")
        t2_v5_lofo_rows = _build_track2_base_rows(records, base_v5_rows, t2_eval_data, "v5", "hud_template")
        t2_v7_lovo_rows = _build_track2_base_rows(records, base_v7_rows, t2_eval_data, "v7", "video_id")
        t2_v7_lofo_rows = _build_track2_base_rows(records, base_v7_rows, t2_eval_data, "v7", "hud_template")
        m1_v5_lovo_rows = _build_m1_direct_base_rows(records, ctx_v5, t2_v5_lovo_rows, base_v5_evs, fm_t1_cached, dual_cached)
        m1_v5_lofo_rows = _build_m1_direct_base_rows(records, ctx_v5, t2_v5_lofo_rows, base_v5_evs, fm_t1_cached, dual_cached)
        stack_specs.insert(0, ("track2_v7", ctx_v7, ctx_v5, t2_v7_lovo_rows, t2_v7_lofo_rows, base_v7_evs, t2_votes_v7))
        stack_specs.insert(0, ("track2_v5", ctx_v5, ctx_v7, t2_v5_lovo_rows, t2_v5_lofo_rows, base_v5_evs, t2_votes_v5))
        stack_specs.insert(0, ("m1_direct_v5", ctx_v5, ctx_v7, m1_v5_lovo_rows, m1_v5_lofo_rows, base_v5_evs, t2_votes_v5))

    for skey, ctx, aux_c, rows_lovo_base, rows_lofo_base, bevs, t2v in stack_specs:
        b_list = [rows_lovo_base[str(r["match_id"])] for r in records]
        lovo = evaluate_wholematch_oof(
            records, ctx, rows_lovo_base, bevs, wm_cached, priority_by_id, "video_id",
            aux_ctx=aux_c, t2_votes_by_id=t2v,
        )
        lofo = evaluate_wholematch_oof(
            records, ctx, rows_lofo_base, bevs, wm_cached, priority_by_id, "hud_template",
            aux_ctx=aux_c, t2_votes_by_id=t2v,
        )
        imp, reg = _diff_rows(records, rows_lovo_base, lovo["best_tier_rows_by_id"] or rows_lovo_base)
        stacks_out[skey] = {
            "baseline": aggregate_metrics(b_list),
            "baseline_big_misses": _count_big_misses(b_list),
            "baseline_buckets": _bucket_metrics(b_list),
            "lovo_12fold": {k: v for k, v in lovo.items() if k != "best_tier_rows_by_id"},
            "lofo_4fold": {k: v for k, v in lofo.items() if k != "best_tier_rows_by_id"},
            "improved_vs_base": imp,
            "regressed_vs_base": reg,
        }

    p15 = build_stage_a_pilot15_table(
        records, ctx_v5, base_v5_rows, t2_v5_lovo_rows, fm_t1_cached, wm_cached, carbon_wm_cached
    )
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": "Cal v2.4 (216)",
        "spend": spend,
        "stage_a_pilot15": p15,
        "stacks": stacks_out,
    }

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    _atomic_write_json(json_path, summary)
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    logger.info("Wrote Wave 2a eval reports: %s and %s", json_path, md_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 2a Whole-Match 2-3fps Composite Ref-Zoom VAR")
    parser.add_argument(
        "--stage",
        choices=("pilot15", "carbon5", "scale", "wave3a", "eval"),
        default="eval",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--v5-shards", default=str(DEFAULT_V5_SHARDS))
    parser.add_argument("--v7-shards", default=str(DEFAULT_V7_SHARDS))
    parser.add_argument("--fx2", default=str(DEFAULT_FX2))
    parser.add_argument("--states", default=str(DEFAULT_STATES))
    parser.add_argument("--neon-cache", default=str(DEFAULT_NEON_CACHE))
    parser.add_argument("--d1-cache", default=str(DEFAULT_D1_CACHE))
    parser.add_argument("--t3-cache", default=str(DEFAULT_T3_CACHE))
    parser.add_argument("--chunked-cache", default=str(DEFAULT_CHUNKED_CACHE))
    parser.add_argument("--prior-hf5-cache", default=str(DEFAULT_PRIOR_HF5_CACHE))
    parser.add_argument("--v71-cache", default=str(DEFAULT_V71_CACHE))
    parser.add_argument("--fm-cache", default=str(DEFAULT_FM_CACHE))
    parser.add_argument("--dual-cache", default=str(DEFAULT_DUAL_CACHE))
    parser.add_argument("--v8-oof", default=str(DEFAULT_V8_OOF))
    parser.add_argument("--active-bout-bounds", default=str(DEFAULT_ACTIVE_BOUT_BOUNDS))
    parser.add_argument("--trim-pad-sec", type=float, default=3.0)
    parser.add_argument("--track2-eval", default=str(DEFAULT_TRACK2_EVAL))
    parser.add_argument("--track2-votes", default=str(DEFAULT_TRACK2_VOTES))
    parser.add_argument("--wm-cache", default=str(DEFAULT_WM_CACHE))
    parser.add_argument("--wm-carbon-cache", default=str(DEFAULT_WM_CARBON_CACHE))
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    parser.add_argument("--top-k", type=int, default=80)
    parser.add_argument("--short-threshold-sec", type=float, default=300.0)
    parser.add_argument("--short-fps", type=int, default=3)
    parser.add_argument("--long-fps", type=int, default=2)
    parser.add_argument("--media-resolution", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--thinking-level", default="high", choices=("low", "medium", "high"))
    parser.add_argument("--max-output-tokens", type=int, default=16384)
    parser.add_argument("--service-tier", default="standard", choices=("standard", "flex", "priority"))
    parser.add_argument("--max-budget-usd", type=float, default=3.00)
    parser.add_argument("--serialize-threshold-usd", type=float, default=10.00)
    parser.add_argument("--incremental-budget-usd", type=float, default=8.45)
    parser.add_argument("--incremental-serialize-usd", type=float, default=7.00)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    records = load_clean_v24_calibration_records(Path(args.dataset))
    for r in records:
        assert_not_dec10_heldout(r)

    ctx_v5 = _build_backbone_context(
        records,
        Path(args.v5_shards),
        Path(args.fx2),
        Path(args.neon_cache),
        Path(args.d1_cache),
        Path(args.t3_cache),
        Path(args.chunked_cache),
        Path(args.prior_hf5_cache),
        Path(args.states),
    )
    ctx_v7 = _build_backbone_context(
        records,
        Path(args.v7_shards),
        Path(args.fx2),
        Path(args.neon_cache),
        Path(args.d1_cache),
        Path(args.t3_cache),
        Path(args.chunked_cache),
        Path(args.prior_hf5_cache),
        Path(args.states),
    )
    v71_cached = _load_json_dir(Path(args.v71_cache), "match_id")
    fm_t1_cached = _load_json_dir(Path(args.fm_cache), "match_id")
    dual_cached = _load_json_dir(Path(args.dual_cache), "match_id")
    v8_pts_by_id = load_v8_oof_points(Path(args.v8_oof))
    active_bounds_by_id = load_active_bout_bounds(Path(args.active_bout_bounds))

    t2_eval_p = Path(args.track2_eval)
    t2_votes_p = Path(args.track2_votes)
    t2_eval_data = json.loads(t2_eval_p.read_text(encoding="utf-8")) if t2_eval_p.is_file() else None
    t2_votes_data = json.loads(t2_votes_p.read_text(encoding="utf-8")) if t2_votes_p.is_file() else None
    t2_votes_v5 = t2_votes_data["backbones"]["v5"] if t2_votes_data else None

    priority_by_id, ranked_nontriv, _ = compute_strictly_causal_wholematch_priority(
        records, ctx_v5, ctx_v7, t2_votes_v5
    )

    wm_cache_dir = Path(args.wm_cache)
    wm_carbon_dir = Path(args.wm_carbon_cache)
    all_spend_dirs = [wm_cache_dir, wm_carbon_dir]

    if args.stage == "pilot15":
        wm_cached, snap = collect_wholematch_refzoom_batch(
            records,
            ctx_v5,
            fx_dir=Path(args.fx2),
            cache_dir=wm_cache_dir,
            all_spend_dirs=all_spend_dirs,
            target_match_ids=list(STAGE_A_PILOT_15),
            model="gemini-4-neon",
            short_threshold_sec=args.short_threshold_sec,
            short_fps=args.short_fps,
            long_fps=args.long_fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            max_output_tokens=args.max_output_tokens,
            service_tier=args.service_tier,
            max_budget_usd=args.max_budget_usd,
            serialize_threshold_usd=args.serialize_threshold_usd,
            concurrency=args.concurrency,
            force_refresh=args.force_refresh,
        )
        logger.info("Budget snapshot after pilot15: %s", snap)
        carbon_wm_cached = _load_json_dir(wm_carbon_dir, "match_id")
    elif args.stage == "carbon5":
        carbon_wm_cached, snap = collect_wholematch_refzoom_batch(
            records,
            ctx_v5,
            fx_dir=Path(args.fx2),
            cache_dir=wm_carbon_dir,
            all_spend_dirs=all_spend_dirs,
            target_match_ids=list(CARBON_5_BLOWOUT_PILOT),
            model="gemini-4-carbon",
            short_threshold_sec=args.short_threshold_sec,
            short_fps=args.short_fps,
            long_fps=args.long_fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            max_output_tokens=args.max_output_tokens,
            service_tier=args.service_tier,
            max_budget_usd=args.max_budget_usd,
            serialize_threshold_usd=args.serialize_threshold_usd,
            concurrency=args.concurrency,
            force_refresh=args.force_refresh,
        )
        logger.info("Budget snapshot after carbon5: %s", snap)
        wm_cached = _load_json_dir(wm_cache_dir, "match_id")
    elif args.stage == "scale":
        target_ids = ranked_nontriv[: int(args.top_k)]
        wm_cached, snap = collect_wholematch_refzoom_batch(
            records,
            ctx_v5,
            fx_dir=Path(args.fx2),
            cache_dir=wm_cache_dir,
            all_spend_dirs=all_spend_dirs,
            target_match_ids=target_ids,
            model="gemini-4-neon",
            short_threshold_sec=args.short_threshold_sec,
            short_fps=args.short_fps,
            long_fps=args.long_fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            max_output_tokens=args.max_output_tokens,
            service_tier=args.service_tier,
            max_budget_usd=args.max_budget_usd,
            serialize_threshold_usd=args.serialize_threshold_usd,
            concurrency=args.concurrency,
            force_refresh=args.force_refresh,
        )
        logger.info("Budget snapshot after scale: %s", snap)
        carbon_wm_cached = _load_json_dir(wm_carbon_dir, "match_id")
    elif args.stage == "wave3a":
        existing_wm = _load_json_dir(wm_cache_dir, "match_id")
        # Wave 3a budget is strictly incremental relative to non-wave3a baseline spend
        non_w3a_tbl = round(
            sum(
                float(d.get("pricing_table_cost_usd", 0.0))
                for d in existing_wm.values()
                if str(d.get("wave") or "") != "wave3a"
            )
            + compute_cumulative_cache_spend([wm_carbon_dir])[0],
            6,
        )
        w3a_cap_total = round(non_w3a_tbl + float(args.incremental_budget_usd), 4)
        w3a_ser_total = round(non_w3a_tbl + float(args.incremental_serialize_usd), 4)
        w3a_prio, w3a_rem_ids = compute_wave3a_causal_ranking(
            records, ctx_v5, t2_votes_v5, v8_pts_by_id, set(existing_wm.keys())
        )
        priority_by_id = w3a_prio
        target_ids = w3a_rem_ids[: int(args.top_k)]
        logger.info(
            "Wave 3a launch: non_w3a_base=$%.4f | inc_cap=$%.2f (tot_cap=$%.4f) | inc_ser=$%.2f (tot_ser=$%.4f) | rem_targets=%d / %d qualifying | active_bounds=%d",
            non_w3a_tbl,
            float(args.incremental_budget_usd),
            w3a_cap_total,
            float(args.incremental_serialize_usd),
            w3a_ser_total,
            len(target_ids),
            len(w3a_rem_ids),
            len(active_bounds_by_id),
        )
        wm_cached, snap = collect_wholematch_refzoom_batch(
            records,
            ctx_v5,
            fx_dir=Path(args.fx2),
            cache_dir=wm_cache_dir,
            all_spend_dirs=all_spend_dirs,
            target_match_ids=target_ids,
            model="gemini-4-neon",
            short_threshold_sec=args.short_threshold_sec,
            short_fps=args.short_fps,
            long_fps=args.long_fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            max_output_tokens=args.max_output_tokens,
            service_tier=args.service_tier,
            active_bounds_by_id=active_bounds_by_id,
            trim_pad_sec=args.trim_pad_sec,
            wave_tag="wave3a",
            max_budget_usd=w3a_cap_total,
            serialize_threshold_usd=w3a_ser_total,
            concurrency=args.concurrency,
            force_refresh=args.force_refresh,
        )
        logger.info("Budget snapshot after wave3a: %s", snap)
        carbon_wm_cached = _load_json_dir(wm_carbon_dir, "match_id")
    else:
        wm_cached = _load_json_dir(wm_cache_dir, "match_id")
        carbon_wm_cached = _load_json_dir(wm_carbon_dir, "match_id")

    summary = run_evaluation(
        records,
        ctx_v5,
        ctx_v7,
        v71_cached,
        wm_cached,
        carbon_wm_cached,
        fm_t1_cached,
        dual_cached,
        t2_eval_data,
        t2_votes_data,
        priority_by_id,
        Path(args.out_prefix),
    )

    t2_blk = summary["stacks"].get("track2_v5") or summary["stacks"]["base_v71_v5"]
    m1_blk = summary["stacks"].get("m1_direct_v5")
    best_lovo = min(
        [t for t in t2_blk["lovo_12fold"]["tiers"] if t["target_pct"] > 0.0],
        key=lambda x: x["mean_mae_best"],
    )
    best_lofo = min(
        [t for t in t2_blk["lofo_4fold"]["tiers"] if t["target_pct"] > 0.0],
        key=lambda x: x["mean_mae_best"],
    )
    m1_msg = ""
    if m1_blk is not None:
        m1_lovo = min(
            [t for t in m1_blk["lovo_12fold"]["tiers"] if t["target_pct"] > 0.0],
            key=lambda x: x["mean_mae_best"],
        )
        m1_lofo = min(
            [t for t in m1_blk["lofo_4fold"]["tiers"] if t["target_pct"] > 0.0],
            key=lambda x: x["mean_mae_best"],
        )
        m1_msg = (
            f" | M1-Direct Base={m1_blk['baseline']['mean_mae_best']:.4f} -> "
            f"LOVO={m1_lovo['mean_mae_best']:.4f}, LOFO={m1_lofo['mean_mae_best']:.4f}"
        )
    logger.info(
        "DONE [%s] | TotSpend=$%.4f (W3a=$%.4f) | Cached=%d Neon (W3a=%d) + %d Carbon | "
        "T2 Base=%.4f -> LOVO=%.4f (esc=%d, >2pt=%d) | LOFO=%.4f (esc=%d, >2pt=%d)%s",
        args.stage,
        summary["spend"]["total_pricing_table_usd"],
        summary["spend"]["wave3a_incremental_pricing_table_usd"],
        summary["spend"]["neon_cached_matches"],
        summary["spend"]["wave3a_neon_matches"],
        summary["spend"]["carbon_cached_matches"],
        t2_blk["baseline"]["mean_mae_best"],
        best_lovo["mean_mae_best"],
        best_lovo["actual_n"],
        best_lovo["big_misses_gt2"],
        best_lofo["mean_mae_best"],
        best_lofo["actual_n"],
        best_lofo["big_misses_gt2"],
        m1_msg,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
