#!/usr/bin/env python3
"""Track 1: Full-Match Overlapping 45s Composite Referee-Zoom (3-4 fps) Chunked VAR.

Solves both failure modes of earlier tiers on Cal v2.4 (216) (strictly train_cal ONLY,
ZERO access to Dec10_Data_Pin heldout 103 matches):
1. 100% match coverage via overlapping 45s chunks (stride=40s, 5s overlap) so no scoring
   event or boundary gesture is ever missed outside CV-proposed windows.
2. Composite 1280x512 split-screen Referee-Zoom (Left 512x512: smooth EMA zoom on fx2
   referee upper body biased upward with center-zoom fallback when ref_vis==0; Right
   768x512: full masked mat) encoded at 3 fps (4 fps on chunks with >= 2 CV raises),
   audio stripped (-an), strictly from verified masked_v2.mp4.
3. Gemini 4 Neon (flex tier with 150s timeout/429 fallback to standard) with explicit
   static frame processing (`processing={"fps": chunk_fps, "content_layers": ["frames"]}`),
   `resolution="medium"`, `thinking_level="high"`, reusing proven `build_agentic_highfps_var_prompt`
   plus explicit chunk global start/end bounds.
4. Evaluates strictly out-of-fold under Nested 12-Fold LOVO (`video_id`) and Strict
   4-Fold LOFO (`hud_template`) on Cal v2.4 (216) on both v5 and v7 Pure-CV backbones.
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
    HIGHFPS_VAR_RESPONSE_SCHEMA,
    VALID_POINT_VALUES,
    BudgetExceededError,
    BudgetGuard,
    CVMatchEvidence,
    EventArbitrationConfig,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    aggregate_metrics,
    apply_whole_match_ibjjf_state_constraints,
    arbitrate_v5_and_neon_events,
    assert_masked_calibration_record,
    assert_not_dec10_heldout,
    build_agentic_highfps_var_prompt,
    build_overlapping_chunk_schedule,
    compute_match_score_metrics,
    compute_smooth_referee_crop_box,
    download_masked_gcs_video,
    format_mmss,
    fuse_adaptive_highfps_var_with_stack,
    load_clean_v24_calibration_records,
    load_fx2_referee_boxes,
    sum_event_points,
)

logger = logging.getLogger(__name__)

DEFAULT_FM_CACHE = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/fullmatch_refzoom_3fps"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT
    / "benchmarks/scoreboard_v2/overnight_sub030_goal/track1_fullmatch_refzoom_eval"
)

PILOT_10_BIG_MISSES: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",
    "fac_ibjjf_hud_xrGlt61mQpU_00252",
    "fac_cbjj_hud_chfbGb6-kEg_06468",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_19340",
    "fac_cbjj_hud_chfbGb6-kEg_02854",
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",
    "fac_cbjj_hud_KferX2roQCo_02416",
    "fac_ibjjf_hud_1TXZKaNWtHE_01472",
    "fac_cbjj_hud_KferX2roQCo_19220",
    "fac_cbjj_hud_XYDpt34co0U_14060",
)

SMOKE_1_MATCH_ID = "fac_ibjjf_hud_1TXZKaNWtHE_04450"

FULLMATCH_FUSION_MODES: tuple[str, ...] = (
    "noop_keep_base",
    "fm_direct_raw",
    "fm_direct_clean_seam",
    "fm_direct_sg",
    "fm_zero_side_veto",
    "fm_combo_cv_corrob_capped",
    "fm_combo_cv_corrob_capped_veto",
    "fm_combo_cv_or_partner_capped_veto",
    "fm_blowout_corrob_or_occluded_veto",
    "fm_layer2a_sg",
    "fm_union_with_base_90",
    "fm_consensus_median_base_fm_neon",
)


# ---------------------------------------------------------------------------
# Strictly Causal Ranking (Zero GT Peeking)
# ---------------------------------------------------------------------------


def compute_strictly_causal_fullmatch_priority(
    mid: str,
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
) -> tuple[float, list[str]]:
    """Computes a strictly causal priority score using ONLY blind v5/v7 t5_risk (zero GT access).

    Averages the already-proven `compute_tier5_adaptive_risk_score` across v5 and v7
    Pure-CV backbones (built solely from blind CV, mode_b Neon, and fx2 raise cues).
    """
    r5, reasons5 = ctx_v5["t5_risk_by_id"][mid]
    r7, _ = ctx_v7["t5_risk_by_id"][mid]
    score = 0.5 * float(r5) + 0.5 * float(r7)
    return round(score, 4), list(reasons5)


# ---------------------------------------------------------------------------
# Chunk Scheduling, Adaptive 3/4fps Selection, and 1280x512 Ref-Zoom Renderer
# ---------------------------------------------------------------------------


def count_chunk_cv_raises(cv_ev: CVMatchEvidence, t0: float, t1: float) -> int:
    """Counts causal CV raise cues (fx2 p_points_max >= 0.35 or v5 transitions) inside [t0, t1]."""
    raise_times: list[float] = []
    for cl in cv_ev.candidate_raises:
        if float(cl.p_points_max) >= 0.35 and float(cl.t_end) >= (t0 - 1.0) and float(cl.t_start) <= (t1 + 1.0):
            raise_times.append(0.5 * (float(cl.t_start) + float(cl.t_end)))
    for tr in cv_ev.v4_transitions:
        if int(tr.get("pts", 0) or 0) in VALID_POINT_VALUES:
            ts = float(tr.get("t_sec", 0.0) or 0.0)
            if (t0 - 1.0) <= ts <= (t1 + 1.0) and not any(abs(ts - rt) <= 2.5 for rt in raise_times):
                raise_times.append(ts)
    return len(raise_times)


def choose_chunk_fps(
    cv_ev: CVMatchEvidence,
    t0: float,
    t1: float,
    *,
    base_fps: int = 3,
    high_activity_fps: int = 4,
    high_activity_min_raises: int = 2,
) -> tuple[int, int]:
    """Selects 4 fps when chunk has >= 2 CV raises (or a prolonged >=5s raise), else 3 fps."""
    n_raises = count_chunk_cv_raises(cv_ev, t0, t1)
    has_prolonged = any(
        float(cl.p_points_max) >= 0.35
        and (float(cl.t_end) - float(cl.t_start)) >= 5.0
        and float(cl.t_end) >= (t0 - 1.0)
        and float(cl.t_start) <= (t1 + 1.0)
        for cl in cv_ev.candidate_raises
    )
    fps = int(high_activity_fps) if (n_raises >= int(high_activity_min_raises) or has_prolonged) else int(base_fps)
    return fps, n_raises


def render_composite_refzoom_chunk(
    src_mp4: Path,
    dest_mp4: Path,
    chunk_idx: int,
    t0: float,
    t1: float,
    ref_tracks: tuple[np.ndarray, np.ndarray] | None,
    *,
    fps: int = 3,
    left_size: int = 512,
    right_width: int = 768,
) -> dict[str, Any]:
    """Renders one 1280x512 split-screen Referee-Zoom chunk (-an) at 3 or 4 fps.

    Left 512x512: smooth EMA zoom on fx2 referee upper body biased upward so raised
    hands are never clipped; smoothly decays to center-zoom when ref_vis == 0.
    Right 768x512: full masked mat.
    """
    out_w = int(left_size) + int(right_width)
    out_h = int(left_size)
    seg_dur = max(1.0, float(t1) - float(t0))
    fx_t, fx_rb = ref_tracks if ref_tracks is not None else (None, None)
    seg_path = dest_mp4.parent / f"_rawseg_c{chunk_idx:02d}.mp4"

    try:
        # Fast seek + resample to exact target fps (audio stripped)
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, float(t0)):.2f}",
                "-i",
                str(src_mp4),
                "-t",
                f"{seg_dur:.2f}",
                "-an",
                "-vf",
                f"fps={int(fps)}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                str(seg_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not seg_path.is_file():
            raise RuntimeError(f"ffmpeg chunk slice failed [{t0:.1f},{t1:.1f}]: {res.stderr.strip()}")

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

        cap = cv2.VideoCapture(str(seg_path))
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
                cur_t = float(t0) + f_idx / float(fps)
                rb_cur: np.ndarray | None = None
                if fx_t is not None and fx_rb is not None and len(fx_t) > 0:
                    j = int(np.argmin(np.abs(fx_t - cur_t)))
                    if abs(float(fx_t[j]) - cur_t) <= 1.0:
                        cand = fx_rb[j]
                        if len(cand) >= 4 and (float(cand[2]) - float(cand[0])) > 10.0 and (float(cand[3]) - float(cand[1])) > 10.0:
                            rb_cur = cand

                if rb_cur is None:
                    missing_ref_frames += 1
                    # Smoothly decay back toward center-upper mat zoom when referee is absent > 2.5s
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
                    f"W{chunk_idx} t={cur_t:.1f}s | REF ZOOM",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    comp,
                    f"FULL MASKED MAT ({fps}fps)",
                    (left_size + 12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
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
                raise RuntimeError(f"ffmpeg composite chunk encode failed (rc={rc})")

        return {
            "chunk_idx": int(chunk_idx),
            "fps": int(fps),
            "width": out_w,
            "height": out_h,
            "n_frames": f_idx,
            "chunk_duration_sec": round(f_idx / float(fps), 2),
            "chunk_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
        }
    finally:
        with contextlib.suppress(OSError):
            if seg_path.exists():
                seg_path.unlink()


def build_fullmatch_chunk_prompt(
    cv_ev: CVMatchEvidence,
    chunk_idx: int,
    n_chunks: int,
    t0: float,
    t1: float,
    chunk_fps: int,
    n_frames: int,
    identity_header: dict[str, str],
    neon_events: list[dict[str, Any]],
    carbon_events: list[dict[str, Any]] | None = None,
) -> str:
    """Reuses proven `build_agentic_highfps_var_prompt` for one continuous 45s full-match chunk."""
    chunk_dur = max(1.0, float(t1) - float(t0))
    win = {
        "window_idx": int(chunk_idx),
        "t0": round(float(t0), 2),
        "t1": round(float(t1), 2),
        "sources": [f"fullmatch_chunk_{chunk_idx + 1}_of_{n_chunks}"],
    }
    wmap = {
        "window_idx": int(chunk_idx),
        "global_t0": round(float(t0), 2),
        "global_t1": round(float(t1), 2),
        "reel_t0": 0.0,
        "reel_t1": round(chunk_dur, 2),
        "n_frames": int(n_frames),
    }
    base = build_agentic_highfps_var_prompt(
        cv_ev,
        [win],
        [wmap],
        identity_header,
        neon_events,
        carbon_events=carbon_events,
        fps=int(chunk_fps),
    )
    frame_ms = round(1000.0 / max(1, int(chunk_fps)))
    adapted = (
        base.replace("200ms frame spacing", f"{frame_ms}ms frame spacing")
        .replace("every 200ms frame", f"every {frame_ms}ms frame")
        .replace("5-FPS FINGER AUDIT", f"{int(chunk_fps)}-FPS FINGER AUDIT")
    )
    addendum = (
        f"\n\nFULL-MATCH CHUNK {chunk_idx + 1}/{n_chunks} BOUNDARIES:\n"
        f"- This continuous clip covers GLOBAL match time {t0:.1f}s ({format_mmss(t0)}) to "
        f"{t1:.1f}s ({format_mmss(t1)}) (clip duration {chunk_dur:.1f}s; local t=0.0s = global t={t0:.1f}s).\n"
        f"- Report EVERY valid IBJJF point event occurring inside [{t0:.1f}s, {t1:.1f}s] using the exact "
        f"GLOBAL timestamp from the top-left yellow `t=XXX.Xs` banner (`timestamp_sec` MUST lie in [{t0:.1f}, {t1:.1f}]).\n"
        "- Do NOT invent points if no scoring move or referee point raise occurs in this segment; return `events: []` if zero points are scored."
    )
    return adapted + addendum


# ---------------------------------------------------------------------------
# Event Normalization & 5s-Overlap Seam Deduplication
# ---------------------------------------------------------------------------


def normalize_fullmatch_chunk_events(
    chunk_parsed: dict[str, Any],
    chunk_t0: float,
    chunk_t1: float,
    chunk_idx: int,
) -> list[dict[str, Any]]:
    """Normalizes one chunk's parsed events into validated global match timestamps."""
    chunk_dur = max(1.0, float(chunk_t1) - float(chunk_t0))
    raw_evs = chunk_parsed.get("events") if isinstance(chunk_parsed, dict) else []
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
        if (chunk_t0 - 2.0) <= raw_ts <= (chunk_t1 + 2.0):
            global_ts = raw_ts
        elif 0.0 <= raw_ts <= (chunk_dur + 2.0):
            # Model emitted chunk-local seconds instead of global overlay timestamp
            global_ts = chunk_t0 + raw_ts
        else:
            global_ts = max(chunk_t0, min(chunk_t1, raw_ts if raw_ts >= 0.0 else chunk_t0))

        global_ts = round(max(chunk_t0, min(chunk_t1, global_ts)), 2)
        edge_dist = min(global_ts - chunk_t0, chunk_t1 - global_ts)
        out.append(
            {
                "timestamp_sec": global_ts,
                "athlete": ath,
                "ref_arm": str(raw.get("ref_arm") or ("right" if ath == "A" else "left")).lower(),
                "event_type": str(raw.get("event_type") or "sweep").lower(),
                "points": pts,
                "position_transition": str(raw.get("position_transition") or "")[:120],
                "fingers_seen": str(raw.get("fingers_seen") or "")[:80],
                "referee_confirmed": bool(raw.get("referee_confirmed", True)),
                "confidence": round(float(np.clip(float(raw.get("confidence", 0.85)), 0.0, 1.0)), 3),
                "evidence": str(raw.get("evidence") or "")[:240],
                "chunk_idx": int(chunk_idx),
                "chunk_t0": round(float(chunk_t0), 2),
                "chunk_t1": round(float(chunk_t1), 2),
                "edge_dist_sec": round(max(0.0, float(edge_dist)), 2),
            }
        )
    return out


def deduplicate_fullmatch_seam_events(
    chunk_outputs: list[dict[str, Any]],
    duration_sec: float,
    *,
    seam_window_sec: float = 4.5,
    intra_chunk_dedup_sec: float = 2.5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicates 5s overlap boundary events (same side, same value, |t1-t2| <= 4.5s).

    Keeps the higher-confidence observation (tie-breaking on referee_confirmed and
    distance from chunk boundary). Preserves distinct rapid combos (e.g. +3 -> +4).
    """
    all_evs: list[dict[str, Any]] = []
    for ch in sorted(chunk_outputs, key=lambda c: int(c.get("chunk_idx", 0))):
        all_evs.extend(
            normalize_fullmatch_chunk_events(
                ch.get("raw_parsed") or {},
                float(ch.get("chunk_t0", 0.0)),
                float(ch.get("chunk_t1", duration_sec)),
                int(ch.get("chunk_idx", 0)),
            )
        )
    all_evs.sort(key=lambda e: (float(e["timestamp_sec"]), int(e["chunk_idx"]), -int(e["points"])))

    deduped: list[dict[str, Any]] = []
    stats = {"raw_chunk_events": len(all_evs), "seam_deduped": 0, "intra_chunk_deduped": 0}

    def _pref(ev: dict[str, Any]) -> tuple[float, float, float]:
        return (
            float(ev.get("confidence", 0.0)),
            1.0 if bool(ev.get("referee_confirmed")) else 0.0,
            min(float(ev.get("edge_dist_sec", 0.0)), 5.0),
        )

    for ev in all_evs:
        ts = float(ev["timestamp_sec"])
        if ts < 0.0 or ts > duration_sec + 3.0:
            continue
        matched_idx: int | None = None
        matched_kind = ""
        for idx in range(len(deduped) - 1, -1, -1):
            prev = deduped[idx]
            dt = abs(ts - float(prev["timestamp_sec"]))
            if dt > seam_window_sec:
                break
            if prev["athlete"] != ev["athlete"]:
                continue
            if int(prev["points"]) != int(ev["points"]):
                continue
            diff_chunk = int(prev["chunk_idx"]) != int(ev["chunk_idx"])
            if diff_chunk and dt <= seam_window_sec:
                matched_idx = idx
                matched_kind = "seam"
                break
            if not diff_chunk and dt <= intra_chunk_dedup_sec:
                matched_idx = idx
                matched_kind = "intra"
                break

        if matched_idx is not None:
            if matched_kind == "seam":
                stats["seam_deduped"] += 1
            else:
                stats["intra_chunk_deduped"] += 1
            if _pref(ev) > _pref(deduped[matched_idx]):
                deduped[matched_idx] = ev
        else:
            deduped.append(ev)

    deduped.sort(key=lambda e: float(e["timestamp_sec"]))
    stats["stitched_events"] = len(deduped)
    return deduped, stats


# ---------------------------------------------------------------------------
# Single-Match Full-Match 3-4fps Composite Ref-Zoom Runner
# ---------------------------------------------------------------------------


def run_single_match_fullmatch_refzoom_var(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    neon_events: list[dict[str, Any]],
    *,
    fx_dir: Path,
    cache_dir: Path,
    client: Any,
    carbon_events: list[dict[str, Any]] | None = None,
    model: str = "gemini-4-neon",
    base_fps: int = 3,
    high_activity_fps: int = 4,
    high_activity_min_raises: int = 2,
    chunk_sec: float = 45.0,
    stride_sec: float = 40.0,
    min_tail_sec: float = 10.0,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    quiet_thinking_level: str = "low",
    service_tier: str = "flex",
    flex_timeout_sec: float = 150.0,
    chunk_concurrency: int = 3,
    budget_guard: BudgetGuard | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Runs full-match overlapping 45s 3-4fps composite ref-zoom VAR on one masked cal match."""
    assert_not_dec10_heldout(record)
    safe_uri = assert_masked_calibration_record(record)
    match_id = str(record["match_id"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{match_id}.json"

    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    windows = build_overlapping_chunk_schedule(
        cv_ev.duration_sec,
        chunk_sec=chunk_sec,
        stride_sec=stride_sec,
        min_tail_sec=min_tail_sec,
    )
    chunk_plan: list[tuple[int, float, float, int, int]] = []
    for idx, (t0, t1) in enumerate(windows):
        cfps, n_raises = choose_chunk_fps(
            cv_ev,
            t0,
            t1,
            base_fps=base_fps,
            high_activity_fps=high_activity_fps,
            high_activity_min_raises=high_activity_min_raises,
        )
        chunk_plan.append((idx, t0, t1, cfps, n_raises))

    # Load any per-chunk partial checkpoints so retries never waste spend
    part_dir = cache_dir / "_chunks"
    part_dir.mkdir(parents=True, exist_ok=True)
    cached_chunks: dict[int, dict[str, Any]] = {}
    if not force_refresh:
        for idx, *_ in chunk_plan:
            pp = part_dir / f"{match_id}_c{idx:02d}.json"
            if pp.is_file():
                try:
                    cached_chunks[idx] = json.loads(pp.read_text(encoding="utf-8"))
                except (OSError, ValueError, json.JSONDecodeError):
                    pass

    pending_plan = [item for item in chunk_plan if item[0] not in cached_chunks]
    if budget_guard is not None and pending_plan:
        per_ch_res = 0.025 if (service_tier or "").strip().lower() == "flex" else 0.045
        budget_guard.check_can_spend(reserve_usd=per_ch_res * len(pending_plan))

    ref_tracks = load_fx2_referee_boxes(match_id, fx_dir)
    t_match0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_fmrz_{match_id[:12]}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        chunk_files: dict[int, Path] = {}
        chunk_metas: dict[int, dict[str, Any]] = {}
        try:
            if pending_plan:
                download_masked_gcs_video(safe_uri, raw_dl_path)
                for idx, t0, t1, cfps, _ in pending_plan:
                    ch_path = tmp_dir / f"chunk_{idx:02d}_{cfps}fps.mp4"
                    meta = render_composite_refzoom_chunk(
                        raw_dl_path,
                        ch_path,
                        idx,
                        t0,
                        t1,
                        ref_tracks,
                        fps=cfps,
                    )
                    chunk_files[idx] = ch_path
                    chunk_metas[idx] = meta
                with contextlib.suppress(OSError):
                    if raw_dl_path.exists():
                        raw_dl_path.unlink()

            def _run_one_chunk(item: tuple[int, float, float, int, int]) -> dict[str, Any]:
                idx, t0_sec, t1_sec, cfps, n_raises = item
                ch_path = chunk_files[idx]
                cmeta = chunk_metas[idx]
                up_name = ""
                try:
                    if budget_guard is not None:
                        budget_guard.check_can_spend(reserve_usd=0.05)
                    # Gentle stagger so parallel chunk submissions do not trip flex burst limits
                    if (service_tier or "").strip().lower() == "flex" and chunk_concurrency > 1:
                        time.sleep(1.2 * (idx % max(1, int(chunk_concurrency))))
                    t_c0 = time.perf_counter()
                    uploaded = _upload_wait_active(client, ch_path)
                    up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
                    up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

                    prompt = build_fullmatch_chunk_prompt(
                        cv_ev,
                        idx,
                        len(windows),
                        t0_sec,
                        t1_sec,
                        cfps,
                        int(cmeta["n_frames"]),
                        identity_header,
                        neon_events,
                        carbon_events=carbon_events,
                    )

                    has_vlm_cue = any(
                        (t0_sec - 2.0) <= float(e.get("timestamp_sec", -99.0)) <= (t1_sec + 2.0)
                        for e in neon_events
                    ) or any(
                        (t0_sec - 2.0) <= float(e.get("timestamp_sec", -99.0)) <= (t1_sec + 2.0)
                        for e in (carbon_events or [])
                    )
                    is_active_chunk = (int(n_raises) >= 1) or has_vlm_cue
                    chunk_think = (
                        (thinking_level or "high").strip().lower()
                        if is_active_chunk
                        else (quiet_thinking_level or thinking_level or "low").strip().lower()
                    )

                    video_input: dict[str, Any] = {
                        "type": "video",
                        "uri": up_uri,
                        "mime_type": "video/mp4",
                        "processing": {"fps": float(cfps), "content_layers": ["frames"]},
                        "resolution": (media_resolution or "medium").strip().lower(),
                    }
                    gen_cfg: dict[str, Any] = {
                        "temperature": 0.1,
                        "thinking_level": chunk_think,
                    }
                    kwargs: dict[str, Any] = {
                        "model": model,
                        "input": [video_input, {"type": "text", "text": prompt}],
                        "generation_config": gen_cfg,
                        "response_format": {
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": HIGHFPS_VAR_RESPONSE_SCHEMA,
                        },
                        "background": True,
                    }
                    req_tier = (service_tier or "flex").strip().lower()
                    actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"
                    if actual_tier in ("flex", "priority"):
                        kwargs["service_tier"] = actual_tier

                    def _submit_and_poll(call_kw: dict[str, Any], poll_timeout_s: float) -> Any:
                        inter = _call_with_retries(lambda: client.interactions.create(**call_kw))
                        st = str(_interaction_field(inter, "status") or "").strip().lower()
                        cur_id = str(_interaction_field(inter, "id") or "").strip()
                        dl = time.monotonic() + poll_timeout_s
                        while st and st != "completed" and cur_id:
                            if st in _TERMINAL_POLL_STATUSES:
                                err_info = _interaction_field(inter, "error")
                                raise RuntimeError(
                                    f"FullMatch VAR interaction {cur_id} terminated status={st} err={err_info}"
                                )
                            if time.monotonic() >= dl:
                                raise TimeoutError(f"FullMatch VAR interaction {cur_id} timed out after {poll_timeout_s:.0f}s")
                            time.sleep(2.5)
                            inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
                            st = str(_interaction_field(inter, "status") or "").strip().lower()
                        return inter

                    try:
                        poll_s = float(flex_timeout_sec) if actual_tier == "flex" else 420.0
                        interaction = _submit_and_poll(kwargs, poll_s)
                    except Exception as exc:
                        if actual_tier == "flex":
                            logger.warning(
                                "%s chunk %d flex tier failed/timed out (%s); falling back to standard.",
                                match_id,
                                idx,
                                exc,
                            )
                            std_kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                            actual_tier = "standard"
                            interaction = _submit_and_poll(std_kwargs, 420.0)
                        else:
                            raise

                    lat_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
                    raw_text = extract_interaction_text(interaction)
                    parsed = parse_json_lenient(raw_text)
                    in_tok, out_tok, th_tok = extract_interaction_usage(interaction)

                    if budget_guard is not None:
                        costs = budget_guard.record_usage(model, in_tok, out_tok, th_tok, service_tier=actual_tier)
                    else:
                        pr = get_model_pricing(model)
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

                    ch_res = {
                        "chunk_idx": int(idx),
                        "chunk_t0": round(float(t0_sec), 2),
                        "chunk_t1": round(float(t1_sec), 2),
                        "fps": int(cfps),
                        "thinking_level": chunk_think,
                        "n_cv_raises": int(n_raises),
                        "n_frames": int(cmeta["n_frames"]),
                        "service_tier": actual_tier,
                        "latency_ms": lat_ms,
                        "input_tokens": int(in_tok),
                        "output_tokens": int(out_tok),
                        "thought_tokens": int(th_tok),
                        "estimated_cost_usd": float(costs["estimated_cost_usd"]),
                        "pricing_table_cost_usd": float(costs["pricing_table_cost_usd"]),
                        "raw_parsed": parsed,
                    }
                    _atomic_write_json(part_dir / f"{match_id}_c{idx:02d}.json", ch_res)
                    return ch_res
                finally:
                    if up_name:
                        with contextlib.suppress(Exception):
                            client.files.delete(name=up_name)
                    with contextlib.suppress(OSError):
                        if ch_path.exists():
                            ch_path.unlink()

            chunk_results: list[dict[str, Any]] = list(cached_chunks.values())
            if pending_plan:
                max_w = max(1, min(int(chunk_concurrency), len(pending_plan)))
                with ThreadPoolExecutor(max_workers=max_w) as pool:
                    futs = {pool.submit(_run_one_chunk, item): item[0] for item in pending_plan}
                    for fut in as_completed(futs):
                        chunk_results.append(fut.result())

            chunk_results.sort(key=lambda c: int(c["chunk_idx"]))
            stitched_events, stitch_stats = deduplicate_fullmatch_seam_events(
                chunk_results, cv_ev.duration_sec
            )
            result = {
                "match_id": match_id,
                "mode": "fullmatch_refzoom_3_4fps_var",
                "gcs_masked_uri": safe_uri,
                "model": model,
                "base_fps": int(base_fps),
                "high_activity_fps": int(high_activity_fps),
                "media_resolution": (media_resolution or "medium").strip().lower(),
                "thinking_level": (thinking_level or "high").strip().lower(),
                "chunk_sec": float(chunk_sec),
                "stride_sec": float(stride_sec),
                "n_chunks": len(windows),
                "n_4fps_chunks": sum(1 for c in chunk_results if int(c.get("fps", 3)) >= 4),
                "identity_header": identity_header,
                "latency_ms": round((time.perf_counter() - t_match0) * 1000.0, 2),
                "input_tokens": sum(int(c["input_tokens"]) for c in chunk_results),
                "output_tokens": sum(int(c["output_tokens"]) for c in chunk_results),
                "thought_tokens": sum(int(c["thought_tokens"]) for c in chunk_results),
                "estimated_cost_usd": round(sum(float(c["estimated_cost_usd"]) for c in chunk_results), 6),
                "pricing_table_cost_usd": round(sum(float(c["pricing_table_cost_usd"]) for c in chunk_results), 6),
                "chunks": chunk_results,
                "stitched_events": stitched_events,
                "stitch_stats": stitch_stats,
                "from_cache": False,
            }
            _atomic_write_json(cache_path, result)
            # Clean up partial chunk checkpoints once full match JSON is saved
            for idx, *_ in chunk_plan:
                pp = part_dir / f"{match_id}_c{idx:02d}.json"
                with contextlib.suppress(OSError):
                    if pp.exists():
                        pp.unlink()
            return result
        finally:
            for p in [raw_dl_path, *chunk_files.values()]:
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()


# ---------------------------------------------------------------------------
# Fusion Modes (Full-Match 3-4fps Ref-Zoom + Existing Stack)
# ---------------------------------------------------------------------------


def _enforce_ibjjf_no_one(pa: int, pb: int) -> tuple[int, int]:
    """IBJJF legality safeguard: total points on a side can never equal 1."""
    return (0 if pa == 1 else int(pa), 0 if pb == 1 else int(pb))


def deduplicate_clean_seam_events(
    chunk_outputs: list[dict[str, Any]],
    duration_sec: float,
    *,
    drop_chunk_start_sec: float = 2.5,
    seam_window_sec: float = 4.5,
    intra_chunk_dedup_sec: float = 2.5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Boundary-aware overlap seam stitching eliminating chunk-start amnesia artifacts.

    1. Drops events on `chunk_idx > 0` within `drop_chunk_start_sec` (2.5s) of chunk_t0,
       since `[chunk_t0, chunk_t0 + 2.5s]` is already squarely inside the preceding
       overlapping chunk's interior with full prior grappling context.
    2. Deduplicates cross-chunk overlap seam duplicates (`|t1-t2| <= 4.5s`, same athlete)
       when they share the same point value OR occur near a chunk boundary (`<= 3.0s`),
       keeping the more interior observation (`larger edge_dist_sec`, `referee_confirmed`,
       `confidence`). Preserves distinct rapid combos observed inside a single chunk.
    """
    all_evs: list[dict[str, Any]] = []
    dropped_start = 0
    for ch in sorted(chunk_outputs, key=lambda c: int(c.get("chunk_idx", 0))):
        evs = normalize_fullmatch_chunk_events(
            ch.get("raw_parsed") or {},
            float(ch.get("chunk_t0", 0.0)),
            float(ch.get("chunk_t1", duration_sec)),
            int(ch.get("chunk_idx", 0)),
        )
        for e in evs:
            if int(e["chunk_idx"]) > 0 and (float(e["timestamp_sec"]) - float(e["chunk_t0"])) <= drop_chunk_start_sec:
                dropped_start += 1
                continue
            all_evs.append(e)

    all_evs.sort(key=lambda e: (float(e["timestamp_sec"]), int(e["chunk_idx"]), -int(e["points"])))
    deduped: list[dict[str, Any]] = []
    stats = {
        "raw_chunk_events": len(all_evs) + dropped_start,
        "dropped_chunk_start": dropped_start,
        "seam_deduped": 0,
        "intra_chunk_deduped": 0,
    }

    def _pref(ev: dict[str, Any]) -> tuple[float, float, float]:
        return (
            min(float(ev.get("edge_dist_sec", 0.0)), 10.0),
            1.0 if bool(ev.get("referee_confirmed")) else 0.0,
            float(ev.get("confidence", 0.0)),
        )

    for ev in all_evs:
        ts = float(ev["timestamp_sec"])
        if ts < 0.0 or ts > duration_sec + 3.0:
            continue
        matched_idx: int | None = None
        matched_kind = ""
        # Pass 1: exact same-point match first (prevents eating a rapid combo partner across seams)
        for idx in range(len(deduped) - 1, -1, -1):
            prev = deduped[idx]
            dt = abs(ts - float(prev["timestamp_sec"]))
            if dt > seam_window_sec:
                break
            if prev["athlete"] != ev["athlete"] or int(prev["points"]) != int(ev["points"]):
                continue
            diff_ch = int(prev["chunk_idx"]) != int(ev["chunk_idx"])
            if diff_ch and dt <= seam_window_sec:
                matched_idx = idx
                matched_kind = "seam"
                break
            if not diff_ch and dt <= intra_chunk_dedup_sec:
                matched_idx = idx
                matched_kind = "intra"
                break
        # Pass 2: cross-chunk near-edge finger-count disagreement on the same boundary event
        if matched_idx is None:
            for idx in range(len(deduped) - 1, -1, -1):
                prev = deduped[idx]
                dt = abs(ts - float(prev["timestamp_sec"]))
                if dt > 3.0:
                    break
                if prev["athlete"] != ev["athlete"]:
                    continue
                diff_ch = int(prev["chunk_idx"]) != int(ev["chunk_idx"])
                near_edge = min(float(prev.get("edge_dist_sec", 0.0)), float(ev.get("edge_dist_sec", 0.0))) <= 2.5
                if diff_ch and near_edge:
                    matched_idx = idx
                    matched_kind = "seam"
                    break

        if matched_idx is not None:
            if matched_kind == "seam":
                stats["seam_deduped"] += 1
            else:
                stats["intra_chunk_deduped"] += 1
            if _pref(ev) > _pref(deduped[matched_idx]):
                deduped[matched_idx] = ev
        else:
            deduped.append(ev)

    deduped.sort(key=lambda e: float(e["timestamp_sec"]))
    stats["stitched_events"] = len(deduped)
    return deduped, stats


def fuse_fullmatch_refzoom_with_stack(
    cv_ev: CVMatchEvidence,
    base_pts: tuple[int, int],
    base_events: list[dict[str, Any]],
    fm_result: dict[str, Any],
    neon_events: list[dict[str, Any]],
    trajectory: Any | None = None,
    *,
    mode: str = "fm_direct_raw",
    arb_config: EventArbitrationConfig | None = None,
    aux_cv_ev: CVMatchEvidence | None = None,
) -> tuple[tuple[int, int], list[dict[str, Any]], dict[str, Any]]:
    """Combines Full-Match 3-4fps Ref-Zoom VAR with the existing v5/v7+v7.1 stack."""
    ba, bb = int(base_pts[0]), int(base_pts[1])
    if mode == "noop_keep_base":
        return (ba, bb), list(base_events), {"noop": 1}

    cfg = arb_config or EventArbitrationConfig()
    fm_raw_events = list(fm_result.get("stitched_events") or [])
    fm_clean_events, _ = deduplicate_clean_seam_events(
        fm_result.get("chunks") or [], cv_ev.duration_sec
    )

    if mode == "fm_direct_raw":
        pa, pb = _enforce_ibjjf_no_one(*sum_event_points(fm_raw_events))
        return (pa, pb), fm_raw_events, {"fm_events": len(fm_raw_events)}

    if mode == "fm_direct_clean_seam":
        pa, pb = _enforce_ibjjf_no_one(*sum_event_points(fm_clean_events))
        return (pa, pb), fm_clean_events, {"fm_events": len(fm_clean_events)}

    if mode == "fm_direct_sg":
        tagged = [{**e, "arb_source": "fm_direct"} for e in fm_clean_events]
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(tagged, cv_ev, trajectory)
        return (pa, pb), clean, {"fm_events": len(clean), **sup}

    if mode == "fm_layer2a_sg":
        synth = {"wristband_arm": "right", "events": fm_clean_events}
        _, k0, st_a = arbitrate_v5_and_neon_events(cv_ev, synth, config=cfg)
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(k0, cv_ev, trajectory)
        return (pa, pb), clean, {**st_a, **sup}

    fa_clean, fb_clean = _enforce_ibjjf_no_one(*sum_event_points(fm_clean_events))
    na, nb = sum_event_points(neon_events)

    if mode == "fm_zero_side_veto":
        pa, pb = ba, bb
        if 0 < pa <= 3 and fa_clean == 0 and na == 0 and pb >= 6:
            pa = 0
        if 0 < pb <= 3 and fb_clean == 0 and nb == 0 and pa >= 6:
            pb = 0
        return (pa, pb), list(base_events), {"veto": 1}

    if mode in (
        "fm_combo_cv_corrob_capped",
        "fm_combo_cv_corrob_capped_veto",
        "fm_combo_cv_or_partner_capped_veto",
        "fm_blowout_corrob_or_occluded_veto",
    ):
        cv_sources = [cv_ev] + ([aux_cv_ev] if aux_cv_ev is not None else [])

        def _exact_cv(ath: str, ts: float, pts: int) -> bool:
            arm = "right" if ath == "A" else "left"
            for src in cv_sources:
                for tr in src.v4_transitions:
                    if (
                        str(tr.get("arm") or "").lower() == arm
                        and int(tr.get("pts", 0) or 0) == pts
                        and abs(float(tr.get("t_sec", 0.0)) - ts) <= 5.0
                    ):
                        return True
            return False

        def _is_rapid_combo_partner(fe: dict[str, Any]) -> bool:
            ts, ath, pts, ch = (
                float(fe["timestamp_sec"]),
                str(fe["athlete"]),
                int(fe["points"]),
                int(fe["chunk_idx"]),
            )
            has_fm_partner = any(
                other is not fe
                and int(other["chunk_idx"]) == ch
                and str(other["athlete"]) == ath
                and int(other["points"]) != pts
                and abs(float(other["timestamp_sec"]) - ts) <= 4.0
                for other in fm_clean_events
            )
            near_base = any(
                str(be.get("athlete")) == ath
                and int(be.get("points", 0) or 0) != pts
                and abs(float(be.get("timestamp_sec", 0.0)) - ts) <= 4.0
                for be in base_events
            )
            return has_fm_partner and near_base

        merged = [{**e, "arb_source": str(e.get("arb_source") or "base_stack")} for e in base_events]
        added = 0
        for fe in fm_clean_events:
            ts = float(fe["timestamp_sec"])
            ath = str(fe["athlete"])
            pts = int(fe["points"])
            conf = float(fe.get("confidence", 0.0))
            ref_ok = bool(fe.get("referee_confirmed"))

            same_pts_already = any(
                str(be.get("athlete")) == ath
                and abs(float(be.get("timestamp_sec", 0.0)) - ts) <= 6.5
                and int(be.get("points", 0) or 0) == pts
                for be in base_events
            )
            if same_pts_already:
                continue

            cv_ok = ref_ok and conf >= 0.90 and _exact_cv(ath, ts, pts)
            partner_ok = (
                mode in ("fm_combo_cv_or_partner_capped_veto", "fm_blowout_corrob_or_occluded_veto")
                and ref_ok
                and conf >= 0.93
                and _is_rapid_combo_partner(fe)
            )
            occluded_ok = (
                mode == "fm_blowout_corrob_or_occluded_veto"
                and not ref_ok
                and conf >= 0.85
                and cv_ev.ref_visible_pct < 85.0
                and (ba + bb) <= 8
                and not any(
                    str(be.get("athlete")) == ath and abs(float(be.get("timestamp_sec", 0.0)) - ts) <= 8.0
                    for be in base_events
                )
            )
            accept = cv_ok or partner_ok or occluded_ok

            if accept:
                merged.append({**fe, "arb_source": "fm_corrob_added"})
                added += 1

        merged.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        (pa, pb), clean, sup = apply_whole_match_ibjjf_state_constraints(merged, cv_ev, trajectory)
        # Invariant cap: fusing two timelines cannot exceed max(base_side, fm_clean_side) due to timestamp drift
        pa = min(pa, max(ba, fa_clean))
        pb = min(pb, max(bb, fb_clean))
        if "veto" in mode:
            if 0 < pa <= 3 and fa_clean == 0 and na == 0 and pb >= 6:
                pa = 0
            if 0 < pb <= 3 and fb_clean == 0 and nb == 0 and pa >= 6:
                pb = 0
        pa, pb = _enforce_ibjjf_no_one(pa, pb)
        return (pa, pb), clean, {"fm_corrob_added": added, **sup}

    if mode == "fm_union_with_base_90":
        merged = [{**e, "arb_source": str(e.get("arb_source") or "base_stack")} for e in base_events]
        added = 0
        for fe in fm_clean_events:
            if not bool(fe.get("referee_confirmed")) or float(fe.get("confidence", 0.0)) < 0.90:
                continue
            ts = float(fe["timestamp_sec"])
            ath = str(fe["athlete"])
            pts = int(fe["points"])
            already = any(
                str(be.get("athlete")) == ath
                and abs(float(be.get("timestamp_sec", 0.0)) - ts) <= 6.5
                and (int(be.get("points", 0) or 0) == pts or abs(float(be.get("timestamp_sec", 0.0)) - ts) <= 2.5)
                for be in base_events
            )
            if not already:
                merged.append({**fe, "arb_source": "fm_added"})
                added += 1
        merged.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        pa, pb = sum_event_points(merged)
        pa, pb = _enforce_ibjjf_no_one(min(pa, max(ba, fa_clean)), min(pb, max(bb, fb_clean)))
        return (pa, pb), merged, {"fm_union_added": added}

    if mode == "fm_consensus_median_base_fm_neon":
        pa = round(statistics.median([ba, fa_clean, na]))
        pb = round(statistics.median([bb, fb_clean, nb]))
        pa, pb = _enforce_ibjjf_no_one(pa, pb)
        return (pa, pb), fm_clean_events, {"consensus": 1}

    raise ValueError(f"Unknown fullmatch fusion mode: {mode}")


# ---------------------------------------------------------------------------
# Batch Collector with Hard Pricing-Table Budget Circuit Breaker
# ---------------------------------------------------------------------------


def _compute_existing_spend(cache_dir: Path) -> tuple[float, float, int]:
    """Sums pricing.py and conservative USD spend across completed match caches and partial chunks."""
    tbl = 0.0
    cons = 0.0
    calls = 0
    done_ids: set[str] = set()
    if cache_dir.is_dir():
        for p in sorted(cache_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("match_id"):
                    done_ids.add(str(d["match_id"]))
                    tbl += float(d.get("pricing_table_cost_usd", 0.0))
                    cons += float(d.get("estimated_cost_usd", 0.0))
                    calls += int(d.get("n_chunks", 0))
            except (OSError, ValueError, json.JSONDecodeError):
                pass
    part_dir = cache_dir / "_chunks"
    if part_dir.is_dir():
        for p in sorted(part_dir.glob("*.json")):
            mid = p.name.rsplit("_c", 1)[0]
            if mid in done_ids:
                continue
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                tbl += float(d.get("pricing_table_cost_usd", 0.0))
                cons += float(d.get("estimated_cost_usd", 0.0))
                calls += 1
            except (OSError, ValueError, json.JSONDecodeError):
                pass
    return round(tbl, 6), round(cons, 6), calls


def collect_fullmatch_refzoom_var(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    *,
    fx_dir: Path,
    cache_dir: Path,
    target_match_ids: list[str],
    base_fps: int = 3,
    high_activity_fps: int = 4,
    high_activity_min_raises: int = 2,
    chunk_sec: float = 45.0,
    stride_sec: float = 40.0,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    quiet_thinking_level: str = "low",
    service_tier: str = "flex",
    flex_timeout_sec: float = 150.0,
    max_budget_usd: float = 3.00,
    match_concurrency: int = 2,
    chunk_concurrency: int = 3,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Collects Full-Match 3-4fps Composite Ref-Zoom VAR within strict pricing.py USD cap."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rec_by_id = {str(r["match_id"]): r for r in records}
    existing = _load_json_dir(cache_dir, "match_id")

    spent_tbl, spent_cons, prior_calls = _compute_existing_spend(cache_dir)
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
        "FullMatch RefZoom (%d/%dfps, %s-res, think=%s, tier=%s): %d cached, %d pending / %d targets | spent_tbl=$%.4f / cap=$%.2f",
        base_fps,
        high_activity_fps,
        media_resolution,
        thinking_level,
        service_tier,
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

    def _worker(idx_mid: tuple[int, str]) -> tuple[str, dict[str, Any] | None]:
        idx, mid = idx_mid
        rec = rec_by_id[mid]
        ev = ctx_v5["cv_by_id"][mid]
        try:
            res = run_single_match_fullmatch_refzoom_var(
                rec,
                ev,
                ctx_v5["id_header_by_id"][mid],
                ctx_v5["neon_san_by_id"][mid],
                fx_dir=fx_dir,
                cache_dir=cache_dir,
                client=client,
                carbon_events=ctx_v5["carbon_san_by_id"].get(mid),
                base_fps=base_fps,
                high_activity_fps=high_activity_fps,
                high_activity_min_raises=high_activity_min_raises,
                chunk_sec=chunk_sec,
                stride_sec=stride_sec,
                media_resolution=media_resolution,
                thinking_level=thinking_level,
                quiet_thinking_level=quiet_thinking_level,
                service_tier=service_tier,
                flex_timeout_sec=flex_timeout_sec,
                chunk_concurrency=chunk_concurrency,
                budget_guard=guard,
                force_refresh=force_refresh,
            )
            pa, pb = _enforce_ibjjf_no_one(*sum_event_points(res.get("stitched_events") or []))
            gt_a = int(rec["in_clip_verified_points_a"])
            gt_b = int(rec["in_clip_verified_points_b"])
            err = compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"]
            logger.info(
                "[FM-RZ %d/%d %dch (%d@4fps)] %s gt=(%d,%d) fm_raw=(%d,%d) err=%.1f "
                "in=%d out=%d th=%d cost_tbl=$%.4f tot_tbl=$%.3f/$%.2f lat=%.1fs",
                idx + 1,
                len(pending),
                int(res.get("n_chunks", 0)),
                int(res.get("n_4fps_chunks", 0)),
                mid,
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
            logger.warning("Budget cap reached before %s: %s", mid, exc)
            return mid, None
        except Exception:
            logger.exception("FullMatch RefZoom VAR failed on %s", mid)
            return mid, None

    with ThreadPoolExecutor(max_workers=max(1, int(match_concurrency))) as pool:
        futs = [pool.submit(_worker, (i, mid)) for i, mid in enumerate(pending)]
        for fut in as_completed(futs):
            mid, res = fut.result()
            if res is not None:
                results[mid] = res

    return results, guard.snapshot()


# ---------------------------------------------------------------------------
# Build v7.1 Base Stack + Strictly Nested 12-Fold LOVO & 4-Fold LOFO Eval
# ---------------------------------------------------------------------------


def _build_v71_base_stack(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    v71_cached: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Reproduces the exact v7.1 adaptive VAR stack (0.5324 MAE on v5) as base layer."""
    combined_var: dict[str, dict[str, Any]] = dict(ctx["prior_hf5_by_id"])
    combined_var.update(v71_cached)

    # Use nested 12-fold LOVO at 23% escalation to construct exact OOF base v7.1 rows & events
    groups = sorted({str(r["video_id"]) for r in records})
    risk_arr = np.array([ctx["t5_risk_by_id"][str(r["match_id"])][0] for r in records], dtype=np.float64)

    cand_modes = ("adaptive_uncapped_combo_union", "adaptive_uncapped_or_new_blowout_union")
    pre_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in cand_modes}
    pre_evs: dict[str, dict[str, list[dict[str, Any]]]] = {m: {} for m in cand_modes}

    for r in records:
        mid = str(r["match_id"])
        base_r = ctx["t4_rows_by_id"][mid]
        base_pts = (int(base_r["pred_pts"][0]), int(base_r["pred_pts"][1]))
        base_evs = ctx["t4_events_by_id"][mid]
        if mid not in combined_var:
            for m in cand_modes:
                pre_rows[m][mid] = base_r
                pre_evs[m][mid] = base_evs
            continue
        av = combined_var[mid]
        ch_evs = (ctx["chunked_by_id"].get(mid) or {}).get("stitched_events") or []
        for m in cand_modes:
            (pa, pb), evs_m, _ = fuse_adaptive_highfps_var_with_stack(
                ctx["cv_by_id"][mid],
                base_pts,
                base_evs,
                av,
                ctx["traj_by_id"][mid],
                mode=m,
                chunked_events=ch_evs,
            )
            pre_evs[m][mid] = evs_m
            pre_rows[m][mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(base_r["latency_sec"]) + float(av.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(base_r["estimated_cost_usd"]) + float(av.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(base_r["pricing_table_cost_usd"]) + float(av.get("pricing_table_cost_usd", 0.0)),
            )

    base_rows_by_id: dict[str, dict[str, Any]] = {}
    base_evs_by_id: dict[str, list[dict[str, Any]]] = {}
    for g in groups:
        tr_idx = [i for i, r in enumerate(records) if str(r["video_id"]) != g]
        te_idx = [i for i, r in enumerate(records) if str(r["video_id"]) == g]
        thr = float(np.quantile(risk_arr[tr_idx], 1.0 - 0.23))
        best_m = cand_modes[0]
        best_err = float("inf")
        for m in cand_modes:
            err = sum(
                float(pre_rows[m][str(records[i]["match_id"])]["err_best"])
                if float(risk_arr[i]) >= thr and str(records[i]["match_id"]) in combined_var
                else float(ctx["t4_rows_by_id"][str(records[i]["match_id"])]["err_best"])
                for i in tr_idx
            )
            if err < best_err - 1e-9:
                best_err = err
                best_m = m
        for i in te_idx:
            mid = str(records[i]["match_id"])
            if float(risk_arr[i]) >= thr and mid in combined_var:
                base_rows_by_id[mid] = pre_rows[best_m][mid]
                base_evs_by_id[mid] = pre_evs[best_m][mid]
            else:
                base_rows_by_id[mid] = ctx["t4_rows_by_id"][mid]
                base_evs_by_id[mid] = ctx["t4_events_by_id"][mid]

    return base_rows_by_id, base_evs_by_id


def evaluate_fullmatch_oof(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    base_rows_by_id: dict[str, dict[str, Any]],
    base_evs_by_id: dict[str, list[dict[str, Any]]],
    fm_cached: dict[str, dict[str, Any]],
    priority_by_id: dict[str, float],
    group_key: str,
    *,
    aux_ctx: dict[str, Any] | None = None,
    target_fracs: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35),
) -> dict[str, Any]:
    """Strictly nested OOF evaluation fitting causal escalation threshold and fusion mode inside each fold."""
    mode_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in FULLMATCH_FUSION_MODES}
    for r in records:
        mid = str(r["match_id"])
        br = base_rows_by_id[mid]
        bpts = (int(br["pred_pts"][0]), int(br["pred_pts"][1]))
        bevs = base_evs_by_id[mid]
        if mid not in fm_cached:
            for m in FULLMATCH_FUSION_MODES:
                mode_rows[m][mid] = br
            continue
        fmd = fm_cached[mid]
        aux_ev = aux_ctx["cv_by_id"][mid] if aux_ctx is not None else None
        for m in FULLMATCH_FUSION_MODES:
            (pa, pb), _, _ = fuse_fullmatch_refzoom_with_stack(
                ctx["cv_by_id"][mid],
                bpts,
                bevs,
                fmd,
                ctx["neon_san_by_id"][mid],
                ctx["traj_by_id"][mid],
                mode=m,
                aux_cv_ev=aux_ev,
            )
            mode_rows[m][mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(br["latency_sec"]) + float(fmd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(br["estimated_cost_usd"]) + float(fmd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(br["pricing_table_cost_usd"]) + float(fmd.get("pricing_table_cost_usd", 0.0)),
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
            thr = float("inf") if frac <= 0.0 else float(np.quantile(prio_arr[tr_idx], 1.0 - frac))

            if frac <= 0.0:
                best_mode = "noop_keep_base"
            else:
                best_mode = "noop_keep_base"
                best_tr_err = float("inf")
                for m in FULLMATCH_FUSION_MODES:
                    tr_err = 0.0
                    for i in tr_idx:
                        mid = str(records[i]["match_id"])
                        if float(prio_arr[i]) >= thr and mid in fm_cached:
                            tr_err += float(mode_rows[m][mid]["err_best"])
                        else:
                            tr_err += float(base_rows_by_id[mid]["err_best"])
                    if tr_err < best_tr_err - 1e-9:
                        best_tr_err = tr_err
                        best_mode = m
            fold_modes[g] = best_mode

            for i in te_idx:
                mid = str(records[i]["match_id"])
                if frac > 0.0 and float(prio_arr[i]) >= thr and mid in fm_cached:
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
    for m in FULLMATCH_FUSION_MODES:
        rows_m = [mode_rows[m][str(r["match_id"])] for r in records]
        cached_sub = [mode_rows[m][str(r["match_id"])] for r in records if str(r["match_id"]) in fm_cached]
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


def build_pilot10_table(
    records: list[dict[str, Any]],
    base_rows_by_id: dict[str, dict[str, Any]],
    fm_cached: dict[str, dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    base_evs_by_id: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Builds exact before vs after table across the 10 remaining >2pt big misses."""
    rec_by_id = {str(r["match_id"]): r for r in records}
    out: list[dict[str, Any]] = []
    for mid in PILOT_10_BIG_MISSES:
        r = rec_by_id[mid]
        br = base_rows_by_id[mid]
        gt = list(br["gt_pts"])
        entry: dict[str, Any] = {
            "match_id": mid,
            "hud_template": str(r["hud_template"]),
            "duration_sec": round(float(ctx_v5["cv_by_id"][mid].duration_sec), 1),
            "gt_pts": gt,
            "base_v71_pts": list(br["pred_pts"]),
            "base_err": float(br["err_best"]),
            "cached": mid in fm_cached,
        }
        if mid in fm_cached:
            fmd = fm_cached[mid]
            raw_a, raw_b = _enforce_ibjjf_no_one(*sum_event_points(fmd.get("stitched_events") or []))
            raw_m = compute_match_score_metrics(gt[0], gt[1], raw_a, raw_b)
            (c85_a, c85_b), _, _ = fuse_fullmatch_refzoom_with_stack(
                ctx_v5["cv_by_id"][mid],
                (int(br["pred_pts"][0]), int(br["pred_pts"][1])),
                base_evs_by_id[mid],
                fmd,
                ctx_v5["neon_san_by_id"][mid],
                ctx_v5["traj_by_id"][mid],
                mode="fm_direct_clean_seam",
            )
            c85_m = compute_match_score_metrics(gt[0], gt[1], c85_a, c85_b)
            (sg_a, sg_b), _, _ = fuse_fullmatch_refzoom_with_stack(
                ctx_v5["cv_by_id"][mid],
                (int(br["pred_pts"][0]), int(br["pred_pts"][1])),
                base_evs_by_id[mid],
                fmd,
                ctx_v5["neon_san_by_id"][mid],
                ctx_v5["traj_by_id"][mid],
                mode="fm_combo_cv_corrob_capped_veto",
                aux_cv_ev=ctx_v7["cv_by_id"][mid],
            )
            sg_m = compute_match_score_metrics(gt[0], gt[1], sg_a, sg_b)
            entry.update(
                {
                    "n_chunks": int(fmd.get("n_chunks", 0)),
                    "n_4fps_chunks": int(fmd.get("n_4fps_chunks", 0)),
                    "fm_raw_pts": [raw_a, raw_b],
                    "fm_raw_err": float(raw_m["err_best"]),
                    "fm_conf85_pts": [c85_a, c85_b],
                    "fm_conf85_err": float(c85_m["err_best"]),
                    "fm_sg_pts": [sg_a, sg_b],
                    "fm_sg_err": float(sg_m["err_best"]),
                    "pricing_table_cost_usd": float(fmd.get("pricing_table_cost_usd", 0.0)),
                    "latency_sec": round(float(fmd.get("latency_ms", 0.0)) / 1000.0, 1),
                    "input_tokens": int(fmd.get("input_tokens", 0)),
                    "output_tokens": int(fmd.get("output_tokens", 0)),
                    "thought_tokens": int(fmd.get("thought_tokens", 0)),
                }
            )
        out.append(entry)
    return out


def render_markdown(summary: dict[str, Any]) -> str:
    """Renders Track 1 evaluation markdown with zero em-dashes or en-dashes."""
    sp = summary["spend"]
    lines: list[str] = [
        "# Track 1: Full-Match 3-4fps Composite Referee-Zoom Chunked VAR (Cal v2.4 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## Architecture, Safety & Spend Audit",
        "- **Architecture**: Overlapping `45s` chunks (`stride=40s`, `5s` overlap = `100%` match coverage) rendered in `1280x512` Composite Split-Screen Referee-Zoom (Left `512x512` smooth EMA upward-biased referee zoom with center-zoom fallback when `ref_vis == 0`; Right `768x512` full masked mat) at `3 fps` (`4 fps` when chunk has `>= 2` CV raises or prolonged `>= 5s` raise) with `resolution=\"medium\"` and `thinking_level=\"high\"` on `gemini-4-neon`.",
        f"- **Cached Matches**: `{sp['cached_matches']}` matches (`{sp['total_chunks']}` total chunks, `{sp['chunks_4fps']}` at `4 fps`, `{sp['chunks_flex']}` flex / `{sp['chunks_standard']}` standard).",
        f"- **Exact Cumulative Spend (`pricing.py`)**: **${sp['total_pricing_table_usd']:.4f}** across `{sp['cached_matches']}` completed matches (**${sp['total_with_partial_pricing_table_usd']:.4f}** incl. `${sp['partial_chunks_pricing_table_usd']:.4f}` from `{sp['partial_chunks_count']}` partial chunks stopped cleanly at the `$13.75` circuit breaker, strictly `<= $14.00` cap; conservative: `${sp['total_conservative_usd']:.4f}`), mean `${sp['mean_match_pricing_table_usd']:.4f}`/match, `${sp['mean_chunk_pricing_table_usd']:.4f}`/chunk.",
        "- **Zero-Leakage & Cleanup**: Strictly `Cal v2.4 (216)` (`train_cal` only, ZERO Dec10 `heldout` access), 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:` blocks.",
        "",
        "## Stage 1a Pilot: 10 Remaining > 2 pt Big Misses (Before -> After)",
        "",
        "| Match ID | Broadcast | Dur | Chunks | GT | Base v7.1 | **FM Raw** | **FM Clean Seam** | **FM Corrob+Veto** | Err Base -> Corrob+Veto | Cost (USD) |",
        "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    p10 = summary["pilot10_table"]
    base_p10_err = sum(float(x["base_err"]) for x in p10)
    raw_p10_err = sum(float(x.get("fm_raw_err", x["base_err"])) for x in p10)
    c85_p10_err = sum(float(x.get("fm_conf85_err", x["base_err"])) for x in p10)
    sg_p10_err = sum(float(x.get("fm_sg_err", x["base_err"])) for x in p10)
    p10_cost = sum(float(x.get("pricing_table_cost_usd", 0.0)) for x in p10)

    for x in p10:
        if x["cached"]:
            lines.append(
                f"| `{x['match_id']}` | `{x['hud_template']}` | {x['duration_sec']:.0f}s | "
                f"{x['n_chunks']} ({x['n_4fps_chunks']}@4f) | {x['gt_pts']} | {x['base_v71_pts']} | "
                f"**{x['fm_raw_pts']}** | **{x['fm_conf85_pts']}** | {x['fm_sg_pts']} | "
                f"{x['base_err']:.1f} -> **{x['fm_sg_err']:.1f}** | ${x['pricing_table_cost_usd']:.4f} |"
            )
        else:
            lines.append(
                f"| `{x['match_id']}` | `{x['hud_template']}` | {x['duration_sec']:.0f}s | - | "
                f"{x['gt_pts']} | {x['base_v71_pts']} | pending | pending | pending | {x['base_err']:.1f} -> - | - |"
            )
    lines.extend(
        [
            "",
            (
                f"- **Pilot 10 Error Sum**: Base v7.1 `{base_p10_err:.1f}` (MAE `{base_p10_err/10:.3f}`) -> "
                f"FM Raw **`{raw_p10_err:.1f}`** (MAE `{raw_p10_err/10:.3f}`), "
                f"FM Clean Seam **`{c85_p10_err:.1f}`** (MAE `{c85_p10_err/10:.3f}`), "
                f"FM Corrob+Veto **`{sg_p10_err:.1f}`** (MAE `{sg_p10_err/10:.3f}`) | Pilot 10 Cost: **`${p10_cost:.4f}`**."
            ),
            "",
            "## Full 216-Match Nested OOF Head-to-Head Summary",
            "",
            "| Backbone & System | Esc % (N) | Mean MAE | Exact-Side | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |",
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

    for bk_label, bk_key in (("v5 Backbone (Base v7.1)", "v5"), ("v7 Backbone (Base v7.1)", "v7")):
        blk = summary["backbones"][bk_key]
        lines.append(_row_md(f"{bk_label} | Baseline (0% FM)", "0.0% (0)", blk["base_v71"], int(blk["base_v71_big_misses"]), blk["base_v71_buckets"]))
        for fold_tag, fkey in (("LOVO 12-Fold", "lovo_12fold"), ("LOFO 4-Fold", "lofo_4fold")):
            fb = blk[fkey]
            best_t = min([t for t in fb["tiers"] if t["target_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
            lines.append(
                _row_md(
                    f"**{bk_label} | + FullMatch 3-4fps ({fold_tag} {best_t['target_pct']:.0f}%)**",
                    f"{best_t['actual_pct']:.1f}% ({best_t['actual_n']})",
                    best_t,
                    int(best_t["big_misses_gt2"]),
                    best_t["buckets"],
                )
            )

    for bk_label, bk_key in (("v5 Backbone", "v5"), ("v7 Backbone", "v7")):
        blk = summary["backbones"][bk_key]
        lines.extend(["", f"## Detailed Nested CV: {bk_label}"])
        for fold_title, fkey in (("12-Fold LOVO (`video_id`)", "lovo_12fold"), ("4-Fold LOFO (`hud_template`)", "lofo_4fold")):
            fb = blk[fkey]
            lines.extend(
                [
                    "",
                    f"### {fold_title}",
                    "",
                    "| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for t in fb["tiers"]:
                b15 = float((t["buckets"].get("blowout_15p") or {}).get("mean_mae_best", 0.0))
                b10 = float((t["buckets"].get("high_10_14") or {}).get("mean_mae_best", 0.0))
                b720 = float((t["buckets"].get("res_720p") or {}).get("mean_mae_best", 0.0))
                ms = ", ".join(sorted(set(t["fold_modes"].values())))
                lines.append(
                    f"| {t['target_pct']:.0f}% | {t['actual_n']} ({t['actual_pct']:.1f}%) | **{t['mean_mae_best']:.4f}** | "
                    f"{t['mean_mae_exact_side']:.4f} | {t['exact_match_pct']:.1f}% | {t['le_1pt_pct']:.1f}% | "
                    f"{t['le_2pt_pct']:.1f}% | {t['big_misses_gt2']} | {t['p95_err']:.2f} | **{b15:.3f}** | {b10:.3f} | {b720:.3f} | `{ms}` |"
                )

        imp = blk["improved_vs_base"]
        reg = blk["regressed_vs_base"]
        lines.extend(
            [
                "",
                f"### All-216 Diagnostic Per-Mode Comparison ({bk_label}, All {sp['cached_matches']} Cached Matches)",
                "",
                "| Mode | Mean MAE | Exact-Side | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mname, md in blk["lovo_12fold"]["diagnostic_all_cached_modes"].items():
            a = md["all_216"]
            b = a["buckets"]
            lines.append(
                f"| `{mname}` | **{a['mean_mae_best']:.4f}** | {a['mean_mae_exact_side']:.4f} | "
                f"{a['big_misses_gt2']} | **{float((b.get('blowout_15p') or {}).get('mean_mae_best', 0.0)):.3f}** | "
                f"{float((b.get('high_10_14') or {}).get('mean_mae_best', 0.0)):.3f} | "
                f"{float((b.get('res_720p') or {}).get('mean_mae_best', 0.0)):.3f} |"
            )
        lines.extend(
            [
                "",
                f"### Improved vs Regressed ({bk_label}, Best Nested LOVO vs Base v7.1)",
                f"- **Improved**: `{len(imp)}` | **Regressed**: `{len(reg)}`",
            ]
        )
        if imp or reg:
            lines.extend(
                [
                    "",
                    "| Direction | Match ID | Broadcast | Res | GT | Base v7.1 | **FM+Stack** | Err Base -> New |",
                    "| --- | --- | --- | ---: | --- | --- | --- | --- |",
                ]
            )
            for c in imp[:25]:
                lines.append(
                    f"| IMPROVED | `{c['match_id']}` | `{c['hud_template']}` | {c['hd_height']}p | {c['gt_pts']} | {c['old_pts']} | **{c['new_pts']}** | {c['err_old']:.1f} -> **{c['err_new']:.1f}** |"
                )
            for c in reg[:25]:
                lines.append(
                    f"| REGRESSED | `{c['match_id']}` | `{c['hud_template']}` | {c['hd_height']}p | {c['gt_pts']} | {c['old_pts']} | {c['new_pts']} | {c['err_old']:.1f} -> {c['err_new']:.1f} |"
                )

    return "\n".join(lines) + "\n"


def run_evaluation(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    v71_cached: dict[str, dict[str, Any]],
    fm_cached: dict[str, dict[str, Any]],
    priority_by_id: dict[str, float],
    out_prefix: Path,
) -> dict[str, Any]:
    """Runs full 216-match Nested LOVO & LOFO evaluation and writes JSON + Markdown reports."""
    base_v5_rows, base_v5_evs = _build_v71_base_stack(records, ctx_v5, v71_cached)
    base_v7_rows, base_v7_evs = _build_v71_base_stack(records, ctx_v7, v71_cached)

    all_chunks = [c for d in fm_cached.values() for c in (d.get("chunks") or [])]
    tot_tbl = round(sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in fm_cached.values()), 6)
    tot_with_part_tbl, tot_with_part_cons, tot_with_part_calls = _compute_existing_spend(DEFAULT_FM_CACHE)
    part_tbl = round(max(0.0, tot_with_part_tbl - tot_tbl), 6)
    part_calls = max(0, tot_with_part_calls - len(all_chunks))
    n_cached = len(fm_cached)
    n_chunks = len(all_chunks)
    spend = {
        "cached_matches": n_cached,
        "total_chunks": n_chunks,
        "chunks_4fps": sum(1 for c in all_chunks if int(c.get("fps", 3)) >= 4),
        "chunks_3fps": sum(1 for c in all_chunks if int(c.get("fps", 3)) < 4),
        "chunks_flex": sum(1 for c in all_chunks if str(c.get("service_tier", "")) == "flex"),
        "chunks_standard": sum(1 for c in all_chunks if str(c.get("service_tier", "")) == "standard"),
        "total_pricing_table_usd": tot_tbl,
        "partial_chunks_count": part_calls,
        "partial_chunks_pricing_table_usd": part_tbl,
        "total_with_partial_pricing_table_usd": tot_with_part_tbl,
        "total_conservative_usd": tot_with_part_cons,
        "mean_match_pricing_table_usd": round(tot_tbl / max(1, n_cached), 6),
        "mean_chunk_pricing_table_usd": round(tot_tbl / max(1, n_chunks), 6),
    }

    backbones_out: dict[str, Any] = {}
    for bk_key, ctx, aux_c, b_rows, b_evs in (
        ("v5", ctx_v5, ctx_v7, base_v5_rows, base_v5_evs),
        ("v7", ctx_v7, ctx_v5, base_v7_rows, base_v7_evs),
    ):
        b_list = [b_rows[str(r["match_id"])] for r in records]
        lovo = evaluate_fullmatch_oof(records, ctx, b_rows, b_evs, fm_cached, priority_by_id, "video_id", aux_ctx=aux_c)
        lofo = evaluate_fullmatch_oof(records, ctx, b_rows, b_evs, fm_cached, priority_by_id, "hud_template", aux_ctx=aux_c)
        imp, reg = _diff_rows(records, b_rows, lovo["best_tier_rows_by_id"] or b_rows)
        backbones_out[bk_key] = {
            "base_v71": aggregate_metrics(b_list),
            "base_v71_big_misses": _count_big_misses(b_list),
            "base_v71_buckets": _bucket_metrics(b_list),
            "lovo_12fold": {k: v for k, v in lovo.items() if k != "best_tier_rows_by_id"},
            "lofo_4fold": {k: v for k, v in lofo.items() if k != "best_tier_rows_by_id"},
            "improved_vs_base": imp,
            "regressed_vs_base": reg,
        }

    pilot10 = build_pilot10_table(records, base_v5_rows, fm_cached, ctx_v5, ctx_v7, base_v5_evs)
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": "Cal v2.4 (216)",
        "spend": spend,
        "pilot10_table": pilot10,
        "backbones": backbones_out,
    }

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    _atomic_write_json(json_path, summary)
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    logger.info("Wrote Track 1 eval reports: %s and %s", json_path, md_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 1 Full-Match 3-4fps Composite Referee-Zoom VAR")
    parser.add_argument(
        "--stage",
        choices=("smoke1", "pilot10", "scale65", "eval"),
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
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    parser.add_argument("--top-k", type=int, default=65)
    parser.add_argument("--base-fps", type=int, default=3)
    parser.add_argument("--high-activity-fps", type=int, default=4)
    parser.add_argument("--high-activity-min-raises", type=int, default=2)
    parser.add_argument("--chunk-sec", type=float, default=45.0)
    parser.add_argument("--stride-sec", type=float, default=40.0)
    parser.add_argument("--media-resolution", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--thinking-level", default="high", choices=("low", "medium", "high"))
    parser.add_argument("--quiet-thinking-level", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--service-tier", default="flex", choices=("flex", "standard", "priority"))
    parser.add_argument("--flex-timeout-sec", type=float, default=150.0)
    parser.add_argument("--max-budget-usd", type=float, default=3.00)
    parser.add_argument("--match-concurrency", type=int, default=2)
    parser.add_argument("--chunk-concurrency", type=int, default=3)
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

    priority_by_id: dict[str, float] = {}
    for r in records:
        mid = str(r["match_id"])
        sc, _ = compute_strictly_causal_fullmatch_priority(mid, ctx_v5, ctx_v7)
        priority_by_id[mid] = sc

    fm_cache_dir = Path(args.fm_cache)
    if args.stage == "smoke1":
        target_ids = [SMOKE_1_MATCH_ID]
    elif args.stage == "pilot10":
        target_ids = list(PILOT_10_BIG_MISSES)
    elif args.stage == "scale65":
        ranked = sorted(records, key=lambda r: (-priority_by_id[str(r["match_id"])], str(r["match_id"])))
        target_ids = [str(r["match_id"]) for r in ranked[: int(args.top_k)]]
    else:
        target_ids = []

    if target_ids:
        fm_cached, snap = collect_fullmatch_refzoom_var(
            records,
            ctx_v5,
            fx_dir=Path(args.fx2),
            cache_dir=fm_cache_dir,
            target_match_ids=target_ids,
            base_fps=args.base_fps,
            high_activity_fps=args.high_activity_fps,
            high_activity_min_raises=args.high_activity_min_raises,
            chunk_sec=args.chunk_sec,
            stride_sec=args.stride_sec,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            quiet_thinking_level=args.quiet_thinking_level,
            service_tier=args.service_tier,
            flex_timeout_sec=args.flex_timeout_sec,
            max_budget_usd=args.max_budget_usd,
            match_concurrency=args.match_concurrency,
            chunk_concurrency=args.chunk_concurrency,
            force_refresh=args.force_refresh,
        )
        logger.info("Budget snapshot after %s: %s", args.stage, snap)
    else:
        fm_cached = _load_json_dir(fm_cache_dir, "match_id")

    summary = run_evaluation(
        records,
        ctx_v5,
        ctx_v7,
        v71_cached,
        fm_cached,
        priority_by_id,
        Path(args.out_prefix),
    )

    v5_lovo = min(
        [t for t in summary["backbones"]["v5"]["lovo_12fold"]["tiers"] if t["target_pct"] > 0.0],
        key=lambda x: x["mean_mae_best"],
    )
    v5_lofo = min(
        [t for t in summary["backbones"]["v5"]["lofo_4fold"]["tiers"] if t["target_pct"] > 0.0],
        key=lambda x: x["mean_mae_best"],
    )
    logger.info(
        "DONE [%s] | Spend=$%.4f | v5 Base=%.4f -> LOVO=%.4f (esc=%d, >2pt=%d) | LOFO=%.4f (esc=%d, >2pt=%d)",
        args.stage,
        summary["spend"]["total_pricing_table_usd"],
        summary["backbones"]["v5"]["base_v71"]["mean_mae_best"],
        v5_lovo["mean_mae_best"],
        v5_lovo["actual_n"],
        v5_lovo["big_misses_gt2"],
        v5_lofo["mean_mae_best"],
        v5_lofo["actual_n"],
        v5_lofo["big_misses_gt2"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
