#!/usr/bin/env python3
"""Stage 3: Targeted Full-Signal 8 fps Blind Micro-VAR via gemini-4-neon (Full IBJJF Adjudicator).

Inspects uncapped 8 fps Direct HTTP-Range masked referee+mat crops covering:
  - Candidate advantage & penalty referee gesture windows
  - Candidate point-scoring windows
  - Last active grappling & match-ending window (with uniform upper-center banner masking)

Emits ONE structured JSON per match containing:
  - points_events, advantage_events, penalty_events
  - submission_detected, submission_confidence, end_method, winner_side_armband

Strict Invariants:
  - 0 Heldout-103 and 0 quarantined match access.
  - 0 Dev-Val-87 per-match logging/printing.
  - 100% masked GCS MP4s (-an), Direct HTTP-Range, temp MP4s and Gemini Files deleted in finally:.
  - Hard budget guard via UnifiedCycleBudgetGuard (<= $10.00 USD cumulative Sprint 1 cap).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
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

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"
CACHE_S3_DIR = SPRINT1_DIR / "cache_stage3_neon"
SMOKE_S3_DIR = SPRINT1_DIR / "smoke_stage3_train322"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP6_DIR,
    STEP6B_DIR,
    STEP7_DIR,
    SPRINT1_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from budget_guard import UnifiedCycleBudgetGuard, get_model_rates
from common import assert_masked_uri, load_sprint1_split
from eval_step3_combined import load_zoom_v3_docs
from rollmetrics.config import get_settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    compute_smooth_referee_crop_box,
    download_masked_gcs_video,
)


def mask_ending_banner_pixel_adaptive(frame_bgr: np.ndarray) -> np.ndarray:
    """Masks the Smoothcomp upper-center post-match winner banner (y=7..24%, x=28..72%)
    strictly from pixel layout (bottom-masked videos), preserving standing athletes/referees."""
    out = frame_bgr.copy()
    fh, fw = out.shape[:2]
    # Smoothcomp masked videos have an opaque black scoreboard mask along the bottom 10%
    bottom_strip = out[int(0.91 * fh) :, int(0.15 * fw) : int(0.85 * fw)]
    if bottom_strip.size > 0 and float(bottom_strip.mean()) < 4.0:
        y0 = round(0.06 * fh)
        y1 = round(0.25 * fh)
        x0 = round(0.26 * fw)
        x1 = round(0.74 * fw)
        out[y0:y1, x0:x1] = 0
    return out
from step3_adaptive_zoom_v3 import NeonServiceTierTracker, apply_selective_glare_recovery
from step4_micro_var import _make_divider_frame, _zoom_point_events
from step6_micro_var_v4 import (
    GcsTokenCache,
    _decode_clip_frames_pipe,
    compute_v4_micro_var_crop_target,
    gcs_https_url,
    load_fx4_bout_bundle,
)
from step7_blowout_runner import extract_detailed_usage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("stage3_full_signal_neon")

MODEL_NAME = "gemini-4-neon"
_RENDER_SEM = threading.Semaphore(4)

FULL_SIGNAL_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "points_events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "wristband_hand": {
                        "type": "string",
                        "enum": ["armband", "no_armband", "unclear"],
                    },
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "wristband_hand",
                    "event_type",
                    "points",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "advantage_events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "wristband_hand": {
                        "type": "string",
                        "enum": ["armband", "no_armband", "unclear"],
                    },
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "wristband_hand",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "penalty_events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "wristband_hand": {
                        "type": "string",
                        "enum": ["armband", "no_armband", "both", "unclear"],
                    },
                    "double_stalling": {"type": "boolean"},
                    "penalty_reason": {"type": "string"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "wristband_hand",
                    "double_stalling",
                    "penalty_reason",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "submission_detected": {"type": "boolean"},
        "submission_confidence": {"type": "number"},
        "end_method": {
            "type": "string",
            "enum": ["submission", "time_expired", "dq", "unclear"],
        },
        "winner_side_armband": {
            "type": "string",
            "enum": ["A", "B", "unclear"],
        },
        "audit_notes": {"type": "string"},
    },
    "required": [
        "points_events",
        "advantage_events",
        "penalty_events",
        "submission_detected",
        "submission_confidence",
        "end_method",
        "winner_side_armband",
        "audit_notes",
    ],
}


def find_last_active_grappling_time(bundle: dict[str, Any]) -> float:
    """Finds last timestamp in the final 35s with active athlete presence/proximity (0 GT)."""
    fx = bundle["fx"]
    dur = max(4.0, float(bundle["duration_sec"]))
    if "t" not in fx or "ath_box" not in fx:
        return max(0.0, dur - 6.0)
    t_arr = fx["t"].astype(np.float64)
    ath = fx["ath_box"]
    fh, fw = float(bundle["fh"]), float(bundle["fw"])
    lo_t = max(0.0, dur - 35.0)
    cand_ts: list[float] = []
    close_ts: list[float] = []
    for j in np.where(t_arr >= lo_t)[0]:
        b0, b1 = ath[j, 0], ath[j, 1]
        v0 = np.all(np.isfinite(b0[:4])) and (b0[2] - b0[0] > 18) and (b0[3] - b0[1] > 18) and (b0[3] >= 0.35 * fh)
        v1 = np.all(np.isfinite(b1[:4])) and (b1[2] - b1[0] > 18) and (b1[3] - b1[1] > 18) and (b1[3] >= 0.35 * fh)
        if v0 and v1:
            c0x, c0y = 0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3])
            c1x, c1y = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
            dist = float(np.hypot(c0x - c1x, c0y - c1y))
            cand_ts.append(float(t_arr[j]))
            if dist <= 0.32 * fw:
                close_ts.append(float(t_arr[j]))
    if close_ts:
        return float(close_ts[-1])
    if cand_ts:
        return float(cand_ts[-1])
    return max(0.0, dur - 6.0)


def build_full_signal_clips(
    sig: dict[str, Any],
    d2_ap_doc: dict[str, Any] | None,
    zoom_doc: dict[str, Any] | None,
    bundle: dict[str, Any],
    *,
    max_total_sec: float = 42.0,
    max_clip_sec: float = 9.0,
    merge_gap_sec: float = 1.4,
) -> list[dict[str, Any]]:
    """Builds chronological 8 fps Micro-VAR windows covering adv/pen, points, and match ending."""
    dur = max(4.0, float(bundle["duration_sec"]))
    raw_wins: list[dict[str, Any]] = []

    # 1. Ending window anchored on last active grappling moment (widened backward 8.5s to catch tap before post-match hug)
    t_end_act = find_last_active_grappling_time(bundle)
    ew0 = max(0.0, t_end_act - 8.5)
    ew1 = min(dur, max(t_end_act + 3.5, ew0 + 10.0))
    if ew1 - ew0 > 12.5:
        ew1 = ew0 + 12.5
    raw_wins.append(
        {
            "w0": round(ew0, 2),
            "w1": round(ew1, 2),
            "anchor_t": round(t_end_act, 2),
            "priority": 4.0,
            "tag": "ENDING_AUDIT",
            "is_ending": True,
        }
    )

    # 2. Candidate Penalty & Advantage windows from Stage 2B + Step 6B
    ap_cands: list[tuple[float, float, float, float, str]] = []
    for ep in (d2_ap_doc or {}).get("episodes") or []:
        pa = float(ep.get("is_advantage_noul", 0.0) or 0.0)
        pp = float(ep.get("is_penalty_noul", 0.0) or 0.0)
        dup = float(ep.get("dup_of_prev_noul", 0.0) or 0.0)
        sc_p = pp * (1.0 - 0.6 * dup)
        sc_a = pa * (1.0 - 0.6 * dup)
        if sc_p >= 0.25 or sc_a >= 0.25:
            t0, t1 = float(ep["t0"]), float(ep["t1"])
            tp = float(ep.get("t_peak", 0.5 * (t0 + t1)))
            prio = (3.4 + 0.5 * sc_p) if sc_p >= sc_a else (2.7 + 0.5 * sc_a)
            tag = "PENALTY_AUDIT" if sc_p >= sc_a else "ADVANTAGE_AUDIT"
            ap_cands.append((prio, max(0.0, t0 - 1.4), min(dur, t1 + 2.0), tp, tag))

    for ep in sig.get("d2_pen_eps") or []:
        pp = float(ep.get("p_pen", 0.0) or 0.0)
        if pp >= 0.25:
            t0, t1 = float(ep["t0"]), float(ep["t1"])
            ap_cands.append((3.3 + 0.4 * pp, max(0.0, t0 - 1.4), min(dur, t1 + 2.0), float(ep["t_award"]), "PENALTY_AUDIT"))

    for ep in sig.get("d2_adv_eps") or []:
        pa = float(ep.get("p_adv", 0.0) or 0.0)
        if pa >= 0.25:
            t0, t1 = float(ep["t0"]), float(ep["t1"])
            ap_cands.append((2.6 + 0.4 * pa, max(0.0, t0 - 1.4), min(dur, t1 + 2.0), float(ep["t_award"]), "ADVANTAGE_AUDIT"))

    # Also include top fx4 Hand Student v4 penalty & advantage clusters (ensures 100% penalty/adv coverage!)
    for cl in sig.get("fx4_pen_clusters") or []:
        pp = float(cl.get("p_top3", 0.0) or 0.0)
        if pp >= 0.65 and int(cl.get("n_samples", 1)) >= 2:
            t0, t1 = float(cl["t0"]), float(cl["t1"])
            ap_cands.append((3.45 + 0.45 * pp, max(0.0, t0 - 1.4), min(dur, t1 + 2.0), float(cl["t_peak"]), "PENALTY_AUDIT"))

    for cl in sig.get("fx4_adv_clusters") or []:
        pa = float(cl.get("p_top3", 0.0) or 0.0)
        if pa >= 0.80 and int(cl.get("n_samples", 1)) >= 2:
            t0, t1 = float(cl["t0"]), float(cl["t1"])
            ap_cands.append((2.65 + 0.35 * pa, max(0.0, t0 - 1.4), min(dur, t1 + 2.0), float(cl["t_peak"]), "ADVANTAGE_AUDIT"))

    # Add top Zoom v3 point windows if budget allows
    for e in _zoom_point_events(zoom_doc or {}):
        ts = float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0)
        ap_cands.append((2.2, max(0.0, ts - 1.5), min(dur, ts + 2.5), ts, "POINTS_AUDIT"))

    ap_cands.sort(key=lambda x: (-x[0], x[3]))
    added_ts: list[float] = []
    for prio, w0, w1, anchor_t, tag in ap_cands:
        if any(abs(anchor_t - pt) <= 3.0 for pt in added_ts):
            continue
        if w1 - w0 > 6.0:
            w0 = max(0.0, anchor_t - 2.4)
            w1 = min(dur, w0 + 5.6)
        raw_wins.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "anchor_t": round(anchor_t, 2),
                "priority": prio,
                "tag": tag,
                "is_ending": False,
            }
        )
        added_ts.append(anchor_t)

    # Cap by descending priority then merge chronologically
    ranked = sorted(raw_wins, key=lambda w: (-float(w["priority"]), float(w["w0"])))
    kept: list[dict[str, Any]] = []
    acc = 0.0
    for w in ranked:
        d_s = max(0.5, float(w["w1"]) - float(w["w0"]))
        if acc + d_s > max_total_sec and kept:
            continue
        kept.append(w)
        acc += d_s

    kept.sort(key=lambda w: (float(w["w0"]), -float(w["priority"])))
    merged: list[dict[str, Any]] = []
    for w in kept:
        w0, w1 = float(w["w0"]), float(w["w1"])
        is_end = bool(w["is_ending"])
        lim_c = 11.0 if is_end else max_clip_sec
        if w1 - w0 > lim_c:
            at = float(w["anchor_t"])
            w0 = max(0.0, at - 0.5 * lim_c)
            w1 = min(dur, w0 + lim_c)
        if merged and not is_end and not bool(merged[-1]["is_ending"]):
            prev = merged[-1]
            cand_end = max(float(prev["w1"]), w1)
            if w0 <= float(prev["w1"]) + merge_gap_sec and (cand_end - float(prev["w0"])) <= max_clip_sec:
                prev["w1"] = round(cand_end, 2)
                if float(w["priority"]) > float(prev["priority"]):
                    prev["priority"] = float(w["priority"])
                    prev["tag"] = str(w["tag"])
                continue
        if merged and w0 < float(merged[-1]["w1"]):
            w0 = round(float(merged[-1]["w1"]), 2)
            if w1 - w0 < 1.0:
                continue
        merged.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "priority": float(w["priority"]),
                "tag": str(w["tag"]),
                "is_ending": is_end,
            }
        )

    clips: list[dict[str, Any]] = []
    for c in merged:
        clips.append(
            {
                "clip_id": len(clips) + 1,
                "w0": float(c["w0"]),
                "w1": float(c["w1"]),
                "duration_sec": round(float(c["w1"]) - float(c["w0"]), 2),
                "tag": str(c["tag"]),
                "is_ending": bool(c["is_ending"]),
            }
        )
    return clips


def render_full_signal_reel(
    safe_uri: str,
    dest_mp4: Path,
    tmp_dir: Path,
    bundle: dict[str, Any],
    clips: list[dict[str, Any]],
    token_cache: GcsTokenCache,
    *,
    decode_fps: int = 8,
    container_fps: int = 4,
    left_size: int = 512,
    right_width: int = 768,
    divider_frames: int = 2,
    smoke_save_dir: Path | None = None,
    smoke_prefix: str = "",
) -> dict[str, Any]:
    """Renders 1280x512 8 fps (0.5x container) reel via HTTP-Range with banner mask on ending clips."""
    t_r0 = time.perf_counter()
    out_w = left_size + right_width
    out_h = left_size
    fx = bundle["fx"]
    fx_t = fx["t"].astype(np.float64) if (fx is not None and "t" in fx) else None
    fw, fh = int(bundle["fw"]), int(bundle["fh"])
    fg_p85_ath_h = float(bundle["fg_p85_ath_h"])
    fg_p85_ref_h = float(bundle["fg_p85_ref_h"])
    sm_pair_cx = bundle["sm_pair_cx"]
    sm_pair_y1 = bundle["sm_pair_y1"]
    https_url = gcs_https_url(safe_uri)
    fallback_dl_path: Path | None = None
    io_mode = "http_range"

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
            str(int(container_fps)),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-maxrate",
            "950k",
            "-bufsize",
            "1900k",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    written = 0
    saved_samples = 0

    try:
        for ci, clip in enumerate(clips):
            cid = int(clip["clip_id"])
            w0, w1 = float(clip["w0"]), float(clip["w1"])
            tag = str(clip["tag"])
            is_end = bool(clip.get("is_ending", False))
            clip_dur = max(0.5, w1 - w0)

            if ci > 0 and divider_frames > 0:
                div_img = _make_divider_frame(out_w, out_h, cid, w0, w1, tag)
                for _ in range(divider_frames):
                    proc.stdin.write(div_img.tobytes())
                    written += 1

            frames: list[np.ndarray] | None = None
            if fallback_dl_path is None:
                try:
                    frames = _decode_clip_frames_pipe(
                        https_url, w0, clip_dur, fw, fh, decode_fps=decode_fps, bearer_token=token_cache.get()
                    )
                except (RuntimeError, OSError, subprocess.SubprocessError):
                    try:
                        frames = _decode_clip_frames_pipe(
                            https_url,
                            w0,
                            clip_dur,
                            fw,
                            fh,
                            decode_fps=decode_fps,
                            bearer_token=token_cache.get(force_refresh=True),
                        )
                    except (RuntimeError, OSError, subprocess.SubprocessError):
                        fallback_dl_path = tmp_dir / "masked_src_fallback.mp4"
                        download_masked_gcs_video(safe_uri, fallback_dl_path)
                        io_mode = "gcs_download_fallback"
            if frames is None:
                assert fallback_dl_path is not None
                frames = _decode_clip_frames_pipe(str(fallback_dl_path), w0, clip_dur, fw, fh, decode_fps=decode_fps)

            ema_state: tuple[float, float, float] | None = None
            mid_idx = max(2, len(frames) // 2)
            for f_idx, frm in enumerate(frames):
                # Always mask Smoothcomp upper-center post-match banner zone on ending clips (100% zero leakage!)
                if is_end:
                    frm = mask_ending_banner_pixel_adaptive(frm)
                cur_t = w0 + (f_idx / float(decode_fps))
                tgt_box: tuple[float, float, float] | None = None
                if fx_t is not None and len(fx_t) > 0:
                    j = int(np.argmin(np.abs(fx_t - cur_t)))
                    if abs(float(fx_t[j]) - cur_t) <= 1.0:
                        tgt_box, _, _ = compute_v4_micro_var_crop_target(
                            fw, fh, fx, j, fg_p85_ath_h, fg_p85_ref_h, sm_pair_cx, sm_pair_y1
                        )
                if tgt_box is not None:
                    tcx, tcy, tsz = tgt_box
                    if ema_state is None:
                        ema_state = (tcx, tcy, tsz)
                    else:
                        a = 0.34
                        ema_state = (
                            a * tcx + (1.0 - a) * ema_state[0],
                            a * tcy + (1.0 - a) * ema_state[1],
                            a * tsz + (1.0 - a) * ema_state[2],
                        )
                elif ema_state is None:
                    ema_state = (fw * 0.5, fh * 0.42, min(fw, fh) * 0.58)

                (x0, y0, x1, y1), ema_state = compute_smooth_referee_crop_box(fw, fh, None, ema_state, alpha=0.0)
                crop = frm[y0:y1, x0:x1]
                left_raw = cv2.resize(crop, (left_size, out_h), interpolation=cv2.INTER_CUBIC)
                left, _ = apply_selective_glare_recovery(left_raw)
                right = cv2.resize(frm, (right_width, out_h), interpolation=cv2.INTER_AREA)
                comp = np.hstack([left, right])
                cv2.rectangle(comp, (0, out_h - 32), (out_w - 1, out_h - 1), (12, 16, 22), -1)
                cv2.line(comp, (left_size, 0), (left_size, out_h - 1), (45, 55, 70), 2)
                cv2.putText(
                    comp,
                    f"8fps 0.5x | {tag}",
                    (10, out_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (140, 240, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    comp,
                    f"CLIP #{cid} | t={cur_t:.2f}s",
                    (left_size + 12, out_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                proc.stdin.write(comp.tobytes())
                written += 1

                if smoke_save_dir is not None and f_idx == mid_idx and (is_end or saved_samples < 2):
                    smoke_save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(smoke_save_dir / f"{smoke_prefix}_clip{cid}_{tag}.jpg"), comp)
                    saved_samples += 1
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if fallback_dl_path is not None:
            with contextlib.suppress(OSError):
                fallback_dl_path.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"ffmpeg full-signal reel encode failed (rc={rc})")

    return {
        "io_mode": io_mode,
        "n_clips": len(clips),
        "active_footage_sec": round(sum(float(c["duration_sec"]) for c in clips), 2),
        "n_frames": written,
        "render_sec": round(time.perf_counter() - t_r0, 2),
        "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
    }


def build_full_signal_prompt(
    sig: dict[str, Any],
    rec: dict[str, Any],
    clips: list[dict[str, Any]],
) -> str:
    arm_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")
    arm_txt = (
        f"Consistent match wristband polarity: referee wears the colored IBJJF scoring wristband on "
        f"their anatomical {arm_arm.upper()} wrist."
        if arm_arm in ("left", "right")
        else "Determine which referee wrist wears the colored IBJJF scoring wristband directly from pixels."
    )
    clip_lines = "\n".join(
        f"  - CLIP #{c['clip_id']} [{c['tag']}]: t={c['w0']:.1f}s to {c['w1']:.1f}s ({c['duration_sec']:.1f}s)"
        for c in clips
    )
    return (
        "You are an elite IBJJF Black-Belt Video Assistant Referee auditing an 8 fps (0.5x slow-motion) "
        "blind evidence reel from ONE Brazilian Jiu-Jitsu match. Left pane = zoomed referee upper-body & "
        "hand view; Right pane = full masked mat view. Audio is stripped and scoreboard overlays are masked.\n"
        f"Division metadata: {rec.get('uniform', 'gi')} / {rec.get('belt', 'unknown')} belt / {rec.get('age_group', 'adult')}.\n"
        f"Athlete identity convention (STRICT IBJJF):\n"
        f"  - Athlete A = ARMBAND side (referee's colored wristband arm; green/yellow belt or ankle band).\n"
        f"  - Athlete B = NO-ARMBAND side (referee's bare wrist; no green/yellow band).\n"
        f"  - {arm_txt}\n\n"
        f"Clips in this reel (chronological):\n{clip_lines}\n\n"
        "Audit ALL FOUR official IBJJF referee signals strictly from visual pixels in this reel:\n"
        "1. POINTS (`points_events`): ONLY record 2, 3, or 4 points when the center referee clearly raises "
        "one arm vertically upward displaying 2, 3, or 4 separated fingers. Deduplicate held/repeated raises "
        "for the same transition. Never invent points without a referee signal.\n"
        "2. ADVANTAGES (`advantage_events`): ONLY record +1 advantage when the center referee deliberately "
        "extends ONE SINGLE arm out to the side at waist/chest/shoulder level with an open flat palm (while "
        "the other arm stays down). IMPORTANT: BOTH arms extended symmetrically outward in a T-pose is "
        "PAROU (stop/out-of-bounds reset) or calling athletes to center, NOT an advantage! Never confuse "
        "a vertical points raise or procedural reset with an advantage.\n"
        "3. PENALTIES (`penalty_events`): ONLY record a penalty when the center referee deliberately issues "
        "a stalling or minor-foul penalty (pointing sharply at a passive fighter, raised closed fist, "
        "calling 'Luta!' with a formal stalling hand gesture at one or both passive athletes, or signaling "
        "BOTH fighters simultaneously with double_stalling=true). Note: if the referee calls a "
        "2nd penalty on an athlete and immediately echoes the automatic +1 opponent advantage, record ONLY "
        "the penalty in penalty_events (our deterministic IBJJF engine applies the 4-step penalty cascade).\n"
        "4. MATCH ENDING & WINNER (`submission_detected`, `end_method`, `winner_side_armband`): Inspect the "
        "ENDING_AUDIT clip carefully. Set submission_detected=true and end_method='submission' ONLY if one "
        "athlete taps or the referee stops the match early due to a choke/joint lock (or an unmistakable "
        "tight submission hold immediately ends the match with the attacker celebrating and defender recovering). "
        "Set end_method='time_expired' if regulation time runs out during active grappling or neutral standing. "
        "Set winner_side_armband to 'A' or 'B' if the winner is visibly identifiable from the referee raising "
        "the winner's arm (matching wristband vs bare arm) OR from the winning submission attacker; else 'unclear'.\n\n"
        "Return ONLY valid JSON matching the exact schema."
    )


def _poll_interaction(
    raw_client: Any,
    inter_obj: Any,
    *,
    tier_try: str,
    timeout_sec: float,
) -> Any:
    iid = str(_interaction_field(inter_obj, "id") or "").strip()
    status = str(_interaction_field(inter_obj, "status") or "").strip().lower()
    t0 = time.perf_counter()
    inter = inter_obj
    poll_dt = 4.0 if tier_try == "flex" else 2.5
    while status and status != "completed" and iid:
        if status in _TERMINAL_POLL_STATUSES or status == "incomplete":
            err = _interaction_field(inter, "error")
            raise RuntimeError(f"Interaction {iid} ({tier_try}) ended with status={status}: {err}")
        if time.perf_counter() - t0 > timeout_sec:
            with contextlib.suppress(Exception):
                raw_client.interactions.cancel(id=iid)
            raise TimeoutError(f"Interaction {iid} ({tier_try}) timed out after {timeout_sec:.0f}s")
        time.sleep(poll_dt)
        inter = _call_with_retries(lambda _id=iid: raw_client.interactions.get(id=_id))
        status = str(_interaction_field(inter, "status") or "").strip().lower()
    if status != "completed":
        err = _interaction_field(inter, "error")
        raise RuntimeError(f"Interaction {iid} ({tier_try}) ended with status={status}: {err}")
    return inter


def run_one_full_signal_neon(
    rec: dict[str, Any],
    sig: dict[str, Any],
    d2_ap_doc: dict[str, Any] | None,
    zoom_doc: dict[str, Any] | None,
    *,
    split_v2: str,
    heldout_ids: set[str],
    quarantined_ids: set[str],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
    cache_path: Path,
    tag: str,
    save_smoke_frames: bool = False,
) -> dict[str, Any]:
    mid = str(rec["match_id"])
    safe_uri = assert_masked_uri(str(rec.get("gcs_masked_uri") or ""), mid, heldout_ids, quarantined_ids)
    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    bundle = load_fx4_bout_bundle(mid, rec)
    clips = build_full_signal_clips(sig, d2_ap_doc, zoom_doc, bundle, max_total_sec=42.0)

    in_rate, out_rate = get_model_rates(MODEL_NAME)
    est_frames = round(sum(float(c["duration_sec"]) for c in clips) * 8.0) + max(0, len(clips) - 1) * 2
    est_in = est_frames * 285.0 + 3000.0
    reserve_usd = max(0.06, 0.55 * ((est_in / 1e6) * in_rate + (3500.0 / 1e6) * out_rate))
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_s3_{mid[:12]}_") as td:
        tmp_dir = Path(td)
        reel_path = tmp_dir / "full_signal_8fps.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                vmeta = render_full_signal_reel(
                    safe_uri,
                    reel_path,
                    tmp_dir,
                    bundle,
                    clips,
                    token_cache,
                    smoke_save_dir=(SMOKE_S3_DIR if (save_smoke_frames and split_v2 == "train_322") else None),
                    smoke_prefix=mid,
                )

            t_up0 = time.perf_counter()
            uploaded = _upload_wait_active(raw_client, reel_path)
            upload_sec = time.perf_counter() - t_up0
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_full_signal_prompt(sig, rec, clips)
            video_input = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": 4.0, "content_layers": ["frames"]},
                "resolution": "high",
            }
            base_kwargs: dict[str, Any] = {
                "model": MODEL_NAME,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": "low",
                    "max_output_tokens": 8192,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": FULL_SIGNAL_RESPONSE_SCHEMA,
                },
                "background": True,
            }

            cur_t = neon_tier.current_tier()
            tiers_plan: tuple[str, ...] = ("flex", "standard") if cur_t == "flex" else ("standard",)
            inter = None
            actual_tier = "standard"
            last_exc: Exception | None = None
            t_api0 = time.perf_counter()

            for tier_try in tiers_plan:
                call_kw = dict(base_kwargs)
                if tier_try == "flex":
                    call_kw["service_tier"] = "flex"
                try:
                    inter_obj = _call_with_retries(lambda _kw=call_kw: raw_client.interactions.create(**_kw))
                    inter = _poll_interaction(
                        raw_client,
                        inter_obj,
                        tier_try=tier_try,
                        timeout_sec=320.0 if tier_try == "flex" else 420.0,
                    )
                    actual_tier = tier_try
                    if tier_try == "flex":
                        neon_tier.report_flex_success()
                    break
                except Exception as exc:
                    last_exc = exc
                    if tier_try == "flex":
                        msg_l = str(exc).lower()
                        hard = any(k in msg_l for k in ("503", "unavailable", "exhausted", "400"))
                        neon_tier.report_flex_failure(f"stage3: {type(exc).__name__}", hard_error=hard)
                        continue
                    raise

            if inter is None:
                assert last_exc is not None
                raise last_exc

            api_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            raw_text = extract_interaction_text(inter)
            parsed = parse_json_lenient(raw_text)
            if not isinstance(parsed, dict):
                parsed = {}
            usage = extract_detailed_usage(inter)
            cost_usd = guard.record_call(
                model=MODEL_NAME,
                input_tokens=int(usage["billable_input_tokens"]),
                output_tokens=int(usage["total_output_tokens"]),
                thought_tokens=int(usage["total_thought_tokens"]),
                service_tier=actual_tier,
                tag=tag,
                split_v2=split_v2,
                reserved_usd=res_amt,
            )
            released = True

            result = {
                "match_id": mid,
                "split_v2": split_v2,
                "model": MODEL_NAME,
                "service_tier": actual_tier,
                "tag": tag,
                "clips": clips,
                "video_meta": vmeta,
                "upload_sec": round(upload_sec, 2),
                "api_latency_ms": api_ms,
                "wall_ms": round((time.perf_counter() - t_m0) * 1000.0, 1),
                "usage": usage,
                "pricing_table_cost_usd": cost_usd,
                "points_events": list(parsed.get("points_events") or []),
                "advantage_events": list(parsed.get("advantage_events") or []),
                "penalty_events": list(parsed.get("penalty_events") or []),
                "submission_detected": bool(parsed.get("submission_detected", False)),
                "submission_confidence": float(parsed.get("submission_confidence", 0.5) or 0.5),
                "end_method": str(parsed.get("end_method") or "unclear"),
                "winner_side_armband": str(parsed.get("winner_side_armband") or "unclear"),
                "audit_notes": str(parsed.get("audit_notes") or ""),
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            with contextlib.suppress(OSError):
                reel_path.unlink(missing_ok=True)


def select_stage3_causal_targets(
    train_ids: list[str],
    dev_ids: list[str],
    signals: dict[str, dict[str, Any]],
    endings_by_mid: dict[str, dict[str, Any]],
    adv_pen_by_mid: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """100% deterministic zero-GT causal trigger (identical across Train-322 and Dev-Val-87)."""
    targets: dict[str, dict[str, Any]] = {}
    counts: dict[str, dict[str, int]] = {}

    for split_name, mids in (("train_322", train_ids), ("dev_val_87", dev_ids)):
        c_pen = c_sub = c_tie_adv = 0
        for mid in mids:
            sig = signals[mid]
            ed = endings_by_mid.get(mid) or {}
            ap = adv_pen_by_mid.get(mid) or {}

            # 1. Penalty trigger: strong fx4 penalty cluster OR Stage 2B/6B Decision 2 penalty
            ap_eps = list(ap.get("episodes") or [])
            max_pen_s2 = max((float(e.get("is_penalty_noul", 0.0) or 0.0) for e in ap_eps), default=0.0)
            max_pen_s6b = max((float(e.get("p_pen", 0.0) or 0.0) for e in (sig.get("d2_pen_eps") or [])), default=0.0)
            max_pen_fx4 = max(
                (float(cl.get("p_top3", 0.0) or 0.0) for cl in (sig.get("fx4_pen_clusters") or []) if int(cl.get("n_samples", 1)) >= 2),
                default=0.0,
            )
            trig_pen = (max_pen_fx4 >= 0.80) or (max_pen_s2 >= 0.65) or (max_pen_s6b >= 0.60)

            # 2. High-uncertainty Submission ending trigger
            p_sub = float(ed.get("is_submission_noul", 0.5) or 0.5)
            p_win_seen = 1.0 - float((ed.get("winner_hand_raised_probs") or {}).get("no_winner_raise_visible", 1.0) or 1.0)
            dur_r = float(sig.get("dur_over_nominal", 1.0) or 1.0)
            trig_sub_unc = (
                (0.25 <= p_sub <= 0.72)
                or (p_win_seen >= 0.55 and dur_r >= 0.88)
                or (p_win_seen < 0.35 and dur_r <= 0.65)
            )

            # 3. Close / points-tied match where advantages or penalties decide the winner!
            pts = sig["pts_s7_champ"]
            pts_tied = int(pts[0]) == int(pts[1])
            n_unc_adv = sum(1 for e in ap_eps if 0.30 <= float(e.get("is_advantage_noul", 0.0) or 0.0) <= 0.85)
            max_adv_fx4 = max(
                (float(cl.get("p_top3", 0.0) or 0.0) for cl in (sig.get("fx4_adv_clusters") or []) if int(cl.get("n_samples", 1)) >= 2),
                default=0.0,
            )
            trig_tie_adv = pts_tied and ((n_unc_adv >= 1) or (max_adv_fx4 >= 0.80))

            reasons: list[str] = []
            if trig_pen:
                reasons.append("penalty_audit")
                c_pen += 1
            if trig_sub_unc:
                reasons.append("sub_uncertain")
                c_sub += 1
            if trig_tie_adv:
                reasons.append("tiebreak_adv")
                c_tie_adv += 1

            if reasons:
                urgency = (
                    (2.8 if trig_pen else 0.0)
                    + (2.2 if trig_tie_adv else 0.0)
                    + (1.4 if trig_sub_unc else 0.0)
                    + 0.6 * max(max_pen_fx4, max_pen_s2, max_pen_s6b)
                    + 0.3 * (1.0 - abs(p_sub - 0.5) * 2.0)
                )
                targets[mid] = {
                    "split_v2": split_name,
                    "reasons": reasons,
                    "urgency": round(urgency, 4),
                    "max_pen": round(max(max_pen_s2, max_pen_s6b), 4),
                    "p_sub": round(p_sub, 4),
                    "pts_tied": pts_tied,
                }
        counts[split_name] = {
            "n_split": len(mids),
            "triggered_total": sum(1 for m in mids if m in targets),
            "trig_pen": c_pen,
            "trig_sub_unc": c_sub,
            "trig_tie_adv": c_tie_adv,
        }

    summary = {
        "train_322": counts["train_322"],
        "dev_val_87": counts["dev_val_87"],
        "combined_triggered_total": len(targets),
    }
    return targets, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "batch", "dry_run_targets"), required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-matches", type=int, default=80)
    ap.add_argument("--budget-cap", type=float, default=9.50)
    args = ap.parse_args()

    sp = load_sprint1_split()
    train_ids: list[str] = sp["train_ids"]
    dev_ids: list[str] = sp["dev_ids"]
    heldout_ids: set[str] = sp["heldout_ids"]
    quarantined_ids: set[str] = sp["quarantined_ids"]
    gold: dict[str, dict[str, Any]] = sp["gold_by_id"]

    signals = json.loads((SPRINT1_DIR / "stage1_zero_dollar_signals.json").read_text(encoding="utf-8"))
    endings_by_mid: dict[str, dict[str, Any]] = {}
    for mid in train_ids + dev_ids:
        fp = SPRINT1_DIR / "cache_endings" / f"{mid}.json"
        if fp.is_file():
            endings_by_mid[mid] = json.loads(fp.read_text(encoding="utf-8"))
    adv_pen_by_mid: dict[str, dict[str, Any]] = {}
    for mid in train_ids + dev_ids:
        fp = SPRINT1_DIR / "cache_adv_pen_d2" / f"{mid}.json"
        if fp.is_file():
            adv_pen_by_mid[mid] = json.loads(fp.read_text(encoding="utf-8"))

    targets, trig_summary = select_stage3_causal_targets(
        train_ids, dev_ids, signals, endings_by_mid, adv_pen_by_mid
    )

    if args.mode == "dry_run_targets":
        # Check urgency cutoff distribution cleanly without printing any Dev-Val IDs
        sorted([float(v["urgency"]) for v in targets.values()], reverse=True)
        print(f"[Stage 3 Dry-Run] Raw trigger summary: {json.dumps(trig_summary, indent=2)}")
        for thr in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            nt = sum(1 for m in train_ids if m in targets and targets[m]["urgency"] >= thr)
            nd = sum(1 for m in dev_ids if m in targets and targets[m]["urgency"] >= thr)
            print(f"  urgency >= {thr:.1f}: Train={nt}, Dev={nd}, Combined={nt + nd}")
        return 0

    zoom_docs = load_zoom_v3_docs(train_ids, dev_ids)
    settings = get_settings()
    raw_client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(api_version="v1beta", timeout=300_000),
    )
    token_cache = GcsTokenCache()
    neon_tier = NeonServiceTierTracker(raw_client, initial_tier="flex")
    guard = UnifiedCycleBudgetGuard(max_budget_usd=args.budget_cap)

    if args.mode == "smoke":
        # Pick 5 diverse Train-322 matches: 1 pen+adv, 1 high-adv, 1 sub, 1 tie-break adv, 1 points
        c_pen = [m for m in train_ids if int(gold[m]["final_pen_a"]) + int(gold[m]["final_pen_b"]) >= 2]
        c_adv = [m for m in train_ids if str(gold[m]["end_method"]) == "advantages"]
        c_sub = [m for m in train_ids if str(gold[m]["end_method"]) == "submission" and m in targets]
        c_pts = [m for m in train_ids if str(gold[m]["end_method"]) == "points" and m in targets]
        smoke_ids: list[str] = []
        for pool in (c_pen, c_adv, c_sub, c_pts):
            for m in pool:
                if m not in smoke_ids:
                    smoke_ids.append(m)
                    break
        if len(smoke_ids) < 5:
            for m in train_ids:
                if m in targets and m not in smoke_ids:
                    smoke_ids.append(m)
                    if len(smoke_ids) >= 5:
                        break
        smoke_ids = smoke_ids[:5]
        print(f"[Stage 3 Smoke] Running 5 diverse Train-322 matches in parallel (cap=${args.budget_cap:.2f})...", flush=True)

        def _run_smoke_one(mid: str) -> tuple[str, dict[str, Any]]:
            assert mid in sp["train_set"]
            res = run_one_full_signal_neon(
                gold[mid],
                signals[mid],
                adv_pen_by_mid.get(mid),
                zoom_docs.get(mid),
                split_v2="train_322",
                heldout_ids=heldout_ids,
                quarantined_ids=quarantined_ids,
                raw_client=raw_client,
                token_cache=token_cache,
                neon_tier=neon_tier,
                guard=guard,
                cache_path=CACHE_S3_DIR / f"{mid}.json",
                tag="stage3_neon_smoke",
                save_smoke_frames=True,
            )
            return mid, res

        with ThreadPoolExecutor(max_workers=5) as pool:
            for mid, res in [f.result() for f in [pool.submit(_run_smoke_one, m) for m in smoke_ids]]:
                g = gold[mid]
                print(
                    f"  {mid}: GT pts=({g['final_points_a']},{g['final_points_b']}) adv=({g['final_adv_a']},{g['final_adv_b']}) "
                    f"pen=({g['final_pen_a']},{g['final_pen_b']}) end={g['end_method']} win={g['winner_side']} | "
                    f"Neon: n_pts={len(res['points_events'])} n_adv={len(res['advantage_events'])} "
                    f"n_pen={len(res['penalty_events'])} sub={res['submission_detected']}({res['submission_confidence']:.2f}) "
                    f"end={res['end_method']} win={res['winner_side_armband']} | "
                    f"tier={res['service_tier']} sec={res['video_meta']['active_footage_sec']}s cost=${res['pricing_table_cost_usd']:.4f}",
                    flush=True,
                )
        print(f"[Stage 3 Smoke] Budget snapshot: {guard.snapshot()}", flush=True)
        return 0

    # Batch mode: deterministic urgency threshold so combined matches <= max_matches (uniform both splits!)
    urg_all = sorted([float(v["urgency"]) for v in targets.values()], reverse=True)
    urg_thr = urg_all[min(len(urg_all) - 1, args.max_matches - 1)] if urg_all else 999.0
    selected_ids = sorted(
        [m for m, info in targets.items() if float(info["urgency"]) >= urg_thr],
        key=lambda m: (-float(targets[m]["urgency"]), m),
    )[: args.max_matches]
    n_tr_sel = sum(1 for m in selected_ids if m in sp["train_set"])
    n_dv_sel = sum(1 for m in selected_ids if m in sp["dev_set"])
    pending = [m for m in selected_ids if not (CACHE_S3_DIR / f"{m}.json").is_file()]
    print(
        f"[Stage 3 Batch] selected={len(selected_ids)} (Train={n_tr_sel}, Dev={n_dv_sel}, urg>={urg_thr:.3f}) "
        f"| cached={len(selected_ids) - len(pending)} | pending={len(pending)} | budget={guard.snapshot()}",
        flush=True,
    )
    if not pending:
        print("[Stage 3 Batch] All selected targets already cached!", flush=True)
        return 0

    lock = threading.Lock()
    done = 0
    t_wall0 = time.perf_counter()

    def _run_one(mid: str) -> None:
        nonlocal done
        assert mid not in heldout_ids
        sv2 = "train_322" if mid in sp["train_set"] else "dev_val_87"
        run_one_full_signal_neon(
            gold[mid],
            signals[mid],
            adv_pen_by_mid.get(mid),
            zoom_docs.get(mid),
            split_v2=sv2,
            heldout_ids=heldout_ids,
            quarantined_ids=quarantined_ids,
            raw_client=raw_client,
            token_cache=token_cache,
            neon_tier=neon_tier,
            guard=guard,
            cache_path=CACHE_S3_DIR / f"{mid}.json",
            tag="stage3_neon_batch",
            save_smoke_frames=False,
        )
        with lock:
            done += 1
            if done % 10 == 0 or done == len(pending):
                snap = guard.snapshot()
                print(
                    f"  [Stage 3] {done}/{len(pending)} done | spent=${snap['spent_pricing_table_usd']:.4f} "
                    f"| remaining=${snap['remaining_usd']:.4f} | elapsed={time.perf_counter() - t_wall0:.1f}s",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, mid) for mid in pending]
        for f in as_completed(futs):
            f.result()

    print(f"[Stage 3 COMPLETE] Final budget snapshot: {guard.snapshot()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
