#!/usr/bin/env python3
"""1-Tap 1080p State-Graph vs OCR Mismatch Auditor for RollMetrics v2.3 calibration bouts.

Reads OOF Temporal Decoder v2 shards and v2.3 calibration ground truth (strictly calibration,
never heldout), ranks the top-50 highest-error bouts, inspects cached fx2 features.npz plus
SoftIBJJFStateGraph beliefs per mismatch event, serves native-resolution JPEG hand filmstrips
and on-demand HTTP 206 Partial Content 1080p masked MP4 streams, and appends 1-tap root-cause
votes to knowledge_base/evals/scoreboard_v2/error_audit_v1.jsonl.

Usage:
  .venv/bin/python scripts/audit_error_bouts.py --host 0.0.0.0 --port 8092
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.temporal_match_decoder import (
    LIFECYCLE_NAMES,
    SoftIBJJFStateGraph,
)

DEFAULT_SHARDS_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/cache_v23_fx2_temporal_v2/shards"
DEFAULT_CAL_JSONL = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
DEFAULT_FEATURE_CACHE_ROOT = REPO_ROOT / "data/runtime/feature_cache/fx2-wide-prox-raise-6fps"
DEFAULT_CLIP_CACHE_DIR = REPO_ROOT / "data/runtime/error_audit_clips"
DEFAULT_AUDIT_OUT = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/error_audit_v1.jsonl"
DEFAULT_PAGE_HTML = Path(__file__).resolve().parent / "audit_error_bouts_page.html"

MAX_RANGE_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB chunk cap for iOS Safari & fast scrubbing
STREAM_IO_CHUNK_BYTES = 64 * 1024
GT_TO_CV_WINDOW_MIN = -16.0  # t_cv - t_gt >= -16.0s (CV fires up to 16s before HUD updates)
GT_TO_CV_WINDOW_MAX = 3.0  # t_cv - t_gt <= +3.0s (CV fires up to 3s after HUD updates)

POINT_KIND_TO_PTS: dict[str, int] = {
    "two_fingers_vertical": 2,
    "three_fingers_vertical": 3,
    "four_fingers_vertical": 4,
}

ROOT_CAUSES: tuple[dict[str, str], ...] = (
    {
        "key": "1",
        "code": "raise_missed_by_cv",
        "label": "CV missed a real score",
        "hint": "Ref clearly signaled points",
    },
    {
        "key": "2",
        "code": "wrong_finger_count",
        "label": "Wrong finger count",
        "hint": "Right time, wrong +2/+3/+4",
    },
    {
        "key": "3",
        "code": "procedural_or_other_mat_fp",
        "label": "Not a score / wrong mat's ref",
        "hint": "Advantage, penalty, wave, or other mat",
    },
    {
        "key": "4",
        "code": "ocr_gt_error_or_lag",
        "label": "Scoreboard / OCR wrong or delayed",
        "hint": "HUD error, reset, or extreme lag",
    },
    {
        "key": "5",
        "code": "ref_missed_or_occluded",
        "label": "Ref off-screen / blocked",
        "hint": "Camera missed or blocked the ref",
    },
    {
        "key": "s",
        "code": "skip",
        "label": "Skip",
        "hint": "Review later",
    },
)
LEGACY_ROOT_CAUSES: frozenset[str] = frozenset({"procedural_or_adv_fp", "other_mat_ref_fp"})
VALID_ROOT_CAUSES: frozenset[str] = frozenset(item["code"] for item in ROOT_CAUSES) | LEGACY_ROOT_CAUSES

SAFE_MATCH_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def classify_family(hud_template: str) -> str:
    """Map raw hud_template to concise family bucket."""
    tpl = (hud_template or "").lower()
    if tpl.startswith("smoothcomp"):
        return "smoothcomp"
    if "ibjjf" in tpl or "cbjj" in tpl:
        return "ibjjf_cbjj"
    return tpl or "other"


def classify_error_type(gt_pts: list[int], cv_pts: list[int]) -> str:
    """Classify bout-level score error direction."""
    gt_total = int(gt_pts[0]) + int(gt_pts[1])
    cv_total = int(cv_pts[0]) + int(cv_pts[1])
    if gt_total == 0 and cv_total > 0:
        return "zero_gt_fp"
    if cv_total > gt_total:
        return "excess"
    if cv_total < gt_total:
        return "deficit"
    return "side_split"


def best_side_breakdown(gt_pts: list[int], cv_pts: list[int]) -> dict[str, int]:
    """Compute aligned deficit and excess points using best side orientation."""
    g0, g1 = int(gt_pts[0]), int(gt_pts[1])
    c0, c1 = int(cv_pts[0]), int(cv_pts[1])
    direct_err = abs(g0 - c0) + abs(g1 - c1)
    swapped_err = abs(g0 - c1) + abs(g1 - c0)
    if swapped_err < direct_err:
        pairs = ((g0, c1), (g1, c0))
    else:
        pairs = ((g0, c0), (g1, c1))
    deficit = sum(max(0, g - c) for g, c in pairs)
    excess = sum(max(0, c - g) for g, c in pairs)
    return {"deficit_pts": deficit, "excess_pts": excess}


def parse_byte_range(
    range_header: str | None,
    file_size: int,
    *,
    max_chunk_bytes: int = MAX_RANGE_CHUNK_BYTES,
) -> tuple[int, int] | None:
    """Parse HTTP Range header into inclusive (start, end) bounded by max_chunk_bytes.

    Returns None when the requested range is unsatisfiable (416).
    """
    if file_size <= 0:
        return None
    if not range_header or not range_header.strip().lower().startswith("bytes="):
        end = min(file_size - 1, max_chunk_bytes - 1)
        return 0, max(0, end)

    spec = range_header.split("=", 1)[1].split(",", 1)[0].strip()
    start_str, sep, end_str = spec.partition("-")
    if not sep:
        return None

    try:
        if not start_str and end_str:
            suffix_len = int(end_str)
            if suffix_len <= 0:
                return None
            start = max(0, file_size - suffix_len)
            requested_end = file_size - 1
        else:
            start = int(start_str) if start_str else 0
            requested_end = int(end_str) if end_str else (file_size - 1)
    except ValueError:
        return None

    if start < 0 or start >= file_size:
        return None
    if requested_end < start:
        return None

    raw_end = min(requested_end, file_size - 1)
    end = min(raw_end, start + max_chunk_bytes - 1)
    return start, max(start, end)


def extract_gt_point_events(cal_row: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract clip-local GT OCR scoring events (pts_delta > 0) from calibration dataset row."""
    gt = cal_row.get("ground_truth") or {}
    raw_events = gt.get("timeline_events") or []
    start_sec = float(cal_row.get("start_sec") or 0.0)
    duration_sec = float(cal_row.get("duration_sec") or 0.0)
    out: list[dict[str, Any]] = []
    for idx, ev in enumerate(raw_events):
        pts_delta = int(ev.get("pts_delta", ev.get("point_delta", 0)) or 0)
        if pts_delta <= 0:
            continue
        if ev.get("match_elapsed_sec") is not None:
            t_local = float(ev["match_elapsed_sec"])
        elif ev.get("video_sec") is not None:
            t_local = float(ev["video_sec"]) - start_sec
        else:
            continue
        if duration_sec > 0:
            t_local = float(np.clip(t_local, 0.0, duration_sec))
        out.append(
            {
                "gt_idx": idx,
                "t_sec": round(t_local, 2),
                "pts": pts_delta,
                "athlete": str(ev.get("athlete") or ev.get("side") or "?"),
                "match_clock_str": str(ev.get("match_clock_str") or ""),
                "score_after": ev.get("score_after") or {},
            }
        )
    out.sort(key=lambda item: (item["t_sec"], item["gt_idx"]))
    return out


def extract_cv_point_events(shard: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract CV predicted point events and non-point context events from a temporal v2 shard."""
    transitions = shard.get("state_transitions") or []
    point_events: list[dict[str, Any]] = []
    non_point_events: list[dict[str, Any]] = []

    for idx, ev in enumerate(shard.get("events") or []):
        kind = str(ev.get("kind") or "")
        t_start = float(ev.get("t_start", 0.0))
        t_end = float(ev.get("t_end", t_start))
        pts = POINT_KIND_TO_PTS.get(kind, 0)
        matched_tr = None
        for tr in transitions:
            if abs(float(tr.get("t_sec", -999.0)) - t_start) <= 0.6:
                if pts > 0 and int(tr.get("pts", 0) or 0) > 0:
                    matched_tr = tr
                    break
                if pts == 0 and int(tr.get("pts", 0) or 0) == 0:
                    matched_tr = tr
                    break

        entry = {
            "cv_idx": idx,
            "t_start": round(t_start, 2),
            "t_end": round(t_end, 2),
            "duration_sec": round(float(ev.get("duration_sec", max(0.0, t_end - t_start))), 2),
            "kind": kind,
            "pts": pts,
            "arm": str(ev.get("arm") or "unknown"),
            "confidence": round(float(ev.get("confidence", 0.0)), 3),
            "rule_article": str(matched_tr.get("rule_article", "")) if matched_tr else "",
            "sg_event_label": str(matched_tr.get("event", "")) if matched_tr else "",
            "sg_to_state": str(matched_tr.get("to_state", "")) if matched_tr else "",
            "sg_stab_sec": round(float(matched_tr.get("stabilization_sec", 0.0)), 2)
            if matched_tr and matched_tr.get("stabilization_sec") is not None
            else None,
        }
        if pts > 0:
            point_events.append(entry)
        else:
            non_point_events.append(entry)

    point_events.sort(key=lambda item: (item["t_start"], item["cv_idx"]))
    non_point_events.sort(key=lambda item: (item["t_start"], item["cv_idx"]))
    return point_events, non_point_events


def match_gt_and_cv_events(
    gt_events: list[dict[str, Any]],
    cv_events: list[dict[str, Any]],
    *,
    win_min: float = GT_TO_CV_WINDOW_MIN,
    win_max: float = GT_TO_CV_WINDOW_MAX,
) -> list[dict[str, Any]]:
    """Match GT OCR jumps with CV scoring events within [-16s, +3s] (t_cv - t_gt).

    Produces a unified chronological timeline of:
      - matched: GT jump paired with a CV event in window (flags pts_mismatch if values differ)
      - missed_gt: GT OCR jump with no CV event within [-16s, +3s]
      - phantom_cv: CV event with no GT OCR jump within [-3s, +16s]
    """
    candidates: list[tuple[int, float, int, int]] = []
    for gi, g in enumerate(gt_events):
        for ci, c in enumerate(cv_events):
            delta = float(c["t_start"]) - float(g["t_sec"])
            if win_min <= delta <= win_max:
                pts_diff = 0 if int(c["pts"]) == int(g["pts"]) else 1
                # Typical OCR HUD lag is ~3.5s after referee signal (delta around -3.5s).
                time_dist = abs(delta - (-3.5))
                candidates.append((pts_diff, time_dist, gi, ci))

    candidates.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    used_gt: set[int] = set()
    used_cv: set[int] = set()
    timeline: list[dict[str, Any]] = []

    for _, _, gi, ci in candidates:
        if gi in used_gt or ci in used_cv:
            continue
        used_gt.add(gi)
        used_cv.add(ci)
        g = gt_events[gi]
        c = cv_events[ci]
        lag_sec = round(float(g["t_sec"]) - float(c["t_start"]), 2)
        pts_mismatch = int(g["pts"]) != int(c["pts"])
        timeline.append(
            {
                "event_id": f"match_gt{g['gt_idx']}_cv{c['cv_idx']}",
                "status": "matched",
                "t_sec": round(float(c["t_start"]), 2),
                "t_end": round(float(c["t_end"]), 2),
                "t_gt": round(float(g["t_sec"]), 2),
                "t_cv": round(float(c["t_start"]), 2),
                "seek_sec": round(max(0.0, float(c["t_start"]) - 2.0), 2),
                "lag_sec": lag_sec,
                "pts_gt": int(g["pts"]),
                "pts_cv": int(c["pts"]),
                "pts_mismatch": pts_mismatch,
                "gt_athlete": g["athlete"],
                "gt_clock": g["match_clock_str"],
                "cv_arm": c["arm"],
                "cv_kind": c["kind"],
                "cv_confidence": c["confidence"],
                "rule_article": c["rule_article"],
                "sg_event_label": c["sg_event_label"],
            }
        )

    for gi, g in enumerate(gt_events):
        if gi in used_gt:
            continue
        timeline.append(
            {
                "event_id": f"missed_gt{g['gt_idx']}",
                "status": "missed_gt",
                "t_sec": round(float(g["t_sec"]), 2),
                "t_end": round(float(g["t_sec"]), 2),
                "t_gt": round(float(g["t_sec"]), 2),
                "t_cv": None,
                "seek_sec": round(max(0.0, float(g["t_sec"]) - 5.0), 2),
                "lag_sec": None,
                "pts_gt": int(g["pts"]),
                "pts_cv": 0,
                "pts_mismatch": False,
                "gt_athlete": g["athlete"],
                "gt_clock": g["match_clock_str"],
                "cv_arm": None,
                "cv_kind": None,
                "cv_confidence": None,
                "rule_article": "",
                "sg_event_label": "",
            }
        )

    for ci, c in enumerate(cv_events):
        if ci in used_cv:
            continue
        timeline.append(
            {
                "event_id": f"phantom_cv{c['cv_idx']}",
                "status": "phantom_cv",
                "t_sec": round(float(c["t_start"]), 2),
                "t_end": round(float(c["t_end"]), 2),
                "t_gt": None,
                "t_cv": round(float(c["t_start"]), 2),
                "seek_sec": round(max(0.0, float(c["t_start"]) - 2.0), 2),
                "lag_sec": None,
                "pts_gt": 0,
                "pts_cv": int(c["pts"]),
                "pts_mismatch": False,
                "gt_athlete": None,
                "gt_clock": "",
                "cv_arm": c["arm"],
                "cv_kind": c["kind"],
                "cv_confidence": c["confidence"],
                "rule_article": c["rule_article"],
                "sg_event_label": c["sg_event_label"],
            }
        )

    timeline.sort(key=lambda item: (item["t_sec"], item["event_id"]))
    return timeline


def loop_window_for_event(t_sec: float, duration_sec: float) -> tuple[float, float]:
    """Compute crisp 8-second loop bounds [max(0, t - 6), min(dur, t + 2)]."""
    t = max(0.0, float(t_sec))
    dur = max(0.0, float(duration_sec))
    start = max(0.0, t - 6.0)
    end = t + 2.0
    if dur > 0.0:
        end = min(dur, max(end, start + 4.0))
        if end <= start:
            start = max(0.0, dur - 8.0)
            end = dur
    return round(start, 2), round(end, 2)


def build_event_question(ev: dict[str, Any]) -> str:
    """Return one plain-English question for a single mismatch event."""
    status = str(ev.get("status") or "")
    pts_gt = int(ev.get("pts_gt") or 0)
    pts_cv = int(ev.get("pts_cv") or 0)
    if status == "missed_gt":
        return f"OCR scoreboard jumped +{pts_gt} pts here, and CV missed it. What do you see in this 8-second loop?"
    if status == "phantom_cv":
        return f"CV called +{pts_cv} pts here, and the scoreboard did not change. What do you see in this 8-second loop?"
    if status == "matched" and ev.get("pts_mismatch"):
        return f"OCR says +{pts_gt} pts here, CV called +{pts_cv} pts. Which is right in this 8-second loop?"
    return "OCR final score and CV prediction disagree here. What do you see in this 8-second loop?"


def resolve_feature_npz(feature_cache_root: Path, match_id: str) -> tuple[Path | None, str]:
    """Locate cached features.npz preferring hudmask_v2 then hudmask_v1."""
    for mask_dir in ("hudmask_v2", "hudmask_v1"):
        candidate = feature_cache_root / mask_dir / match_id / "features.npz"
        if candidate.is_file():
            return candidate, mask_dir
    return None, "missing"


def _arm_label(arm_val: int) -> str:
    return "right" if int(arm_val) == 1 else "left"


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return round(f, 3) if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def inspect_bout_diagnostics(
    npz_path: Path | None,
    match_id: str,
    timeline: list[dict[str, Any]],
    *,
    max_crops_per_event: int = 8,
) -> list[dict[str, Any]]:
    """Enrich timeline events with features.npz metrics, SoftIBJJFStateGraph beliefs, and crop refs."""
    if npz_path is None or not npz_path.is_file():
        enriched = []
        for ev in timeline:
            item = dict(ev)
            item["diag"] = {
                "has_features": False,
                "ref_visible_pct": None,
                "ref_visible_at_t": None,
                "r_hits": 0,
                "r_strict_hits": 0,
                "dr_hits": 0,
                "p_points_max": None,
                "p_points_mean": None,
                "p_adv_max": None,
                "p_pen_max": None,
                "p_2": None,
                "p_3": None,
                "p_4": None,
                "sg_state": "UNKNOWN",
                "sg_lifecycle": "UNKNOWN",
                "stabilizing_sec": 0.0,
                "max_stab_sec": 0.0,
                "stalling_sec": 0.0,
                "crops": [],
            }
            enriched.append(item)
        return enriched

    with np.load(npz_path, allow_pickle=True) as z:
        meta_raw = z["meta_json"] if "meta_json" in z.files else None
        meta = json.loads(bytes(meta_raw.tolist()).decode("utf-8")) if meta_raw is not None else {}
        frame_hw = tuple(meta.get("frame_hw") or (1080, 1920))
        fps = float(meta.get("fps") or 6.0)

        t_arr = np.asarray(z["t"], dtype=np.float64)
        ref_has_kp = np.asarray(z["ref_has_kp"], dtype=bool)
        r_frame = np.asarray(z["r_frame"], dtype=np.int32) if "r_frame" in z.files else np.zeros(0, np.int32)
        r_arm = np.asarray(z["r_arm"], dtype=np.int8) if "r_arm" in z.files else np.zeros(0, np.int8)
        r_strict = np.asarray(z["r_strict"], dtype=bool) if "r_strict" in z.files else np.zeros(0, bool)
        r_tile_ok = np.asarray(z["r_tile_ok"], dtype=bool) if "r_tile_ok" in z.files else np.zeros(0, bool)
        r_ps = np.asarray(z["r_ps"], dtype=np.float32) if "r_ps" in z.files else np.zeros((0, 5), np.float32)
        r_pv = np.asarray(z["r_pv"], dtype=np.float32) if "r_pv" in z.files else np.zeros((0, 3), np.float32)
        r_crop_off = np.asarray(z["r_crop_off"], dtype=np.int64) if "r_crop_off" in z.files else np.zeros(1, np.int64)

        dr_t = np.asarray(z["dr_t"], dtype=np.float64) if "dr_t" in z.files else np.zeros(0, np.float64)
        dr_arm = np.asarray(z["dr_arm"], dtype=np.int8) if "dr_arm" in z.files else np.zeros(0, np.int8)
        dr_tile_ok = np.asarray(z["dr_tile_ok"], dtype=bool) if "dr_tile_ok" in z.files else np.zeros(0, bool)
        dr_ps = np.asarray(z["dr_ps"], dtype=np.float32) if "dr_ps" in z.files else np.zeros((0, 5), np.float32)
        dr_pv = np.asarray(z["dr_pv"], dtype=np.float32) if "dr_pv" in z.files else np.zeros((0, 3), np.float32)
        dr_crop_off = (
            np.asarray(z["dr_crop_off"], dtype=np.int64) if "dr_crop_off" in z.files else np.zeros(1, np.int64)
        )

        sg_arrays = {
            "t": t_arr,
            "ath_box": np.asarray(z["ath_box"], dtype=np.float32),
            "ath_kp": np.asarray(z["ath_kp"], dtype=np.float32),
            "ath_sc": np.asarray(z["ath_sc"], dtype=np.float32),
            "ath_has_pose": np.asarray(z["ath_has_pose"], dtype=bool),
            "sam_used": np.asarray(z["sam_used"], dtype=bool),
            "ref_kp": np.asarray(z["ref_kp"], dtype=np.float32),
            "ref_crop": np.asarray(z["ref_crop"], dtype=np.int32),
            "ref_has_kp": ref_has_kp,
            "r_frame": r_frame,
            "r_ps": r_ps,
            "r_tile_ok": r_tile_ok,
            "r_arm": r_arm,
            "r_strict": r_strict,
            "r_pv": r_pv,
        }

    sg = SoftIBJJFStateGraph.run_on_arrays(sg_arrays, frame_hw, fps=fps)
    r_times = (
        t_arr[np.clip(r_frame, 0, max(0, len(t_arr) - 1))]
        if len(r_frame) > 0 and len(t_arr) > 0
        else np.zeros(0, dtype=np.float64)
    )

    enriched: list[dict[str, Any]] = []
    for ev in timeline:
        status = ev["status"]
        if status == "missed_gt":
            win_lo = float(ev["t_sec"]) - 14.0
            win_hi = float(ev["t_sec"]) + 2.0
            anchor_t = max(0.0, float(ev["t_sec"]) - 3.5)
        else:
            win_lo = float(ev["t_sec"]) - 2.0
            win_hi = float(ev.get("t_end", ev["t_sec"])) + 2.5
            anchor_t = float(ev["t_sec"])

        if len(t_arr) > 0:
            i0 = int(np.searchsorted(t_arr, win_lo, side="left"))
            i1 = int(np.searchsorted(t_arr, win_hi, side="right"))
            i0_c = max(0, min(i0, len(t_arr) - 1))
            i1_c = max(i0_c + 1, min(i1, len(t_arr)))
            ref_vis_pct = round(100.0 * float(np.mean(ref_has_kp[i0_c:i1_c])), 1)

            k_anchor = int(np.clip(np.searchsorted(t_arr, anchor_t, side="left"), 0, len(t_arr) - 1))
            ref_vis_at_t = bool(ref_has_kp[k_anchor])
            sg_state = sg.dominant_position_at(k_anchor)
            sg_lifecycle = (
                LIFECYCLE_NAMES[int(np.argmax(sg.lifecycle[k_anchor]))]
                if len(sg.lifecycle) > k_anchor
                else "ACTIVE"
            )
            stab_at_t = round(float(sg.stab_sec[k_anchor]), 2) if len(sg.stab_sec) > k_anchor else 0.0
            stall_at_t = round(float(sg.stalling_sec[k_anchor]), 1) if len(sg.stalling_sec) > k_anchor else 0.0

            s0 = int(np.searchsorted(t_arr, max(0.0, anchor_t - 4.0), side="left"))
            s1 = int(np.searchsorted(t_arr, anchor_t + 1.5, side="right"))
            s0_c = max(0, min(s0, len(t_arr) - 1))
            s1_c = max(s0_c + 1, min(s1, len(t_arr)))
            max_stab = round(float(np.max(sg.stab_sec[s0_c:s1_c])), 2) if len(sg.stab_sec) > 0 else 0.0
        else:
            ref_vis_pct = 0.0
            ref_vis_at_t = False
            sg_state = "UNKNOWN"
            sg_lifecycle = "UNKNOWN"
            stab_at_t = 0.0
            stall_at_t = 0.0
            max_stab = 0.0

        r_idx_in = np.where((r_times >= win_lo) & (r_times <= win_hi))[0] if len(r_times) > 0 else np.zeros(0, int)
        dr_idx_in = np.where((dr_t >= win_lo) & (dr_t <= win_hi))[0] if len(dr_t) > 0 else np.zeros(0, int)

        r_hits = len(r_idx_in)
        r_strict_hits = int(np.sum(r_strict[r_idx_in])) if r_hits > 0 else 0
        dr_hits = len(dr_idx_in)

        ps_rows: list[np.ndarray] = []
        pv_rows: list[np.ndarray] = []
        crop_candidates: list[dict[str, Any]] = []

        for ri in r_idx_in.tolist():
            ok = bool(r_tile_ok[ri]) and np.all(np.isfinite(r_ps[ri]))
            p_pts = float(r_ps[ri, 0]) if ok else 0.0
            pv_row = r_pv[ri] if ok and np.all(np.isfinite(r_pv[ri])) else None
            if ok:
                ps_rows.append(r_ps[ri])
                if pv_row is not None:
                    pv_rows.append(pv_row)
            has_jpeg = (ri + 1) < len(r_crop_off) and int(r_crop_off[ri + 1] - r_crop_off[ri]) > 32
            if has_jpeg:
                crop_candidates.append(
                    {
                        "source": "r",
                        "idx": int(ri),
                        "t": round(float(r_times[ri]), 2),
                        "arm": _arm_label(int(r_arm[ri])),
                        "strict": bool(r_strict[ri]),
                        "p_points": round(p_pts, 3) if ok else None,
                        "p_2": _safe_float(pv_row[0]) if pv_row is not None else None,
                        "p_3": _safe_float(pv_row[1]) if pv_row is not None else None,
                        "p_4": _safe_float(pv_row[2]) if pv_row is not None else None,
                        "score_rank": (1 if bool(r_strict[ri]) else 0, p_pts),
                        "url": f"/api/crop/{match_id}/r/{int(ri)}",
                    }
                )

        for di in dr_idx_in.tolist():
            ok = bool(dr_tile_ok[di]) and np.all(np.isfinite(dr_ps[di]))
            p_pts = float(dr_ps[di, 0]) if ok else 0.0
            pv_row = dr_pv[di] if ok and np.all(np.isfinite(dr_pv[di])) else None
            if ok:
                ps_rows.append(dr_ps[di])
                if pv_row is not None:
                    pv_rows.append(pv_row)
            has_jpeg = (di + 1) < len(dr_crop_off) and int(dr_crop_off[di + 1] - dr_crop_off[di]) > 32
            if has_jpeg:
                crop_candidates.append(
                    {
                        "source": "dr",
                        "idx": int(di),
                        "t": round(float(dr_t[di]), 2),
                        "arm": _arm_label(int(dr_arm[di])),
                        "strict": False,
                        "p_points": round(p_pts, 3) if ok else None,
                        "p_2": _safe_float(pv_row[0]) if pv_row is not None else None,
                        "p_3": _safe_float(pv_row[1]) if pv_row is not None else None,
                        "p_4": _safe_float(pv_row[2]) if pv_row is not None else None,
                        "score_rank": (0, p_pts),
                        "url": f"/api/crop/{match_id}/dr/{int(di)}",
                    }
                )

        # Select top informative crops then sort chronologically for filmstrip readability
        crop_candidates.sort(key=lambda c: (-c["score_rank"][0], -c["score_rank"][1], c["t"]))
        selected_crops = crop_candidates[:max_crops_per_event]
        selected_crops.sort(key=lambda c: (c["t"], c["source"], c["idx"]))
        for c in selected_crops:
            c.pop("score_rank", None)

        if ps_rows:
            ps_mat = np.stack(ps_rows, axis=0)
            best_i = int(np.argmax(ps_mat[:, 0]))
            p_points_max = round(float(ps_mat[best_i, 0]), 3)
            p_points_mean = round(float(np.mean(ps_mat[:, 0])), 3)
            p_adv_max = round(float(np.max(ps_mat[:, 1])), 3)
            p_pen_max = round(float(np.max(ps_mat[:, 2])), 3)
        else:
            p_points_max = None
            p_points_mean = None
            p_adv_max = None
            p_pen_max = None

        if pv_rows:
            pv_mat = np.stack(pv_rows, axis=0)
            weights = np.asarray([max(0.05, float(r[0])) for r in ps_rows[: len(pv_rows)]], dtype=np.float32)
            w_mean = np.average(pv_mat, axis=0, weights=weights)
            p_2 = round(float(w_mean[0]), 3)
            p_3 = round(float(w_mean[1]), 3)
            p_4 = round(float(w_mean[2]), 3)
        else:
            p_2 = p_3 = p_4 = None

        item = dict(ev)
        item["diag"] = {
            "has_features": True,
            "window": [round(max(0.0, win_lo), 1), round(max(0.0, win_hi), 1)],
            "ref_visible_pct": ref_vis_pct,
            "ref_visible_at_t": ref_vis_at_t,
            "r_hits": r_hits,
            "r_strict_hits": r_strict_hits,
            "dr_hits": dr_hits,
            "p_points_max": p_points_max,
            "p_points_mean": p_points_mean,
            "p_adv_max": p_adv_max,
            "p_pen_max": p_pen_max,
            "p_2": p_2,
            "p_3": p_3,
            "p_4": p_4,
            "sg_state": sg_state,
            "sg_lifecycle": sg_lifecycle,
            "stabilizing_sec": stab_at_t,
            "max_stab_sec": max_stab,
            "stalling_sec": stall_at_t,
            "crops": selected_crops,
        }
        enriched.append(item)

    return enriched


def read_crop_jpeg(npz_path: Path, source: str, idx: int) -> bytes | None:
    """Read raw native-resolution JPEG bytes for one r or dr crop index from features.npz."""
    if not npz_path.is_file() or idx < 0:
        return None
    off_key = "r_crop_off" if source == "r" else "dr_crop_off"
    blob_key = "r_crop_jpeg" if source == "r" else "dr_crop_jpeg"
    with np.load(npz_path, allow_pickle=True) as z:
        if off_key not in z.files or blob_key not in z.files:
            return None
        off = z[off_key]
        if idx + 1 >= len(off):
            return None
        lo = int(off[idx])
        hi = int(off[idx + 1])
        if hi <= lo:
            return None
        blob = z[blob_key]
        return bytes(blob[lo:hi].tobytes())


class ErrorAuditStore:
    """In-memory manifest + lazy feature diagnostics + append-only vote store + on-demand GCS clip cache."""

    def __init__(
        self,
        *,
        shards_dir: Path = DEFAULT_SHARDS_DIR,
        cal_jsonl: Path = DEFAULT_CAL_JSONL,
        feature_cache_root: Path = DEFAULT_FEATURE_CACHE_ROOT,
        clip_cache_dir: Path = DEFAULT_CLIP_CACHE_DIR,
        audit_out: Path = DEFAULT_AUDIT_OUT,
        top_k: int = 50,
        gcs_downloader: Callable[[str, Path], None] | None = None,
    ) -> None:
        if "heldout" in Path(cal_jsonl).name.lower():
            raise ValueError("Refusing to load heldout dataset; strictly calibration split only.")

        self.shards_dir = Path(shards_dir)
        self.cal_jsonl = Path(cal_jsonl)
        self.feature_cache_root = Path(feature_cache_root)
        self.clip_cache_dir = Path(clip_cache_dir)
        self.audit_out = Path(audit_out)
        self.top_k = max(1, int(top_k))
        self._gcs_downloader = gcs_downloader or self._default_gcs_download

        self._vote_lock = threading.Lock()
        self._diag_lock = threading.Lock()
        self._diag_cache: dict[str, dict[str, Any]] = {}
        self._dl_locks_guard = threading.Lock()
        self._dl_locks: dict[str, threading.Lock] = {}
        self._dl_status: dict[str, dict[str, Any]] = {}

        self.bouts: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        cal_rows: dict[str, dict[str, Any]] = {}
        if self.cal_jsonl.is_file():
            for line in self.cal_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") != "calibration":
                    continue
                mid = str(row.get("match_id") or "")
                if mid:
                    cal_rows[mid] = row

        ranked: list[dict[str, Any]] = []
        if self.shards_dir.is_dir():
            for shard_path in sorted(self.shards_dir.glob("*.json")):
                shard = json.loads(shard_path.read_text(encoding="utf-8"))
                mid = str(shard.get("match_id") or shard_path.stem)
                cal_row = cal_rows.get(mid)
                if cal_row is None:
                    continue

                gt_pts = [int(shard["gt_pts"][0]), int(shard["gt_pts"][1])]
                cv_pts = [int(shard["cv_pts"][0]), int(shard["cv_pts"][1])]
                gt_total = gt_pts[0] + gt_pts[1]
                cv_total = cv_pts[0] + cv_pts[1]
                net_delta = cv_total - gt_total
                mae = round(float(shard.get("pts_mae_best_side", 0.0)), 2)
                hud_template = str(shard.get("hud_template") or cal_row.get("hud_template") or "unknown")
                family = classify_family(hud_template)
                error_type = classify_error_type(gt_pts, cv_pts)
                side_bd = best_side_breakdown(gt_pts, cv_pts)

                gt_events = extract_gt_point_events(cal_row)
                cv_events, non_point_events = extract_cv_point_events(shard)
                timeline = match_gt_and_cv_events(gt_events, cv_events)

                n_missed = sum(1 for e in timeline if e["status"] == "missed_gt")
                n_phantom = sum(1 for e in timeline if e["status"] == "phantom_cv")
                n_matched = sum(1 for e in timeline if e["status"] == "matched")
                n_pts_mismatch = sum(1 for e in timeline if e["status"] == "matched" and e["pts_mismatch"])
                npz_path, mask_dir = resolve_feature_npz(self.feature_cache_root, mid)

                ranked.append(
                    {
                        "match_id": mid,
                        "video_id": str(shard.get("video_id") or cal_row.get("video_id") or ""),
                        "event_name": str(cal_row.get("event_name") or ""),
                        "athlete_a": str(cal_row.get("athlete_a") or "Athlete A"),
                        "athlete_b": str(cal_row.get("athlete_b") or "Athlete B"),
                        "belt": str(cal_row.get("belt") or ""),
                        "uniform": str(shard.get("uniform") or cal_row.get("uniform") or ""),
                        "hud_template": hud_template,
                        "family": family,
                        "mask_version": str(cal_row.get("mask_version") or mask_dir),
                        "feature_mask_dir": mask_dir,
                        "npz_path": str(npz_path) if npz_path else None,
                        "gcs_masked_uri": str(cal_row.get("gcs_masked_uri") or ""),
                        "duration_sec": round(float(shard.get("duration_sec") or cal_row.get("duration_sec") or 0.0), 1),
                        "gt_pts": gt_pts,
                        "cv_pts": cv_pts,
                        "cv_adv": [int(x) for x in (shard.get("cv_adv") or [0, 0])],
                        "cv_pen": [int(x) for x in (shard.get("cv_pen") or [0, 0])],
                        "gt_total": gt_total,
                        "cv_total": cv_total,
                        "net_delta": net_delta,
                        "deficit_pts": side_bd["deficit_pts"],
                        "excess_pts": side_bd["excess_pts"],
                        "mae": mae,
                        "error_type": error_type,
                        "ref_visible_pct": round(float(shard.get("ref_visible_pct", 0.0)), 1),
                        "temporal_decoder": shard.get("temporal_decoder") or {},
                        "n_missed": n_missed,
                        "n_phantom": n_phantom,
                        "n_matched": n_matched,
                        "n_pts_mismatch": n_pts_mismatch,
                        "n_mismatches": n_missed + n_phantom + n_pts_mismatch,
                        "raw_timeline": timeline,
                        "non_point_events": non_point_events,
                    }
                )

        ranked.sort(key=lambda b: (-b["mae"], -abs(b["net_delta"]), b["match_id"]))
        top_bouts = ranked[: self.top_k]
        for rank_idx, bout in enumerate(top_bouts, start=1):
            bout["rank"] = rank_idx
        self.bouts = top_bouts
        self.by_id = {b["match_id"]: b for b in top_bouts}

    def _read_votes_raw(self) -> list[dict[str, Any]]:
        if not self.audit_out.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.audit_out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def latest_votes_map(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Deduplicated latest vote per (match_id, event_id); supports append-only undo entries."""
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in self._read_votes_raw():
            mid = str(row.get("match_id") or "")
            eid = str(row.get("event_id") or "__bout__")
            if not mid:
                continue
            if row.get("action") == "undo":
                latest.pop((mid, eid), None)
            elif row.get("root_cause") in VALID_ROOT_CAUSES:
                latest[(mid, eid)] = row
        return latest

    def votes_for_bout(self, match_id: str) -> dict[str, dict[str, Any]]:
        latest = self.latest_votes_map()
        return {eid: row for (mid, eid), row in latest.items() if mid == match_id}

    def bout_matches_tab(self, bout: dict[str, Any], tab: str) -> bool:
        t = (tab or "all").lower()
        if t in ("all", "top50"):
            return True
        if t == "deficit":
            return bout["cv_total"] < bout["gt_total"]
        if t in ("over_count", "excess", "zero_gt_fp"):
            return bout["cv_total"] > bout["gt_total"] or (bout["gt_total"] == 0 and bout["cv_total"] > 0)
        if t == "smoothcomp":
            return bout["family"] == "smoothcomp"
        if t in ("ibjjf_cbjj", "ibjjf"):
            return bout["family"] == "ibjjf_cbjj"
        return True

    def get_queue(self, tab: str = "all", include_done: bool = True) -> dict[str, Any]:
        latest = self.latest_votes_map()
        votes_by_bout: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for (mid, eid), row in latest.items():
            votes_by_bout[mid][eid] = row

        tab_counts = {
            "all": len(self.bouts),
            "deficit": sum(1 for b in self.bouts if self.bout_matches_tab(b, "deficit")),
            "over_count": sum(1 for b in self.bouts if self.bout_matches_tab(b, "over_count")),
            "smoothcomp": sum(1 for b in self.bouts if self.bout_matches_tab(b, "smoothcomp")),
            "ibjjf_cbjj": sum(1 for b in self.bouts if self.bout_matches_tab(b, "ibjjf_cbjj")),
        }

        items: list[dict[str, Any]] = []
        audited_bouts_total = 0
        for b in self.bouts:
            mid = b["match_id"]
            b_votes = votes_by_bout.get(mid, {})
            mismatch_ids = [
                e["event_id"]
                for e in b["raw_timeline"]
                if e["status"] in ("missed_gt", "phantom_cv") or (e["status"] == "matched" and e["pts_mismatch"])
            ]
            voted_mismatches = sum(1 for eid in mismatch_ids if eid in b_votes)
            has_bout_vote = "__bout__" in b_votes or len(b_votes) > 0
            is_complete = (
                (len(mismatch_ids) > 0 and voted_mismatches >= len(mismatch_ids))
                or (len(mismatch_ids) == 0 and has_bout_vote)
            )
            if has_bout_vote:
                audited_bouts_total += 1
            if not self.bout_matches_tab(b, tab):
                continue
            if not include_done and is_complete:
                continue

            items.append(
                {
                    "rank": b["rank"],
                    "match_id": mid,
                    "event_name": b["event_name"],
                    "athlete_a": b["athlete_a"],
                    "athlete_b": b["athlete_b"],
                    "hud_template": b["hud_template"],
                    "family": b["family"],
                    "duration_sec": b["duration_sec"],
                    "gt_pts": b["gt_pts"],
                    "cv_pts": b["cv_pts"],
                    "gt_total": b["gt_total"],
                    "cv_total": b["cv_total"],
                    "net_delta": b["net_delta"],
                    "deficit_pts": b["deficit_pts"],
                    "excess_pts": b["excess_pts"],
                    "mae": b["mae"],
                    "error_type": b["error_type"],
                    "ref_visible_pct": b["ref_visible_pct"],
                    "n_missed": b["n_missed"],
                    "n_phantom": b["n_phantom"],
                    "n_matched": b["n_matched"],
                    "n_pts_mismatch": b["n_pts_mismatch"],
                    "n_mismatches": b["n_mismatches"],
                    "voted_mismatches": voted_mismatches,
                    "n_votes": len(b_votes),
                    "audited": has_bout_vote,
                    "complete": is_complete,
                    "video_cached": self.clip_path(mid).is_file(),
                }
            )

        return {
            "tab": tab,
            "total_top_k": len(self.bouts),
            "audited_bouts": audited_bouts_total,
            "tab_counts": tab_counts,
            "root_causes": list(ROOT_CAUSES),
            "items": items,
        }

    def get_event_queue(self) -> dict[str, Any]:
        """Flat 1-event-at-a-time queue ordered by biggest bout error first, then time."""
        latest = self.latest_votes_map()
        events: list[dict[str, Any]] = []
        audited_events = 0

        for b in self.bouts:
            mid = b["match_id"]
            dur = float(b["duration_sec"] or 0.0)
            mismatches = [
                e
                for e in b["raw_timeline"]
                if e["status"] in ("missed_gt", "phantom_cv")
                or (e["status"] == "matched" and e["pts_mismatch"])
            ]
            if not mismatches:
                mismatches = [
                    {
                        "event_id": "__bout__",
                        "status": "bout",
                        "t_sec": round(min(dur * 0.5, max(0.0, dur - 2.0)), 2) if dur > 0 else 0.0,
                        "pts_gt": b["gt_total"],
                        "pts_cv": b["cv_total"],
                        "pts_mismatch": True,
                        "gt_athlete": None,
                        "cv_arm": None,
                    }
                ]

            for ev in mismatches:
                eid = str(ev["event_id"])
                vote = latest.get((mid, eid))
                if vote is not None:
                    audited_events += 1
                loop_start, loop_end = loop_window_for_event(float(ev["t_sec"]), dur)
                events.append(
                    {
                        "match_id": mid,
                        "rank": b["rank"],
                        "event_id": eid,
                        "status": ev["status"],
                        "t_sec": ev["t_sec"],
                        "loop_start": loop_start,
                        "loop_end": loop_end,
                        "pts_gt": ev["pts_gt"],
                        "pts_cv": ev["pts_cv"],
                        "pts_mismatch": bool(ev.get("pts_mismatch", False)),
                        "question": build_event_question(ev),
                        "gt_pts": b["gt_pts"],
                        "cv_pts": b["cv_pts"],
                        "mae": b["mae"],
                        "family": b["family"],
                        "hud_template": b["hud_template"],
                        "duration_sec": b["duration_sec"],
                        "event_name": b["event_name"],
                        "voted": vote is not None,
                        "vote": vote,
                        "video_cached": self.clip_path(mid).is_file(),
                    }
                )

        total_events = len(events)
        for idx, item in enumerate(events, start=1):
            item["queue_index"] = idx
            item["total_events"] = total_events

        next_idx = next((i for i, item in enumerate(events) if not item["voted"]), 0)
        return {
            "total_events": total_events,
            "audited_events": audited_events,
            "remaining_events": max(0, total_events - audited_events),
            "next_index": next_idx,
            "root_causes": list(ROOT_CAUSES),
            "items": events,
        }

    def get_event_detail(self, match_id: str, event_id: str) -> dict[str, Any] | None:
        """Single-event diagnostic payload with 8s loop bounds, question, crops, and technical details."""
        bout_detail = self.get_bout_detail(match_id)
        if bout_detail is None:
            return None
        ev = next((e for e in bout_detail["timeline"] if e["event_id"] == event_id), None)
        if ev is None:
            dur = float(bout_detail["duration_sec"] or 0.0)
            ev = {
                "event_id": event_id,
                "status": "bout",
                "t_sec": round(dur * 0.5, 2) if dur > 0 else 0.0,
                "pts_gt": bout_detail["gt_total"],
                "pts_cv": bout_detail["cv_total"],
                "pts_mismatch": True,
                "vote": bout_detail["existing_votes"].get(event_id),
                "diag": {
                    "has_features": False,
                    "ref_visible_pct": bout_detail["ref_visible_pct"],
                    "r_hits": 0,
                    "r_strict_hits": 0,
                    "dr_hits": 0,
                    "p_points_max": None,
                    "p_points_mean": None,
                    "p_adv_max": None,
                    "p_pen_max": None,
                    "p_2": None,
                    "p_3": None,
                    "p_4": None,
                    "sg_state": "UNKNOWN",
                    "sg_lifecycle": "UNKNOWN",
                    "stabilizing_sec": 0.0,
                    "max_stab_sec": 0.0,
                    "stalling_sec": 0.0,
                    "crops": [],
                },
            }
        loop_start, loop_end = loop_window_for_event(float(ev["t_sec"]), float(bout_detail["duration_sec"] or 0.0))
        return {
            "match_id": match_id,
            "rank": bout_detail["rank"],
            "event_id": ev["event_id"],
            "status": ev["status"],
            "t_sec": ev["t_sec"],
            "loop_start": loop_start,
            "loop_end": loop_end,
            "question": build_event_question(ev),
            "event": ev,
            "gt_pts": bout_detail["gt_pts"],
            "cv_pts": bout_detail["cv_pts"],
            "mae": bout_detail["mae"],
            "family": bout_detail["family"],
            "hud_template": bout_detail["hud_template"],
            "mask_version": bout_detail["mask_version"],
            "event_name": bout_detail["event_name"],
            "athlete_a": bout_detail["athlete_a"],
            "athlete_b": bout_detail["athlete_b"],
            "duration_sec": bout_detail["duration_sec"],
            "ref_visible_pct": bout_detail["ref_visible_pct"],
            "timeline": bout_detail["timeline"],
            "video_cached": bout_detail["video_cached"],
            "video_status": bout_detail["video_status"],
            "video_url": bout_detail["video_url"],
        }

    def get_bout_detail(self, match_id: str) -> dict[str, Any] | None:
        bout = self.by_id.get(match_id)
        if bout is None:
            return None

        with self._diag_lock:
            cached = self._diag_cache.get(match_id)
        if cached is None:
            npz_path = Path(bout["npz_path"]) if bout["npz_path"] else None
            enriched_timeline = inspect_bout_diagnostics(npz_path, match_id, bout["raw_timeline"])
            cached = {"timeline": enriched_timeline}
            with self._diag_lock:
                self._diag_cache[match_id] = cached

        votes = self.votes_for_bout(match_id)
        timeline_with_votes = []
        for ev in cached["timeline"]:
            ev_copy = dict(ev)
            ev_copy["vote"] = votes.get(ev["event_id"])
            timeline_with_votes.append(ev_copy)

        return {
            "rank": bout["rank"],
            "match_id": match_id,
            "video_id": bout["video_id"],
            "event_name": bout["event_name"],
            "athlete_a": bout["athlete_a"],
            "athlete_b": bout["athlete_b"],
            "belt": bout["belt"],
            "uniform": bout["uniform"],
            "hud_template": bout["hud_template"],
            "family": bout["family"],
            "mask_version": bout["mask_version"],
            "feature_mask_dir": bout["feature_mask_dir"],
            "gcs_masked_uri": bout["gcs_masked_uri"],
            "duration_sec": bout["duration_sec"],
            "gt_pts": bout["gt_pts"],
            "cv_pts": bout["cv_pts"],
            "cv_adv": bout["cv_adv"],
            "cv_pen": bout["cv_pen"],
            "gt_total": bout["gt_total"],
            "cv_total": bout["cv_total"],
            "net_delta": bout["net_delta"],
            "deficit_pts": bout["deficit_pts"],
            "excess_pts": bout["excess_pts"],
            "mae": bout["mae"],
            "error_type": bout["error_type"],
            "ref_visible_pct": bout["ref_visible_pct"],
            "temporal_decoder": bout["temporal_decoder"],
            "n_missed": bout["n_missed"],
            "n_phantom": bout["n_phantom"],
            "n_matched": bout["n_matched"],
            "n_pts_mismatch": bout["n_pts_mismatch"],
            "timeline": timeline_with_votes,
            "non_point_events": bout["non_point_events"],
            "existing_votes": votes,
            "video_cached": self.clip_path(match_id).is_file(),
            "video_status": self.get_video_status(match_id),
            "video_url": f"/video/{match_id}",
        }

    def get_crop_jpeg(self, match_id: str, source: str, idx: int) -> bytes | None:
        if source not in ("r", "dr"):
            return None
        bout = self.by_id.get(match_id)
        if bout is None or not bout.get("npz_path"):
            return None
        return read_crop_jpeg(Path(bout["npz_path"]), source, idx)

    def record_vote(self, payload: dict[str, Any]) -> dict[str, Any]:
        match_id = str(payload.get("match_id") or "").strip()
        if match_id not in self.by_id:
            raise ValueError(f"Unknown match_id: {match_id}")
        bout = self.by_id[match_id]

        action = str(payload.get("action") or "vote").strip().lower()
        now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        if action == "undo":
            with self._vote_lock:
                raw = self._read_votes_raw()
                # Find the most recent non-undo vote to undo (optionally scoped by match_id/event_id)
                target_eid = payload.get("event_id")
                target_row = None
                active = self.latest_votes_map()
                for row in reversed(raw):
                    if row.get("action") == "undo":
                        continue
                    key = (str(row.get("match_id") or ""), str(row.get("event_id") or "__bout__"))
                    if key not in active:
                        continue
                    if target_eid and key != (match_id, str(target_eid)):
                        continue
                    if not target_eid and payload.get("scope") == "bout" and key[0] != match_id:
                        continue
                    target_row = active[key]
                    break
                if target_row is None:
                    return {"ok": True, "undone": None, "summary": self.get_summary()}
                undo_rec = {
                    "action": "undo",
                    "ts_utc": now_utc,
                    "match_id": target_row["match_id"],
                    "event_id": target_row["event_id"],
                    "undone_root_cause": target_row["root_cause"],
                }
                self.audit_out.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_out.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(undo_rec, sort_keys=True) + "\n")
            return {
                "ok": True,
                "undone": undo_rec,
                "existing_votes": self.votes_for_bout(match_id),
                "summary": self.get_summary(),
            }

        root_cause = str(payload.get("root_cause") or "").strip()
        if root_cause not in VALID_ROOT_CAUSES:
            raise ValueError(f"Invalid root_cause: {root_cause}")

        note = str(payload.get("note") or "").strip()[:400]
        apply_all = bool(payload.get("apply_all_mismatches", False))
        timeline_by_id = {e["event_id"]: e for e in bout["raw_timeline"]}

        records_to_write: list[dict[str, Any]] = []
        if apply_all:
            existing = self.votes_for_bout(match_id)
            targets = [
                e
                for e in bout["raw_timeline"]
                if (e["status"] in ("missed_gt", "phantom_cv") or (e["status"] == "matched" and e["pts_mismatch"]))
                and e["event_id"] not in existing
            ]
            if not targets:
                targets = [
                    e
                    for e in bout["raw_timeline"]
                    if e["status"] in ("missed_gt", "phantom_cv")
                    or (e["status"] == "matched" and e["pts_mismatch"])
                ]
            if not targets:
                targets = [{"event_id": "__bout__", "status": "bout", "t_sec": 0.0, "pts_gt": bout["gt_total"], "pts_cv": bout["cv_total"]}]
            for ev in targets:
                records_to_write.append(self._build_vote_record(bout, ev, root_cause, note, now_utc))
        else:
            event_id = str(payload.get("event_id") or "__bout__").strip()
            ev = timeline_by_id.get(event_id)
            if ev is None:
                ev = {
                    "event_id": event_id,
                    "status": str(payload.get("event_status") or "bout"),
                    "t_sec": float(payload.get("t_sec") or 0.0),
                    "pts_gt": int(payload.get("pts_gt") or 0),
                    "pts_cv": int(payload.get("pts_cv") or 0),
                }
            records_to_write.append(self._build_vote_record(bout, ev, root_cause, note, now_utc))

        with self._vote_lock:
            self.audit_out.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_out.open("a", encoding="utf-8") as fh:
                for rec in records_to_write:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")

        return {
            "ok": True,
            "saved": records_to_write,
            "existing_votes": self.votes_for_bout(match_id),
            "summary": self.get_summary(),
        }

    def _build_vote_record(
        self,
        bout: dict[str, Any],
        ev: dict[str, Any],
        root_cause: str,
        note: str,
        ts_utc: str,
    ) -> dict[str, Any]:
        return {
            "action": "vote",
            "ts_utc": ts_utc,
            "match_id": bout["match_id"],
            "rank": bout["rank"],
            "event_id": ev["event_id"],
            "event_status": ev.get("status", "bout"),
            "t_sec": round(float(ev.get("t_sec") or 0.0), 2),
            "pts_gt": int(ev.get("pts_gt") or 0),
            "pts_cv": int(ev.get("pts_cv") or 0),
            "root_cause": root_cause,
            "note": note,
            "hud_template": bout["hud_template"],
            "family": bout["family"],
            "error_type": bout["error_type"],
            "mae": bout["mae"],
            "gt_pts": bout["gt_pts"],
            "cv_pts": bout["cv_pts"],
            "net_delta": bout["net_delta"],
        }

    def get_summary(self) -> dict[str, Any]:
        latest = self.latest_votes_map()
        active_votes = list(latest.values())

        counts_by_cause: Counter[str] = Counter()
        by_family: dict[str, Counter[str]] = defaultdict(Counter)
        by_template: dict[str, Counter[str]] = defaultdict(Counter)
        by_error_type: dict[str, Counter[str]] = defaultdict(Counter)
        by_event_status: dict[str, Counter[str]] = defaultdict(Counter)
        bouts_by_cause: dict[str, set[str]] = defaultdict(set)
        mae_share_by_cause: dict[str, float] = defaultdict(float)

        votes_per_bout: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in active_votes:
            votes_per_bout[v["match_id"]].append(v)

        for v in active_votes:
            rc = v["root_cause"]
            counts_by_cause[rc] += 1
            by_family[v.get("family") or "other"][rc] += 1
            by_template[v.get("hud_template") or "other"][rc] += 1
            by_error_type[v.get("error_type") or "other"][rc] += 1
            by_event_status[v.get("event_status") or "bout"][rc] += 1
            bouts_by_cause[rc].add(v["match_id"])

        for mid, vlist in votes_per_bout.items():
            bout = self.by_id.get(mid)
            bout_mae = float(bout["mae"]) if bout else float(vlist[0].get("mae") or 0.0)
            non_skip = [v for v in vlist if v["root_cause"] != "skip"]
            denom = max(1, len(non_skip))
            for v in non_skip:
                mae_share_by_cause[v["root_cause"]] += bout_mae / denom

        audited_bouts = len(votes_per_bout)
        audited_mae_sum = round(
            sum(float(self.by_id[m]["mae"]) for m in votes_per_bout if m in self.by_id),
            2,
        )
        total_top_mae_sum = round(sum(float(b["mae"]) for b in self.bouts), 2)

        recent = sorted(active_votes, key=lambda r: r.get("ts_utc", ""), reverse=True)[:15]
        return {
            "total_top_k": len(self.bouts),
            "audited_bouts": audited_bouts,
            "remaining_bouts": max(0, len(self.bouts) - audited_bouts),
            "total_votes": len(active_votes),
            "audited_mae_sum": audited_mae_sum,
            "total_top_mae_sum": total_top_mae_sum,
            "root_causes": list(ROOT_CAUSES),
            "counts_by_cause": dict(counts_by_cause),
            "bouts_by_cause": {k: len(v) for k, v in bouts_by_cause.items()},
            "mae_impact_by_cause": {k: round(v, 2) for k, v in mae_share_by_cause.items()},
            "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
            "by_template": {k: dict(v) for k, v in sorted(by_template.items())},
            "by_error_type": {k: dict(v) for k, v in sorted(by_error_type.items())},
            "by_event_status": {k: dict(v) for k, v in sorted(by_event_status.items())},
            "recent": recent,
            "audit_path": str(self.audit_out),
            "updated_utc": datetime.now(UTC).strftime("%H:%M:%S UTC"),
        }

    def clip_path(self, match_id: str) -> Path:
        if not SAFE_MATCH_ID_RE.match(match_id):
            raise ValueError(f"Invalid match_id: {match_id}")
        return self.clip_cache_dir / f"{match_id}.mp4"

    def _lock_for_match(self, match_id: str) -> threading.Lock:
        with self._dl_locks_guard:
            lk = self._dl_locks.get(match_id)
            if lk is None:
                lk = threading.Lock()
                self._dl_locks[match_id] = lk
            return lk

    def get_video_status(self, match_id: str) -> dict[str, Any]:
        if match_id not in self.by_id:
            return {"state": "unknown", "cached": False}
        p = self.clip_path(match_id)
        if p.is_file() and p.stat().st_size > 1024:
            return {"state": "ready", "cached": True, "bytes": p.stat().st_size}
        st = self._dl_status.get(match_id)
        if st:
            return dict(st)
        return {"state": "not_cached", "cached": False, "gcs_uri": self.by_id[match_id].get("gcs_masked_uri", "")}

    @staticmethod
    def _default_gcs_download(gcs_uri: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".mp4.tmp")
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        cmd = ["gcloud", "storage", "cp", gcs_uri, str(tmp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 1024:
            tmp.unlink(missing_ok=True)
            err = (proc.stderr or proc.stdout or "gcloud storage cp failed").strip()
            raise RuntimeError(err[:300])
        os.replace(tmp, dest)

    def ensure_video_cached(self, match_id: str) -> Path:
        bout = self.by_id.get(match_id)
        if bout is None:
            raise FileNotFoundError(f"Unknown match_id: {match_id}")
        dest = self.clip_path(match_id)
        if dest.is_file() and dest.stat().st_size > 1024:
            self._dl_status[match_id] = {"state": "ready", "cached": True, "bytes": dest.stat().st_size}
            return dest

        gcs_uri = str(bout.get("gcs_masked_uri") or "").strip()
        if not gcs_uri:
            raise FileNotFoundError(f"No gcs_masked_uri for {match_id}")

        lk = self._lock_for_match(match_id)
        with lk:
            if dest.is_file() and dest.stat().st_size > 1024:
                self._dl_status[match_id] = {"state": "ready", "cached": True, "bytes": dest.stat().st_size}
                return dest
            self._dl_status[match_id] = {"state": "downloading", "cached": False, "started": time.time()}
            try:
                self._gcs_downloader(gcs_uri, dest)
                self._dl_status[match_id] = {"state": "ready", "cached": True, "bytes": dest.stat().st_size}
                return dest
            except Exception as exc:
                self._dl_status[match_id] = {"state": "error", "cached": False, "error": str(exc)[:240]}
                raise

    def start_prefetch(self, match_id: str) -> dict[str, Any]:
        if match_id not in self.by_id:
            return {"state": "unknown", "cached": False}
        p = self.clip_path(match_id)
        if p.is_file() and p.stat().st_size > 1024:
            return {"state": "ready", "cached": True, "bytes": p.stat().st_size}
        cur = self._dl_status.get(match_id)
        if cur and cur.get("state") == "downloading":
            return dict(cur)

        self._dl_status[match_id] = {"state": "downloading", "cached": False, "started": time.time()}

        def _worker() -> None:
            try:
                self.ensure_video_cached(match_id)
            except Exception:  # noqa: BLE001
                return

        threading.Thread(target=_worker, daemon=True).start()
        return {"state": "downloading", "cached": False}


def make_handler(store: ErrorAuditStore, page_path: Path = DEFAULT_PAGE_HTML) -> type[BaseHTTPRequestHandler]:
    """Create ThreadingHTTPServer request handler bound to an ErrorAuditStore."""

    class AuditRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            code: int,
            body: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
            head_only: bool = False,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if not head_only and body:
                self.wfile.write(body)

        def _send_json(self, code: int, payload: Any, *, head_only: bool = False) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(code, body, "application/json; charset=utf-8", head_only=head_only)

        def _serve_video(self, match_id: str, *, head_only: bool) -> None:
            if match_id not in store.by_id:
                self._send_json(404, {"error": "unknown match_id"}, head_only=head_only)
                return
            try:
                clip_file = store.ensure_video_cached(match_id)
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, {"error": f"clip unavailable: {exc}"}, head_only=head_only)
                return

            file_size = clip_file.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                parsed = parse_byte_range(range_hdr, file_size, max_chunk_bytes=MAX_RANGE_CHUNK_BYTES)
                if parsed is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start, end = parsed
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                if head_only:
                    return
                self._stream_file_slice(clip_file, start, length)
                return

            if head_only:
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(file_size))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                return

            # Bounded 206 even if a client omits Range on GET so responses stay <= 4 MiB
            end = min(file_size - 1, MAX_RANGE_CHUNK_BYTES - 1)
            length = end + 1
            self.send_response(206)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes 0-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self._stream_file_slice(clip_file, 0, length)

        def _stream_file_slice(self, path: Path, start: int, length: int) -> None:
            remaining = length
            try:
                with path.open("rb") as fh:
                    fh.seek(start)
                    while remaining > 0:
                        chunk = fh.read(min(STREAM_IO_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_HEAD(self) -> None:
            u = urlparse(self.path)
            if u.path.startswith("/video/"):
                match_id = unquote(u.path[len("/video/") :]).strip("/")
                self._serve_video(match_id, head_only=True)
            elif u.path in ("/", "/summary"):
                self._send_bytes(200, page_path.read_bytes(), "text/html; charset=utf-8", head_only=True)
            elif u.path == "/api/summary":
                self._send_json(200, store.get_summary(), head_only=True)
            else:
                self._send_json(404, {"error": "not found"}, head_only=True)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if u.path in ("/", "/summary"):
                self._send_bytes(200, page_path.read_bytes(), "text/html; charset=utf-8")
                return
            if u.path == "/ocr-proof":
                proof_dir = REPO_ROOT / "data" / "runtime" / "ocr_proof"
                imgs = sorted(
                    p.name
                    for p in proof_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
                ) if proof_dir.is_dir() else []
                cards_html = "\n".join(
                    f'<section style="margin:20px 0;background:#131821;border:1px solid #222B3A;border-radius:12px;padding:14px;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;font-family:monospace;color:#CBD5E1;">'
                    f'<span>{name}</span>'
                    f'<a href="/ocr-proof/img/{name}" target="_blank" style="color:#60A5FA;text-decoration:none;">Open full size</a></div>'
                    f'<a href="/ocr-proof/img/{name}" target="_blank">'
                    f'<img src="/ocr-proof/img/{name}" alt="{name}" style="width:100%;height:auto;border-radius:8px;display:block;cursor:zoom-in;"></a>'
                    f'</section>'
                    for name in imgs
                ) or '<p style="color:#94A3B8;">No OCR proof sheets found in data/runtime/ocr_proof/.</p>'
                html = (
                    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<title>RollMetrics | HUD to OCR Proof Sheets</title></head>'
                    '<body style="margin:0;background:#0B0E13;color:#F8FAFC;font-family:Inter,-apple-system,sans-serif;">'
                    '<header style="position:sticky;top:0;background:rgba(11,14,19,0.94);border-bottom:1px solid #222B3A;padding:12px 18px;display:flex;justify-content:space-between;align-items:center;">'
                    '<strong style="font-size:16px;">RollMetrics HUD to OCR Proof Sheets</strong>'
                    '<a href="/" style="color:#F8FAFC;background:#19202C;border:1px solid #334155;border-radius:8px;padding:6px 12px;text-decoration:none;font-size:13px;">Back to Auditor</a>'
                    '</header>'
                    '<main style="max-width:1400px;margin:0 auto;padding:16px 18px 40px;">'
                    '<p style="color:#CBD5E1;margin:4px 0 14px;">Random blind sample across all 4 broadcast scoreboard layouts. Click any sheet to zoom full size.</p>'
                    f'{cards_html}</main></body></html>'
                )
                self._send_bytes(200, html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if u.path.startswith("/ocr-proof/img/"):
                name = Path(unquote(u.path[len("/ocr-proof/img/") :])).name
                target = (REPO_ROOT / "data" / "runtime" / "ocr_proof" / name).resolve()
                proof_root = (REPO_ROOT / "data" / "runtime" / "ocr_proof").resolve()
                if not target.is_file() or target.parent != proof_root or target.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    self._send_json(404, {"error": "proof image not found"})
                    return
                ctype = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
                self._send_bytes(200, target.read_bytes(), ctype, extra_headers={"Cache-Control": "no-cache"})
                return
            if u.path == "/healthz":
                self._send_json(200, {"status": "ok", "top_k": len(store.bouts)})
                return
            if u.path == "/api/queue":
                tab = (qs.get("tab") or ["all"])[0]
                include_done = (qs.get("include_done") or ["1"])[0] not in ("0", "false", "no")
                self._send_json(200, store.get_queue(tab=tab, include_done=include_done))
                return
            if u.path == "/api/event_queue":
                self._send_json(200, store.get_event_queue())
                return
            if u.path == "/api/event_detail":
                match_id = (qs.get("match_id") or [""])[0].strip()
                event_id = (qs.get("event_id") or [""])[0].strip()
                detail = store.get_event_detail(match_id, event_id)
                if detail is None:
                    self._send_json(404, {"error": "unknown match_id or event_id"})
                else:
                    self._send_json(200, detail)
                return
            if u.path == "/api/summary":
                self._send_json(200, store.get_summary())
                return
            if u.path.startswith("/api/bout/"):
                match_id = unquote(u.path[len("/api/bout/") :]).strip("/")
                detail = store.get_bout_detail(match_id)
                if detail is None:
                    self._send_json(404, {"error": "unknown match_id"})
                else:
                    self._send_json(200, detail)
                return
            if u.path.startswith("/api/video_status/"):
                match_id = unquote(u.path[len("/api/video_status/") :]).strip("/")
                self._send_json(200, store.get_video_status(match_id))
                return
            if u.path.startswith("/api/crop/"):
                parts = [unquote(p) for p in u.path[len("/api/crop/") :].strip("/").split("/")]
                if len(parts) != 3:
                    self._send_json(400, {"error": "expected /api/crop/<match_id>/<source>/<idx>"})
                    return
                match_id, source, idx_str = parts
                try:
                    idx = int(idx_str)
                except ValueError:
                    self._send_json(400, {"error": "invalid crop index"})
                    return
                jpg = store.get_crop_jpeg(match_id, source, idx)
                if jpg is None:
                    self._send_json(404, {"error": "crop not found"})
                    return
                self._send_bytes(
                    200,
                    jpg,
                    "image/jpeg",
                    extra_headers={"Cache-Control": "public, max-age=3600"},
                )
                return
            if u.path.startswith("/video/"):
                match_id = unquote(u.path[len("/video/") :]).strip("/")
                self._serve_video(match_id, head_only=False)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            u = urlparse(self.path)
            content_len = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid JSON"})
                return

            if u.path == "/api/vote":
                try:
                    result = store.record_vote(payload)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, result)
                return

            if u.path.startswith("/api/prefetch/"):
                match_id = unquote(u.path[len("/api/prefetch/") :]).strip("/")
                if match_id not in store.by_id:
                    self._send_json(404, {"error": "unknown match_id"})
                    return
                self._send_json(200, store.start_prefetch(match_id))
                return

            self._send_json(404, {"error": "not found"})

    return AuditRequestHandler


def create_server(
    store: ErrorAuditStore,
    *,
    host: str = "0.0.0.0",
    port: int = 8092,
    page_path: Path = DEFAULT_PAGE_HTML,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer for the 1080p Error Auditor UI."""

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    handler_cls = make_handler(store, page_path=page_path)
    return ReusableThreadingHTTPServer((host, port), handler_cls)


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RollMetrics 1-Tap 1080p State-Graph vs OCR Mismatch Auditor")
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--cal-jsonl", type=Path, default=DEFAULT_CAL_JSONL)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE_ROOT)
    parser.add_argument("--clip-cache", type=Path, default=DEFAULT_CLIP_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_AUDIT_OUT)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8092)
    args = parser.parse_args(argv)

    store = ErrorAuditStore(
        shards_dir=args.shards_dir,
        cal_jsonl=args.cal_jsonl,
        feature_cache_root=args.feature_cache,
        clip_cache_dir=args.clip_cache,
        audit_out=args.out,
        top_k=args.top_k,
    )
    server = create_server(store, host=args.host, port=args.port)
    lan_ip = _detect_lan_ip()
    print(
        f"RollMetrics 1080p Error Auditor ready: {len(store.bouts)} calibration bouts loaded\n"
        f"  Local: http://127.0.0.1:{args.port}\n"
        f"  LAN:   http://{lan_ip}:{args.port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
