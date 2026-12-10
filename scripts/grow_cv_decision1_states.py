#!/usr/bin/env python3
"""CV change-point + gemini-decision-1 positional state, gi-color, and camera-angle grower.

Pipeline stages per masked match:
1. Stage 1 (CV Keyframe / Change-Point Selection, $0.00):
   Selects 8 to 14 timestamps per match anchored on match start, every scoring moment
   (t - 4.0s and t - 0.5s), and top kinematic/layout change-points from fx2 .npz caches.
   Downloads gcs_masked_uri once to /tmp/rm_state_grow/{match_id}/, computes masked video
   SHA256 + fps + frame_count, extracts 768px JPEG keyframes in memory, and deletes the
   temporary MP4 directory in finally:.
2. Stage 2 (Batched gemini-decision-1 Calibrated System-1 Calls, $0.10 / 1M input tokens):
   Calls gemini-decision-1 (v1beta) on inline JPEG keyframes (zero Neon calls).
   Start frame queries camera_angle_bucket, left_athlete_outfit, right_athlete_outfit,
   position, and top_control_side on one shared image prefill.
   Subsequent frames query position, top_control_side, and is_reset_or_stopped.
3. Stage 3 (Deterministic IBJJF State-Transition Viterbi / HMM Smoother):
   Decodes calibrated 9-state position probabilities + top_control_side into clean,
   flicker-free canonical state_changes with legal transition types.
4. Resumable JSONL Output:
   Appends atomically to --out-jsonl, skipping already-completed match_ids on resume,
   and tracks exact input tokens and USD cost under a hard --max-budget-usd cap.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import logging
import math
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.config import get_settings
from rollmetrics.video.cv_neon_hybrid import (
    DECISION1_MODEL_ID,
    DECISION1_USD_PER_M_INPUT,
    BudgetExceededError,
    BudgetGuard,
    _is_transient_error,
    assert_masked_uri,
    download_masked_gcs_video,
    estimate_decision1_cost_usd,
)

logger = logging.getLogger(__name__)

DEFAULT_DATASETS: tuple[Path, ...] = (
    REPO_ROOT
    / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl",
)
DEFAULT_EVENT_LABELS: tuple[Path, ...] = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl",
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/event_labels_train_v1.jsonl",
)
DEFAULT_OUT_JSONL = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cv_decision1_states.jsonl"
)
DEFAULT_FEATURE_CACHE_ROOTS: tuple[Path, ...] = (
    REPO_ROOT / "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps",
    REPO_ROOT / "data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps",
    REPO_ROOT / "data/runtime/feature_cache/fx2-heldout-a518b42-scaleaug-6fps",
)
DEFAULT_TMP_ROOT = Path("/tmp/rm_state_grow")

CANONICAL_POSITIONS: tuple[str, ...] = (
    "standing",
    "closed_guard",
    "open_guard",
    "half_guard",
    "side_control",
    "knee_on_belly",
    "mount",
    "back_control",
    "turtle",
)
POSITION_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(CANONICAL_POSITIONS)}

GUARD_STATES: frozenset[str] = frozenset({"closed_guard", "open_guard", "half_guard"})
DOMINANT_STATES: frozenset[str] = frozenset(
    {"side_control", "knee_on_belly", "mount", "back_control"}
)

CAMERA_ANGLE_BUCKETS: tuple[str, ...] = ("matside_low", "elevated_wide", "overhead")
OUTFIT_CHOICES: tuple[str, ...] = (
    "white_gi",
    "blue_gi",
    "black_gi",
    "other_gi",
    "nogi_rashguard",
)
TOP_CONTROL_CHOICES: tuple[str, ...] = (
    "left_athlete",
    "right_athlete",
    "neutral_or_standing",
)
TRANSITION_TYPES: tuple[str, ...] = (
    "takedown",
    "guard_pull",
    "sweep",
    "guard_pass",
    "mount_entry",
    "back_take",
    "escape",
    "reset",
    "position_shift",
)

# Direct legal 1-step BJJ positional transitions (higher transition prior on short dt)
DIRECT_LEGAL_TRANSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # From standing
        ("standing", "closed_guard"),
        ("standing", "open_guard"),
        ("standing", "half_guard"),
        ("standing", "side_control"),
        ("standing", "turtle"),
        ("standing", "back_control"),
        # From closed_guard
        ("closed_guard", "open_guard"),
        ("closed_guard", "half_guard"),
        ("closed_guard", "mount"),
        ("closed_guard", "side_control"),
        ("closed_guard", "back_control"),
        ("closed_guard", "standing"),
        # From open_guard
        ("open_guard", "closed_guard"),
        ("open_guard", "half_guard"),
        ("open_guard", "side_control"),
        ("open_guard", "knee_on_belly"),
        ("open_guard", "mount"),
        ("open_guard", "back_control"),
        ("open_guard", "turtle"),
        ("open_guard", "standing"),
        # From half_guard
        ("half_guard", "closed_guard"),
        ("half_guard", "open_guard"),
        ("half_guard", "side_control"),
        ("half_guard", "knee_on_belly"),
        ("half_guard", "mount"),
        ("half_guard", "back_control"),
        ("half_guard", "turtle"),
        ("half_guard", "standing"),
        # From side_control
        ("side_control", "knee_on_belly"),
        ("side_control", "mount"),
        ("side_control", "back_control"),
        ("side_control", "turtle"),
        ("side_control", "half_guard"),
        ("side_control", "open_guard"),
        ("side_control", "closed_guard"),
        ("side_control", "standing"),
        # From knee_on_belly
        ("knee_on_belly", "side_control"),
        ("knee_on_belly", "mount"),
        ("knee_on_belly", "back_control"),
        ("knee_on_belly", "turtle"),
        ("knee_on_belly", "half_guard"),
        ("knee_on_belly", "open_guard"),
        ("knee_on_belly", "standing"),
        # From mount
        ("mount", "side_control"),
        ("mount", "knee_on_belly"),
        ("mount", "back_control"),
        ("mount", "turtle"),
        ("mount", "half_guard"),
        ("mount", "open_guard"),
        ("mount", "closed_guard"),
        ("mount", "standing"),
        # From back_control
        ("back_control", "turtle"),
        ("back_control", "mount"),
        ("back_control", "side_control"),
        ("back_control", "open_guard"),
        ("back_control", "closed_guard"),
        ("back_control", "half_guard"),
        ("back_control", "standing"),
        # From turtle
        ("turtle", "back_control"),
        ("turtle", "side_control"),
        ("turtle", "mount"),
        ("turtle", "open_guard"),
        ("turtle", "half_guard"),
        ("turtle", "closed_guard"),
        ("turtle", "standing"),
    }
)

# Rare / multi-step jumps that need strong visual emission evidence over short windows
DISFAVORED_SHORT_JUMPS: frozenset[tuple[str, str]] = frozenset(
    {
        ("standing", "mount"),
        ("standing", "knee_on_belly"),
        ("standing", "back_control"),
        ("closed_guard", "knee_on_belly"),
        ("closed_guard", "turtle"),
    }
)

_JSONL_WRITE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Strict Zero-Leakage & Split Guards
# ---------------------------------------------------------------------------


def assert_masked_video_uri(uri: str) -> str:
    """Enforces 100% masked video invariant ('masked' in URI and 'raw.mp4' absent)."""
    cleaned = assert_masked_uri(uri)
    low = cleaned.lower()
    if "masked" not in low or "raw.mp4" in low:
        raise ValueError(f"Strict masked video guard rejected URI: {cleaned!r}")
    return cleaned


def assert_allowed_record(record: dict[str, Any], *, allow_heldout: bool = False) -> str:
    """Validates a dataset row for zero raw-video leakage and split safety."""
    split = str(record.get("split") or "").strip().lower()
    if split == "heldout" and not allow_heldout:
        raise ValueError(
            f"Heldout split blocked by default safety guard for {record.get('match_id')}."
        )
    if "leakage_check_passed" in record and record.get("leakage_check_passed") is not True:
        raise ValueError(
            f"Zero-leakage violation: leakage_check_passed is not True for {record.get('match_id')}."
        )
    uri = assert_masked_video_uri(str(record.get("gcs_masked_uri") or ""))
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// masked URI, got {uri!r}.")
    return uri


# ---------------------------------------------------------------------------
# Stage 1: CV Keyframe / Change-Point Selection ($0.00)
# ---------------------------------------------------------------------------


def find_fx2_npz_path(
    match_id: str,
    cache_roots: tuple[Path, ...] | list[Path] = DEFAULT_FEATURE_CACHE_ROOTS,
) -> Path | None:
    """Locates the precomputed fx2 features.npz for a match_id across cache roots."""
    for root in cache_roots:
        if not root.is_dir():
            continue
        direct = root / match_id / "features.npz"
        if direct.is_file():
            return direct
        for sub in sorted(root.iterdir()):
            if sub.is_dir():
                cand = sub / match_id / "features.npz"
                if cand.is_file():
                    return cand
    return None


def load_fx2_features(npz_path: Path | None) -> dict[str, np.ndarray] | None:
    """Loads needed arrays and source frame_hw from an fx2 features.npz cache file."""
    if npz_path is None or not npz_path.is_file():
        return None
    wanted = ("t", "cut_score", "thumb", "ath_box", "ath_kp", "ath_sc", "ath_has_pose")
    out: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=True) as data:
        for k in wanted:
            if k in data.files:
                out[k] = np.asarray(data[k])
        if "meta_json" in data.files:
            try:
                meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))
                fhw = meta.get("frame_hw")
                if isinstance(fhw, list) and len(fhw) == 2:
                    out["frame_hw"] = np.asarray([float(fhw[0]), float(fhw[1])], dtype=np.float64)
            except (ValueError, TypeError, UnicodeDecodeError):
                pass
    return out if "t" in out and len(out["t"]) > 0 else None


def extract_scoring_moment_times(
    record: dict[str, Any],
    extra_events: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extracts normalized scoring moments (points, adv, pen) sorted chronologically."""
    moments: list[dict[str, Any]] = []

    raw_sm = record.get("scoring_moments")
    if isinstance(raw_sm, list) and raw_sm:
        for item in raw_sm:
            if not isinstance(item, dict):
                continue
            t_val = item.get("hud_t", item.get("t_sec", item.get("video_sec")))
            if t_val is None:
                continue
            kind = str(item.get("kind") or "points").strip().lower()
            val = int(item.get("value", item.get("pts_delta", item.get("point_delta", 0))) or 0)
            ath = str(item.get("side", item.get("athlete", "")) or "")
            moments.append(
                {
                    "t_sec": round(float(t_val), 2),
                    "kind": kind,
                    "value": val,
                    "athlete": ath,
                }
            )
    else:
        gt = record.get("ground_truth") or {}
        tl = gt.get("timeline_events") if isinstance(gt, dict) else None
        if isinstance(tl, list):
            for ev in tl:
                if not isinstance(ev, dict):
                    continue
                t_val = ev.get("video_sec", ev.get("match_elapsed_sec"))
                if t_val is None:
                    continue
                pts = int(ev.get("pts_delta", ev.get("point_delta", 0)) or 0)
                adv = int(ev.get("adv_delta", 0) or 0)
                pen = int(ev.get("pen_delta", 0) or 0)
                if pts > 0:
                    kind, val = "points", pts
                elif adv > 0:
                    kind, val = "adv", adv
                elif pen > 0:
                    kind, val = "pen", pen
                else:
                    continue
                ath = str(ev.get("athlete", ev.get("side", "")) or "")
                moments.append(
                    {
                        "t_sec": round(float(t_val), 2),
                        "kind": kind,
                        "value": val,
                        "athlete": ath,
                    }
                )

    # Merge refined timestamps from event_labels_v1 when provided
    if extra_events:
        for ev in extra_events:
            t_val = ev.get("hud_t", ev.get("hud_t_coarse"))
            if t_val is None:
                continue
            t_f = round(float(t_val), 2)
            kind = str(ev.get("kind") or "points").strip().lower()
            val = int(ev.get("value", 0) or 0)
            ath = str(ev.get("side", "") or "")
            matched = False
            for m in moments:
                if m["kind"] == kind and abs(m["t_sec"] - t_f) <= 2.5:
                    m["t_sec"] = t_f
                    matched = True
                    break
            if not matched:
                moments.append({"t_sec": t_f, "kind": kind, "value": val, "athlete": ath})

    moments.sort(key=lambda x: (x["t_sec"], 0 if x["kind"] == "points" else 1))
    return moments


def _rolling_mean_shift(mat: np.ndarray, half_win: int = 12, gap: int = 2) -> np.ndarray:
    """Computes O(T) L2 shift between trailing [i-half_win-gap, i-gap] and leading [i+gap, i+half_win+gap]."""
    n_frames = mat.shape[0]
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32)
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if n_frames < (2 * (half_win + gap) + 1):
        diffs = np.linalg.norm(np.diff(arr, axis=0, prepend=arr[:1]), axis=1)
        return diffs.astype(np.float32)

    cs = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(arr, axis=0)])
    out = np.zeros((n_frames,), dtype=np.float64)
    idx = np.arange(half_win + gap, n_frames - half_win - gap)
    if idx.size == 0:
        return out.astype(np.float32)
    before = (cs[idx - gap] - cs[idx - gap - half_win]) / float(half_win)
    after = (cs[idx + gap + half_win] - cs[idx + gap]) / float(half_win)
    out[idx] = np.linalg.norm(after - before, axis=1)
    return out.astype(np.float32)


def _robust_normalize(vec: np.ndarray) -> np.ndarray:
    """Normalizes a nonnegative 1D score array into [0, 1] using 95th percentile clipping."""
    if vec.size == 0:
        return vec.astype(np.float32)
    v = np.maximum(0.0, np.nan_to_num(vec.astype(np.float64), nan=0.0))
    hi = float(np.percentile(v, 95))
    if hi <= 1e-8:
        hi = float(np.max(v))
    if hi <= 1e-8:
        return np.zeros_like(v, dtype=np.float32)
    return np.clip(v / hi, 0.0, 1.5).astype(np.float32)


def compute_fx2_change_point_curve(
    fx2_features: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes per-frame BJJ positional change-point novelty from fx2 .npz kinematics and thumbnails."""
    if not fx2_features or "t" not in fx2_features:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float32)

    t_arr = np.asarray(fx2_features["t"], dtype=np.float64)
    n_frames = len(t_arr)
    if n_frames < 4:
        return t_arr, np.zeros((n_frames,), dtype=np.float32)

    dt_med = float(np.median(np.diff(t_arr))) if n_frames > 1 else (1.0 / 6.0)
    fps = 1.0 / max(dt_med, 1e-3)
    half_win = max(3, round(2.0 * fps))
    gap = max(1, round(0.35 * fps))

    components: list[tuple[float, np.ndarray]] = []

    # 1. Athlete bounding-box geometry: height, aspect ratio, vertical centers, separation, IoU
    if "ath_box" in fx2_features and np.asarray(fx2_features["ath_box"]).shape[:2] == (n_frames, 2):
        boxes = np.asarray(fx2_features["ath_box"], dtype=np.float64)
        valid = (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1])
        scale = float(np.percentile(boxes[valid], 98)) if np.any(valid) else 1000.0
        scale = max(scale, 1.0)
        b = boxes / scale
        w = np.maximum(0.0, b[:, :, 2] - b[:, :, 0])
        h = np.maximum(0.0, b[:, :, 3] - b[:, :, 1])
        cx = 0.5 * (b[:, :, 0] + b[:, :, 2])
        cy = 0.5 * (b[:, :, 1] + b[:, :, 3])
        aspect = np.where(w > 1e-4, np.clip(h / np.maximum(w, 1e-4), 0.0, 4.0) / 4.0, 0.0)

        # Pairwise separation and IoU
        dist_xy = np.hypot(cx[:, 0] - cx[:, 1], cy[:, 0] - cy[:, 1])
        dy_rel = cy[:, 0] - cy[:, 1]
        ix1 = np.maximum(b[:, 0, 0], b[:, 1, 0])
        iy1 = np.maximum(b[:, 0, 1], b[:, 1, 1])
        ix2 = np.minimum(b[:, 0, 2], b[:, 1, 2])
        iy2 = np.minimum(b[:, 0, 3], b[:, 1, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = (w[:, 0] * h[:, 0]) + (w[:, 1] * h[:, 1]) - inter
        iou = np.where(union > 1e-6, inter / np.maximum(union, 1e-6), 0.0)

        # Sort athlete 0/1 order-invariantly for height/aspect/cy while keeping signed dy_rel
        h_mean = 0.5 * (h[:, 0] + h[:, 1])
        h_diff = np.abs(h[:, 0] - h[:, 1])
        aspect_mean = 0.5 * (aspect[:, 0] + aspect[:, 1])
        cy_mean = 0.5 * (cy[:, 0] + cy[:, 1])

        geom_mat = np.column_stack([h_mean, h_diff, aspect_mean, cy_mean, dist_xy, dy_rel, iou])
        components.append((0.50, _robust_normalize(_rolling_mean_shift(geom_mat, half_win, gap))))

    # 2. Athlete COCO keypoint hip/shoulder vertical posture kinematics
    if (
        "ath_kp" in fx2_features
        and "ath_sc" in fx2_features
        and np.asarray(fx2_features["ath_kp"]).shape[:2] == (n_frames, 2)
    ):
        kp = np.asarray(fx2_features["ath_kp"], dtype=np.float64)
        sc = np.asarray(fx2_features["ath_sc"], dtype=np.float64)
        if kp.shape[2] >= 13:
            # COCO shoulders (5, 6) and hips (11, 12)
            torso_y = kp[:, :, [5, 6, 11, 12], 1]
            torso_sc = sc[:, :, [5, 6, 11, 12]]
            mask = torso_sc > 0.25
            y_scale = float(np.percentile(torso_y[mask], 98)) if np.any(mask) else 720.0
            y_scale = max(y_scale, 1.0)
            norm_y = np.where(mask, torso_y / y_scale, 0.0)
            denom = np.maximum(1.0, mask.sum(axis=2))
            ath_torso_y = norm_y.sum(axis=2) / denom
            sh_y = np.where(
                (sc[:, :, 5] > 0.25) | (sc[:, :, 6] > 0.25),
                0.5 * (kp[:, :, 5, 1] + kp[:, :, 6, 1]) / y_scale,
                ath_torso_y,
            )
            hip_y = np.where(
                (sc[:, :, 11] > 0.25) | (sc[:, :, 12] > 0.25),
                0.5 * (kp[:, :, 11, 1] + kp[:, :, 12, 1]) / y_scale,
                ath_torso_y,
            )
            posture_span = np.abs(hip_y - sh_y)
            kp_mat = np.column_stack(
                [
                    0.5 * (ath_torso_y[:, 0] + ath_torso_y[:, 1]),
                    ath_torso_y[:, 0] - ath_torso_y[:, 1],
                    0.5 * (posture_span[:, 0] + posture_span[:, 1]),
                ]
            )
            components.append((0.25, _robust_normalize(_rolling_mean_shift(kp_mat, half_win, gap))))

    # 3. Tiny thumbnail spatial layout shift (18x32x3 -> pooled 6x8 grayscale for fast O(T) shift)
    if "thumb" in fx2_features and np.asarray(fx2_features["thumb"]).shape[0] == n_frames:
        thumb = np.asarray(fx2_features["thumb"], dtype=np.float32)
        if thumb.ndim == 4 and thumb.shape[1] >= 6 and thumb.shape[2] >= 8:
            gray = thumb.mean(axis=3) / 255.0
            # Pool into 6x8 grid
            h_step = max(1, gray.shape[1] // 6)
            w_step = max(1, gray.shape[2] // 8)
            pooled = gray[:, : h_step * 6, : w_step * 8].reshape(
                n_frames, 6, h_step, 8, w_step
            ).mean(axis=(2, 4))
            flat = pooled.reshape(n_frames, -1)
            components.append((0.20, _robust_normalize(_rolling_mean_shift(flat, half_win, gap))))

    # 4. Gentle contribution from cut_score (capped so flash/cut spikes do not dominate)
    if "cut_score" in fx2_features and len(fx2_features["cut_score"]) == n_frames:
        cut = np.asarray(fx2_features["cut_score"], dtype=np.float32)
        components.append((0.05, _robust_normalize(cut)))

    if not components:
        return t_arr, np.zeros((n_frames,), dtype=np.float32)

    total_w = sum(w for w, _ in components)
    combined = np.zeros((n_frames,), dtype=np.float32)
    for w, arr in components:
        combined += (w / total_w) * arr
    return t_arr, combined


def select_state_keyframes(
    fx2_features: dict[str, np.ndarray] | None,
    scoring_moments: list[dict[str, Any]],
    duration_sec: float,
    *,
    max_keyframes: int = 14,
    min_keyframes: int = 8,
    min_anchor_gap_sec: float = 4.0,
    min_cp_spacing_sec: float = 12.0,
) -> list[dict[str, Any]]:
    """Selects 8 to 14 keyframe timestamps per match from match start, scoring moments, and fx2 change-points.

    Anchoring rules:
    1. t_start = min(8.0, duration_sec * 0.08) is always included for initial stance, outfits, and camera angle.
    2. Around every scoring moment t_m, anchors t_m - 4.0s (pre_score) and t_m - 0.5s (at_score) are added,
       deduplicated against other anchors using min_anchor_gap_sec (4.0s) while allowing the 3.5s intra-pair
       spacing between a moment's own pre_score and at_score frames.
    3. Remaining budget up to target_count (capped at max_keyframes) is filled with top fx2 change-point peaks
       enforcing min_cp_spacing_sec (12.0s) across quiet intervals, then gap-filling if needed.
    """
    dur = max(2.0, float(duration_sec))
    cap = max(1, int(max_keyframes))
    lo_bound = 0.5
    hi_bound = max(lo_bound, dur - 0.5)

    def _clamp(val: float) -> float:
        return round(min(hi_bound, max(lo_bound, float(val))), 2)

    selected: list[dict[str, Any]] = []
    t_base = _clamp(min(8.0, dur * 0.08))
    t_start = t_base
    if (
        fx2_features is not None
        and "t" in fx2_features
        and "ath_has_pose" in fx2_features
        and np.asarray(fx2_features["ath_has_pose"]).ndim == 2
        and np.asarray(fx2_features["ath_has_pose"]).shape[1] >= 2
    ):
        t_fx = np.asarray(fx2_features["t"], dtype=np.float64)
        hp = np.asarray(fx2_features["ath_has_pose"], dtype=bool)
        both = hp[:, 0] & hp[:, 1]
        if len(t_fx) == len(both) and len(t_fx) > 0:
            idx0 = int(np.argmin(np.abs(t_fx - t_base)))
            if not bool(both[idx0]):
                max_snap_t = min(dur * 0.25, 60.0)
                in_win = (t_fx >= t_base) & (t_fx <= max_snap_t)
                cand_idxs = np.where(in_win & both)[0]
                for ci in cand_idxs:
                    # Require at least 2 of 3 consecutive frames with both athletes visible
                    window_end = min(len(both), int(ci) + 3)
                    if int(np.sum(both[int(ci) : window_end])) >= 2:
                        t_start = _clamp(float(t_fx[int(ci)]))
                        break
    selected.append(
        {
            "t_sec": t_start,
            "reason": "match_start",
            "score": 1.0,
            "moment_idx": None,
        }
    )

    # Sort scoring moments prioritizing points before adv/pen, then chronological
    indexed_moments = list(enumerate(scoring_moments or []))
    indexed_moments.sort(
        key=lambda pair: (
            0 if str(pair[1].get("kind", "points")).lower() == "points" else 1,
            float(pair[1].get("t_sec", pair[1].get("video_sec", pair[1].get("hud_t", 0.0)))),
        )
    )

    def _too_close(t_cand: float, gap_sec: float, *, exclude_moment_idx: int | None = None) -> bool:
        for item in selected:
            if exclude_moment_idx is not None and item.get("moment_idx") == exclude_moment_idx:
                if abs(t_cand - float(item["t_sec"])) < 2.5:
                    return True
                continue
            if abs(t_cand - float(item["t_sec"])) < gap_sec:
                return True
        return False

    # Pass A: add post-score (t - 0.5s) and pre-score (t - 4.0s) anchors for scoring moments
    # First reserve at_score for every distinct scoring moment, then pair pre_score if budget allows.
    post_added_for: list[tuple[int, float]] = []
    for m_idx, mom in indexed_moments:
        if len(selected) >= cap:
            break
        t_raw = mom.get("t_sec", mom.get("video_sec", mom.get("hud_t")))
        if t_raw is None:
            continue
        t_m = float(t_raw)
        if t_m < 0.0 or t_m > dur + 2.0:
            continue
        t_post = _clamp(t_m - 0.5)
        if not _too_close(t_post, min_anchor_gap_sec):
            selected.append(
                {
                    "t_sec": t_post,
                    "reason": "at_score",
                    "score": 0.95,
                    "moment_idx": m_idx,
                }
            )
            post_added_for.append((m_idx, t_m))

    for m_idx, t_m in post_added_for:
        if len(selected) >= cap:
            break
        t_pre = _clamp(t_m - 4.0)
        if not _too_close(t_pre, min_anchor_gap_sec, exclude_moment_idx=m_idx):
            selected.append(
                {
                    "t_sec": t_pre,
                    "reason": "pre_score",
                    "score": 0.90,
                    "moment_idx": m_idx,
                }
            )

    # Target frame count scales smoothly with match duration inside [min_keyframes, max_keyframes]
    if dur < 30.0:
        target_count = min(cap, max(2, int(dur // 6.0) + 1))
    else:
        target_count = min(cap, max(min(min_keyframes, cap), round(dur / 35.0) + 4))

    # Pass B: top CV change-points from fx2 kinematics/layout with >= min_cp_spacing_sec spacing
    t_arr, cp_curve = compute_fx2_change_point_curve(fx2_features)
    if len(selected) < target_count and t_arr.size > 0 and cp_curve.size == t_arr.size:
        order = np.argsort(-cp_curve)
        for idx in order:
            if len(selected) >= target_count:
                break
            t_cand = _clamp(float(t_arr[idx]))
            if t_cand < t_start + min_cp_spacing_sec or t_cand > dur - 2.0:
                continue
            if _too_close(t_cand, min_cp_spacing_sec):
                continue
            selected.append(
                {
                    "t_sec": t_cand,
                    "reason": "fx2_change_point",
                    "score": round(float(cp_curve[idx]), 4),
                    "moment_idx": None,
                }
            )

    # Pass C: gap-fill across widest quiet intervals if still under target_count
    effective_gap = min_cp_spacing_sec
    while len(selected) < target_count:
        ts_sorted = sorted(float(item["t_sec"]) for item in selected)
        boundaries = [t_start] + [t for t in ts_sorted if t > t_start] + [max(t_start, dur - 2.0)]
        best_mid: float | None = None
        best_span = 0.0
        for a, b in itertools.pairwise(boundaries):
            span = b - a
            if span > best_span:
                cand = _clamp(0.5 * (a + b))
                if not _too_close(cand, effective_gap):
                    best_span = span
                    best_mid = cand
        if best_mid is None:
            if len(selected) < min(min_keyframes, cap) and effective_gap > 6.0 and dur >= 30.0:
                effective_gap = max(6.0, effective_gap * 0.65)
                continue
            break
        selected.append(
            {
                "t_sec": best_mid,
                "reason": "quiet_interval_fill",
                "score": 0.25,
                "moment_idx": None,
            }
        )

    selected.sort(key=lambda item: float(item["t_sec"]))
    return selected[:cap]


# ---------------------------------------------------------------------------
# Stage 1B: Masked Video Hashing & 768px JPEG Keyframe Extraction
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path) -> str:
    """Computes streaming SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resize_to_width(frame: np.ndarray, target_width: int = 768) -> np.ndarray:
    """Resizes a BGR frame proportionally to target_width (even height)."""
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0 or w == target_width:
        return frame
    new_h = max(2, round(h * (float(target_width) / float(w))))
    if new_h % 2 == 1:
        new_h += 1
    interp = cv2.INTER_AREA if target_width < w else cv2.INTER_LINEAR
    return cv2.resize(frame, (int(target_width), new_h), interpolation=interp)


def _resize_max_dim(frame: np.ndarray, max_dim: int = 768) -> np.ndarray:
    """Resizes a BGR crop proportionally so max(width, height) <= max_dim."""
    h, w = frame.shape[:2]
    cur_max = max(h, w)
    if cur_max <= 0 or cur_max <= max_dim:
        return frame
    scale = float(max_dim) / float(cur_max)
    new_w = max(2, round(w * scale))
    new_h = max(2, round(h * scale))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_athlete_pair_crop_box(
    fx2_features: dict[str, np.ndarray] | None,
    t_sec: float,
    frame_w: int,
    frame_h: int,
    *,
    pad_frac: float = 0.30,
    min_frac: float = 0.25,
    fallback_center_frac: float = 0.70,
) -> tuple[int, int, int, int, str]:
    """Computes a tight padded union box around both grappling athletes clamped strictly to frame bounds.

    Uses nearest 6fps fx2 ath_box (checking +-2 frames if an athlete box is transiently missing),
    falling back to valid ath_kp points, and finally to a center 70% crop if athlete detections
    are absent. Always enforces >= 25% of frame width/height and strict [0, frame_w] x [0, frame_h]
    clamping.
    """
    fw = max(2, int(frame_w))
    fh = max(2, int(frame_h))

    sx, sy = 1.0, 1.0
    if fx2_features is not None and "frame_hw" in fx2_features:
        fhw = np.asarray(fx2_features["frame_hw"], dtype=np.float64).ravel()
        if fhw.size == 2 and fhw[0] > 1.0 and fhw[1] > 1.0:
            sy = float(fh) / float(fhw[0])
            sx = float(fw) / float(fhw[1])

    union_box: tuple[float, float, float, float] | None = None
    crop_source = "center_fallback"

    if fx2_features is not None and "t" in fx2_features and len(fx2_features["t"]) > 0:
        t_arr = np.asarray(fx2_features["t"], dtype=np.float64)
        i0 = int(np.argmin(np.abs(t_arr - float(t_sec))))
        n_t = len(t_arr)
        probe_idxs = [i for i in (i0, i0 - 1, i0 + 1, i0 - 2, i0 + 2) if 0 <= i < n_t and abs(float(t_arr[i]) - float(t_sec)) <= 0.75]

        # 1. Try fx2 ath_box (preferring frames with both athletes detected)
        if "ath_box" in fx2_features and np.asarray(fx2_features["ath_box"]).ndim == 3:
            boxes = np.asarray(fx2_features["ath_box"], dtype=np.float64)
            if boxes.shape[0] == n_t and boxes.shape[2] >= 4:
                best_boxes: list[tuple[float, float, float, float]] = []
                for idx in probe_idxs:
                    cur: list[tuple[float, float, float, float]] = []
                    for a_i in range(boxes.shape[1]):
                        b = boxes[idx, a_i, :4]
                        if np.all(np.isfinite(b)) and b[2] > b[0] and b[3] > b[1]:
                            cur.append((float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy))
                    if len(cur) >= 2:
                        best_boxes = cur
                        break
                    if len(cur) > len(best_boxes):
                        best_boxes = cur
                if best_boxes:
                    union_box = (
                        min(b[0] for b in best_boxes),
                        min(b[1] for b in best_boxes),
                        max(b[2] for b in best_boxes),
                        max(b[3] for b in best_boxes),
                    )
                    crop_source = "fx2_ath_box"

        # 2. Fallback to valid ath_kp pose coordinates if ath_box unavailable
        if (
            union_box is None
            and "ath_kp" in fx2_features
            and "ath_sc" in fx2_features
            and np.asarray(fx2_features["ath_kp"]).shape[0] == n_t
        ):
            kp = np.asarray(fx2_features["ath_kp"], dtype=np.float64)
            sc = np.asarray(fx2_features["ath_sc"], dtype=np.float64)
            for idx in probe_idxs:
                pts = kp[idx][sc[idx] > 0.25]
                if pts.size >= 4:
                    xs = pts[:, 0] * sx
                    ys = pts[:, 1] * sy
                    valid_m = np.isfinite(xs) & np.isfinite(ys)
                    if np.sum(valid_m) >= 2:
                        xs_v, ys_v = xs[valid_m], ys[valid_m]
                        if float(np.max(xs_v)) > float(np.min(xs_v)) and float(np.max(ys_v)) > float(np.min(ys_v)):
                            union_box = (
                                float(np.min(xs_v)),
                                float(np.min(ys_v)),
                                float(np.max(xs_v)),
                                float(np.max(ys_v)),
                            )
                            crop_source = "fx2_ath_kp"
                            break

    if union_box is not None:
        ux1 = max(0.0, min(float(fw), union_box[0]))
        uy1 = max(0.0, min(float(fh), union_box[1]))
        ux2 = max(0.0, min(float(fw), union_box[2]))
        uy2 = max(0.0, min(float(fh), union_box[3]))
        bw = max(1.0, ux2 - ux1)
        bh = max(1.0, uy2 - uy1)

        px = float(pad_frac) * bw
        py = float(pad_frac) * bh
        x1 = ux1 - px
        x2 = ux2 + px
        y1 = uy1 - py
        y2 = uy2 + py

        min_w = float(min_frac) * float(fw)
        min_h = float(min_frac) * float(fh)
        if (x2 - x1) < min_w:
            cx = 0.5 * (x1 + x2)
            x1 = cx - 0.5 * min_w
            x2 = cx + 0.5 * min_w
        if (y2 - y1) < min_h:
            cy = 0.5 * (y1 + y2)
            y1 = cy - 0.5 * min_h
            y2 = cy + 0.5 * min_h

        # Shift back inside frame bounds before final strict clamping
        if x1 < 0.0:
            x2 = min(float(fw), x2 - x1)
            x1 = 0.0
        if x2 > float(fw):
            x1 = max(0.0, x1 - (x2 - float(fw)))
            x2 = float(fw)
        if y1 < 0.0:
            y2 = min(float(fh), y2 - y1)
            y1 = 0.0
        if y2 > float(fh):
            y1 = max(0.0, y1 - (y2 - float(fh)))
            y2 = float(fh)

        ix1 = max(0, min(fw - 2, math.floor(x1)))
        iy1 = max(0, min(fh - 2, math.floor(y1)))
        ix2 = max(ix1 + 2, min(fw, math.ceil(x2)))
        iy2 = max(iy1 + 2, min(fh, math.ceil(y2)))
        return ix1, iy1, ix2, iy2, crop_source

    # Fallback: center 70% crop when athlete detections are absent
    cw = max(2, round(float(fallback_center_frac) * float(fw)))
    ch = max(2, round(float(fallback_center_frac) * float(fh)))
    ix1 = max(0, (fw - cw) // 2)
    iy1 = max(0, (fh - ch) // 2)
    ix2 = min(fw, ix1 + cw)
    iy2 = min(fh, iy1 + ch)
    return ix1, iy1, ix2, iy2, "center_fallback"


def extract_masked_keyframes_and_metadata(
    gcs_masked_uri: str,
    match_id: str,
    keyframes: list[dict[str, Any]],
    *,
    fx2_features: dict[str, np.ndarray] | None = None,
    crop_athletes: bool = True,
    tmp_root: Path = DEFAULT_TMP_ROOT,
    target_width: int = 768,
    jpeg_quality: int = 88,
    local_video_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Downloads masked video, hashes it, grabs 768px JPEG keyframes (and athlete crops), and cleans up in finally:."""
    safe_uri = assert_masked_video_uri(gcs_masked_uri)
    match_dir = tmp_root / match_id
    cleanup_dir = local_video_path is None

    if local_video_path is not None:
        assert_masked_video_uri(str(local_video_path))
        video_path = local_video_path
    else:
        match_dir.mkdir(parents=True, exist_ok=True)
        video_path = match_dir / "masked_v2.mp4"

    try:
        if local_video_path is None:
            download_masked_gcs_video(safe_uri, video_path)

        sha256_hex = compute_file_sha256(video_path)
        size_bytes = int(video_path.stat().st_size)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open masked video: {video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            video_dur = round(frame_count / fps, 3) if fps > 0.0 and frame_count > 0 else 0.0

            extracted: list[dict[str, Any]] = []
            for kf_idx, kf in enumerate(keyframes):
                t_sec = float(kf["t_sec"])
                if fps > 0.0 and frame_count > 0:
                    f_idx = max(0, min(frame_count - 1, round(t_sec * fps)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                else:
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec * 1000.0))

                ok, frame = cap.read()
                if (not ok or frame is None) and fps > 0.0 and frame_count > 5:
                    fallback_idx = max(0, frame_count - 5)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fallback_idx)
                    ok, frame = cap.read()
                if not ok or frame is None:
                    logger.warning("Failed to decode frame at t=%.2fs for %s", t_sec, match_id)
                    continue

                fh, fw = frame.shape[:2]
                full_jpeg_bytes: bytes | None = None
                if crop_athletes:
                    x1, y1, x2, y2, crop_src = compute_athlete_pair_crop_box(
                        fx2_features, t_sec, fw, fh
                    )
                    cropped = frame[y1:y2, x1:x2]
                    resized_crop = _resize_max_dim(cropped, max_dim=target_width)
                    enc_ok, buf = cv2.imencode(
                        ".jpg", resized_crop, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                    )
                    if not enc_ok:
                        logger.warning("Failed to encode crop JPEG at t=%.2fs for %s", t_sec, match_id)
                        continue
                    out_w, out_h = int(resized_crop.shape[1]), int(resized_crop.shape[0])
                    crop_box = [x1, y1, x2, y2]

                    # Keep full masked frame on t_start (kf_idx == 0) for camera_angle_bucket
                    if kf_idx == 0:
                        resized_full = _resize_to_width(frame, target_width=target_width)
                        f_ok, f_buf = cv2.imencode(
                            ".jpg", resized_full, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                        )
                        if f_ok:
                            full_jpeg_bytes = f_buf.tobytes()
                else:
                    resized = _resize_to_width(frame, target_width=target_width)
                    enc_ok, buf = cv2.imencode(
                        ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                    )
                    if not enc_ok:
                        logger.warning("Failed to encode JPEG at t=%.2fs for %s", t_sec, match_id)
                        continue
                    out_w, out_h = int(resized.shape[1]), int(resized.shape[0])
                    crop_box = [0, 0, fw, fh]
                    crop_src = "full_frame"

                extracted.append(
                    {
                        **kf,
                        "jpeg_bytes": buf.tobytes(),
                        "full_jpeg_bytes": full_jpeg_bytes,
                        "frame_w": out_w,
                        "frame_h": out_h,
                        "crop_box": crop_box,
                        "crop_source": crop_src,
                    }
                )
        finally:
            cap.release()

        video_meta = {
            "masked_video_sha256": sha256_hex,
            "masked_video_bytes": size_bytes,
            "fps": round(fps, 4),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "video_duration_sec": video_dur,
        }
        return extracted, video_meta
    finally:
        if cleanup_dir:
            shutil.rmtree(match_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 2: Batched gemini-decision-1 Calibrated System-1 Calls
# ---------------------------------------------------------------------------


def _position_question() -> dict[str, Any]:
    return {
        "type": "choice",
        "instructions": "Primary BJJ position of the two foreground competing athletes?",
        "criteria": {
            "standing": "Both athletes standing on their feet.",
            "closed_guard": "Bottom athlete on back with ankles locked around top athlete's waist.",
            "open_guard": "Bottom athlete seated/supine playing open guard (DLR, spider, butterfly, X, SLX, guard pull).",
            "half_guard": "Bottom athlete entangling one leg of the top athlete (half guard, knee shield, deep half).",
            "side_control": "Top athlete past legs pinning torso/shoulders (side control, north-south, scarf hold).",
            "knee_on_belly": "Top athlete past guard with one knee/shin across bottom athlete's belly/chest.",
            "mount": "Top athlete straddling seated or chest-down on top of opponent's torso/chest.",
            "back_control": "Attacker behind opponent's back with chest-to-back control and hooks/body triangle.",
            "turtle": "Defender balled face-down on hands/knees or elbows/knees.",
        },
    }


def _top_control_question(*, left_outfit: str | None = None, right_outfit: str | None = None) -> dict[str, Any]:
    distinct = (
        left_outfit
        and right_outfit
        and left_outfit != right_outfit
        and left_outfit in OUTFIT_CHOICES
        and right_outfit in OUTFIT_CHOICES
    )
    if distinct:
        l_desc = f"Athlete in {left_outfit} (left_athlete)"
        r_desc = f"Athlete in {right_outfit} (right_athlete)"
    else:
        l_desc = "Left/top-side athlete"
        r_desc = "Right/top-side athlete"
    return {
        "type": "choice",
        "instructions": "Which athlete holds top position or back control?",
        "criteria": {
            "left_athlete": f"{l_desc} on top or taking back.",
            "right_athlete": f"{r_desc} on top or taking back.",
            "neutral_or_standing": "Standing, separated, double guard pull, or neutral.",
        },
    }


def build_camera_angle_question() -> dict[str, Any]:
    """Builds camera_angle_bucket question intended for the full masked frame at t_start."""
    return {
        "camera_angle_bucket": {
            "type": "choice",
            "instructions": "Camera angle filming the foreground BJJ mat?",
            "criteria": {
                "matside_low": "Mat/floor level or low sideline camera.",
                "elevated_wide": "Elevated stands/tripod angled down over mat.",
                "overhead": "Mounted almost straight overhead looking down.",
            },
        }
    }


def build_start_crop_questions() -> dict[str, Any]:
    """Builds 4 calibrated System-1 questions on the tight athlete-pair crop at t_start."""
    outfit_criteria = {
        "white_gi": "White BJJ gi kimono.",
        "blue_gi": "Blue BJJ gi kimono.",
        "black_gi": "Black BJJ gi kimono.",
        "other_gi": "Other-color BJJ gi kimono.",
        "nogi_rashguard": "No-gi rashguard/t-shirt and shorts/spats.",
    }
    return {
        "left_athlete_outfit": {
            "type": "choice",
            "instructions": "Outfit of the foreground athlete on the LEFT side?",
            "criteria": outfit_criteria,
        },
        "right_athlete_outfit": {
            "type": "choice",
            "instructions": "Outfit of the foreground athlete on the RIGHT side?",
            "criteria": outfit_criteria,
        },
        "position": _position_question(),
        "top_control_side": _top_control_question(),
    }


def build_start_frame_questions() -> dict[str, Any]:
    """Builds 5 calibrated System-1 questions on one shared full t_start keyframe prefill."""
    return {
        **build_camera_angle_question(),
        **build_start_crop_questions(),
    }


def build_subsequent_frame_questions(
    *, left_outfit: str | None = None, right_outfit: str | None = None
) -> dict[str, Any]:
    """Builds 3 calibrated System-1 questions on one shared subsequent keyframe prefill."""
    return {
        "position": _position_question(),
        "top_control_side": _top_control_question(left_outfit=left_outfit, right_outfit=right_outfit),
        "is_reset_or_stopped": {
            "type": "choice",
            "instructions": "Is the bout paused/stopped by the referee (Parou, walkback reset, belt tie, or match over)?",
            "criteria": {
                "yes": "Paused/stopped, walking back to center, out of bounds, or match ended.",
                "no": "Live grappling or active standing gripping/circling.",
            },
        },
    }


def _extract_choice_answer(ans_obj: Any, choices: tuple[str, ...]) -> tuple[str, dict[str, float]]:
    raw_probs = dict(getattr(ans_obj, "probabilities", {}) or {})
    probs: dict[str, float] = {}
    for c in choices:
        probs[c] = round(float(raw_probs.get(c, 0.0)), 5)
    total = sum(probs.values())
    if total > 0.0:
        probs = {c: round(v / total, 5) for c, v in probs.items()}
    else:
        u = round(1.0 / len(choices), 5)
        probs = {c: u for c in choices}
    choice = str(getattr(ans_obj, "choice", "") or "")
    if choice not in probs:
        choice = max(probs, key=lambda k: probs[k])
    return choice, probs


def call_decision1_frame(
    client: Any,
    jpeg_bytes: bytes,
    *,
    context_text: str,
    questions: dict[str, Any],
    budget_guard: BudgetGuard | None = None,
    resolution: str | None = None,
) -> dict[str, Any]:
    """Calls gemini-decision-1 (v1beta) on one inline JPEG keyframe with retry and budget guard."""
    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.0005)

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    img_block: dict[str, Any] = {"type": "image", "data": b64, "mime_type": "image/jpeg"}
    if resolution:
        img_block["resolution"] = resolution

    t0 = time.perf_counter()
    res = None
    last_err = ""
    for attempt in range(3):
        try:
            res = client.decisions.create(
                model=DECISION1_MODEL_ID,
                input=[
                    {"type": "text", "text": context_text},
                    img_block,
                ],
                questions=questions,
            )
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            low = last_err.lower()
            if "prohibited_content" in low or "input blocked" in low:
                return {
                    "blocked": True,
                    "error": last_err[:200],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "input_tokens": 0,
                    "cost_usd": 0.0,
                    "answers": None,
                }
            if "resolution" in low and "resolution" in img_block:
                img_block.pop("resolution", None)
                continue
            if attempt + 1 >= 3 or not _is_transient_error(exc):
                raise
            time.sleep(1.0 * (attempt + 1))

    if res is None:
        raise RuntimeError(f"gemini-decision-1 call failed: {last_err}")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    usage = getattr(res, "usage", None)
    in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
    cost_usd = estimate_decision1_cost_usd(in_tok)

    if budget_guard is not None:
        with budget_guard._lock:
            budget_guard.spent_conservative_usd = round(
                budget_guard.spent_conservative_usd + cost_usd, 6
            )
            budget_guard.spent_pricing_table_usd = round(
                budget_guard.spent_pricing_table_usd + cost_usd, 6
            )
            budget_guard.total_input_tokens += in_tok
            budget_guard.call_count += 1

    return {
        "blocked": False,
        "error": None,
        "latency_ms": latency_ms,
        "input_tokens": in_tok,
        "cost_usd": cost_usd,
        "answers": res.answers,
    }


def _uniform_dict(choices: tuple[str, ...]) -> dict[str, float]:
    u = round(1.0 / len(choices), 5)
    return {c: u for c in choices}


def classify_keyframes_decision1(
    client: Any,
    extracted_frames: list[dict[str, Any]],
    *,
    match_id: str,
    duration_sec: float,
    budget_guard: BudgetGuard | None = None,
    concurrency: int = 6,
    resolution: str | None = None,
    crop_athletes: bool = True,
) -> dict[str, Any]:
    """Runs calibrated System-1 gemini-decision-1 classification on all keyframes of a match."""
    if not extracted_frames:
        raise ValueError(f"No extracted keyframes provided for {match_id}.")

    total_input_tokens = 0
    total_cost_usd = 0.0
    api_calls = 0
    blocked_calls = 0

    # 1. Start frame (index 0):
    # When crop_athletes=True and full_jpeg_bytes is present, query camera_angle_bucket on the
    # full masked frame and query outfits + position + top_control_side on the tight athlete crop.
    f0 = extracted_frames[0]
    full_f0 = f0.get("full_jpeg_bytes")
    split_start = bool(crop_athletes and full_f0)

    if split_start:
        ctx_cam = (
            f"Full masked IBJJF BJJ broadcast frame at t={float(f0['t_sec']):.1f}s "
            "(scoreboard areas masked black). Classify overall mat camera angle.\n"
        )
        ctx_crop0 = (
            f"Tight masked athlete-pair crop at match start t={float(f0['t_sec']):.1f}s of {duration_sec:.1f}s "
            "(scoreboard masked black). Focus on the two foreground competing athletes.\n"
        )
        with ThreadPoolExecutor(max_workers=2) as start_pool:
            fut_cam = start_pool.submit(
                call_decision1_frame,
                client,
                full_f0,
                context_text=ctx_cam,
                questions=build_camera_angle_question(),
                budget_guard=budget_guard,
                resolution=resolution,
            )
            fut_crop = start_pool.submit(
                call_decision1_frame,
                client,
                f0["jpeg_bytes"],
                context_text=ctx_crop0,
                questions=build_start_crop_questions(),
                budget_guard=budget_guard,
                resolution=resolution,
            )
            res_cam = fut_cam.result()
            res0 = fut_crop.result()

        api_calls += 2
        total_input_tokens += int(res_cam["input_tokens"]) + int(res0["input_tokens"])
        total_cost_usd = round(
            total_cost_usd + float(res_cam["cost_usd"]) + float(res0["cost_usd"]), 6
        )

        if res_cam["blocked"] or res_cam["answers"] is None:
            blocked_calls += 1
            camera_angle = "elevated_wide"
            camera_probs = _uniform_dict(CAMERA_ANGLE_BUCKETS)
        else:
            camera_angle, camera_probs = _extract_choice_answer(
                res_cam["answers"]["camera_angle_bucket"], CAMERA_ANGLE_BUCKETS
            )

        if res0["blocked"] or res0["answers"] is None:
            blocked_calls += 1
            left_outfit, left_probs = "other_gi", _uniform_dict(OUTFIT_CHOICES)
            right_outfit, right_probs = "other_gi", _uniform_dict(OUTFIT_CHOICES)
            pos0, pos0_probs = "standing", _uniform_dict(CANONICAL_POSITIONS)
            top0, top0_probs = "neutral_or_standing", _uniform_dict(TOP_CONTROL_CHOICES)
        else:
            ans0 = res0["answers"]
            left_outfit, left_probs = _extract_choice_answer(
                ans0["left_athlete_outfit"], OUTFIT_CHOICES
            )
            right_outfit, right_probs = _extract_choice_answer(
                ans0["right_athlete_outfit"], OUTFIT_CHOICES
            )
            pos0, pos0_probs = _extract_choice_answer(ans0["position"], CANONICAL_POSITIONS)
            top0, top0_probs = _extract_choice_answer(
                ans0["top_control_side"], TOP_CONTROL_CHOICES
            )
    else:
        ctx0 = (
            f"Masked IBJJF BJJ match start frame at t={float(f0['t_sec']):.1f}s of {duration_sec:.1f}s "
            "(broadcast scoreboard overlays are masked black). Focus only on the two foreground competing athletes.\n"
        )
        res0 = call_decision1_frame(
            client,
            f0["jpeg_bytes"],
            context_text=ctx0,
            questions=build_start_frame_questions(),
            budget_guard=budget_guard,
            resolution=resolution,
        )
        api_calls += 1
        total_input_tokens += int(res0["input_tokens"])
        total_cost_usd = round(total_cost_usd + float(res0["cost_usd"]), 6)

        if res0["blocked"] or res0["answers"] is None:
            blocked_calls += 1
            camera_angle = "elevated_wide"
            camera_probs = _uniform_dict(CAMERA_ANGLE_BUCKETS)
            left_outfit = "other_gi"
            left_probs = _uniform_dict(OUTFIT_CHOICES)
            right_outfit = "other_gi"
            right_probs = _uniform_dict(OUTFIT_CHOICES)
            pos0, pos0_probs = "standing", _uniform_dict(CANONICAL_POSITIONS)
            top0, top0_probs = "neutral_or_standing", _uniform_dict(TOP_CONTROL_CHOICES)
        else:
            ans0 = res0["answers"]
            camera_angle, camera_probs = _extract_choice_answer(
                ans0["camera_angle_bucket"], CAMERA_ANGLE_BUCKETS
            )
            left_outfit, left_probs = _extract_choice_answer(
                ans0["left_athlete_outfit"], OUTFIT_CHOICES
            )
            right_outfit, right_probs = _extract_choice_answer(
                ans0["right_athlete_outfit"], OUTFIT_CHOICES
            )
            pos0, pos0_probs = _extract_choice_answer(ans0["position"], CANONICAL_POSITIONS)
            top0, top0_probs = _extract_choice_answer(
                ans0["top_control_side"], TOP_CONTROL_CHOICES
            )

    observations: list[dict[str, Any]] = [
        {
            "t_sec": round(float(f0["t_sec"]), 2),
            "reason": str(f0.get("reason") or "match_start"),
            "crop_source": str(f0.get("crop_source") or "full_frame"),
            "position_choice": pos0,
            "position_probs": pos0_probs,
            "top_control_choice": top0,
            "top_control_probs": top0_probs,
            "p_reset": 0.0,
            "blocked": bool(res0["blocked"]),
            "input_tokens": int(res0["input_tokens"]),
            "cost_usd": float(res0["cost_usd"]),
            "latency_ms": float(res0["latency_ms"]),
        }
    ]

    # 2. Subsequent keyframes (indices 1..K-1) in parallel with outfit anchor context
    sub_questions = build_subsequent_frame_questions(
        left_outfit=left_outfit,
        right_outfit=right_outfit,
    )
    outfit_note = (
        f" At match start, left_athlete wore {left_outfit} and right_athlete wore {right_outfit}."
        if left_outfit != right_outfit
        else f" Both athletes wore {left_outfit} at match start."
    )
    crop_prefix = (
        "Tight masked athlete-pair crop" if crop_athletes else "Masked IBJJF BJJ match frame"
    )

    def _run_sub(idx: int, kf: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        ctx = (
            f"{crop_prefix} at t={float(kf['t_sec']):.1f}s of {duration_sec:.1f}s "
            f"(scoreboard areas masked black).{outfit_note} Focus on the two foreground competing athletes.\n"
        )
        r = call_decision1_frame(
            client,
            kf["jpeg_bytes"],
            context_text=ctx,
            questions=sub_questions,
            budget_guard=budget_guard,
            resolution=resolution,
        )
        if r["blocked"] or r["answers"] is None:
            pos_c, pos_p = "standing", _uniform_dict(CANONICAL_POSITIONS)
            top_c, top_p = "neutral_or_standing", _uniform_dict(TOP_CONTROL_CHOICES)
            p_reset = 0.0
        else:
            ans = r["answers"]
            pos_c, pos_p = _extract_choice_answer(ans["position"], CANONICAL_POSITIONS)
            top_c, top_p = _extract_choice_answer(ans["top_control_side"], TOP_CONTROL_CHOICES)
            _, reset_p = _extract_choice_answer(ans["is_reset_or_stopped"], ("yes", "no"))
            p_reset = round(float(reset_p.get("yes", 0.0)), 5)
        obs = {
            "t_sec": round(float(kf["t_sec"]), 2),
            "reason": str(kf.get("reason") or "keyframe"),
            "crop_source": str(kf.get("crop_source") or "full_frame"),
            "position_choice": pos_c,
            "position_probs": pos_p,
            "top_control_choice": top_c,
            "top_control_probs": top_p,
            "p_reset": p_reset,
            "blocked": bool(r["blocked"]),
            "input_tokens": int(r["input_tokens"]),
            "cost_usd": float(r["cost_usd"]),
            "latency_ms": float(r["latency_ms"]),
        }
        return idx, obs

    sub_frames = list(enumerate(extracted_frames[1:], start=1))
    sub_results: dict[int, dict[str, Any]] = {}
    if sub_frames:
        workers = max(1, min(int(concurrency), len(sub_frames)))
        if workers == 1:
            for idx, kf in sub_frames:
                k_idx, obs = _run_sub(idx, kf)
                sub_results[k_idx] = obs
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_sub, idx, kf) for idx, kf in sub_frames]
                for fut in as_completed(futs):
                    k_idx, obs = fut.result()
                    sub_results[k_idx] = obs

    for idx in range(1, len(extracted_frames)):
        obs = sub_results[idx]
        api_calls += 1
        total_input_tokens += int(obs["input_tokens"])
        total_cost_usd = round(total_cost_usd + float(obs["cost_usd"]), 6)
        if obs["blocked"]:
            blocked_calls += 1
        observations.append(obs)

    return {
        "camera_angle_bucket": camera_angle,
        "camera_angle_confidence": round(float(camera_probs.get(camera_angle, 0.0)), 4),
        "camera_angle_probs": camera_probs,
        "left_outfit": left_outfit,
        "left_outfit_confidence": round(float(left_probs.get(left_outfit, 0.0)), 4),
        "left_outfit_probs": left_probs,
        "right_outfit": right_outfit,
        "right_outfit_confidence": round(float(right_probs.get(right_outfit, 0.0)), 4),
        "right_outfit_probs": right_probs,
        "frame_observations": observations,
        "api_calls": api_calls,
        "blocked_calls": blocked_calls,
        "total_input_tokens": total_input_tokens,
        "total_cost_usd": total_cost_usd,
    }


# ---------------------------------------------------------------------------
# Stage 3: Deterministic IBJJF State-Transition Viterbi / HMM Smoother
# ---------------------------------------------------------------------------


def _build_transition_logp(dt_sec: float, *, stay_bonus: float = 0.85) -> np.ndarray:
    """Builds a 9x9 log-transition matrix modulated by inter-frame interval dt_sec."""
    n = len(CANONICAL_POSITIONS)
    # Decay transition stiffness smoothly as dt grows beyond 4 seconds
    stiffness = math.exp(-max(0.0, float(dt_sec) - 4.0) / 18.0)
    eff_stay = 0.25 + (float(stay_bonus) * stiffness)
    direct_pen = -0.15 * stiffness
    disfavored_pen = -1.10 * stiffness
    other_pen = -0.45 * stiffness

    mat = np.full((n, n), other_pen, dtype=np.float64)
    for i, s_from in enumerate(CANONICAL_POSITIONS):
        for j, s_to in enumerate(CANONICAL_POSITIONS):
            if i == j:
                mat[i, j] = eff_stay
            elif (s_from, s_to) in DISFAVORED_SHORT_JUMPS:
                mat[i, j] = disfavored_pen
            elif (s_from, s_to) in DIRECT_LEGAL_TRANSITIONS:
                mat[i, j] = direct_pen

    # Row-normalize in log space so transition rows are proper log-probabilities
    row_max = np.max(mat, axis=1, keepdims=True)
    log_z = row_max + np.log(np.sum(np.exp(mat - row_max), axis=1, keepdims=True))
    return mat - log_z


def classify_ibjjf_transition_type(
    from_state: str,
    to_state: str,
    *,
    prev_top_side: str,
    cur_top_side: str,
    p_reset: float = 0.0,
    reset_threshold: float = 0.65,
    nearby_point_delta: int | None = None,
) -> str:
    """Deterministically labels an IBJJF positional state transition."""
    top_flipped = (
        prev_top_side in ("left_athlete", "right_athlete")
        and cur_top_side in ("left_athlete", "right_athlete")
        and prev_top_side != cur_top_side
    )

    if to_state == "standing" and p_reset >= reset_threshold:
        return "reset"

    if from_state == "standing":
        if to_state in ("side_control", "knee_on_belly", "mount", "back_control", "turtle"):
            return "takedown"
        if to_state in GUARD_STATES:
            if nearby_point_delta == 2:
                return "takedown"
            return "guard_pull"

    if to_state == "back_control" and from_state != "back_control":
        return "back_take"

    if to_state == "mount" and from_state != "mount":
        return "mount_entry"

    if from_state in GUARD_STATES and to_state in ("side_control", "knee_on_belly"):
        if top_flipped:
            return "sweep"
        return "guard_pass"

    if from_state in GUARD_STATES and to_state in GUARD_STATES and top_flipped:
        return "sweep"

    if from_state in DOMINANT_STATES and to_state in (GUARD_STATES | {"standing"}):
        return "escape"

    if from_state == "turtle" and to_state in (GUARD_STATES | {"standing"}):
        return "escape"

    if from_state == "turtle" and to_state in ("side_control", "knee_on_belly"):
        return "position_shift"

    return "position_shift"


def _nearby_points(
    t_sec: float, scoring_moments: list[dict[str, Any]] | None, window_sec: float = 6.0
) -> int | None:
    if not scoring_moments:
        return None
    best_dt = window_sec + 1.0
    best_val: int | None = None
    for m in scoring_moments:
        if str(m.get("kind", "points")).lower() != "points":
            continue
        t_m = float(m.get("t_sec", m.get("video_sec", m.get("hud_t", -999.0))))
        dt = abs(t_m - t_sec)
        if dt <= window_sec and dt < best_dt:
            best_dt = dt
            best_val = int(m.get("value", 0) or 0)
    return best_val


def decode_ibjjf_state_timeline(
    frame_observations: list[dict[str, Any]],
    *,
    scoring_moments: list[dict[str, Any]] | None = None,
    stay_bonus: float = 0.55,
    top_stay_bonus: float = 0.55,
    reset_threshold: float = 0.72,
) -> dict[str, Any]:
    """Runs Viterbi DP over 9 IBJJF states + top_control_side to emit clean state_changes."""
    if not frame_observations:
        return {
            "initial_state": "standing",
            "state_changes": [],
            "decoded_frames": [],
            "state_dwell_sec": {},
        }

    obs_sorted = sorted(frame_observations, key=lambda x: float(x["t_sec"]))
    n_k = len(obs_sorted)
    n_s = len(CANONICAL_POSITIONS)
    eps = 1e-4

    # Build emission probability matrix (K, 9)
    emit = np.full((n_k, n_s), eps, dtype=np.float64)
    for k, obs in enumerate(obs_sorted):
        raw_p = obs.get("position_probs") or {}
        for s_idx, s_name in enumerate(CANONICAL_POSITIONS):
            emit[k, s_idx] = max(eps, float(raw_p.get(s_name, 0.0)))
        # High-confidence referee stoppage boosts standing only when frame already has standing support
        p_reset = float(obs.get("p_reset", 0.0))
        if p_reset >= 0.85 and emit[k, POSITION_TO_IDX["standing"]] >= 0.25:
            emit[k, POSITION_TO_IDX["standing"]] += 0.25 * p_reset
        emit[k] /= float(np.sum(emit[k]))

    log_emit = np.log(emit)

    # Gentle initial prior slightly favoring standing at match start
    init_prior = np.full((n_s,), 0.095, dtype=np.float64)
    init_prior[POSITION_TO_IDX["standing"]] = 0.24
    init_prior /= float(np.sum(init_prior))

    dp = np.zeros((n_k, n_s), dtype=np.float64)
    back = np.zeros((n_k, n_s), dtype=np.int32)
    dp[0] = log_emit[0] + np.log(init_prior)

    for k in range(1, n_k):
        dt = max(0.1, float(obs_sorted[k]["t_sec"]) - float(obs_sorted[k - 1]["t_sec"]))
        cur_reason = str(obs_sorted[k].get("reason") or "")
        # Relax stay bonus on scoring-anchored frames so pre-score -> at-score transitions pass cleanly
        eff_stay = min(stay_bonus, 0.20) if cur_reason in ("at_score", "pre_score") else stay_bonus
        log_tr = _build_transition_logp(dt, stay_bonus=eff_stay)
        scores = dp[k - 1][:, None] + log_tr
        best_prev = np.argmax(scores, axis=0)
        dp[k] = log_emit[k] + scores[best_prev, np.arange(n_s)]
        back[k] = best_prev

    state_idxs = [0] * n_k
    state_idxs[-1] = int(np.argmax(dp[-1]))
    for k in range(n_k - 2, -1, -1):
        state_idxs[k] = int(back[k + 1, state_idxs[k + 1]])

    decoded_states = [CANONICAL_POSITIONS[i] for i in state_idxs]

    # Smooth top_control_side across ground frames via 2-state Viterbi (left vs right)
    top_lr = ("left_athlete", "right_athlete")
    top_emit = np.full((n_k, 2), eps, dtype=np.float64)
    for k, obs in enumerate(obs_sorted):
        tp = obs.get("top_control_probs") or {}
        p_l = max(eps, float(tp.get("left_athlete", 0.0)))
        p_r = max(eps, float(tp.get("right_athlete", 0.0)))
        s_lr = p_l + p_r
        top_emit[k, 0] = p_l / s_lr
        top_emit[k, 1] = p_r / s_lr

    dp_t = np.zeros((n_k, 2), dtype=np.float64)
    back_t = np.zeros((n_k, 2), dtype=np.int32)
    dp_t[0] = np.log(top_emit[0])
    for k in range(1, n_k):
        dt = max(0.1, float(obs_sorted[k]["t_sec"]) - float(obs_sorted[k - 1]["t_sec"]))
        # Relax stay bonus on standing resets or long gaps
        if decoded_states[k - 1] == "standing" or decoded_states[k] == "standing":
            eff_top_stay = 0.05
        else:
            eff_top_stay = float(top_stay_bonus) * math.exp(-max(0.0, dt - 4.0) / 20.0)
        tr_t = np.array([[eff_top_stay, 0.0], [0.0, eff_top_stay]], dtype=np.float64)
        sc_t = dp_t[k - 1][:, None] + tr_t
        bp_t = np.argmax(sc_t, axis=0)
        dp_t[k] = np.log(top_emit[k]) + sc_t[bp_t, np.arange(2)]
        back_t[k] = bp_t

    top_idxs = [0] * n_k
    top_idxs[-1] = int(np.argmax(dp_t[-1]))
    for k in range(n_k - 2, -1, -1):
        top_idxs[k] = int(back_t[k + 1, top_idxs[k + 1]])

    decoded_top: list[str] = []
    for k in range(n_k):
        if decoded_states[k] == "standing":
            decoded_top.append("neutral_or_standing")
        else:
            tp = obs_sorted[k].get("top_control_probs") or {}
            p_neu = float(tp.get("neutral_or_standing", 0.0))
            if p_neu >= 0.78:
                decoded_top.append("neutral_or_standing")
            else:
                decoded_top.append(top_lr[top_idxs[k]])

    # Compress decoded timeline into canonical state_changes
    state_changes: list[dict[str, Any]] = []
    decoded_frames: list[dict[str, Any]] = []
    for k, obs in enumerate(obs_sorted):
        st = decoded_states[k]
        top_s = decoded_top[k]
        conf = round(float(emit[k, POSITION_TO_IDX[st]]), 4)
        p_reset = round(float(obs.get("p_reset", 0.0)), 4)
        decoded_frames.append(
            {
                "t_sec": round(float(obs["t_sec"]), 2),
                "reason": str(obs.get("reason") or "keyframe"),
                "state": st,
                "raw_top_state": str(obs.get("position_choice") or st),
                "top_side": top_s,
                "confidence": conf,
                "p_reset": p_reset,
            }
        )
        if k == 0:
            continue
        prev_st = decoded_states[k - 1]
        prev_top = decoded_top[k - 1]
        top_flipped = (
            prev_top in ("left_athlete", "right_athlete")
            and top_s in ("left_athlete", "right_athlete")
            and prev_top != top_s
        )
        if st != prev_st or (st in GUARD_STATES and top_flipped):
            t_cur = round(float(obs["t_sec"]), 2)
            t_type = classify_ibjjf_transition_type(
                prev_st,
                st,
                prev_top_side=prev_top,
                cur_top_side=top_s,
                p_reset=p_reset,
                reset_threshold=reset_threshold,
                nearby_point_delta=_nearby_points(t_cur, scoring_moments),
            )
            state_changes.append(
                {
                    "t_sec": t_cur,
                    "from_state": prev_st,
                    "to_state": st,
                    "top_side": top_s,
                    "transition_type": t_type,
                    "confidence": conf,
                }
            )

    # Approximate dwell time per state across keyframe midpoints
    dwell: dict[str, float] = {}
    for k in range(n_k):
        t_cur = float(obs_sorted[k]["t_sec"])
        t_left = 0.0 if k == 0 else 0.5 * (float(obs_sorted[k - 1]["t_sec"]) + t_cur)
        t_right = (
            t_cur
            if k == n_k - 1
            else 0.5 * (t_cur + float(obs_sorted[k + 1]["t_sec"]))
        )
        span = max(0.0, t_right - t_left)
        st = decoded_states[k]
        dwell[st] = round(dwell.get(st, 0.0) + span, 2)

    return {
        "initial_state": decoded_states[0],
        "state_changes": state_changes,
        "decoded_frames": decoded_frames,
        "state_dwell_sec": dwell,
    }


# ---------------------------------------------------------------------------
# Stage 4: Honest Outfit Mapping & Resumable Atomic JSONL I/O
# ---------------------------------------------------------------------------


def map_athlete_outfits(
    left_outfit: str,
    right_outfit: str,
    *,
    explicit_starting_side_lr: str | None = None,
) -> dict[str, str]:
    """Maps left/right outfits to athlete_a/athlete_b honestly without HUD leakage."""
    side_lr = str(explicit_starting_side_lr or "").strip()
    if side_lr == "A_left_B_right":
        return {
            "starting_side_lr": "A_left_B_right",
            "athlete_a_gi_color": left_outfit,
            "athlete_b_gi_color": right_outfit,
            "left_outfit": left_outfit,
            "right_outfit": right_outfit,
        }
    if side_lr == "B_left_A_right":
        return {
            "starting_side_lr": "B_left_A_right",
            "athlete_a_gi_color": right_outfit,
            "athlete_b_gi_color": left_outfit,
            "left_outfit": left_outfit,
            "right_outfit": right_outfit,
        }
    # Scoreboard is masked, so left/right cannot be linked to Athlete A/B without HUD.
    if left_outfit == right_outfit:
        a_color, b_color = left_outfit, right_outfit
    else:
        a_color, b_color = "unknown", "unknown"
    return {
        "starting_side_lr": "unknown",
        "athlete_a_gi_color": a_color,
        "athlete_b_gi_color": b_color,
        "left_outfit": left_outfit,
        "right_outfit": right_outfit,
    }


def load_completed_match_ids(jsonl_path: Path) -> set[str]:
    """Reads already-completed match_ids from a resumable output JSONL."""
    completed: set[str] = set()
    if not jsonl_path.is_file():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                mid = str(row.get("match_id") or "").strip()
                if mid:
                    completed.add(mid)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt JSONL line in %s", jsonl_path)
    return completed


def append_jsonl_atomic(jsonl_path: Path, row: dict[str, Any]) -> None:
    """Appends one JSON line with thread lock, flush, and fsync for crash-safe resumability."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n"
    with _JSONL_WRITE_LOCK, jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())


def load_event_labels_by_match(
    paths: Path | list[Path] | tuple[Path, ...] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Loads optional event_labels JSONL files grouped by match_id."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    if paths is None:
        return grouped
    path_list = [paths] if isinstance(paths, Path) else list(paths)
    for path in path_list:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                mid = str(row.get("match_id") or "").strip()
                if mid:
                    grouped.setdefault(mid, []).append(row)
    return grouped


def load_audit_by_match(
    paths: Path | list[Path] | tuple[Path, ...] | None,
) -> dict[str, dict[str, Any]]:
    """Loads optional OCR/camera audit JSON files (e.g. heldout252_ocr_and_url_audit.json) keyed by match_id."""
    out: dict[str, dict[str, Any]] = {}
    if paths is None:
        return out
    path_list = [paths] if isinstance(paths, Path) else list(paths)
    for path in path_list:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        bouts = payload.get("bouts") if isinstance(payload, dict) else payload
        if not isinstance(bouts, list):
            continue
        for item in bouts:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("match_id") or "").strip()
            if mid:
                out[mid] = item
    return out


def is_gold_hd_clean_record(
    row: dict[str, Any],
    audit_entry: dict[str, Any] | None = None,
) -> bool:
    """Checks strict Gold HD clean single-camera eligibility (directly or joined with an audit JSON)."""
    if row.get("gold_hd_singlecam_ocr_clean") is True:
        return True
    hd_ok = row.get("hd_available") is True and int(row.get("hd_height") or 0) >= 720
    if not hd_ok:
        return False
    src = audit_entry if isinstance(audit_entry, dict) else row
    ocr_ok = (row.get("ocr_verified_clean") is True) or (src.get("ocr_verified_clean") is True)
    cam_ok = (row.get("single_fixed_camera") is True) or (src.get("single_fixed_camera") is True)
    return bool(ocr_ok and cam_ok)


def load_dataset_records(
    dataset_paths: Path | list[Path] | tuple[Path, ...],
    *,
    audit_by_match: dict[str, dict[str, Any]] | None = None,
    clean_only: bool = True,
    gold_only: bool = True,
    allow_heldout: bool = False,
) -> list[dict[str, Any]]:
    """Loads dataset rows across one or more JSONL files and enforces masked-video and split safety guards."""
    path_list = [dataset_paths] if isinstance(dataset_paths, Path) else list(dataset_paths)
    audits = audit_by_match or {}
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for dataset_path in path_list:
        with dataset_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                mid = str(row.get("match_id") or "").strip()
                a_entry = audits.get(mid)
                if clean_only:
                    if gold_only:
                        if not is_gold_hd_clean_record(row, a_entry):
                            continue
                    elif (
                        not is_gold_hd_clean_record(row, a_entry)
                        and row.get("ocr_verified_clean") is not True
                        and (not isinstance(a_entry, dict) or a_entry.get("ocr_verified_clean") is not True)
                    ):
                        continue
                assert_allowed_record(row, allow_heldout=allow_heldout)
                if mid and mid not in seen_ids:
                    seen_ids.add(mid)
                    rows.append(row)
    return rows


def select_diverse_matches(records: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Selects a diverse deterministic mix of scoring and 0-0 matches across HUD templates."""
    if limit <= 0 or len(records) <= limit:
        return records[:limit] if limit > 0 else list(records)

    by_hud: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(records, key=lambda x: str(x.get("match_id") or "")):
        hud = str(r.get("hud_template") or "unknown")
        by_hud.setdefault(hud, []).append(r)

    def _is_zero(r: dict[str, Any]) -> bool:
        a = int(r.get("in_clip_verified_points_a", r.get("final_points_a", 0)) or 0)
        b = int(r.get("in_clip_verified_points_b", r.get("final_points_b", 0)) or 0)
        return (a + b) == 0

    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    huds = sorted(by_hud.keys())

    # Round 1: pick one scoring match from each HUD family (preferring multi-score bouts)
    for hud in huds:
        if len(chosen) >= limit:
            break
        scoring = [r for r in by_hud[hud] if not _is_zero(r)]
        if scoring:
            # Prefer a match with >= 2 timeline events for richer transition testing
            rich = [
                r
                for r in scoring
                if len((r.get("ground_truth") or {}).get("timeline_events") or []) >= 2
            ]
            pick = rich[0] if rich else scoring[0]
            chosen.append(pick)
            chosen_ids.add(str(pick["match_id"]))

    # Round 2: ensure at least 1 or 2 clean 0-0 matches across distinct HUD families
    for hud in huds:
        if len(chosen) >= limit:
            break
        zeros = [r for r in by_hud[hud] if _is_zero(r) and str(r["match_id"]) not in chosen_ids]
        if zeros:
            chosen.append(zeros[0])
            chosen_ids.add(str(zeros[0]["match_id"]))

    # Fill any remaining slots round-robin across HUD families
    for hud in huds:
        for r in by_hud[hud]:
            if len(chosen) >= limit:
                break
            mid = str(r["match_id"])
            if mid not in chosen_ids:
                chosen.append(r)
                chosen_ids.add(mid)
    return chosen[:limit]


# ---------------------------------------------------------------------------
# End-to-End Single-Match Processor
# ---------------------------------------------------------------------------


def process_one_match(
    record: dict[str, Any],
    *,
    client: Any,
    extra_events: list[dict[str, Any]] | None = None,
    feature_cache_roots: tuple[Path, ...] | list[Path] = DEFAULT_FEATURE_CACHE_ROOTS,
    tmp_root: Path = DEFAULT_TMP_ROOT,
    max_keyframes: int = 14,
    frame_concurrency: int = 6,
    budget_guard: BudgetGuard | None = None,
    resolution: str | None = "low",
    crop_athletes: bool = True,
    allow_heldout: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Runs the full CV + gemini-decision-1 + Viterbi positional state grower on one match."""
    t_wall0 = time.perf_counter()
    match_id = str(record["match_id"])
    gcs_masked_uri = assert_allowed_record(record, allow_heldout=allow_heldout)
    duration_sec = float(record.get("duration_sec") or 0.0)
    if duration_sec <= 0.0:
        duration_sec = max(10.0, float(record.get("end_sec", 0.0)) - float(record.get("start_sec", 0.0)))

    scoring_moments = extract_scoring_moment_times(record, extra_events=extra_events)
    fx2_path = find_fx2_npz_path(match_id, feature_cache_roots)
    fx2_features = load_fx2_features(fx2_path)
    keyframes = select_state_keyframes(
        fx2_features,
        scoring_moments,
        duration_sec,
        max_keyframes=max_keyframes,
    )

    if dry_run:
        return {
            "schema_version": "cv_decision1_states_v1",
            "match_id": match_id,
            "split": str(record.get("split") or ""),
            "hud_template": str(record.get("hud_template") or ""),
            "uniform_label": str(record.get("uniform") or ""),
            "gcs_masked_uri": gcs_masked_uri,
            "fx2_cache_found": fx2_path is not None,
            "crop_athletes": bool(crop_athletes),
            "n_scoring_moments": len(scoring_moments),
            "n_keyframes": len(keyframes),
            "keyframes": keyframes,
            "dry_run": True,
        }

    t_dl0 = time.perf_counter()
    extracted_frames, video_meta = extract_masked_keyframes_and_metadata(
        gcs_masked_uri,
        match_id,
        keyframes,
        fx2_features=fx2_features,
        crop_athletes=crop_athletes,
        tmp_root=tmp_root,
    )
    download_extract_sec = round(time.perf_counter() - t_dl0, 2)

    t_api0 = time.perf_counter()
    d1_out = classify_keyframes_decision1(
        client,
        extracted_frames,
        match_id=match_id,
        duration_sec=video_meta["video_duration_sec"] or duration_sec,
        budget_guard=budget_guard,
        concurrency=frame_concurrency,
        resolution=resolution,
        crop_athletes=crop_athletes,
    )
    api_sec = round(time.perf_counter() - t_api0, 2)

    decoded = decode_ibjjf_state_timeline(
        d1_out["frame_observations"],
        scoring_moments=scoring_moments,
    )
    outfit_map = map_athlete_outfits(
        d1_out["left_outfit"],
        d1_out["right_outfit"],
        explicit_starting_side_lr=record.get("starting_side_lr"),
    )

    wall_sec = round(time.perf_counter() - t_wall0, 2)
    pts_a = int(record.get("in_clip_verified_points_a", record.get("final_points_a", 0)) or 0)
    pts_b = int(record.get("in_clip_verified_points_b", record.get("final_points_b", 0)) or 0)
    n_fx2_cropped = sum(
        1 for f in extracted_frames if str(f.get("crop_source") or "").startswith("fx2_")
    )

    return {
        "schema_version": "cv_decision1_states_v1",
        "model_id": DECISION1_MODEL_ID,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "match_id": match_id,
        "split": str(record.get("split") or ""),
        "hud_template": str(record.get("hud_template") or ""),
        "uniform_label": str(record.get("uniform") or ""),
        "gt_points": [pts_a, pts_b],
        "duration_sec": round(duration_sec, 2),
        "gcs_masked_uri": gcs_masked_uri,
        "masked_video_sha256": video_meta["masked_video_sha256"],
        "masked_video_bytes": video_meta["masked_video_bytes"],
        "fps": video_meta["fps"],
        "frame_count": video_meta["frame_count"],
        "video_width": video_meta["width"],
        "video_height": video_meta["height"],
        "fx2_cache_found": fx2_path is not None,
        "crop_athletes": bool(crop_athletes),
        "n_fx2_cropped_frames": n_fx2_cropped,
        "camera_angle_bucket": d1_out["camera_angle_bucket"],
        "camera_angle_confidence": d1_out["camera_angle_confidence"],
        "camera_angle_probs": d1_out["camera_angle_probs"],
        "left_outfit": outfit_map["left_outfit"],
        "left_outfit_confidence": d1_out["left_outfit_confidence"],
        "left_outfit_probs": d1_out["left_outfit_probs"],
        "right_outfit": outfit_map["right_outfit"],
        "right_outfit_confidence": d1_out["right_outfit_confidence"],
        "right_outfit_probs": d1_out["right_outfit_probs"],
        "starting_side_lr": outfit_map["starting_side_lr"],
        "athlete_a_gi_color": outfit_map["athlete_a_gi_color"],
        "athlete_b_gi_color": outfit_map["athlete_b_gi_color"],
        "state_changes_status": "cv_decision1_v1",
        "initial_state": decoded["initial_state"],
        "n_state_changes": len(decoded["state_changes"]),
        "state_changes": decoded["state_changes"],
        "state_dwell_sec": decoded["state_dwell_sec"],
        "n_keyframes": len(extracted_frames),
        "decoded_frames": decoded["decoded_frames"],
        "n_scoring_moments": len(scoring_moments),
        "api_calls": d1_out["api_calls"],
        "blocked_calls": d1_out["blocked_calls"],
        "total_input_tokens": d1_out["total_input_tokens"],
        "cost_usd": d1_out["total_cost_usd"],
        "download_extract_sec": download_extract_sec,
        "api_sec": api_sec,
        "wall_sec": wall_sec,
    }


def _build_client() -> Any:
    from google import genai

    cfg = get_settings()
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY is missing.")
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Grow IBJJF positional state_changes, outfits, and camera angles with CV + gemini-decision-1."
    )
    p.add_argument("--dataset", type=Path, nargs="+", default=list(DEFAULT_DATASETS))
    p.add_argument(
        "--audit-json",
        type=Path,
        nargs="*",
        default=[],
        help="Optional OCR/camera audit JSONs (e.g. heldout252_ocr_and_url_audit.json) to join Gold HD flags.",
    )
    p.add_argument("--event-labels", type=Path, nargs="*", default=list(DEFAULT_EVENT_LABELS))
    p.add_argument(
        "--feature-cache-roots",
        type=Path,
        nargs="+",
        default=list(DEFAULT_FEATURE_CACHE_ROOTS),
    )
    p.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--tmp-root", type=Path, default=DEFAULT_TMP_ROOT)
    p.add_argument("--limit", type=int, default=0, help="Max new matches to process (0 = all).")
    p.add_argument(
        "--diverse-sample",
        action="store_true",
        help="Pick a diverse mix of scoring and 0-0 matches across HUD families when --limit > 0.",
    )
    p.add_argument(
        "--match-ids",
        type=str,
        default="",
        help="Optional comma-separated subset of match_ids to process.",
    )
    p.add_argument("--max-keyframes", type=int, default=14)
    p.add_argument("--workers", type=int, default=1, help="Parallel match workers (e.g. 4 to 6).")
    p.add_argument("--frame-concurrency", type=int, default=6)
    p.add_argument("--max-budget-usd", type=float, default=0.10)
    p.add_argument("--image-resolution", type=str, default="low")
    p.add_argument(
        "--crop-athletes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Crop keyframes tightly around the two athletes using fx2 boxes (camera_angle stays full-frame).",
    )
    p.add_argument(
        "--allow-heldout",
        action="store_true",
        default=False,
        help="Explicit opt-in for strictly masked data-hydration on heldout rows (default False blocks heldout).",
    )
    p.add_argument("--all-rows", action="store_true", help="Include non-gold rows in dataset.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    audit_by_match = load_audit_by_match(args.audit_json)
    records = load_dataset_records(
        args.dataset,
        audit_by_match=audit_by_match,
        clean_only=not args.all_rows,
        gold_only=not args.all_rows,
        allow_heldout=bool(args.allow_heldout),
    )
    if args.match_ids.strip():
        wanted = {m.strip() for m in args.match_ids.split(",") if m.strip()}
        records = [r for r in records if str(r.get("match_id")) in wanted]

    completed = load_completed_match_ids(args.out_jsonl)
    pending = [r for r in records if str(r.get("match_id")) not in completed]

    if args.limit and args.limit > 0:
        if args.diverse_sample:
            pending = select_diverse_matches(pending, args.limit)
        else:
            pending = pending[: args.limit]

    logger.info(
        "Loaded %d eligible matches (%d already in %s, %d queued; workers=%d crop_athletes=%s).",
        len(records),
        len(completed),
        args.out_jsonl,
        len(pending),
        max(1, int(args.workers)),
        bool(args.crop_athletes),
    )
    if not pending:
        return 0

    event_labels = load_event_labels_by_match(args.event_labels)
    budget_guard = BudgetGuard(max_budget_usd=float(args.max_budget_usd))
    match_workers = max(1, int(args.workers))
    # Cap per-match frame threads when running multiple match workers to stay gentle on API rate limits
    eff_frame_conc = (
        max(1, int(args.frame_concurrency))
        if match_workers == 1
        else max(2, min(int(args.frame_concurrency), 4))
    )

    t_run0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    failed_ids: list[tuple[str, str]] = []
    budget_stop = threading.Event()
    progress_lock = threading.Lock()
    done_counter = [0]
    total_queued = len(pending)

    def _run_match_worker(rec: dict[str, Any]) -> dict[str, Any] | None:
        if budget_stop.is_set():
            return None
        mid = str(rec["match_id"])
        local_client = None if args.dry_run else _build_client()
        last_err = ""
        for attempt in range(3):
            if budget_stop.is_set():
                return None
            try:
                row = process_one_match(
                    rec,
                    client=local_client,
                    extra_events=event_labels.get(mid),
                    feature_cache_roots=args.feature_cache_roots,
                    tmp_root=args.tmp_root,
                    max_keyframes=args.max_keyframes,
                    frame_concurrency=eff_frame_conc,
                    budget_guard=budget_guard,
                    resolution=args.image_resolution,
                    crop_athletes=bool(args.crop_athletes),
                    allow_heldout=bool(args.allow_heldout),
                    dry_run=args.dry_run,
                )
                if not args.dry_run:
                    append_jsonl_atomic(args.out_jsonl, row)
                with progress_lock:
                    done_counter[0] += 1
                    n_now = done_counter[0]
                    results.append(row)
                logger.info(
                    "[%d/%d] Done %s (%s): kfs=%d fx2_crops=%d chg=%d angle=%s outfits=(%s,%s) tok=%d cost=$%.6f wall=%.2fs",
                    n_now,
                    total_queued,
                    mid,
                    rec.get("hud_template"),
                    row.get("n_keyframes", 0),
                    row.get("n_fx2_cropped_frames", 0),
                    row.get("n_state_changes", 0),
                    row.get("camera_angle_bucket", "n/a"),
                    row.get("left_outfit", "n/a"),
                    row.get("right_outfit", "n/a"),
                    row.get("total_input_tokens", 0),
                    float(row.get("cost_usd", 0.0)),
                    float(row.get("wall_sec", 0.0)),
                )
                return row
            except BudgetExceededError as exc:
                budget_stop.set()
                logger.error("Budget cap reached ($%.4f) on %s: %s", args.max_budget_usd, mid, exc)
                return None
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < 3:
                    wait_s = 2.0 * (attempt + 1)
                    logger.warning(
                        "Retry %d/3 for %s after error (%s); sleeping %.1fs",
                        attempt + 1,
                        mid,
                        last_err[:200],
                        wait_s,
                    )
                    time.sleep(wait_s)
                else:
                    logger.error("Failed %s after 3 attempts: %s", mid, last_err[:300])
                    with progress_lock:
                        failed_ids.append((mid, last_err[:300]))
                    return None
        return None

    if match_workers == 1:
        for rec in pending:
            _run_match_worker(rec)
            if budget_stop.is_set():
                break
    else:
        with ThreadPoolExecutor(max_workers=match_workers) as pool:
            futs = [pool.submit(_run_match_worker, rec) for rec in pending]
            for fut in as_completed(futs):
                fut.result()

    total_wall = round(time.perf_counter() - t_run0, 2)
    n_done = len(results)
    tot_tokens = sum(int(r.get("total_input_tokens", 0)) for r in results)
    tot_cost = round(sum(float(r.get("cost_usd", 0.0)) for r in results), 6)
    avg_cost = round(tot_cost / n_done, 6) if n_done else 0.0
    avg_wall = round(total_wall / n_done, 2) if n_done else 0.0
    avg_tokens = round(tot_tokens / n_done, 1) if n_done else 0.0
    avg_kf = round(sum(int(r.get("n_keyframes", 0)) for r in results) / n_done, 2) if n_done else 0.0

    summary = {
        "schema_version": "cv_decision1_state_run_summary_v1",
        "model_id": DECISION1_MODEL_ID,
        "usd_per_m_input_tokens": DECISION1_USD_PER_M_INPUT,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "datasets": [str(p) for p in args.dataset],
        "out_jsonl": str(args.out_jsonl),
        "crop_athletes": bool(args.crop_athletes),
        "workers": match_workers,
        "n_matches_processed": n_done,
        "n_matches_failed": len(failed_ids),
        "failed_matches": failed_ids,
        "total_wall_sec": total_wall,
        "avg_wall_sec_per_match": avg_wall,
        "avg_keyframes_per_match": avg_kf,
        "total_input_tokens": tot_tokens,
        "avg_input_tokens_per_match": avg_tokens,
        "total_cost_usd": tot_cost,
        "avg_cost_usd_per_match": avg_cost,
        "matches": results,
    }
    logger.info(
        "Run complete: %d done (%d failed), total_tokens=%d, total_cost=$%.6f ($%.6f/match), "
        "total_wall=%.2fs (%.2fs/match)",
        n_done,
        len(failed_ids),
        tot_tokens,
        tot_cost,
        avg_cost,
        total_wall,
        avg_wall,
    )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_rep = args.report_json.with_suffix(".json.tmp")
        tmp_rep.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_rep.replace(args.report_json)

    return 1 if failed_ids else 0


if __name__ == "__main__":
    raise SystemExit(main())
