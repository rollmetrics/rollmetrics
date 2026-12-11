"""Adaptive 15 fps Referee-Raise Burst Re-Sampler (Pure-CV, $0.00 API cost).

Keeps fast 6 fps coarse mat scanning (`a518b42`) and selectively decodes only tight
`[t0 - 0.5s, t1 + 0.5s]` windows around detected referee arm-raises from masked video
at 15 fps (2.5x temporal density), ranks hand crops by Laplacian sharpness, and
re-scores them with `hand_student_v2_scaleaug` (`student_v2_emb.onnx` + `student_v2_burst.onnx`).

Safety invariants:
  - Strictly masked video inputs only (`"masked"` in path/URI and `"raw.mp4"` absent).
  - Never accesses locked heldout streams or `split == "heldout"`.
  - Temporary downloaded clips under `/tmp/rm_burst15/` are always removed in `finally:`.
"""

from __future__ import annotations

import contextlib
import math
import subprocess
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rollmetrics.video.hand_student import (
    HAND_KP,
    HAND_SPAN_SCALE,
    MIN_HAND_SIDE,
    crop_pad,
    hand_center_and_span,
)
from rollmetrics.video.hand_student_v2 import (
    EMBED_DIM,
    STUDENT_V2_SIZE,
    HandStudentV2Inference,
    preprocess_raw_crop_to_tile,
)

DEFAULT_BURST_TMP_DIR = Path("/tmp/rm_burst15")

LOCKED_HELDOUT_STREAMS: frozenset[str] = frozenset({
    "9HbgUSGukyQ",
    "LJaD3OXjecM",
    "htAqXZc6p_E",
    "rUXoseEaeuk",
    "sbbnwGeUhfI",
    "yKYIlLbQMvk",
})


def assert_masked_video_uri(video_ref: str | Path) -> str:
    """Enforces 100% masked-only video access; raises ValueError on raw or unmasked paths."""
    ref_str = str(video_ref).strip()
    low = ref_str.lower()
    if not ref_str:
        raise ValueError("Empty video path or URI; masked video is required.")
    if "raw.mp4" in low or "unmasked" in low or "masked" not in low:
        raise ValueError(
            f"Refusing non-masked video input '{ref_str}': URI/path must contain 'masked' and exclude 'raw.mp4'."
        )
    return ref_str


def assert_not_locked_heldout(row: dict[str, Any]) -> None:
    """Blocks any access to Dec10_Data_Pin heldout split or locked heldout streams."""
    split = str(row.get("split") or "").strip().lower()
    vid = str(row.get("video_id") or "").strip()
    if split == "heldout":
        raise ValueError(f"Blocked access to heldout split record: {row.get('match_id')}")
    if vid in LOCKED_HELDOUT_STREAMS:
        raise ValueError(f"Blocked access to locked heldout stream '{vid}': {row.get('match_id')}")


def compute_laplacian_sharpness(crop_bgr: np.ndarray, *, inner_margin_frac: float = 0.15) -> float:
    """Computes raw Laplacian variance on the inner hand region to avoid black-pad edge bias."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return 0.0
    if 0.0 < inner_margin_frac < 0.45:
        my = round(h * inner_margin_frac)
        mx = round(w * inner_margin_frac)
        y0, y1 = my, max(my + 2, h - my)
        x0, x1 = mx, max(mx + 2, w - mx)
        roi = crop_bgr[y0:y1, x0:x1]
    else:
        roi = crop_bgr
    if roi.size == 0:
        roi = crop_bgr
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    return float(max(0.0, cv2.Laplacian(gray, cv2.CV_64F).var()))


def _normalize_roi_table(roi_boxes_6fps: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Normalizes 6 fps ROI boxes into sorted float64 `(M, 4)` array `[t_sec, cx, cy, side]`.

    Accepts either `(M, 4)` rows `[t_sec, cx, cy, side]` or `(M, 5)` rows `[t_sec, x0, y0, x1, y1]`.
    """
    arr = np.asarray(roi_boxes_6fps, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError("roi_boxes_6fps must be a non-empty 2D sequence of ROI anchors.")
    if arr.shape[1] == 4:
        out = arr.copy()
    elif arr.shape[1] == 5:
        t_col = arr[:, 0]
        cx = 0.5 * (arr[:, 1] + arr[:, 3])
        cy = 0.5 * (arr[:, 2] + arr[:, 4])
        side = np.maximum(arr[:, 3] - arr[:, 1], arr[:, 4] - arr[:, 2])
        out = np.column_stack([t_col, cx, cy, side])
    else:
        raise ValueError(f"Expected 4 or 5 columns in roi_boxes_6fps, got shape {arr.shape}")

    finite = np.all(np.isfinite(out), axis=1) & (out[:, 3] > 0.0)
    out = out[finite]
    if len(out) == 0:
        raise ValueError("roi_boxes_6fps contains no finite positive-side ROI anchors.")

    order = np.argsort(out[:, 0], kind="mergesort")
    out = out[order]
    # Deduplicate identical timestamps by averaging their anchors
    uniq_t, inv = np.unique(out[:, 0], return_inverse=True)
    if len(uniq_t) < len(out):
        merged = np.zeros((len(uniq_t), 4), dtype=np.float64)
        merged[:, 0] = uniq_t
        for i in range(len(uniq_t)):
            merged[i, 1:] = np.mean(out[inv == i, 1:], axis=0)
        out = merged
    return out


def interpolate_roi_boxes(
    query_times: np.ndarray | Sequence[float],
    roi_boxes_6fps: np.ndarray | Sequence[Sequence[float]],
    *,
    motion_pad_scale: float = 1.15,
    min_side: int = MIN_HAND_SIDE,
) -> np.ndarray:
    """Linearly interpolates 6 fps hand ROI `[t, cx, cy, side]` to 15 fps timestamps with padding.

    Returns float64 array of shape `(N, 3)` with columns `[cx, cy, padded_side]`.
    """
    q = np.asarray(query_times, dtype=np.float64).reshape(-1)
    if len(q) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    anchors = _normalize_roi_table(roi_boxes_6fps)
    t_a = anchors[:, 0]
    cx = np.interp(q, t_a, anchors[:, 1])
    cy = np.interp(q, t_a, anchors[:, 2])
    side_raw = np.interp(q, t_a, anchors[:, 3])
    pad = max(1.0, float(motion_pad_scale))
    side_padded = np.maximum(float(min_side), side_raw * pad)
    return np.column_stack([cx, cy, side_padded])


@dataclass
class ResampleBurstSpec:
    """Candidate referee arm-raise burst extracted from 6 fps `a518b42` cache arrays."""

    burst_id: int
    arm: str
    arm_int: int
    t0: float
    t1: float
    win_t0: float
    win_t1: float
    r_idxs: list[int]
    fks: list[int]
    roi_boxes_6fps: np.ndarray  # (M, 4) float64 [t_sec, cx, cy, side]
    baseline_p_unusable: float
    baseline_max_p_points: float
    baseline_mean_p_points: float
    baseline_pv_mean: np.ndarray  # (3,)
    baseline_ps_mean: np.ndarray  # (5,)
    median_tile_side: float
    selected: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class ResampledBurstFrames:
    """15 fps hand crops and Laplacian sharpness values decoded for one burst window."""

    timestamps: np.ndarray  # (N,) float64
    frame_indices: np.ndarray  # (N,) int32
    raw_crops: list[np.ndarray]
    tiles_224: list[np.ndarray]
    sharpness: np.ndarray  # (N,) float64 raw Laplacian variance
    roi_boxes: np.ndarray  # (N, 3) float64 [cx, cy, side_padded]
    decode_ms: float
    n_frames_grabbed: int
    n_frames_decoded: int
    total_video_frames: int
    native_fps: float
    win_t0: float
    win_t1: float


@dataclass
class ResampledBurstScore:
    """Burst-level probabilities and sharpness metrics from `hand_student_v2_scaleaug`."""

    p_points: float
    p_2: float
    p_3: float
    p_4: float
    p_unusable: float
    ps: np.ndarray  # (5,) float32 [points, advantage, penalty, other, unusable]
    pv: np.ndarray  # (3,) float32 [two, three, four]
    burst_embedding: np.ndarray  # (768,) float32
    attn_weights: np.ndarray  # (K,) float32
    frame_pv: np.ndarray  # (K, 3) float32
    frame_ps: np.ndarray  # (K, 5) float32
    frame_emb: np.ndarray  # (K, 768) float32
    selected_indices: list[int]
    selected_sharpness_mean: float
    all_sharpness_mean: float
    sharpness_gain_ratio: float
    decode_ms: float
    inference_ms: float
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_points": round(float(self.p_points), 5),
            "p_2": round(float(self.p_2), 5),
            "p_3": round(float(self.p_3), 5),
            "p_4": round(float(self.p_4), 5),
            "p_unusable": round(float(self.p_unusable), 5),
            "ps": [round(float(x), 5) for x in self.ps],
            "pv": [round(float(x), 5) for x in self.pv],
            "selected_indices": list(self.selected_indices),
            "selected_sharpness_mean": round(float(self.selected_sharpness_mean), 3),
            "all_sharpness_mean": round(float(self.all_sharpness_mean), 3),
            "sharpness_gain_ratio": round(float(self.sharpness_gain_ratio), 4),
            "decode_ms": round(float(self.decode_ms), 2),
            "inference_ms": round(float(self.inference_ms), 2),
            "mode": self.mode,
        }


def _hand_roi_from_ref_kp(
    arrays: dict[str, np.ndarray],
    fk: int,
    arm: str,
    fallback_side: float,
) -> tuple[float, float, float] | None:
    """Computes native-pixel `(cx, cy, side)` from cached RTMW-133 keypoints for one 6 fps frame."""
    ref_has_kp = arrays.get("ref_has_kp")
    ref_kp = arrays.get("ref_kp")
    ref_sc = arrays.get("ref_sc")
    ref_crop = arrays.get("ref_crop")
    if ref_has_kp is None or ref_kp is None or ref_sc is None or ref_crop is None:
        return None
    if fk < 0 or fk >= len(ref_has_kp) or not bool(ref_has_kp[fk]):
        return None
    kp_f = np.asarray(ref_kp[fk, :, :2], dtype=np.float32) + np.asarray(ref_crop[fk, :2], dtype=np.float32)
    sc_f = np.asarray(ref_sc[fk], dtype=np.float32)
    center, span = hand_center_and_span(kp_f, sc_f, arm)
    if center is None:
        return None
    if fallback_side > 1.0:
        side = fallback_side
    elif span is not None and span > 1.0:
        side = HAND_SPAN_SCALE * float(span)
    else:
        _hs, _he, wi, el = HAND_KP["left" if arm == "left" else "right"]
        forearm = float(np.linalg.norm(kp_f[wi] - kp_f[el]))
        side = HAND_SPAN_SCALE * 0.7 * max(16.0, forearm)
    return float(center[0]), float(center[1]), float(max(MIN_HAND_SIDE, side))


def identify_resample_bursts(
    fx2_arrays: dict[str, np.ndarray],
    *,
    min_conf: float = 0.05,
    target_blur_or_low_conf: bool = True,
    mode: str | None = None,
    p_unusable_thr: float = 0.25,
    uncertain_lo: float = 0.20,
    uncertain_hi: float = 0.85,
    is_720p: bool = False,
    high_activity: bool = False,
    high_activity_min_bursts: int = 18,
    merge_gap_sec: float = 1.0,
    pad_before_sec: float = 0.5,
    pad_after_sec: float = 0.5,
    include_edge_kp_anchors: bool = True,
) -> list[ResampleBurstSpec]:
    """Identifies 6 fps referee arm-raise episodes and flags bursts for 15 fps re-sampling.

    Modes:
      - `"all_raises"` (or `target_blur_or_low_conf=False`): selects every valid raise episode
        whose max `p_points >= min_conf`.
      - `"smart_selective"` (default when `target_blur_or_low_conf=True`): selects raises where
        `mean(p_unusable) > 0.25`, `max(p_points)` lies in `[0.20, 0.85]`, or the match is
        `720p` / `high_activity` with `max(p_points) >= min_conf`.
    """
    eff_mode = mode if mode is not None else ("smart_selective" if target_blur_or_low_conf else "all_raises")
    if eff_mode not in ("all_raises", "smart_selective"):
        raise ValueError(f"Unknown mode '{eff_mode}'; expected 'all_raises' or 'smart_selective'.")

    t = np.asarray(fx2_arrays.get("t", np.zeros(0, dtype=np.float64)), dtype=np.float64)
    r_frame = np.asarray(fx2_arrays.get("r_frame", np.zeros(0, dtype=np.int32)), dtype=np.int32)
    r_arm = np.asarray(fx2_arrays.get("r_arm", np.zeros(0, dtype=np.int8)), dtype=np.int8)
    if len(t) == 0 or len(r_frame) == 0:
        return []

    r_tile_ok = np.asarray(fx2_arrays.get("r_tile_ok", np.zeros(len(r_frame), dtype=bool)), dtype=bool)
    r_tile_center = np.asarray(
        fx2_arrays.get("r_tile_center", np.full((len(r_frame), 2), np.nan, dtype=np.float32)),
        dtype=np.float64,
    )
    r_tile_side = np.asarray(
        fx2_arrays.get("r_tile_side", np.full(len(r_frame), np.nan, dtype=np.float32)),
        dtype=np.float64,
    )
    r_ps = np.asarray(
        fx2_arrays.get("r_ps", np.full((len(r_frame), 5), np.nan, dtype=np.float32)),
        dtype=np.float32,
    )
    r_pv = np.asarray(
        fx2_arrays.get("r_pv", np.full((len(r_frame), 3), np.nan, dtype=np.float32)),
        dtype=np.float32,
    )

    # Group consecutive 6 fps raises per arm matching feature_extractor._raise_episodes
    base_eps: list[dict[str, Any]] = []
    last_by_arm: dict[int, int] = {}
    for ri in range(len(r_frame)):
        fk = int(r_frame[ri])
        if fk < 0 or fk >= len(t):
            continue
        arm_i = int(r_arm[ri])
        tk = float(t[fk])
        prev_bi = last_by_arm.get(arm_i)
        if prev_bi is not None and (tk - base_eps[prev_bi]["t1"]) <= merge_gap_sec:
            base_eps[prev_bi]["r_idxs"].append(ri)
            base_eps[prev_bi]["fks"].append(fk)
            base_eps[prev_bi]["t1"] = tk
        else:
            last_by_arm[arm_i] = len(base_eps)
            base_eps.append({
                "arm_int": arm_i,
                "r_idxs": [ri],
                "fks": [fk],
                "t0": tk,
                "t1": tk,
            })

    inferred_high_activity = bool(high_activity or len(base_eps) >= high_activity_min_bursts)
    t_max = float(t[-1])

    specs: list[ResampleBurstSpec] = []
    for bid, ep in enumerate(base_eps):
        r_idxs: list[int] = ep["r_idxs"]
        fks: list[int] = ep["fks"]
        arm_i = int(ep["arm_int"])
        arm_s = "right" if arm_i == 1 else "left"
        t0_ep = float(ep["t0"])
        t1_ep = float(ep["t1"])
        win_t0 = max(0.0, t0_ep - float(pad_before_sec))
        win_t1 = min(t_max + float(pad_after_sec), t1_ep + float(pad_after_sec))

        valid_sides = [
            float(r_tile_side[ri])
            for ri in r_idxs
            if bool(r_tile_ok[ri]) and np.isfinite(r_tile_side[ri]) and float(r_tile_side[ri]) > 1.0
        ]
        med_side = float(np.median(valid_sides)) if valid_sides else float(MIN_HAND_SIDE)

        anchors: list[tuple[float, float, float, float]] = []
        used_fks: set[int] = set()
        for ri, fk in zip(r_idxs, fks, strict=True):
            tk = float(t[fk])
            if (
                bool(r_tile_ok[ri])
                and np.all(np.isfinite(r_tile_center[ri]))
                and np.isfinite(r_tile_side[ri])
                and float(r_tile_side[ri]) > 1.0
            ):
                anchors.append((tk, float(r_tile_center[ri, 0]), float(r_tile_center[ri, 1]), float(r_tile_side[ri])))
                used_fks.add(fk)
            else:
                fb = _hand_roi_from_ref_kp(fx2_arrays, fk, arm_s, med_side)
                if fb is not None:
                    anchors.append((tk, fb[0], fb[1], fb[2]))
                    used_fks.add(fk)

        if include_edge_kp_anchors and anchors:
            edge_fks = np.where((t >= win_t0) & (t <= win_t1))[0]
            for efk_np in edge_fks:
                efk = int(efk_np)
                if efk in used_fks:
                    continue
                fb = _hand_roi_from_ref_kp(fx2_arrays, efk, arm_s, med_side)
                if fb is not None:
                    anchors.append((float(t[efk]), fb[0], fb[1], med_side))

        if not anchors:
            continue
        roi_arr = _normalize_roi_table(anchors)

        ps_valid = [
            r_ps[ri]
            for ri in r_idxs
            if bool(r_tile_ok[ri]) and np.all(np.isfinite(r_ps[ri]))
        ]
        pv_valid = [
            r_pv[ri]
            for ri in r_idxs
            if bool(r_tile_ok[ri]) and np.all(np.isfinite(r_pv[ri]))
        ]
        if ps_valid:
            ps_mat = np.stack(ps_valid, axis=0)
            ps_mean = np.mean(ps_mat, axis=0).astype(np.float32)
            base_unusable = float(ps_mean[4])
            base_max_pts = float(np.max(ps_mat[:, 0]))
            base_mean_pts = float(ps_mean[0])
        else:
            ps_mean = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            base_unusable = 1.0
            base_max_pts = 0.0
            base_mean_pts = 0.0

        if pv_valid:
            pv_mean = np.mean(np.stack(pv_valid, axis=0), axis=0).astype(np.float32)
        else:
            pv_mean = np.full(3, 1.0 / 3.0, dtype=np.float32)

        reasons: list[str] = []
        if eff_mode == "all_raises":
            if base_max_pts >= min_conf or not ps_valid:
                reasons.append("all_raises")
        else:
            if base_unusable > p_unusable_thr:
                reasons.append("high_unusable")
            if uncertain_lo <= base_max_pts <= uncertain_hi:
                reasons.append("uncertain_points")
            if is_720p and base_max_pts >= max(min_conf, 0.08):
                reasons.append("low_res_720p")
            if inferred_high_activity and base_max_pts >= max(min_conf, 0.12):
                reasons.append("high_activity")

        specs.append(
            ResampleBurstSpec(
                burst_id=bid,
                arm=arm_s,
                arm_int=arm_i,
                t0=t0_ep,
                t1=t1_ep,
                win_t0=win_t0,
                win_t1=win_t1,
                r_idxs=r_idxs,
                fks=fks,
                roi_boxes_6fps=roi_arr,
                baseline_p_unusable=base_unusable,
                baseline_max_p_points=base_max_pts,
                baseline_mean_p_points=base_mean_pts,
                baseline_pv_mean=pv_mean,
                baseline_ps_mean=ps_mean,
                median_tile_side=med_side,
                selected=bool(reasons),
                reasons=reasons,
            )
        )
    return specs


def resample_burst_frames_15fps(
    masked_video_path: Path | str,
    t0: float,
    t1: float,
    roi_boxes_6fps: np.ndarray | Sequence[Sequence[float]],
    *,
    target_fps: float = 15.0,
    pad_before_sec: float = 0.5,
    pad_after_sec: float = 0.5,
    motion_pad_scale: float = 1.15,
    min_side: int = MIN_HAND_SIDE,
    cap: cv2.VideoCapture | None = None,
) -> ResampledBurstFrames:
    """Seeks strictly to `[t0 - pad_before_sec, t1 + pad_after_sec]` and extracts 15 fps hand crops.

    Linearly interpolates `roi_boxes_6fps` to each 15 fps frame timestamp with `motion_pad_scale`
    padding, builds 224x224 CLAHE tiles, and computes per-frame Laplacian sharpness.
    """
    ref_str = assert_masked_video_uri(masked_video_path)
    anchors = _normalize_roi_table(roi_boxes_6fps)
    if target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")

    win_t0 = max(0.0, float(t0) - float(pad_before_sec))
    win_t1 = max(win_t0, float(t1) + float(pad_after_sec))

    t_dec0 = time.perf_counter()
    owns_cap = cap is None
    if cap is None:
        cap = cv2.VideoCapture(ref_str)
    if not cap.isOpened():
        if owns_cap:
            cap.release()
        raise RuntimeError(f"Failed to open masked video: {ref_str}")

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(native_fps) or native_fps <= 0.0:
            native_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        fi_start = max(0, round(win_t0 * native_fps))
        fi_end = round(win_t1 * native_fps)
        if total_frames > 0:
            fi_start = min(fi_start, max(0, total_frames - 1))
            fi_end = min(fi_end, max(0, total_frames - 1))

        # Exact target frame index grid at target_fps inside [fi_start, fi_end]
        step = max(1.0, native_fps / float(target_fps))
        wanted_fis: list[int] = []
        k = 0
        while True:
            fi_val = round(fi_start + k * step)
            if fi_val > fi_end:
                break
            if not wanted_fis or fi_val > wanted_fis[-1]:
                wanted_fis.append(fi_val)
            k += 1
        if not wanted_fis and fi_end >= fi_start:
            wanted_fis = [fi_start]

        timestamps: list[float] = []
        frame_indices: list[int] = []
        raw_crops: list[np.ndarray] = []
        tiles_224: list[np.ndarray] = []
        sharpness_vals: list[float] = []
        roi_used: list[tuple[float, float, float]] = []

        n_grabbed = 0
        if wanted_fis:
            q_times = np.asarray([fi / native_fps for fi in wanted_fis], dtype=np.float64)
            interp_rois = interpolate_roi_boxes(
                q_times,
                anchors,
                motion_pad_scale=motion_pad_scale,
                min_side=min_side,
            )

            cap.set(cv2.CAP_PROP_POS_FRAMES, wanted_fis[0])
            pos = wanted_fis[0]
            for idx_w, fi_target in enumerate(wanted_fis):
                while pos < fi_target:
                    if not cap.grab():
                        pos = -1
                        break
                    pos += 1
                    n_grabbed += 1
                if pos < 0:
                    break
                if not cap.grab():
                    break
                pos += 1
                n_grabbed += 1
                ok, frame_bgr = cap.retrieve()
                if not ok or frame_bgr is None:
                    break

                cx, cy, side_f = float(interp_rois[idx_w, 0]), float(interp_rois[idx_w, 1]), float(interp_rois[idx_w, 2])
                side_i = int(max(min_side, round(side_f)))
                raw = crop_pad(frame_bgr, cx, cy, side_i)
                sharp = compute_laplacian_sharpness(raw)
                tile = preprocess_raw_crop_to_tile(raw, size=STUDENT_V2_SIZE)

                timestamps.append(float(q_times[idx_w]))
                frame_indices.append(int(fi_target))
                raw_crops.append(raw)
                tiles_224.append(tile)
                sharpness_vals.append(sharp)
                roi_used.append((cx, cy, float(side_i)))

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        return ResampledBurstFrames(
            timestamps=np.asarray(timestamps, dtype=np.float64),
            frame_indices=np.asarray(frame_indices, dtype=np.int32),
            raw_crops=raw_crops,
            tiles_224=tiles_224,
            sharpness=np.asarray(sharpness_vals, dtype=np.float64),
            roi_boxes=np.asarray(roi_used, dtype=np.float64).reshape(-1, 3),
            decode_ms=decode_ms,
            n_frames_grabbed=n_grabbed,
            n_frames_decoded=len(raw_crops),
            total_video_frames=total_frames,
            native_fps=native_fps,
            win_t0=win_t0,
            win_t1=win_t1,
        )
    finally:
        if owns_cap:
            cap.release()


def select_sharpest_indices(
    sharpness: np.ndarray | Sequence[float],
    top_k: int = 5,
    *,
    in_core_mask: np.ndarray | Sequence[bool] | None = None,
) -> list[int]:
    """Selects up to `top_k` sharpest frame indices and returns them in chronological order.

    When `in_core_mask` is supplied and contains at least `min(top_k, n)` True frames,
    selection prefers those core-raise frames so sharp non-raise background frames in the
    0.5s padding never displace the actual raised hand.
    """
    s = np.asarray(sharpness, dtype=np.float64).reshape(-1)
    n = len(s)
    if n == 0 or top_k <= 0:
        return []
    k = min(int(top_k), n)
    if in_core_mask is not None:
        cm = np.asarray(in_core_mask, dtype=bool).reshape(-1)
        if len(cm) == n and int(np.sum(cm)) >= k:
            cand = np.where(cm)[0]
            ranked = sorted(cand.tolist(), key=lambda i: (-float(s[i]), i))
            return sorted(ranked[:k])
    ranked_all = sorted(range(n), key=lambda i: (-float(s[i]), i))
    return sorted(ranked_all[:k])


def _ensure_student_tiles(crops: Sequence[np.ndarray], *, already_preprocessed: bool = False) -> list[np.ndarray]:
    tiles: list[np.ndarray] = []
    for c in crops:
        if already_preprocessed and c.shape[:2] == (STUDENT_V2_SIZE, STUDENT_V2_SIZE):
            tiles.append(c)
        else:
            tiles.append(preprocess_raw_crop_to_tile(c, size=STUDENT_V2_SIZE))
    return tiles


def score_resampled_burst_scaleaug(
    crops: Sequence[np.ndarray],
    sharpness: np.ndarray | Sequence[float],
    student_model: Any,
    *,
    top_k: int = 5,
    mode: str = "topk_sharp",
    already_preprocessed: bool = False,
    in_core_mask: np.ndarray | Sequence[bool] | None = None,
    baseline_sharpness: float | None = None,
    decode_ms: float = 0.0,
    batch_size: int = 64,
    precomputed_encoded: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> ResampledBurstScore:
    """Scores 15 fps burst hand crops using `hand_student_v2_scaleaug` (`emb` + `burst` ONNX).

    Args:
        crops: Sequence of raw hand crops (or 224x224 CLAHE tiles when `already_preprocessed=True`).
        sharpness: Per-frame Laplacian sharpness scores aligned with `crops`.
        student_model: `HandStudentV2Inference` (or duck-typed runner with `encode_tiles` + `pool_embeddings_batch`).
        top_k: Number of sharpest frames kept when `mode == "topk_sharp"`.
        mode: `"topk_sharp"` (sharpness-gated top-K) or `"all"` (all 15 fps frames in burst).
        in_core_mask: Optional boolean mask marking frames inside the core raise `[t0, t1]`.
        baseline_sharpness: Optional 6 fps baseline sharpness mean for `sharpness_gain_ratio`.
        decode_ms: Burst video decode time in milliseconds passed through for telemetry.
        precomputed_encoded: Optional `(frame_pv, frame_ps, frame_emb, frame_attn)` for all frames
            to avoid re-encoding when comparing `"all"` vs `"topk_sharp"` on the exact same burst.
    """
    if mode not in ("topk_sharp", "all"):
        raise ValueError(f"Unknown scoring mode '{mode}'; expected 'topk_sharp' or 'all'.")

    n = len(crops)
    s_arr = np.asarray(sharpness, dtype=np.float64).reshape(-1)
    if n == 0:
        return ResampledBurstScore(
            p_points=0.0,
            p_2=1.0 / 3.0,
            p_3=1.0 / 3.0,
            p_4=1.0 / 3.0,
            p_unusable=1.0,
            ps=np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            pv=np.full(3, 1.0 / 3.0, dtype=np.float32),
            burst_embedding=np.zeros(EMBED_DIM, dtype=np.float32),
            attn_weights=np.zeros(0, dtype=np.float32),
            frame_pv=np.zeros((0, 3), dtype=np.float32),
            frame_ps=np.zeros((0, 5), dtype=np.float32),
            frame_emb=np.zeros((0, EMBED_DIM), dtype=np.float32),
            selected_indices=[],
            selected_sharpness_mean=0.0,
            all_sharpness_mean=0.0,
            sharpness_gain_ratio=1.0,
            decode_ms=float(decode_ms),
            inference_ms=0.0,
            mode=mode,
        )
    if len(s_arr) != n:
        raise ValueError(f"Length mismatch between crops ({n}) and sharpness ({len(s_arr)}).")

    if mode == "topk_sharp":
        sel_idxs = select_sharpest_indices(s_arr, top_k=top_k, in_core_mask=in_core_mask)
    else:
        sel_idxs = list(range(n))

    all_sharp_mean = float(np.mean(s_arr))
    sel_sharp_mean = float(np.mean(s_arr[sel_idxs]))
    denom = float(baseline_sharpness) if (baseline_sharpness is not None and baseline_sharpness > 1e-6) else all_sharp_mean
    gain_ratio = float(sel_sharp_mean / denom) if denom > 1e-6 else 1.0

    t_inf0 = time.perf_counter()
    if precomputed_encoded is not None:
        all_fpv, all_fps, all_femb, _all_fal = precomputed_encoded
        fpv = all_fpv[sel_idxs]
        fps = all_fps[sel_idxs]
        femb = all_femb[sel_idxs]
    else:
        sel_crops = [crops[i] for i in sel_idxs]
        tiles = _ensure_student_tiles(sel_crops, already_preprocessed=already_preprocessed)
        fpv, fps, femb, _fal = student_model.encode_tiles(tiles, batch_size=batch_size)

    mask = np.ones((1, len(sel_idxs)), dtype=np.float32)
    pv_b, ps_b, emb_b, attn_w = student_model.pool_embeddings_batch(femb[None, :, :].astype(np.float32), mask)
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0

    pv = np.asarray(pv_b[0], dtype=np.float32)
    ps = np.asarray(ps_b[0], dtype=np.float32)
    b_emb = np.asarray(emb_b[0], dtype=np.float32)
    aw = np.asarray(attn_w[0], dtype=np.float32)

    return ResampledBurstScore(
        p_points=float(ps[0]),
        p_2=float(pv[0]),
        p_3=float(pv[1]),
        p_4=float(pv[2]),
        p_unusable=float(ps[4]),
        ps=ps,
        pv=pv,
        burst_embedding=b_emb,
        attn_weights=aw,
        frame_pv=np.asarray(fpv, dtype=np.float32),
        frame_ps=np.asarray(fps, dtype=np.float32),
        frame_emb=np.asarray(femb, dtype=np.float32),
        selected_indices=sel_idxs,
        selected_sharpness_mean=sel_sharp_mean,
        all_sharpness_mean=all_sharp_mean,
        sharpness_gain_ratio=gain_ratio,
        decode_ms=float(decode_ms),
        inference_ms=inf_ms,
        mode=mode,
    )


def apply_resampled_bursts_to_arrays(
    fx2_arrays: dict[str, np.ndarray],
    burst_updates: Sequence[tuple[ResampleBurstSpec, ResampledBurstScore]],
    *,
    strip_existing_dr: bool = False,
    only_when_sharper_or_less_unusable: bool = False,
    min_unusable_drop: float = 0.0,
    inject_as_dr: bool = False,
    burst_timestamps: Sequence[np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Returns an in-memory copy of `fx2_arrays` with resampled 15 fps burst scores applied.

    Never modifies on-disk feature caches. When `inject_as_dr=True`, populates `dr_*` arrays
    from the selected 15 fps frames while keeping `r_*` intact (or blended); otherwise updates
    `r_ps`, `r_pv`, `r_emb`, `r_tile_ok` (and overlapping `dr_*` if retained).
    """
    out: dict[str, np.ndarray] = {}
    for k, v in fx2_arrays.items():
        if (strip_existing_dr or inject_as_dr) and k.startswith("dr_"):
            continue
        out[k] = v.copy() if isinstance(v, np.ndarray) else v

    if not burst_updates or "r_ps" not in out:
        return out

    r_ps = out["r_ps"].astype(np.float32, copy=True)
    r_pv = out["r_pv"].astype(np.float32, copy=True)
    r_emb = out["r_emb"].copy()
    r_tile_ok = out["r_tile_ok"].astype(bool, copy=True)

    if inject_as_dr:
        dr_t_list: list[float] = []
        dr_ep_list: list[int] = []
        dr_arm_list: list[int] = []
        dr_ok_list: list[bool] = []
        dr_ps_list: list[np.ndarray] = []
        dr_pv_list: list[np.ndarray] = []
        dr_emb_list: list[np.ndarray] = []
        for idx_u, (spec, score) in enumerate(burst_updates):
            if not score.selected_indices:
                continue
            if only_when_sharper_or_less_unusable:
                unusable_drop = spec.baseline_p_unusable - score.p_unusable
                if unusable_drop < min_unusable_drop and score.sharpness_gain_ratio <= 1.05:
                    continue
            ts_arr = burst_timestamps[idx_u] if burst_timestamps is not None else None
            for k_i, orig_i in enumerate(score.selected_indices):
                t_val = (
                    float(ts_arr[orig_i])
                    if (ts_arr is not None and orig_i < len(ts_arr))
                    else float(spec.t0 + (spec.t1 - spec.t0) * (k_i / max(1, len(score.selected_indices) - 1)))
                )
                dr_t_list.append(t_val)
                dr_ep_list.append(int(spec.burst_id))
                dr_arm_list.append(int(spec.arm_int))
                dr_ok_list.append(True)
                # Store burst-pooled score weighted with frame score so TCN sees clean low-blur signal
                dr_ps_list.append(score.ps.astype(np.float32))
                dr_pv_list.append(score.pv.astype(np.float32))
                dr_emb_list.append(score.burst_embedding.astype(np.float16))
        if dr_t_list:
            out["dr_t"] = np.asarray(dr_t_list, dtype=np.float64)
            out["dr_episode"] = np.asarray(dr_ep_list, dtype=np.int32)
            out["dr_arm"] = np.asarray(dr_arm_list, dtype=np.int8)
            out["dr_tile_ok"] = np.asarray(dr_ok_list, dtype=bool)
            out["dr_ps"] = np.stack(dr_ps_list, axis=0).astype(np.float32)
            out["dr_pv"] = np.stack(dr_pv_list, axis=0).astype(np.float32)
            out["dr_emb"] = np.stack(dr_emb_list, axis=0).astype(np.float16)
            out["dr_mp_lms"] = np.full((len(dr_t_list), 21, 3), np.nan, dtype=np.float32)
        return out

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
        dr_ps = out["dr_ps"].astype(np.float32, copy=True)
        dr_pv = out["dr_pv"].astype(np.float32, copy=True)
        dr_emb = out["dr_emb"].copy()
        dr_tile_ok = out["dr_tile_ok"].astype(bool, copy=True)

    for spec, score in burst_updates:
        if not score.selected_indices:
            continue
        if only_when_sharper_or_less_unusable:
            unusable_drop = spec.baseline_p_unusable - score.p_unusable
            if unusable_drop < min_unusable_drop and score.sharpness_gain_ratio <= 1.05:
                continue
        for ri in spec.r_idxs:
            if 0 <= ri < len(r_ps):
                r_ps[ri] = score.ps
                r_pv[ri] = score.pv
                r_emb[ri] = score.burst_embedding.astype(r_emb.dtype)
                r_tile_ok[ri] = True
        if has_dr:
            dm = dr_ep == int(spec.burst_id)
            if np.any(dm):
                dr_ps[dm] = score.ps
                dr_pv[dm] = score.pv
                dr_emb[dm] = score.burst_embedding.astype(dr_emb.dtype)
                dr_tile_ok[dm] = True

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


def pool_local_15fps_windows_for_r_idxs(
    spec: ResampleBurstSpec,
    timestamps_15fps: np.ndarray,
    sharpness_15fps: np.ndarray,
    frame_embs_15fps: np.ndarray,
    t_6fps: np.ndarray,
    r_frame: np.ndarray,
    student_model: Any,
    *,
    half_win_sec: float = 0.65,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pools up to `top_k` sharpest 15 fps frames inside `[tk - half_win_sec, tk + half_win_sec]` per `r_idx`.

    Preserves temporal onset/plateau/release shape and multi-award combo transitions (`+2 -> +3`)
    for downstream 1D TCN inference.
    """
    n_r = len(spec.r_idxs)
    if n_r == 0 or len(timestamps_15fps) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 5), dtype=np.float32),
            np.zeros((0, EMBED_DIM), dtype=np.float32),
        )
    windows: list[list[int]] = []
    for ri in spec.r_idxs:
        tk = float(t_6fps[int(r_frame[ri])])
        in_win = np.where(np.abs(timestamps_15fps - tk) <= half_win_sec)[0]
        if len(in_win) == 0:
            in_win = np.array([int(np.argmin(np.abs(timestamps_15fps - tk)))], dtype=np.int64)
        ranked = sorted(in_win.tolist(), key=lambda i: (-float(sharpness_15fps[i]), i))
        windows.append(sorted(ranked[: min(top_k, len(ranked))]))

    max_k = max(len(w) for w in windows)
    z_seq = np.zeros((n_r, max_k, EMBED_DIM), dtype=np.float32)
    m_seq = np.zeros((n_r, max_k), dtype=np.float32)
    for bi, w_idxs in enumerate(windows):
        k_i = len(w_idxs)
        z_seq[bi, :k_i] = frame_embs_15fps[w_idxs]
        m_seq[bi, :k_i] = 1.0
    pv_b, ps_b, emb_b, _aw = student_model.pool_embeddings_batch(z_seq, m_seq)
    return (
        np.asarray(pv_b, dtype=np.float32),
        np.asarray(ps_b, dtype=np.float32),
        np.asarray(emb_b, dtype=np.float32),
    )


class FastScaleAugStudentRunner:
    """Wrapper over `hand_student_v2_scaleaug` supporting ONNX CPU/CUDA and fast Apple MPS parity mode.

    Default (`device="cpu"` or `"cuda:0"`) delegates 100% to `HandStudentV2Inference` ONNX sessions.
    When `device="mps"` is requested on Apple Silicon and `student_v2.pt` exists alongside
    `student_v2_burst.onnx`, runs the DINOv2 frame encoder on MPS (~5x faster, <1.2e-5 parity)
    and pools burst embeddings with `student_v2_burst.onnx`.
    """

    def __init__(self, model_dir: Path | str, *, device: str = "cpu") -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self._onnx = HandStudentV2Inference(self.model_dir, device="cpu" if device == "mps" else device)
        self._mps_model: Any = None
        self.backend = self._onnx.backend

        if device == "mps":
            import torch

            pt_path = self.model_dir / "student_v2.pt"
            if torch.backends.mps.is_available() and pt_path.is_file():
                from rollmetrics.video.hand_student_v2 import MultiFrameHandStudentV2

                ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
                model = MultiFrameHandStudentV2(pretrained=False)
                model.load_state_dict(ckpt["state_dict"], strict=True)
                self._mps_model = model.to("mps").eval()
                self.backend = "torch:mps+onnx:burst"

    def encode_tiles(
        self,
        tiles_bgr: list[np.ndarray],
        *,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._mps_model is None:
            return self._onnx.encode_tiles(tiles_bgr, batch_size=batch_size)
        n = len(tiles_bgr)
        if n == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 5), dtype=np.float32),
                np.zeros((0, EMBED_DIM), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        import torch

        from rollmetrics.video.hand_student import _softmax, preprocess_batch

        pvs, pss, embs, attns = [], [], [], []
        with torch.no_grad():
            for s in range(0, n, batch_size):
                x = torch.from_numpy(preprocess_batch(tiles_bgr[s : s + batch_size])).to("mps")
                lv, ls, emb, al = self._mps_model.encode_frames(x)
                pvs.append(_softmax(lv.float().cpu().numpy()))
                pss.append(_softmax(ls.float().cpu().numpy()))
                embs.append(emb.float().cpu().numpy())
                attns.append(al.float().cpu().numpy().reshape(-1))
        return (
            np.concatenate(pvs, axis=0),
            np.concatenate(pss, axis=0),
            np.concatenate(embs, axis=0),
            np.concatenate(attns, axis=0),
        )

    def pool_embeddings_batch(
        self,
        z_seq: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._onnx.pool_embeddings_batch(z_seq, mask)


@contextlib.contextmanager
def temporary_masked_video(
    gcs_uri_or_path: str | Path,
    *,
    tmp_dir: Path = DEFAULT_BURST_TMP_DIR,
    match_id: str = "clip",
) -> Iterator[Path]:
    """Yields a local masked MP4 path, downloading from GCS if needed and deleting in `finally:`."""
    ref_str = assert_masked_video_uri(gcs_uri_or_path)
    if not ref_str.startswith("gs://"):
        local_p = Path(ref_str)
        if not local_p.is_file():
            raise FileNotFoundError(f"Local masked video missing: {local_p}")
        yield local_p
        return

    tmp_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(ref_str).name
    if "masked" not in suffix.lower():
        suffix = f"{match_id}_masked.mp4"
    dst = tmp_dir / f"{match_id}_{uuid.uuid4().hex[:8]}_{suffix}"
    try:
        proc = subprocess.run(
            ["gcloud", "storage", "cp", ref_str, str(dst)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not dst.is_file():
            raise RuntimeError(f"Failed downloading masked clip {ref_str}: {proc.stderr[-300:]}")
        yield dst
    finally:
        dst.unlink(missing_ok=True)
