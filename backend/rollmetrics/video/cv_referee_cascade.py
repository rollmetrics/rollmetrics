"""Full-FPS 6-Stage Cascaded Local CV Referee Scorer (IBJJF Rulebook v6.1/v6.2 + 2027).

Runs 100% locally ($0 API cost) with sequential frame streaming (`cap.grab` / `cap.retrieve`):
  Stage 0: Zero-leakage corner/scoreboard overlay masking + graphic-slide & scene-cut detection.
  Stage 1: Batched YOLO11s-Pose (MPS / CUDA / CPU) full-FPS multi-person detection & COCO-17 pose.
  Stage 2: Strict IBJJF Center-Referee isolation (hard dark-attire gate, standing uprightness,
           feet-on-mat horizon gate, corner-judge rejection, scene-cut-aware smooth tracking).
  Stage 3: Dynamic high-res padded square referee crop (with raised-arm headroom).
  Stage 4: Lossless active-arm cascade prefilter -> RTMW-l 133-keypoint WholeBody ONNX.
  Stage 5: IBJJF Rulebook gesture state machine (90-deg bent-elbow raise pp.10-11, single-arm
           level open-palm advantage p.10, PAROU! T-pose p.8, DQ crossed forearms X p.10,
           plus Rulebook p.9 penalty-pointing temporal suppression).
  Stage 6: Ramp-trimmed peak-sharpness fused hand pose (Zoomed MediaPipe HandLandmarker primary
           + high-confidence RTMW-l 21-pt fist fallback + flat-palm point deduction spread
           + Green/Yellow wristband HSV verification per IBJJF Art. 1.3.3).
"""

from __future__ import annotations

import queue
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from rollmetrics.video.ref_gesture_detector import (
    RefGestureKind,
    classify_ref_arm_posture,
    count_extended_fingers,
    detect_green_yellow_wristband_hsv,
)

GESTURE_POINTS_MAP: dict[str, int] = {
    RefGestureKind.TWO_FINGERS_VERTICAL.value: 2,
    RefGestureKind.THREE_FINGERS_VERTICAL.value: 3,
    RefGestureKind.FOUR_FINGERS_VERTICAL.value: 4,
}


class FrameMatchState(BaseModel):
    """Lightweight frame-level match & athlete state derived at zero extra inference cost from Stage 1 YOLO."""

    t_sec: float
    phase: str = "active_standing"
    athlete_posture: str = "unknown"
    pair_centroid_norm: tuple[float, float] | None = None
    ref_center_norm: tuple[float, float] | None = None
    isolated_ref: bool = True
    cum_pts_right: int = 0
    cum_pts_left: int = 0
    cum_adv_right: int = 0
    cum_adv_left: int = 0
    cum_pen_right: int = 0
    cum_pen_left: int = 0


class UncertaintyFlag(BaseModel):
    """Machine-readable failure-mode or uncertainty attribution per bout or event window."""

    code: str
    scope: str = "bout"
    t_start: float | None = None
    t_end: float | None = None
    timestamp_sec: float | None = None
    detail: str = ""


class CascadedRefEvent(BaseModel):
    """Single temporally consolidated referee gesture burst."""

    t_start: float
    t_end: float
    duration_sec: float
    kind: str
    arm: str
    votes: dict[str, int] = Field(default_factory=dict)
    wristband_detected: bool = False
    confidence: float = 0.85
    match_phase: str = ""
    low_hand_resolution: bool = False
    uncertainty_flags: list[str] = Field(default_factory=list)


class CascadedMatchTally(BaseModel):
    """Deterministic IBJJF match tally produced purely from local CV referee gestures."""

    pts_right: int = 0
    pts_left: int = 0
    adv_right: int = 0
    adv_left: int = 0
    pen_right: int = 0
    pen_left: int = 0
    dq: bool = False
    parou_count: int = 0
    deduction_count: int = 0
    wristband_arm_observed: str = "right"
    ref_visible_pct: float = 0.0
    frames_processed: int = 0
    rtmw_calls: int = 0
    events: list[CascadedRefEvent] = Field(default_factory=list)
    frame_states: list[FrameMatchState] = Field(default_factory=list)
    state_transitions: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty_flags: list[UncertaintyFlag] = Field(default_factory=list)
    uncertainty_codes: list[str] = Field(default_factory=list)


def _bgr_to_opencv_hsv(bgr: np.ndarray) -> np.ndarray:
    """Vectorized BGR uint8 -> OpenCV-compatible HSV uint8 (H in 0..179, S in 0..255, V in 0..255)."""
    arr = bgr.astype(np.float32)
    b, g, r = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-5
    rmax = nz & (cmax == r)
    gmax = nz & (cmax == g) & ~rmax
    bmax = nz & ~rmax & ~gmax

    h[rmax] = (30.0 * (((g[rmax] - b[rmax]) / delta[rmax]) % 6.0))
    h[gmax] = (30.0 * (((b[gmax] - r[gmax]) / delta[gmax]) + 2.0))
    h[bmax] = (30.0 * (((r[bmax] - g[bmax]) / delta[bmax]) + 4.0))

    s = np.where(cmax > 1e-5, (delta / np.maximum(cmax, 1e-5)) * 255.0, 0.0)
    out = np.stack([h, s, cmax], axis=-1)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _resize_bgr(
    bgr: np.ndarray,
    width: int,
    height: int,
    *,
    bicubic: bool = False,
    lanczos: bool = False,
) -> np.ndarray:
    if lanczos:
        resample = Image.Resampling.LANCZOS
    elif bicubic:
        resample = Image.Resampling.BICUBIC
    else:
        resample = Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(bgr).resize((width, height), resample=resample), dtype=np.uint8)


def _fast_thumb_bgr(bgr: np.ndarray, width: int = 160, height: int = 90) -> np.ndarray:
    """Zero-allocation strided thumbnail for fast slide/scene-cut checks on full frames."""
    h, w = bgr.shape[:2]
    if h >= height * 2 and w >= width * 2:
        sy = max(1, h // height)
        sx = max(1, w // width)
        return bgr[::sy, ::sx][:height, :width]
    return _resize_bgr(bgr, width, height)


def _laplacian_var_bgr(bgr: np.ndarray) -> float:
    """Pure NumPy discrete Laplacian variance on grayscale luminance."""
    if bgr.size == 0 or bgr.shape[0] < 3 or bgr.shape[1] < 3:
        return 0.0
    sub = bgr[::2, ::2] if min(bgr.shape[:2]) >= 200 else bgr
    gray = 0.114 * sub[:, :, 0].astype(np.float32) + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def is_graphic_slide_frame(small_bgr: np.ndarray) -> bool:
    """Detects IBJJF graphic slides (including photo-inset slides) via outer border ring."""
    if small_bgr.size == 0:
        return True
    hsv = _bgr_to_opencv_hsv(small_bgr)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    deep_blue = (h_ch >= 98) & (h_ch <= 132) & (s_ch >= 125) & (v_ch >= 25) & (v_ch <= 220)
    yellow_mat = (h_ch >= 16) & (h_ch <= 36) & (s_ch >= 90) & (v_ch >= 115)
    orange_wall = (h_ch >= 8) & (h_ch < 22) & (s_ch >= 105) & (v_ch >= 125)
    if float(deep_blue.mean()) > 0.58 and float((yellow_mat | orange_wall).mean()) < 0.015:
        return True
    # Check outer border ring (catches v11 photo-inset slides: ring_blue ~0.91-0.95 vs live mats <=0.59)
    bh, bw = small_bgr.shape[:2]
    my, mx = max(1, int(bh * 0.14)), max(1, int(bw * 0.12))
    ring_mask = np.zeros((bh, bw), dtype=bool)
    ring_mask[:my, :] = True
    ring_mask[bh - my :, :] = True
    ring_mask[:, :mx] = True
    ring_mask[:, bw - mx :] = True
    ring_blue = float(deep_blue[ring_mask].mean())
    ring_mat = float((yellow_mat | orange_wall)[ring_mask].mean())
    return ring_blue > 0.80 and ring_mat < 0.10


def mask_instructional_overlays(frame_bgr: np.ndarray) -> np.ndarray:
    """Conditionally masks bright white corner text badges without clipping raised referee hands."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    boxes = [
        (0, int(h * 0.12), 0, int(w * 0.28)),
        (0, int(h * 0.12), int(w * 0.76), w),
        (int(h * 0.88), h, 0, int(w * 0.24)),
    ]
    for y1, y2, x1, x2 in boxes:
        roi = out[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        # IBJJF text pills are bright low-saturation white rectangles
        white_mask = (roi[:, :, 0] > 205) & (roi[:, :, 1] > 205) & (roi[:, :, 2] > 205)
        if float(white_mask.mean()) >= 0.28:
            out[y1:y2, x1:x2] = 0
    return out


def _compute_neutral_gray_ratio(torso_bgr: np.ndarray) -> float:
    """Returns fraction of neutral medium-gray pixels (e.g. Smoothcomp/No-Gi referee polos)."""
    if torso_bgr.size == 0 or torso_bgr.shape[0] < 4 or torso_bgr.shape[1] < 4:
        return 0.0
    hsv = _bgr_to_opencv_hsv(torso_bgr)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    gray = (v_ch >= 92) & (v_ch <= 168) & (s_ch < 65)
    return float(gray.mean())


def compute_referee_attire_ratios(torso_bgr: np.ndarray) -> tuple[float, float, float]:
    """Returns `(dark_suit_ratio, white_gi_ratio, blue_gi_ratio)` on a referee/athlete torso patch."""
    if torso_bgr.size == 0 or torso_bgr.shape[0] < 4 or torso_bgr.shape[1] < 4:
        return 0.0, 0.0, 0.0
    hsv = _bgr_to_opencv_hsv(torso_bgr)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    dark_suit = ((v_ch < 58) & (s_ch < 175)) | ((v_ch < 95) & (s_ch < 120))
    white_gi = (v_ch > 165) & (s_ch < 55)
    blue_gi = (h_ch >= 98) & (h_ch <= 132) & (s_ch >= 140) & (v_ch >= 68)
    return float(dark_suit.mean()), float(white_gi.mean()), float(blue_gi.mean())


def isolate_center_referee_coco17(
    boxes_xyxy: np.ndarray,
    kpts_xy: np.ndarray,
    kpts_conf: np.ndarray,
    w: int,
    h: int,
    prev_center: tuple[float, float] | None = None,
    frame_bgr: np.ndarray | None = None,
    boxes_conf: np.ndarray | None = None,
    require_dark_attire: bool = True,
) -> tuple[int, tuple[float, float, float, float], np.ndarray] | None:
    """Stage 2: Isolates the standing dark-attire IBJJF center referee with zero false positives."""
    if len(boxes_xyxy) == 0 or len(kpts_xy) == 0:
        return None

    best_idx = -1
    best_score = -1e9
    n_cands = min(len(boxes_xyxy), len(kpts_xy))

    # Precompute tightly paired/overlapping person flags so standing No-Gi athletes in dark rashguards
    # clinching inside the grappling pair do not steal isolation from an outside standing referee.
    entangled_with_partner = [False] * n_cands
    if n_cands >= 2 and w > 0 and h > 0:
        centers: list[tuple[float, float, float, float, float, float, bool]] = []
        for idx_p in range(n_cands):
            c_ok = boxes_conf is None or idx_p >= len(boxes_conf) or float(boxes_conf[idx_p]) >= 0.40
            px1, py1, px2, py2 = [float(v) for v in boxes_xyxy[idx_p]]
            pbh = max(1.0, py2 - py1)
            centers.append((0.5 * (px1 + px2) / w, 0.5 * (py1 + py2) / h, px1, py1, px2, py2, c_ok and pbh >= 0.11 * h))
        for a_i in range(n_cands):
            if not centers[a_i][6]:
                continue
            ax, ay, ax1, ay1, ax2, ay2, _ = centers[a_i]
            for b_i in range(a_i + 1, n_cands):
                if not centers[b_i][6]:
                    continue
                bx, by, bx1, by1, bx2, by2, _ = centers[b_i]
                dist_n = float(np.hypot(ax - bx, ay - by))
                iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
                ih = max(0.0, min(ay2, by2) - max(ay1, by1))
                min_area = max(1.0, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
                iou_small = (iw * ih) / min_area
                if dist_n < 0.11 or iou_small >= 0.22:
                    entangled_with_partner[a_i] = True
                    entangled_with_partner[b_i] = True

    has_non_entangled_standing = any(
        not entangled_with_partner[k]
        and (boxes_conf is None or k >= len(boxes_conf) or float(boxes_conf[k]) >= 0.45)
        and (float(boxes_xyxy[k][3]) - float(boxes_xyxy[k][1])) >= h * 0.165
        for k in range(n_cands)
    )

    for i in range(n_cands):
        if boxes_conf is not None and i < len(boxes_conf) and float(boxes_conf[i]) < 0.45:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        cx_n = cx / w
        track_dist_n = (
            float(np.hypot((cx - prev_center[0]) / w, (cy - prev_center[1]) / h))
            if prev_center is not None
            else 1.0
        )
        # Must be standing-scale person with feet on the mat horizon; allow bh/bw >= 0.70 for T-pose (PAROU!)
        # or 0.55 when already tracked, and y2 >= 0.32*h (further gated by standing ankles + attire below).
        kp = kpts_xy[i]
        kc = kpts_conf[i]
        if len(kp) < 17:
            continue
        wide_standing_fg = max(float(kc[15]), float(kc[16])) >= 0.28 and y2 >= h * 0.48
        min_bh = h * 0.142 if wide_standing_fg else h * 0.165
        min_aspect = 0.55 if (prev_center is not None and track_dist_n <= 0.16) else 0.70
        if bh < min_bh or (bh / bw) < min_aspect or y2 < h * 0.32:
            continue
        all_torso_conf = min(float(kc[5]), float(kc[6]), float(kc[11]), float(kc[12])) >= 0.30
        edge_clipped = (cx_n < 0.14 or cx_n > 0.86 or track_dist_n <= 0.18) and (
            max(float(kc[5]), float(kc[6])) >= 0.35 and max(float(kc[11]), float(kc[12])) >= 0.35
        )
        if not all_torso_conf and not edge_clipped:
            continue

        if all_torso_conf:
            sh_x = 0.5 * (float(kp[5][0]) + float(kp[6][0]))
            sh_y = 0.5 * (float(kp[5][1]) + float(kp[6][1]))
            hip_x = 0.5 * (float(kp[11][0]) + float(kp[12][0]))
            hip_y = 0.5 * (float(kp[11][1]) + float(kp[12][1]))
        else:
            s_idx = 5 if float(kc[5]) >= float(kc[6]) else 6
            h_idx = 11 if float(kc[11]) >= float(kc[12]) else 12
            sh_x, sh_y = float(kp[s_idx][0]), float(kp[s_idx][1])
            hip_x, hip_y = float(kp[h_idx][0]), float(kp[h_idx][1])
        torso_dy = hip_y - sh_y
        torso_dx = abs(hip_x - sh_x)
        # Standing legs vs seated corner-judge disambiguation
        leg_bonus = 0.0
        seated_pen = 0.0
        leg_ext = 0.0
        has_ankles = max(float(kc[15]), float(kc[16])) >= 0.28
        if has_ankles:
            ank_y = max(float(kp[15][1]), float(kp[16][1]))
            leg_ext = (ank_y - hip_y) / max(1.0, torso_dy)
            if leg_ext >= 0.85:
                leg_bonus = 0.55
            elif leg_ext < 0.65:
                seated_pen = 0.85

        if has_ankles and leg_ext >= 0.80 and y2 >= h * 0.48:
            min_torso_dy = h * 0.048
        elif prev_center is not None and track_dist_n <= 0.14:
            min_torso_dy = h * 0.056 if (has_ankles and leg_ext >= 0.72) else h * 0.062
        else:
            min_torso_dy = h * 0.075
        lean_slope = (
            0.78
            if (prev_center is not None and track_dist_n <= 0.14 and has_ankles and leg_ext >= 0.70 and torso_dy >= h * 0.052)
            else (0.85 if (has_ankles and leg_ext >= 0.78 and torso_dy >= h * 0.048) else 1.35)
        )
        if torso_dy < min_torso_dy or torso_dy < torso_dx * lean_slope:
            continue

        # Keypoint-anchored IBJJF attire gate: sample strictly between shoulders & hips
        # so extended horizontal/T-pose arms never widen the sample onto a blue mat wall.
        # Supports dark IBJJF polos and neutral-gray Smoothcomp/No-Gi polos paired with dark slacks.
        attire_bonus = 0.0
        if frame_bgr is not None:
            pad_x = max(4.0, abs(float(kp[5][0]) - float(kp[6][0])) * 0.15)
            tx1 = max(0, int(min(float(kp[5][0]), float(kp[6][0]), float(kp[11][0]), float(kp[12][0])) - pad_x))
            tx2 = min(w, int(max(float(kp[5][0]), float(kp[6][0]), float(kp[11][0]), float(kp[12][0])) + pad_x))
            ty1 = max(0, int(sh_y + torso_dy * 0.12))
            ty2 = min(h, int(hip_y))
            torso_patch = frame_bgr[ty1:ty2, tx1:tx2]
            dark_r, white_r, blue_r = compute_referee_attire_ratios(torso_patch)
            if require_dark_attire:
                if white_r >= 0.30 or blue_r >= 0.30:
                    continue
                if dark_r < 0.25:
                    gray_r = _compute_neutral_gray_ratio(torso_patch)
                    gray_ok = False
                    if (dark_r + gray_r) >= 0.38 and has_ankles and leg_ext >= 0.80:
                        ly1 = max(0, int(hip_y + torso_dy * 0.05))
                        ly2 = min(h, int(max(float(kp[15][1]), float(kp[16][1]))))
                        if ly2 > ly1 + 4:
                            ld, lw_r, lb_r = compute_referee_attire_ratios(frame_bgr[ly1:ly2, tx1:tx2])
                            if (
                                ld >= 0.28
                                and lw_r < 0.25
                                and lb_r < 0.25
                                and (y2 >= h * 0.48 or ((dark_r + gray_r) >= 0.42 and ld >= 0.35))
                            ):
                                gray_ok = True
                    elif prev_center is not None and track_dist_n <= 0.10 and (dark_r + gray_r) >= 0.45 and y2 >= h * 0.48:
                        gray_ok = True
                    if not gray_ok:
                        continue
                    if y2 < h * 0.48 and not (has_ankles and leg_ext >= 0.70):
                        continue
                    attire_bonus = (dark_r + 0.55 * gray_r) * 1.5
                else:
                    if y2 < h * 0.48 and not (
                        (has_ankles and leg_ext >= 0.70 and dark_r >= 0.32)
                        or (not has_ankles and torso_dy >= h * 0.075 and y2 >= h * 0.44 and dark_r >= 0.45)
                        or (not has_ankles and torso_dy >= h * 0.085 and dark_r >= 0.35)
                    ):
                        continue
                    attire_bonus = dark_r * 1.6
            else:
                if y2 < h * 0.48 and not ((has_ankles and leg_ext >= 0.70) or (not has_ankles and torso_dy >= h * 0.085)):
                    continue
                attire_bonus = dark_r * 1.6
        elif y2 < h * 0.48 and not ((has_ankles and leg_ext >= 0.70) or (not has_ankles and torso_dy >= h * 0.085)):
            continue

        # Corner referees sit near left/right mat edges; center referee stands closer to center
        edge_pen = 0.65 if (cx_n < 0.12 or cx_n > 0.88) else (0.25 if (cx_n < 0.18 or cx_n > 0.82) else 0.0)

        track_bonus = 0.0
        if prev_center is not None:
            track_bonus = max(-0.60, 0.65 - track_dist_n * 2.2)

        pair_pen = (
            0.80
            if (
                entangled_with_partner[i]
                and has_non_entangled_standing
                and (prev_center is None or track_dist_n > 0.14)
            )
            else 0.0
        )

        fg_bonus = min(0.28, max(0.0, (y2 / h - 0.54) * 1.4)) if (has_ankles and leg_ext >= 0.80) else 0.0
        upright = min(4.0, torso_dy / max(0.02 * h, torso_dx + 0.015 * h))
        aspect = min(3.2, bh / bw)
        score = (
            (torso_dy / h) * upright * 2.5
            + aspect * 0.35
            + attire_bonus
            + leg_bonus
            + fg_bonus
            + track_bonus
            - seated_pen
            - edge_pen
            - pair_pen
        )
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        return None
    b = boxes_xyxy[best_idx]
    return best_idx, (float(b[0]), float(b[1]), float(b[2]), float(b[3])), kpts_xy[best_idx]


def crop_referee_for_wholebody(
    frame_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    *,
    kp17: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], list[float]]:
    """Stage 3: Crops a square ROI around the referee + local bbox with 28% top headroom."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bh = max(80.0, y2 - y1)
    bw = max(50.0, x2 - x1)
    cx = 0.5 * (x1 + x2)
    cy = y1 + bh * 0.40
    side = int(min(max(bh * 1.50, bw * 2.1, 256.0), min(w, h)))
    cx1 = max(0, min(w - side, int(cx - side / 2)))
    cy1 = max(0, min(h - side, int(cy - side / 2)))
    cx2 = min(w, cx1 + side)
    cy2 = min(h, cy1 + side)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    lx1 = max(0.0, x1 - cx1 - 12.0)
    ly1 = max(0.0, y1 - cy1 - bh * 0.28)
    lx2 = min(float(cw), x2 - cx1 + 12.0)
    ly2 = min(float(ch), y2 - cy1 + 12.0)
    if kp17 is not None and len(kp17) >= 11:
        for w_idx in (9, 10):
            wy = float(kp17[w_idx, 1])
            if wy > 0.0:
                ly1 = min(ly1, max(0.0, wy - cy1 - bh * 0.18))
    return crop, (cx1, cy1, cx2, cy2), [lx1, ly1, lx2, ly2]


def _is_arm_gesture_candidate(
    kp17: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    w: int,
    h: int,
    *,
    kp17_conf: np.ndarray | None = None,
) -> bool:
    """Fast Stage-4 prefilter normalizing COCO-17 keypoints into the referee crop before posture check."""
    if len(kp17) < 17:
        return is_referee_arm_active(kp17, box_xyxy=box_xyxy)
    x1, y1, x2, y2 = box_xyxy
    bh = max(80.0, y2 - y1)
    bw = max(50.0, x2 - x1)
    cx = 0.5 * (x1 + x2)
    cy = y1 + bh * 0.40
    side = float(max(1, int(min(max(bh * 1.50, bw * 2.1, 256.0), min(w, h)))))
    cx1 = max(0.0, min(float(w) - side, float(int(cx - side / 2.0))))
    cy1 = max(0.0, min(float(h) - side, float(int(cy - side / 2.0))))
    kp_norm = [((float(x) - cx1) / side, (float(y) - cy1) / side) for x, y in kp17[:17]]
    post = classify_ref_arm_posture(
        kp_norm,
        vertical_angle_deg=35.0,
        horizontal_max_angle_deg=30.0,
        layout="coco17",
    )
    if post.posture not in ("neutral", "occluded"):
        return True
    sh_y = 0.5 * (float(kp17[5, 1]) + float(kp17[6, 1]))
    hip_y = 0.5 * (float(kp17[11, 1]) + float(kp17[12, 1]))
    torso_h = max(12.0, hip_y - sh_y)
    high_thresh = sh_y + torso_h * 0.02
    for idx_w in (9, 10):
        wy = float(kp17[idx_w, 1])
        has_pt = (kp17_conf is not None and float(kp17_conf[idx_w]) >= 0.20) or wy > 0.0
        if has_pt and wy < high_thresh:
            return True
    return False


def is_referee_arm_active(
    kp17: np.ndarray,
    box_xyxy: tuple[float, float, float, float] | None = None,
) -> bool:
    """Stage 4 fast prefilter: True when COCO-17 arm posture matches an IBJJF signal candidate."""
    if len(kp17) < 17:
        return True
    ls, rs = kp17[5], kp17[6]
    le, re = kp17[7], kp17[8]
    lw, rw = kp17[9], kp17[10]
    lh, rh = kp17[11], kp17[12]
    sh_x = 0.5 * (float(ls[0]) + float(rs[0]))
    sh_y = 0.5 * (float(ls[1]) + float(rs[1]))
    hip_y = 0.5 * (float(lh[1]) + float(rh[1]))
    torso_h = max(12.0, hip_y - sh_y)
    sh_w = max(10.0, abs(float(ls[0]) - float(rs[0])))

    lw_y, rw_y = float(lw[1]), float(rw[1])
    le_y, re_y = float(le[1]), float(re[1])
    chest_thresh = sh_y + torso_h * 0.56
    elbow_thresh = sh_y + torso_h * 0.30
    ext_y_thresh = hip_y - torso_h * 0.12
    if (1.0 < lw_y < chest_thresh) or (1.0 < rw_y < chest_thresh):
        return True
    if (1.0 < le_y < elbow_thresh) or (1.0 < re_y < elbow_thresh):
        return True
    if (1.0 < lw_y < ext_y_thresh and abs(float(lw[0]) - float(ls[0])) > sh_w * 0.48) or (
        1.0 < rw_y < ext_y_thresh and abs(float(rw[0]) - float(rs[0])) > sh_w * 0.48
    ):
        return True
    if box_xyxy is not None and float(box_xyxy[1]) < 60.0 and (lw_y <= 1.0 or rw_y <= 1.0):
        return True

    if box_xyxy is not None:
        x1, y1, x2, y2 = box_xyxy
        bh = max(80.0, y2 - y1)
        bw = max(50.0, x2 - x1)
        scale = max(bh * 1.50, bw * 2.1, 256.0)
        ox = 0.5 * (x1 + x2) - 0.5 * scale
        oy = (y1 + bh * 0.40) - 0.5 * scale
    else:
        scale = max(80.0, torso_h * 3.0)
        ox = sh_x - 0.5 * scale
        oy = sh_y - 0.35 * scale
    kp_norm = [((float(x) - ox) / scale, (float(y) - oy) / scale) for x, y in kp17[:17]]
    post = classify_ref_arm_posture(
        kp_norm,
        vertical_angle_deg=20.0,
        horizontal_max_angle_deg=30.0,
        layout="coco17",
    )
    return post.posture not in ("neutral", "occluded")


def normalize_hand_21_px(hand_xy: np.ndarray) -> list[tuple[float, float]]:
    """Normalizes 21 pixel-space hand keypoints into [0, 1] square coordinates."""
    xs = hand_xy[:, 0]
    ys = hand_xy[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    span = max(8.0, max_x - min_x, max_y - min_y)
    return [((float(x) - min_x) / span, (float(y) - min_y) / span) for x, y in hand_xy]


def classify_hand_ibjjf(
    hand_lms: list[Any],
    *,
    hand_span_px: float | None = None,
) -> tuple[str, int]:
    """Classifies 21 hand landmarks into IBJJF +2/+3/+4, penalty_fist, or flat-palm point_deduction."""
    res = count_extended_fingers(hand_lms)
    if res.finger_count == 5:
        return RefGestureKind.POINT_DEDUCTION.value, 5
    if res.finger_count == 4 and set(res.extended_fingers) == {"index", "middle", "ring", "pinky"}:
        def _xy(p: Any) -> tuple[float, float]:
            if isinstance(p, tuple | list):
                return float(p[0]), float(p[1])
            return float(p.x), float(p.y)

        wrist = _xy(hand_lms[0])
        mid_mcp = _xy(hand_lms[9])
        palm_len = max(1e-4, float(np.hypot(wrist[0] - mid_mcp[0], wrist[1] - mid_mcp[1])))
        tips = [_xy(hand_lms[i]) for i in (8, 12, 16, 20)]
        spread = sum(float(np.hypot(tips[i + 1][0] - tips[i][0], tips[i + 1][1] - tips[i][1])) for i in range(3)) / 3.0
        min_spread_ratio = 0.17 if (hand_span_px is not None and hand_span_px < 72.0) else 0.27
        if (spread / palm_len) < min_spread_ratio:
            return RefGestureKind.POINT_DEDUCTION.value, 4
    if res.gesture_kind != RefGestureKind.NONE:
        return res.gesture_kind.value, res.finger_count
    return "none", res.finger_count


def extract_zoomed_hand_rgb(
    ref_crop_bgr: np.ndarray,
    kp133: np.ndarray,
    arm: str,
    *,
    pad_scale: float = 0.60,
    contrast_norm: bool = True,
) -> np.ndarray | None:
    """Extracts and Lanczos-upscales (`>=224px`) the signaling hand ROI with contrast norm & edge padding."""
    ch, cw = ref_crop_bgr.shape[:2]
    h_slice = kp133[112:133] if arm == "right" else kp133[91:112]
    xs, ys = h_slice[:, 0], h_slice[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    span = max(24.0, max_x - min_x, max_y - min_y)
    pad = span * pad_scale
    raw_x1, raw_y1 = int(min_x - pad), int(min_y - pad)
    raw_x2, raw_y2 = int(max_x + pad), int(max_y + pad)
    x1, y1 = max(0, raw_x1), max(0, raw_y1)
    x2, y2 = min(cw, raw_x2), min(ch, raw_y2)
    if (x2 - x1) < 14 or (y2 - y1) < 14:
        return None
    sub = ref_crop_bgr[y1:y2, x1:x2]
    pt, pb = max(0, -raw_y1), max(0, raw_y2 - ch)
    pl, pr = max(0, -raw_x1), max(0, raw_x2 - cw)
    if pt or pb or pl or pr:
        sub = np.pad(sub, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
    rgb = sub[:, :, ::-1].copy()
    if contrast_norm and rgb.size > 0:
        p2, p98 = np.percentile(rgb, (2.0, 98.0))
        dyn = float(p98 - p2)
        if 12.0 <= dyn < 130.0:
            stretched = (rgb.astype(np.float32) - float(p2)) * (255.0 / dyn)
            rgb = np.clip(np.round(stretched), 0.0, 255.0).astype(np.uint8)
    if min(rgb.shape[:2]) < 224:
        sc = 224.0 / float(min(rgb.shape[:2]))
        rgb = _resize_bgr(rgb, int(rgb.shape[1] * sc), int(rgb.shape[0] * sc), lanczos=True)
    return np.ascontiguousarray(rgb)


def extract_wristband_patch_rgb(ref_crop_bgr: np.ndarray, kp133: np.ndarray, arm: str) -> np.ndarray | None:
    """Extracts forearm/wrist RGB patch to verify the IBJJF Green/Yellow wristband (Art. 1.3.3)."""
    ch, cw = ref_crop_bgr.shape[:2]
    w_idx, e_idx = (10, 8) if arm == "right" else (9, 7)
    wx, wy = float(kp133[w_idx, 0]), float(kp133[w_idx, 1])
    ex, ey = float(kp133[e_idx, 0]), float(kp133[e_idx, 1])
    px = wx + (ex - wx) * 0.18
    py = wy + (ey - wy) * 0.18
    rad = max(10, int(np.hypot(wx - ex, wy - ey) * 0.25))
    x1, y1 = max(0, int(px - rad)), max(0, int(py - rad))
    x2, y2 = min(cw, int(px + rad)), min(ch, int(py + rad))
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return None
    return np.ascontiguousarray(ref_crop_bgr[y1:y2, x1:x2, ::-1])


def extract_frame_match_state(
    t_sec: float,
    boxes_xyxy: np.ndarray,
    kpts_xy: np.ndarray,
    kpts_conf: np.ndarray,
    w: int,
    h: int,
    *,
    ref_idx: int | None = None,
    ref_box: tuple[float, float, float, float] | None = None,
    boxes_conf: np.ndarray | None = None,
) -> FrameMatchState:
    """Derives lightweight frame-level match phase and athlete posture from Stage 1 YOLO11s-Pose."""
    ref_center_norm: tuple[float, float] | None = None
    if ref_box is not None and w > 0 and h > 0:
        ref_center_norm = (
            round(0.5 * (float(ref_box[0]) + float(ref_box[2])) / float(w), 4),
            round(0.5 * (float(ref_box[1]) + float(ref_box[3])) / float(h), 4),
        )

    n_cands = min(len(boxes_xyxy), len(kpts_xy))
    non_ref: list[tuple[float, float, str]] = []
    for i in range(n_cands):
        if ref_idx is not None and i == ref_idx:
            continue
        if boxes_conf is not None and i < len(boxes_conf) and float(boxes_conf[i]) < 0.35:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        if h <= 0 or w <= 0 or bh < h * 0.08:
            continue
        cx_n = 0.5 * (x1 + x2) / float(w)
        cy_n = 0.5 * (y1 + y2) / float(h)
        if cx_n < 0.05 or cx_n > 0.95 or y2 < h * 0.22:
            continue
        kp = kpts_xy[i]
        kc = kpts_conf[i]
        is_standing = False
        if len(kp) >= 17 and min(float(kc[5]), float(kc[6]), float(kc[11]), float(kc[12])) >= 0.25:
            sh_y = 0.5 * (float(kp[5][1]) + float(kp[6][1]))
            hip_y = 0.5 * (float(kp[11][1]) + float(kp[12][1]))
            sh_x = 0.5 * (float(kp[5][0]) + float(kp[6][0]))
            hip_x = 0.5 * (float(kp[11][0]) + float(kp[12][0]))
            tdy = hip_y - sh_y
            tdx = abs(hip_x - sh_x)
            leg_ext = 0.0
            if max(float(kc[15]), float(kc[16])) >= 0.25:
                leg_ext = (max(float(kp[15][1]), float(kp[16][1])) - hip_y) / max(1.0, tdy)
            if tdy >= h * 0.07 and tdy >= tdx * 0.90 and (leg_ext >= 0.60 or (bh / bw) >= 1.25):
                is_standing = True
        elif (bh / bw) >= 1.35 and bh >= h * 0.16:
            is_standing = True
        non_ref.append((cx_n, cy_n, "standing" if is_standing else "grounded"))

    pair_centroid: tuple[float, float] | None = None
    posture = "unknown"
    if len(non_ref) >= 2:
        best_d = 1e9
        best_pair: tuple[tuple[float, float, str], tuple[float, float, str]] | None = None
        for a_i in range(len(non_ref)):
            ax, ay, ap = non_ref[a_i]
            for b_i in range(a_i + 1, len(non_ref)):
                bx, by, bp = non_ref[b_i]
                d = float(np.hypot(ax - bx, ay - by))
                if d < best_d:
                    best_d = d
                    best_pair = ((ax, ay, ap), (bx, by, bp))
        if best_pair is not None and best_d <= 0.36:
            pa, pb = best_pair
            pair_centroid = (round(0.5 * (pa[0] + pb[0]), 4), round(0.5 * (pa[1] + pb[1]), 4))
            if pa[2] == pb[2]:
                posture = pa[2]
            else:
                posture = "mixed"
    elif len(non_ref) == 1:
        nx, ny, npst = non_ref[0]
        pair_centroid = (round(nx, 4), round(ny, 4))
        posture = npst

    isolated_ref = True
    if ref_center_norm is not None and pair_centroid is not None:
        ref_dist = float(np.hypot(ref_center_norm[0] - pair_centroid[0], ref_center_norm[1] - pair_centroid[1]))
        isolated_ref = ref_dist >= 0.14

    if posture in ("grounded", "mixed"):
        phase = "active_ground"
    elif posture == "standing":
        phase = "active_standing"
    elif ref_center_norm is None and pair_centroid is None:
        phase = "pre_match"
    else:
        phase = "active_standing"

    return FrameMatchState(
        t_sec=round(float(t_sec), 2),
        phase=phase,
        athlete_posture=posture,
        pair_centroid_norm=pair_centroid,
        ref_center_norm=ref_center_norm,
        isolated_ref=isolated_ref,
    )


def filter_and_tally_ibjjf_events(
    raw_events: list[CascadedRefEvent],
    *,
    wristband_arm_observed: str = "right",
    ref_visible_pct: float = 0.0,
    frames_processed: int = 0,
    rtmw_calls: int = 0,
    frame_states: list[FrameMatchState] | None = None,
    has_uncounted_back_turned: bool = False,
    occluded_frames: int = 0,
    active_window_frames: int = 0,
    frozen_camera_feed: bool = False,
) -> CascadedMatchTally:
    """Applies IBJJF Rulebook p.9 temporal pointing suppression + deterministic score tally."""
    # 1. Suppress horizontal pointing bursts that immediately precede/follow a Penalty, Stop, or DQ
    #    (Rulebook pp. 8-10: Ref points to athlete's chest/belt right before Penalty Fist or after DQ X).
    anchors = [
        e for e in raw_events
        if e.kind in (
            RefGestureKind.PENALTY_FIST.value,
            RefGestureKind.MATCH_END_X_ARMS.value,
            RefGestureKind.PAROU_STOP.value,
        )
    ]
    filtered: list[CascadedRefEvent] = []
    for ev in raw_events:
        if ev.kind == "vertical_arm_uncounted":
            continue
        if ev.kind == RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value:
            # True advantage requires >= 0.32s steady hold AND not coupled to a penalty/stop/DQ
            if ev.duration_sec < 0.32:
                continue
            coupled = any(
                (a.t_start - 3.5) <= ev.t_end and ev.t_start <= (a.t_end + 2.5)
                for a in anchors
            )
            if coupled:
                continue
        filtered.append(ev)

    pts = {"right": 0, "left": 0}
    adv = {"right": 0, "left": 0}
    pen = {"right": 0, "left": 0}
    dq = False
    parou_count = 0
    deduction_count = 0
    last_pt: dict[str, tuple[float, int] | None] = {"right": None, "left": None}
    last_pt_end: dict[str, float] = {"right": -99.0, "left": -99.0}
    recent_pts: dict[str, list[tuple[float, float, int]]] = {"right": [], "left": []}
    last_adv_ts: dict[str, float] = {"right": -99.0, "left": -99.0}
    last_pen_ts: dict[str, float] = {"right": -99.0, "left": -99.0}

    score_checkpoints: list[tuple[float, dict[str, int], dict[str, int], dict[str, int], bool]] = []
    parou_windows: list[tuple[float, float]] = []
    post_match_start: float | None = None

    raw_states = sorted(frame_states or [], key=lambda s: float(s.t_sec))
    first_active_t = next((float(s.t_sec) for s in raw_states if s.phase in ("active_standing", "active_ground")), None)
    max_event_t = max((float(e.t_end) for e in filtered), default=0.0)
    max_state_t = max((float(s.t_sec) for s in raw_states), default=0.0)
    bout_end_t = max(max_event_t, max_state_t)
    tail_ground_max = max((float(s.t_sec) for s in raw_states if s.phase == "active_ground"), default=0.0)
    is_full_length_bout = max_event_t >= 75.0
    min_pt_hold_sec = 0.85 if is_full_length_bout else 0.0
    wb_confirmed_bout = wristband_arm_observed in ("right", "left") and any(
        e.wristband_detected
        and e.kind in (*GESTURE_POINTS_MAP.keys(), RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value, RefGestureKind.PENALTY_FIST.value)
        for e in filtered
    )
    opp_wb_arm = "left" if wristband_arm_observed == "right" else "right"

    # Detect post-match winner-raise clusters (>=3 same-arm vertical holds within 35s in final 115s)
    winner_raise_start: float | None = None
    if is_full_length_bout:
        tail_pts = [
            e
            for e in filtered
            if e.kind in GESTURE_POINTS_MAP
            and e.duration_sec >= min_pt_hold_sec
            and float(e.t_start) >= max_event_t - 115.0
        ]
        for ti in range(len(tail_pts) - 2):
            anchor_ev = tail_pts[ti]
            cluster = [
                x
                for x in tail_pts[ti:]
                if float(x.t_start) - float(anchor_ev.t_start) <= 35.0 and x.arm == anchor_ev.arm
            ]
            later_ground = any(
                float(s.t_sec) >= float(cluster[-1].t_end) + 5.0 and s.phase == "active_ground"
                for s in raw_states
            )
            if len(cluster) >= 3 and not later_ground:
                winner_raise_start = float(anchor_ev.t_start)
                break

    for idx, ev in enumerate(filtered):
        kind = ev.kind
        arm = ev.arm
        ts = ev.t_start
        if (
            first_active_t is not None
            and ts < 1.8
            and (ev.t_end + 1.0) < first_active_t
            and ev.duration_sec < 0.85
            and kind not in (RefGestureKind.PAROU_STOP.value, RefGestureKind.MATCH_END_X_ARMS.value)
        ):
            continue
        if kind == RefGestureKind.MATCH_END_X_ARMS.value:
            later_scoring = any(
                o.t_start >= ev.t_end + 12.0
                and (o.kind in GESTURE_POINTS_MAP or o.kind == RefGestureKind.PAROU_STOP.value)
                for o in filtered[idx + 1 :]
            )
            later_active_sts = [
                s
                for s in raw_states
                if float(s.t_sec) >= ev.t_end + 8.0
                and s.phase in ("active_ground", "active_standing")
                and s.pair_centroid_norm is not None
            ]
            later_active_resume = (
                len(later_active_sts) >= 3
                and (float(later_active_sts[-1].t_sec) - float(later_active_sts[0].t_sec)) >= 6.0
            )
            near_parou = any(
                a.kind == RefGestureKind.PAROU_STOP.value
                and (a.t_start - 2.0) <= ev.t_end
                and ev.t_start <= (a.t_end + 3.0)
                for a in anchors
            )
            if later_active_resume or (later_scoring and (ev.duration_sec < 1.50 or near_parou)):
                continue
            dq = True
            post_match_start = float(ev.t_start)
            score_checkpoints.append((ts, dict(pts), dict(adv), dict(pen), True))
            # IBJJF Art. 2.1: Match End / DQ crossed forearms terminates the match immediately;
            # subsequent post-match belt-pointing or winner wrist-raising cannot score.
            break
        if kind == RefGestureKind.PAROU_STOP.value:
            parou_count += 1
            parou_windows.append((float(ev.t_start), float(ev.t_end) + 2.5))
            continue
        if arm not in ("right", "left"):
            continue
        if wb_confirmed_bout:
            if ev.wristband_detected:
                arm = wristband_arm_observed
            elif (
                "ref_back_turned_or_occluded" in ev.uncertainty_flags
                and arm == wristband_arm_observed
            ):
                arm = opp_wb_arm
        opp = "left" if arm == "right" else "right"

        if kind in GESTURE_POINTS_MAP:
            dur_ev = float(ev.duration_sec)
            if dur_ev < min_pt_hold_sec:
                continue
            if is_full_length_bout and ev.match_phase == "parou_reset":
                continue
            if is_full_length_bout and ev.votes:
                tot_v = sum(int(v) for v in ev.votes.values())
                win_v = int(ev.votes.get(kind, 0))
                bad_v = int(ev.votes.get(RefGestureKind.PENALTY_FIST.value, 0)) + int(
                    ev.votes.get(RefGestureKind.POINT_DEDUCTION.value, 0)
                )
                if tot_v > 0:
                    if win_v < 3 or (win_v / tot_v) < 0.45:
                        continue
                    if (bad_v / tot_v) > 0.33:
                        continue
            if is_full_length_bout and bout_end_t >= 150.0 and ts >= (bout_end_t - 26.0) and tail_ground_max <= ts + 2.0:
                near_st = min(raw_states, key=lambda s: abs(float(s.t_sec) - ts), default=None)
                near_phase = near_st.phase if near_st is not None else ""
                tot_vt = sum(int(v) for v in (ev.votes or {}).values())
                win_vt = int((ev.votes or {}).get(kind, 0))
                if near_phase == "active_standing" and (
                    kind in (RefGestureKind.THREE_FINGERS_VERTICAL.value, RefGestureKind.FOUR_FINGERS_VERTICAL.value)
                    or dur_ev < 1.35
                    or (tot_vt > 0 and win_vt < 6)
                ):
                    continue
            if winner_raise_start is not None and ts >= winner_raise_start:
                if post_match_start is None:
                    post_match_start = winner_raise_start
                continue
            val = GESTURE_POINTS_MAP[kind]
            prev = last_pt[arm]
            if prev is not None and (ts - prev[0]) < 4.0 and prev[1] == val:
                continue
            if any((ts - p_end) < 3.6 and p_val == val for (_, p_end, p_val) in recent_pts[arm]):
                continue
            pts[arm] += val
            last_pt[arm] = (ts, val)
            last_pt_end[arm] = float(ev.t_end)
            recent_pts[arm].append((ts, float(ev.t_end), val))
        elif kind == RefGestureKind.POINT_DEDUCTION.value:
            if ev.low_hand_resolution or is_full_length_bout:
                continue
            prev = last_pt[arm]
            if prev is not None and (ts - last_pt_end[arm]) < 0.85 and ev.duration_sec < 0.55:
                continue
            pd_votes = int(ev.votes.get(RefGestureKind.POINT_DEDUCTION.value, 0))
            pt_vote_sum = sum(int(ev.votes.get(k, 0)) for k in GESTURE_POINTS_MAP)
            if prev is None and (ev.duration_sec < 0.55 or (pt_vote_sum > 0 and pd_votes <= pt_vote_sum)):
                continue
            deduction_count += 1
            if prev is not None and (ts - prev[0]) <= 15.0:
                pts[arm] = max(0, pts[arm] - prev[1])
                last_pt[arm] = None
        elif kind == RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value:
            if (ts - last_adv_ts[arm]) < 4.0:
                continue
            adv[arm] += 1
            last_adv_ts[arm] = ts
        elif kind == RefGestureKind.PENALTY_FIST.value:
            if (ts - last_pen_ts[arm]) < 4.5:
                continue
            pen[arm] += 1
            last_pen_ts[arm] = ts
            # Only synthesize 2nd/3rd penalty bonus if the referee did NOT physically gesture it nearby
            if pen[arm] == 2:
                has_phys_adv = any(
                    o.arm == opp
                    and o.kind == RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value
                    and abs(o.t_start - ts) <= 6.5
                    for o in filtered[max(0, idx - 2) : idx + 3]
                )
                if not has_phys_adv:
                    adv[opp] += 1
            elif pen[arm] == 3 and not is_full_length_bout:
                has_phys_2pt = any(
                    o.arm == opp
                    and o.kind == RefGestureKind.TWO_FINGERS_VERTICAL.value
                    and abs(o.t_start - ts) <= 6.5
                    for o in filtered[max(0, idx - 2) : idx + 3]
                )
                if not has_phys_2pt:
                    pts[opp] += 2
            elif pen[arm] >= 4 and not is_full_length_bout:
                dq = True
                post_match_start = float(ev.t_start)
        score_checkpoints.append((ts, dict(pts), dict(adv), dict(pen), dq))

    # Build lightweight phase + cumulative state timeline without dense per-frame payloads.
    compressed_states: list[FrameMatchState] = []
    state_transitions: list[dict[str, Any]] = []
    prev_sig: tuple[Any, ...] | None = None
    last_emit_t = -99.0

    for st in raw_states:
        t_cur = float(st.t_sec)
        phase = st.phase
        if post_match_start is not None and t_cur >= post_match_start:
            phase = "post_match"
        elif any(pw0 <= t_cur <= pw1 for pw0, pw1 in parou_windows):
            phase = "parou_reset"
        elif first_active_t is not None and t_cur < first_active_t and st.athlete_posture == "unknown":
            phase = "pre_match"

        c_pts_r = c_pts_l = c_adv_r = c_adv_l = c_pen_r = c_pen_l = 0
        for cp_t, cp_pts, cp_adv, cp_pen, _ in score_checkpoints:
            if cp_t <= t_cur:
                c_pts_r, c_pts_l = cp_pts["right"], cp_pts["left"]
                c_adv_r, c_adv_l = cp_adv["right"], cp_adv["left"]
                c_pen_r, c_pen_l = cp_pen["right"], cp_pen["left"]
            else:
                break

        upd = st.model_copy(
            update={
                "phase": phase,
                "cum_pts_right": c_pts_r,
                "cum_pts_left": c_pts_l,
                "cum_adv_right": c_adv_r,
                "cum_adv_left": c_adv_l,
                "cum_pen_right": c_pen_r,
                "cum_pen_left": c_pen_l,
            }
        )
        sig = (phase, upd.athlete_posture, upd.isolated_ref, c_pts_r, c_pts_l, c_adv_r, c_adv_l, c_pen_r, c_pen_l)
        if sig != prev_sig:
            state_transitions.append(
                {
                    "t_sec": upd.t_sec,
                    "phase": upd.phase,
                    "athlete_posture": upd.athlete_posture,
                    "isolated_ref": upd.isolated_ref,
                    "cum_pts_right": c_pts_r,
                    "cum_pts_left": c_pts_l,
                    "cum_adv_right": c_adv_r,
                    "cum_adv_left": c_adv_l,
                    "cum_pen_right": c_pen_r,
                    "cum_pen_left": c_pen_l,
                }
            )
            compressed_states.append(upd)
            prev_sig = sig
            last_emit_t = t_cur
        elif (t_cur - last_emit_t) >= 2.0 and len(compressed_states) < 240:
            compressed_states.append(upd)
            last_emit_t = t_cur

    for i_ev, ev in enumerate(filtered):
        if post_match_start is not None and ev.t_start > post_match_start:
            ev_phase = "post_match"
        elif any(pw0 <= ev.t_start <= pw1 for pw0, pw1 in parou_windows):
            ev_phase = "parou_reset"
        else:
            nearest_st = min(compressed_states, key=lambda s: abs(s.t_sec - ev.t_start), default=None)
            ev_phase = nearest_st.phase if nearest_st is not None else "active_standing"
        ev_flags = list(ev.uncertainty_flags)
        if ev.low_hand_resolution and "low_hand_resolution" not in ev_flags:
            ev_flags.append("low_hand_resolution")
        if (
            ev.kind in (*GESTURE_POINTS_MAP.keys(), RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value, RefGestureKind.PENALTY_FIST.value)
            and ev.arm in ("left", "right")
            and not ev.wristband_detected
            and "wristband_unconfirmed" not in ev_flags
        ):
            ev_flags.append("wristband_unconfirmed")
        filtered[i_ev] = ev.model_copy(update={"match_phase": ev_phase, "uncertainty_flags": ev_flags})

    # Explicit bout-level failure-mode / uncertainty flags
    u_flags: list[UncertaintyFlag] = []
    if frozen_camera_feed:
        u_flags.append(
            UncertaintyFlag(
                code="frozen_camera_feed",
                scope="bout",
                detail="Broadcast camera frame remained static across >=85% of sampled frames (OBS capture freeze).",
            )
        )
    if frames_processed > 0 and ref_visible_pct < 35.0:
        u_flags.append(
            UncertaintyFlag(
                code="low_ref_visibility",
                scope="bout",
                detail=f"Center referee visible in only {ref_visible_pct:.1f}% (<35%) of frames.",
            )
        )
    low_res_evs = [e for e in filtered if e.low_hand_resolution]
    if low_res_evs:
        for e in low_res_evs[:6]:
            u_flags.append(
                UncertaintyFlag(
                    code="low_hand_resolution",
                    scope="event",
                    t_start=e.t_start,
                    t_end=e.t_end,
                    timestamp_sec=round(0.5 * (e.t_start + e.t_end), 2),
                    detail=f"Low hand crop span/resolution during {e.kind} ({e.t_start:.2f}s..{e.t_end:.2f}s).",
                )
            )
    scoring_evs = [
        e for e in filtered
        if e.kind in (*GESTURE_POINTS_MAP.keys(), RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value, RefGestureKind.PENALTY_FIST.value)
    ]
    if scoring_evs and not any(e.wristband_detected for e in scoring_evs):
        u_flags.append(
            UncertaintyFlag(
                code="wristband_unconfirmed",
                scope="bout",
                detail="No green/yellow referee wristband HSV confirmation across scoring gestures.",
            )
        )
    back_evs = [e for e in filtered if "ref_back_turned_or_occluded" in e.uncertainty_flags]
    occ_ratio = (float(occluded_frames) / float(active_window_frames)) if active_window_frames > 0 else 0.0
    if back_evs or has_uncounted_back_turned or occ_ratio > 0.15:
        ev0 = back_evs[0] if back_evs else None
        u_flags.append(
            UncertaintyFlag(
                code="ref_back_turned_or_occluded",
                scope="event" if ev0 is not None else "bout",
                t_start=ev0.t_start if ev0 is not None else None,
                t_end=ev0.t_end if ev0 is not None else None,
                timestamp_sec=round(0.5 * (ev0.t_start + ev0.t_end), 2) if ev0 is not None else None,
                detail=f"Referee back-turned or occluded during gesture/active frames (occ_ratio={occ_ratio:.2f}).",
            )
        )
    u_codes = sorted({f.code for f in u_flags})

    return CascadedMatchTally(
        pts_right=pts["right"],
        pts_left=pts["left"],
        adv_right=adv["right"],
        adv_left=adv["left"],
        pen_right=pen["right"],
        pen_left=pen["left"],
        dq=dq,
        parou_count=parou_count,
        deduction_count=deduction_count,
        wristband_arm_observed=wristband_arm_observed,
        ref_visible_pct=round(ref_visible_pct, 1),
        frames_processed=frames_processed,
        rtmw_calls=rtmw_calls,
        events=filtered,
        frame_states=compressed_states[:240],
        state_transitions=state_transitions[:120],
        uncertainty_flags=u_flags,
        uncertainty_codes=u_codes,
    )


def merge_time_windows(
    intervals: list[tuple[float, float]],
    merge_gap_sec: float = 0.75,
) -> list[tuple[float, float]]:
    """Merges overlapping or closely spaced `[start, end]` timestamp windows."""
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b >= a)
    if not ordered:
        return []
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + merge_gap_sec:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(round(a, 3), round(b, 3)) for a, b in merged]


def _iter_cv2_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float | None,
    target_fps: float,
) -> Iterator[tuple[float, np.ndarray]]:  # pragma: no cover
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 0.0:
        native_fps = 30.0
    step = 1.0 if target_fps <= 0.0 or native_fps <= target_fps * 1.02 else max(1.0, native_fps / target_fps)
    start_f = max(0, round(start_sec * native_fps))
    end_f = round(end_sec * native_fps) if end_sec is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 10**9)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    fi = start_f
    next_f = float(start_f)
    while fi < end_f:
        if not cap.grab():
            break
        if fi >= round(next_f):
            ok, f_raw = cap.retrieve()
            if not ok:
                break
            yield (fi / native_fps, f_raw)
            next_f += step
        fi += 1
    cap.release()


def _iter_cv2_windows(
    video_path: Path,
    windows: list[tuple[float, float]],
    target_fps: float,
) -> Iterator[tuple[float, np.ndarray]]:  # pragma: no cover
    import cv2

    if not windows:
        return
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 0.0:
        native_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 10**9)
    step = 1.0 if target_fps <= 0.0 or native_fps <= target_fps * 1.02 else max(1.0, native_fps / target_fps)
    for w_start, w_end in windows:
        start_f = max(0, round(w_start * native_fps))
        end_f = min(total_frames, max(start_f + 1, round(w_end * native_fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        fi = start_f
        next_f = float(start_f)
        while fi < end_f:
            if not cap.grab():
                break
            if fi >= round(next_f):
                ok, f_raw = cap.retrieve()
                if not ok:
                    break
                yield (fi / native_fps, f_raw)
                next_f += step
            fi += 1
    cap.release()


def _iter_prefetched_batches(
    stream: Iterator[tuple[float, np.ndarray]],
    batch_size: int,
    mask_overlays: bool,
    max_prefetch: int = 2,
) -> Iterator[tuple[list[np.ndarray], list[float]]]:  # pragma: no cover
    """Decodes and batches video frames on a background thread to overlap CPU decode with GPU inference."""
    q: queue.Queue[tuple[list[np.ndarray], list[float]] | BaseException | None] = queue.Queue(maxsize=max_prefetch)
    stop_ev = threading.Event()

    def _producer() -> None:
        b_frames: list[np.ndarray] = []
        b_ts: list[float] = []
        try:
            for ts, f_raw in stream:
                if stop_ev.is_set():
                    break
                f_use = mask_instructional_overlays(f_raw) if mask_overlays else f_raw
                b_frames.append(f_use)
                b_ts.append(ts)
                if len(b_frames) >= batch_size:
                    q.put((b_frames, b_ts))
                    b_frames = []
                    b_ts = []
            if b_frames and not stop_ev.is_set():
                q.put((b_frames, b_ts))
        except BaseException as exc:  # noqa: BLE001
            q.put(exc)
        finally:
            q.put(None)

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop_ev.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=2.0)


def scout_active_referee_windows(
    video_path: Path,
    *,
    yolo_pose: Any,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    scout_fps: float = 2.0,
    batch_size: int = 32,
    device: str = "mps",
    window_pad_before: float = 1.0,
    window_pad_after: float = 1.5,
    merge_gap_sec: float = 0.75,
    mask_overlays: bool = False,
    frame_iterator: Callable[[], Iterator[tuple[float, np.ndarray]]] | None = None,
    out_frame_states: list[FrameMatchState] | None = None,
    out_stats: dict[str, Any] | None = None,
    yolo_imgsz: int | None = None,
) -> tuple[list[tuple[float, float]], int, int]:
    """Pass 1 GPU scout: scans at low FPS (e.g. 2 fps) using Stage 1-3 only to locate active gesture windows."""
    raw_windows: list[tuple[float, float]] = []
    prev_center: tuple[float, float] | None = None
    prev_thumb: np.ndarray | None = None
    scout_frames = 0
    scout_ref_visible = 0
    thumb_pairs = 0
    static_thumb_pairs = 0
    batch_frames: list[np.ndarray] = []
    batch_ts: list[float] = []

    def _run_scout_batch() -> None:
        nonlocal prev_center, prev_thumb, scout_frames, scout_ref_visible, thumb_pairs, static_thumb_pairs
        if not batch_frames:
            return
        use_imgsz = (
            int(yolo_imgsz)
            if (yolo_imgsz is not None and yolo_imgsz > 0)
            else (1280 if batch_frames[0].shape[1] >= 1200 else 640)
        )
        use_half = str(device).startswith("cuda")
        y_results = yolo_pose.predict(
            batch_frames,
            device=device,
            imgsz=use_imgsz,
            conf=0.30,
            half=use_half,
            verbose=False,
        )
        scout_frames += len(batch_frames)
        for f_bgr, ts, yres in zip(batch_frames, batch_ts, y_results, strict=False):
            thumb = _fast_thumb_bgr(f_bgr, 160, 90)
            if prev_thumb is not None:
                diff = float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
                thumb_pairs += 1
                if diff < 0.45:
                    static_thumb_pairs += 1
                if diff > 26.0:
                    prev_center = None
            prev_thumb = thumb
            if is_graphic_slide_frame(thumb):
                prev_center = None
                continue
            h, w = f_bgr.shape[:2]
            if yres.boxes is None or yres.keypoints is None or len(yres.boxes) == 0:
                if out_frame_states is not None:
                    out_frame_states.append(
                        FrameMatchState(t_sec=round(float(ts), 2), phase="pre_match", athlete_posture="unknown")
                    )
                continue
            b_xyxy = yres.boxes.xyxy.cpu().numpy()
            k_xy = yres.keypoints.xy.cpu().numpy()
            k_cf = yres.keypoints.conf.cpu().numpy()
            b_cf = yres.boxes.conf.cpu().numpy() if yres.boxes.conf is not None else None
            picked = isolate_center_referee_coco17(
                b_xyxy,
                k_xy,
                k_cf,
                w,
                h,
                prev_center=prev_center,
                frame_bgr=f_bgr,
                boxes_conf=b_cf,
            )
            if out_frame_states is not None:
                out_frame_states.append(
                    extract_frame_match_state(
                        ts,
                        b_xyxy,
                        k_xy,
                        k_cf,
                        w,
                        h,
                        ref_idx=picked[0] if picked is not None else None,
                        ref_box=picked[1] if picked is not None else None,
                        boxes_conf=b_cf,
                    )
                )
            if picked is None:
                continue
            scout_ref_visible += 1
            _, rbox, kp17 = picked
            rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
            prev_center = (
                (rcx, rcy)
                if prev_center is None
                else (0.72 * prev_center[0] + 0.28 * rcx, 0.72 * prev_center[1] + 0.28 * rcy)
            )
            if _is_arm_gesture_candidate(kp17, rbox, w, h, kp17_conf=k_cf[picked[0]]):
                w0 = max(float(start_sec), float(ts) - window_pad_before)
                w1 = float(ts) + window_pad_after
                if end_sec is not None:
                    w1 = min(float(end_sec), w1)
                raw_windows.append((w0, w1))
        batch_frames.clear()
        batch_ts.clear()

    if frame_iterator is not None:
        for ts, f_raw in frame_iterator():
            f_use = mask_instructional_overlays(f_raw) if mask_overlays else f_raw
            batch_frames.append(f_use)
            batch_ts.append(ts)
            if len(batch_frames) >= batch_size:
                _run_scout_batch()
        _run_scout_batch()
    else:
        for pf_frames, pf_ts in _iter_prefetched_batches(
            _iter_cv2_frames(video_path, start_sec, end_sec, scout_fps),
            batch_size=batch_size,
            mask_overlays=mask_overlays,
        ):
            batch_frames = pf_frames
            batch_ts = pf_ts
            _run_scout_batch()
    if out_stats is not None:
        out_stats["thumb_pairs"] = thumb_pairs
        out_stats["static_thumb_pairs"] = static_thumb_pairs
        out_stats["frozen_camera_feed"] = bool(thumb_pairs >= 20 and (static_thumb_pairs / thumb_pairs) >= 0.85)

    return merge_time_windows(raw_windows, merge_gap_sec=merge_gap_sec), scout_frames, scout_ref_visible


def run_cascaded_cv_on_clip(
    video_path: Path,
    *,
    yolo_pose: Any,
    rtmw_wholebody: Any,
    mp_hand_landmarker: Any,
    mp_image_cls: Any,
    mp_srgb_format: Any,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_fps: float = 24.0,
    batch_size: int = 32,
    device: str = "mps",
    min_burst_sec: float = 0.28,
    mask_overlays: bool = False,
    coarse_to_fine: bool = False,
    scout_fps: float = 2.0,
    window_pad_before: float = 1.0,
    window_pad_after: float = 1.5,
    frame_iterator: Callable[[], Iterator[tuple[float, np.ndarray]]] | None = None,
    scout_frame_iterator: Callable[[], Iterator[tuple[float, np.ndarray]]] | None = None,
    yolo_imgsz: int | None = None,
    rtmw_max_hz: float = 8.0,
) -> CascadedMatchTally:
    """Runs the complete 6-stage local CV referee scorer on `[start_sec, end_sec]`.

    When `coarse_to_fine=True`, Pass 1 runs GPU-only Stage 1-3 scouting at `scout_fps`
    (e.g. `2.0 fps`) and Pass 2 runs full `target_fps` (e.g. `24.0 fps`) `RTMW + MediaPipe`
    strictly inside the merged candidate windows where an active referee arm was observed.
    """
    scout_frames = 0
    scout_ref_visible = 0
    stage1_frame_states: list[FrameMatchState] = []
    scout_stats: dict[str, Any] = {}
    active_windows: list[tuple[float, float]] | None = None
    if coarse_to_fine:
        active_windows, scout_frames, scout_ref_visible = scout_active_referee_windows(
            video_path,
            yolo_pose=yolo_pose,
            start_sec=start_sec,
            end_sec=end_sec,
            scout_fps=scout_fps,
            batch_size=batch_size,
            device=device,
            window_pad_before=window_pad_before,
            window_pad_after=window_pad_after,
            mask_overlays=mask_overlays,
            frame_iterator=scout_frame_iterator,
            out_frame_states=stage1_frame_states,
            out_stats=scout_stats,
            yolo_imgsz=yolo_imgsz,
        )
        if not active_windows:
            vis_pct = 100.0 * scout_ref_visible / max(1, scout_frames)
            return filter_and_tally_ibjjf_events(
                [],
                wristband_arm_observed="right",
                ref_visible_pct=vis_pct,
                frames_processed=scout_frames,
                rtmw_calls=0,
                frame_states=stage1_frame_states,
                frozen_camera_feed=bool(scout_stats.get("frozen_camera_feed", False)),
            )
    raw_events: list[CascadedRefEvent] = []
    wb_votes: Counter[str] = Counter()
    prev_center: tuple[float, float] | None = None
    prev_thumb: np.ndarray | None = None
    frames_processed = 0
    ref_visible_frames = 0
    occluded_frames = 0
    has_uncounted_back_turned = False
    rtmw_calls = 0
    last_state_t = -99.0
    last_static_check_t = -99.0
    last_static_thumb: np.ndarray | None = None
    dense_thumb_pairs = 0
    dense_static_pairs = 0

    active_posture: str | None = None
    active_arm: str = "none"
    burst_start = 0.0
    burst_end = 0.0
    burst_samples: list[dict[str, Any]] = []

    def _score_vertical_samples(
        cands: list[dict[str, Any]],
        mp_cache: dict[int, tuple[str | None, bool]] | None = None,
    ) -> tuple[str, dict[str, int], bool]:
        votes: Counter[str] = Counter()
        wb_hit = False
        if not cands:
            return "vertical_arm_uncounted", {}, False
        n_bins = min(12, len(cands))
        top_pairs: list[tuple[int, dict[str, Any]]] = []
        for b_i in range(n_bins):
            b0 = int(b_i * len(cands) / n_bins)
            b1 = max(b0 + 1, int((b_i + 1) * len(cands) / n_bins))

            def _cand_rank(pair: tuple[int, dict[str, Any]]) -> tuple[int, float]:
                s_item = pair[1]
                a = s_item["arm"]
                if a in ("left", "right"):
                    hs_b, he_b = (112, 133) if a == "right" else (91, 112)
                    msc_b = float(np.mean(s_item["sc133"][hs_b:he_b]))
                    return (1 if msc_b >= 0.42 else 0, float(s_item["sharp"]))
                return (0, float(s_item["sharp"]))

            top_pairs.append(max(((k, cands[k]) for k in range(b0, b1)), key=_cand_rank))

        sampled_set: set[int] = set()
        mp_ok_total = 0
        pt_indices: list[float] = []
        fist_indices: list[float] = []
        denom = float(max(1, len(cands) - 1))
        for idx_c, s in top_pairs:
            sampled_set.add(idx_c)
            arm = s["arm"]
            if arm not in ("left", "right"):
                continue
            sid = id(s)
            if mp_cache is not None and sid in mp_cache:
                voted_kind, cached_wb = mp_cache[sid]
                if cached_wb:
                    wb_hit = True
            else:
                mp_ok = False
                h_s, h_e = (112, 133) if arm == "right" else (91, 112)
                hand_xy = s["kp133"][h_s:h_e]
                top_edge_clipped = bool(s.get("crop_at_top", False) and float(hand_xy[:, 1].min()) <= 4.0)
                h_span_px = max(
                    float(hand_xy[:, 0].max() - hand_xy[:, 0].min()),
                    float(hand_xy[:, 1].max() - hand_xy[:, 1].min()),
                )
                mean_sc = float(np.mean(s["sc133"][h_s:h_e]))
                pads = (0.45, 0.75, 1.15) if h_span_px >= 14.0 else (0.55, 0.90)
                voted_kind = None
                for pad_try in pads:
                    hcrop = extract_zoomed_hand_rgb(s["rcrop"], s["kp133"], arm, pad_scale=pad_try)
                    if hcrop is None:
                        continue
                    mp_res = mp_hand_landmarker.detect(mp_image_cls(image_format=mp_srgb_format, data=hcrop))
                    if mp_res.hand_landmarks:
                        g_kind, _ = classify_hand_ibjjf(mp_res.hand_landmarks[0], hand_span_px=h_span_px)
                        if g_kind == RefGestureKind.PENALTY_FIST.value:
                            if pad_try > 0.80 or top_edge_clipped:
                                continue
                            if h_span_px < 28.0 and mean_sc >= 0.55:
                                rt_kind, _ = classify_hand_ibjjf(normalize_hand_21_px(hand_xy), hand_span_px=h_span_px)
                                if rt_kind in GESTURE_POINTS_MAP:
                                    g_kind = rt_kind
                            if g_kind == RefGestureKind.PENALTY_FIST.value and h_span_px < 12.0:
                                continue
                        if g_kind != "none":
                            voted_kind = g_kind
                            mp_ok = True
                            mp_ok_total += 1
                            break
                if not mp_ok and mean_sc >= 0.42:
                    norm_21 = normalize_hand_21_px(hand_xy)
                    g_kind, _ = classify_hand_ibjjf(norm_21, hand_span_px=h_span_px)
                    min_fist_sc = 0.68 if (s.get("low_res", False) or h_span_px < 28.0) else 0.62
                    if g_kind == RefGestureKind.PENALTY_FIST.value and (mean_sc < min_fist_sc or top_edge_clipped):
                        g_kind = "none"
                    elif (
                        not s.get("low_res", False)
                        and g_kind == RefGestureKind.THREE_FINGERS_VERTICAL.value
                        and mean_sc < 0.65
                        and set(count_extended_fingers(norm_21).extended_fingers) == {"index", "middle", "pinky"}
                    ):
                        g_kind = RefGestureKind.TWO_FINGERS_VERTICAL.value
                    if g_kind != "none":
                        voted_kind = g_kind
                wpatch = extract_wristband_patch_rgb(s["rcrop"], s["kp133"], arm)
                cached_wb = bool(
                    wpatch is not None and detect_green_yellow_wristband_hsv(wpatch).has_green_yellow_wristband
                )
                if cached_wb:
                    wb_hit = True
                    wb_votes[arm] += 1
                if mp_cache is not None:
                    mp_cache[sid] = (voted_kind, cached_wb)

            if voted_kind is not None:
                votes[voted_kind] += 1
                pos = idx_c / denom
                if voted_kind in GESTURE_POINTS_MAP:
                    pt_indices.append(pos)
                elif voted_kind == RefGestureKind.PENALTY_FIST.value:
                    fist_indices.append(pos)

        if sum(votes.values()) < 2 and len(cands) > len(sampled_set):
            n_rt = min(24, len(cands))
            for b_r in range(n_rt):
                idx_r = int(b_r * len(cands) / n_rt)
                if idx_r in sampled_set:
                    continue
                sampled_set.add(idx_r)
                sr = cands[idx_r]
                arm_r = sr["arm"]
                if arm_r not in ("left", "right"):
                    continue
                hs_r, he_r = (112, 133) if arm_r == "right" else (91, 112)
                hand_r = sr["kp133"][hs_r:he_r]
                top_clip_r = bool(sr.get("crop_at_top", False) and float(hand_r[:, 1].min()) <= 4.0)
                msc_r = float(np.mean(sr["sc133"][hs_r:he_r]))
                if msc_r < 0.42:
                    continue
                h_span_r = max(
                    float(hand_r[:, 0].max() - hand_r[:, 0].min()),
                    float(hand_r[:, 1].max() - hand_r[:, 1].min()),
                )
                norm_r = normalize_hand_21_px(hand_r)
                g_r, _ = classify_hand_ibjjf(norm_r, hand_span_px=h_span_r)
                min_fist_r = 0.68 if (sr.get("low_res", False) or h_span_r < 28.0) else 0.62
                if g_r == RefGestureKind.PENALTY_FIST.value and (msc_r < min_fist_r or top_clip_r):
                    g_r = "none"
                elif (
                    not sr.get("low_res", False)
                    and g_r == RefGestureKind.THREE_FINGERS_VERTICAL.value
                    and msc_r < 0.65
                    and set(count_extended_fingers(norm_r).extended_fingers) == {"index", "middle", "pinky"}
                ):
                    g_r = RefGestureKind.TWO_FINGERS_VERTICAL.value
                if g_r != "none":
                    votes[g_r] += 1
                    pos_r = idx_r / denom
                    if g_r in GESTURE_POINTS_MAP:
                        pt_indices.append(pos_r)
                    elif g_r == RefGestureKind.PENALTY_FIST.value:
                        fist_indices.append(pos_r)

        if not votes:
            # Low-resolution distant-hand fallback: admit RTMW point-only calls (0.28..0.42 conf)
            # only when higher-confidence passes produced zero votes.
            for idx_r, sr in enumerate(cands):
                arm_r = sr["arm"]
                if arm_r not in ("left", "right"):
                    continue
                hs_r, he_r = (112, 133) if arm_r == "right" else (91, 112)
                hand_r = sr["kp133"][hs_r:he_r]
                msc_r = float(np.mean(sr["sc133"][hs_r:he_r]))
                if msc_r < 0.28:
                    continue
                h_span_fb = max(
                    float(hand_r[:, 0].max() - hand_r[:, 0].min()),
                    float(hand_r[:, 1].max() - hand_r[:, 1].min()),
                )
                g_r, _ = classify_hand_ibjjf(normalize_hand_21_px(hand_r), hand_span_px=h_span_fb)
                if g_r in GESTURE_POINTS_MAP:
                    votes[g_r] += 1
                    pt_indices.append(idx_r / denom)

        if not votes:
            return "vertical_arm_uncounted", {}, wb_hit
        pt_votes = {k: v for k, v in votes.items() if k in GESTURE_POINTS_MAP}
        pt_total = sum(pt_votes.values())
        total_v = sum(votes.values())
        fist_v = int(votes.get(RefGestureKind.PENALTY_FIST.value, 0))
        if (
            fist_indices
            and fist_v > 0
            and (
                (pt_total >= 4 and pt_total * 3 >= total_v)
                or (
                    pt_total >= fist_v
                    and pt_total >= 2
                    and pt_total * 3 >= total_v
                    and (sum(pt_indices) / len(pt_indices)) < (sum(fist_indices) / len(fist_indices))
                )
            )
        ):
            best_pt = max(pt_votes.items(), key=lambda kv: (kv[1], 6 - GESTURE_POINTS_MAP[kv[0]]))[0]
            return best_pt, dict(votes), wb_hit
        pd_v = int(votes.get(RefGestureKind.POINT_DEDUCTION.value, 0))
        if pd_v > 0 and (
            (pt_total >= 3 and fist_v <= 1 and pd_v <= pt_total + 3)
            or (pt_total >= 2 and fist_v < pt_total and pd_v <= pt_total + 1)
        ):
            best_pt = max(pt_votes.items(), key=lambda kv: (kv[1], 6 - GESTURE_POINTS_MAP[kv[0]]))[0]
            return best_pt, dict(votes), wb_hit
        best_any = max(
            votes.items(),
            key=lambda kv: (
                kv[1],
                6 - GESTURE_POINTS_MAP[kv[0]]
                if kv[0] in GESTURE_POINTS_MAP
                else (0.5 if kv[0] == RefGestureKind.POINT_DEDUCTION.value else 0.0),
            ),
        )[0]
        return best_any, dict(votes), wb_hit

    def _flush_burst() -> None:
        nonlocal active_posture, active_arm, burst_start, burst_end, burst_samples
        nonlocal has_uncounted_back_turned
        if active_posture is None:
            return
        dur = burst_end - burst_start
        if dur < min_burst_sec:
            active_posture = None
            burst_samples = []
            return

        kind = active_posture
        votes: dict[str, int] = {}
        wb_hit = False

        # Compute explicit per-burst failure-mode attributes (low_hand_resolution, ref_back_turned_or_occluded, 180-deg orientation)
        hand_spans: list[float] = []
        back_hits = 0
        away_hits = 0
        for s_m in burst_samples:
            a_m = s_m["arm"]
            kp_m = s_m["kp133"]
            sc_m = s_m["sc133"]
            if a_m in ("left", "right"):
                hs_m, he_m = (112, 133) if a_m == "right" else (91, 112)
                h_m = kp_m[hs_m:he_m]
                hand_spans.append(
                    max(float(h_m[:, 0].max() - h_m[:, 0].min()), float(h_m[:, 1].max() - h_m[:, 1].min()))
                )
            th_m = max(
                20.0,
                abs(0.5 * (float(kp_m[11, 1]) + float(kp_m[12, 1])) - 0.5 * (float(kp_m[5, 1]) + float(kp_m[6, 1]))),
            )
            sh_dx_m = abs(float(kp_m[5, 0]) - float(kp_m[6, 0]))
            if float(kp_m[5, 0]) < float(kp_m[6, 0]) and float(sc_m[0]) < 0.35:
                away_hits += 1
            if float(sc_m[0]) < 0.25 or sh_dx_m < 0.28 * th_m:
                back_hits += 1
        mean_h_span = (sum(hand_spans) / len(hand_spans)) if hand_spans else 0.0
        burst_low_res = bool(
            burst_samples
            and (
                (any(bool(s_m.get("low_res", False)) for s_m in burst_samples) and mean_h_span < 22.0)
                or (hand_spans and mean_h_span < 16.0)
            )
        )
        burst_back_occ = bool(burst_samples and (back_hits * 2 > len(burst_samples)))
        burst_facing_away = bool(burst_samples and (away_hits * 2 > len(burst_samples)))
        ev_uflags: list[str] = []
        if burst_low_res:
            ev_uflags.append("low_hand_resolution")
        if burst_back_occ:
            ev_uflags.append("ref_back_turned_or_occluded")

        if active_posture.startswith("vertical_") and burst_samples:
            cands = burst_samples
            if len(cands) >= 16:
                t_head = max(1, int(len(cands) * 0.10))
                t_tail = max(1, int(len(cands) * 0.16))
                if len(cands) - t_head - t_tail >= 6:
                    cands = cands[t_head : len(cands) - t_tail]
            elif len(cands) >= 8:
                t_head = min(2, int(len(cands) * 0.10))
                t_tail = min(2, int(len(cands) * 0.10))
                cands = cands[t_head : len(cands) - t_tail]

            burst_mp_cache: dict[int, tuple[str | None, bool]] = {}

            # Sliding intra-burst +3 -> +4 / +2 -> +4 chained transition splitter (>= 2.2s, zero extra MP inference).
            if dur >= 2.2 and len(cands) >= 12:
                best_split: tuple[int, float, str, dict[str, int], bool, str, dict[str, int], bool] | None = None
                for frac in (0.50, 0.36, 0.64):
                    mid = int(len(cands) * frac)
                    if mid < 4 or (len(cands) - mid) < 4:
                        continue
                    k1, v1, wb1 = _score_vertical_samples(cands[:mid], mp_cache=burst_mp_cache)
                    k2, v2, wb2 = _score_vertical_samples(cands[mid:], mp_cache=burst_mp_cache)
                    if (
                        k1 in GESTURE_POINTS_MAP
                        and k2 in GESTURE_POINTS_MAP
                        and k1 != k2
                        and v1.get(k1, 0) >= 2
                        and v2.get(k2, 0) >= 2
                    ):
                        margin = int(v1.get(k1, 0)) + int(v2.get(k2, 0))
                        if best_split is None or margin > best_split[0]:
                            best_split = (margin, frac, k1, v1, wb1, k2, v2, wb2)
                if best_split is not None:
                    _, frac, k1, v1, wb1, k2, v2, wb2 = best_split
                    mid_t = round(burst_start + dur * frac, 2)
                    raw_events.append(
                        CascadedRefEvent(
                            t_start=round(burst_start, 2),
                            t_end=mid_t,
                            duration_sec=round(max(min_burst_sec, mid_t - burst_start), 2),
                            kind=k1,
                            arm=active_arm,
                            votes=v1,
                            wristband_detected=wb1,
                            low_hand_resolution=burst_low_res,
                            uncertainty_flags=list(ev_uflags),
                        )
                    )
                    raw_events.append(
                        CascadedRefEvent(
                            t_start=mid_t,
                            t_end=round(burst_end, 2),
                            duration_sec=round(max(min_burst_sec, burst_end - mid_t), 2),
                            kind=k2,
                            arm=active_arm,
                            votes=v2,
                            wristband_detected=wb2,
                            low_hand_resolution=burst_low_res,
                            uncertainty_flags=list(ev_uflags),
                        )
                    )
                    active_posture = None
                    burst_samples = []
                    return

            kind, votes, wb_hit = _score_vertical_samples(cands, mp_cache=burst_mp_cache)
            if (
                burst_facing_away
                and wb_hit
                and active_arm in ("left", "right")
                and wb_votes
            ):
                dom_wb_arm, dom_wb_cnt = wb_votes.most_common(1)[0]
                if dom_wb_arm != active_arm and dom_wb_cnt >= 2 and wb_votes.get(active_arm, 0) <= 1:
                    active_arm = dom_wb_arm

            # Stationary or non-waving raised 4-finger/open palm is not an IBJJF waving point deduction (Rulebook p.9).
            if kind == RefGestureKind.POINT_DEDUCTION.value and len(burst_samples) >= 3:
                wxs: list[float] = []
                for s_w in burst_samples:
                    a_w = s_w["arm"]
                    if a_w not in ("left", "right"):
                        continue
                    kp_w = s_w["kp133"]
                    sh_w_s = max(
                        12.0,
                        float(np.hypot(float(kp_w[5, 0]) - float(kp_w[6, 0]), float(kp_w[5, 1]) - float(kp_w[6, 1]))),
                    )
                    sh_x_s = 0.5 * (float(kp_w[5, 0]) + float(kp_w[6, 0]))
                    w_i_s = 10 if a_w == "right" else 9
                    wxs.append((float(kp_w[w_i_s, 0]) - sh_x_s) / sh_w_s)
                wx_span = (max(wxs) - min(wxs)) if len(wxs) >= 3 else 0.0
                if (
                    len(wxs) >= 3
                    and wx_span < 0.30
                    and dur >= 0.85
                    and (
                        int(votes.get(RefGestureKind.FOUR_FINGERS_VERTICAL.value, 0)) >= 2
                        or (
                            wx_span < 0.24
                            and int(votes.get(RefGestureKind.FOUR_FINGERS_VERTICAL.value, 0)) >= 1
                            and int(votes.get(RefGestureKind.PENALTY_FIST.value, 0)) == 0
                        )
                    )
                ):
                    kind = RefGestureKind.FOUR_FINGERS_VERTICAL.value
                elif len(wxs) >= 3 and wx_span < 0.16 and float(np.std(wxs)) < 0.045:
                    kind = "vertical_arm_uncounted"

        elif active_posture == "horizontal_both":
            kind = RefGestureKind.PAROU_STOP.value
        elif active_posture.startswith("horizontal_"):
            mean_ang = (
                float(np.mean([s["arm_angle"] for s in burst_samples]))
                if burst_samples
                else 0.0
            )
            if -25.0 <= mean_ang <= 25.0:
                kind = RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value
            else:
                kind = "vertical_arm_uncounted"
        elif active_posture == "crossed_overhead_x":
            kind = RefGestureKind.MATCH_END_X_ARMS.value

        if kind == "vertical_arm_uncounted" and burst_back_occ:
            has_uncounted_back_turned = True

        raw_events.append(
            CascadedRefEvent(
                t_start=round(burst_start, 2),
                t_end=round(burst_end, 2),
                duration_sec=round(dur, 2),
                kind=kind,
                arm=active_arm,
                votes=votes,
                wristband_detected=wb_hit,
                low_hand_resolution=burst_low_res,
                uncertainty_flags=list(ev_uflags),
            )
        )
        active_posture = None
        burst_samples = []

    batch_frames: list[np.ndarray] = []
    batch_ts: list[float] = []
    prev_rtmw_key: tuple[tuple[int, ...], tuple[float, ...], np.ndarray] | None = None
    prev_rtmw_res: tuple[np.ndarray, np.ndarray] | None = None
    last_rtmw_ts = -99.0

    def _process_batch() -> None:
        nonlocal prev_center, prev_thumb, frames_processed, ref_visible_frames, rtmw_calls
        nonlocal active_posture, active_arm, burst_start, burst_end, burst_samples
        nonlocal prev_rtmw_key, prev_rtmw_res, occluded_frames, last_state_t, last_rtmw_ts
        nonlocal last_static_check_t, last_static_thumb, dense_thumb_pairs, dense_static_pairs
        if not batch_frames:
            return

        use_imgsz = (
            int(yolo_imgsz)
            if (yolo_imgsz is not None and yolo_imgsz > 0)
            else (1280 if batch_frames[0].shape[1] >= 1200 else 640)
        )
        use_half = str(device).startswith("cuda")
        y_results = yolo_pose.predict(
            batch_frames,
            device=device,
            imgsz=use_imgsz,
            conf=0.30,
            half=use_half,
            verbose=False,
        )
        frames_processed += len(batch_frames)

        for f_bgr, ts, yres in zip(batch_frames, batch_ts, y_results, strict=False):
            thumb = _fast_thumb_bgr(f_bgr, 160, 90)
            if not coarse_to_fine and (ts - last_static_check_t) >= 0.48:
                if last_static_thumb is not None:
                    s_diff = float(np.mean(np.abs(thumb.astype(np.float32) - last_static_thumb.astype(np.float32))))
                    dense_thumb_pairs += 1
                    if s_diff < 0.45:
                        dense_static_pairs += 1
                last_static_thumb = thumb
                last_static_check_t = ts
            if prev_thumb is not None:
                diff = float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
                if diff > 26.0:
                    _flush_burst()
                    prev_center = None
            prev_thumb = thumb

            if is_graphic_slide_frame(thumb):
                _flush_burst()
                prev_center = None
                continue

            h, w = f_bgr.shape[:2]
            if yres.boxes is None or yres.keypoints is None or len(yres.boxes) == 0:
                occluded_frames += 1
                if not coarse_to_fine and (ts - last_state_t) >= 0.45:
                    stage1_frame_states.append(
                        FrameMatchState(t_sec=round(float(ts), 2), phase="pre_match", athlete_posture="unknown")
                    )
                    last_state_t = ts
                if active_posture is not None and (ts - burst_end) > 0.48:
                    _flush_burst()
                continue

            b_xyxy = yres.boxes.xyxy.cpu().numpy()
            k_xy = yres.keypoints.xy.cpu().numpy()
            kconf_arr = yres.keypoints.conf.cpu().numpy()
            b_cf = yres.boxes.conf.cpu().numpy() if yres.boxes.conf is not None else None
            picked = isolate_center_referee_coco17(
                b_xyxy,
                k_xy,
                kconf_arr,
                w,
                h,
                prev_center=prev_center,
                frame_bgr=f_bgr,
                boxes_conf=b_cf,
            )
            if not coarse_to_fine and (ts - last_state_t) >= 0.45:
                stage1_frame_states.append(
                    extract_frame_match_state(
                        ts,
                        b_xyxy,
                        k_xy,
                        kconf_arr,
                        w,
                        h,
                        ref_idx=picked[0] if picked is not None else None,
                        ref_box=picked[1] if picked is not None else None,
                        boxes_conf=b_cf,
                    )
                )
                last_state_t = ts
            if picked is None:
                occluded_frames += 1
                if active_posture is not None and (ts - burst_end) > 0.48:
                    _flush_burst()
                continue

            ref_visible_frames += 1
            ref_idx, rbox, kp17 = picked
            rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
            prev_center = (
                (rcx, rcy)
                if prev_center is None
                else (0.72 * prev_center[0] + 0.28 * rcx, 0.72 * prev_center[1] + 0.28 * rcy)
            )

            # Stage 4 fast lossless prefilter
            if not _is_arm_gesture_candidate(kp17, rbox, w, h, kp17_conf=kconf_arr[ref_idx]):
                if active_posture is not None and (ts - burst_end) > 0.48:
                    _flush_burst()
                continue

            # Fixed hand-model sampling cadence (default 8 Hz) keeps vote density FPS-invariant
            # across 24/30/60 fps streams while preserving native-FPS burst boundary precision.
            if (
                frame_iterator is None
                and rtmw_max_hz > 0.0
                and active_posture is not None
                and (ts - last_rtmw_ts) < (1.0 / rtmw_max_hz)
                and (ts - burst_end) <= 0.48
            ):
                burst_end = ts
                continue

            rcrop, crop_origin, local_bbox = crop_referee_for_wholebody(f_bgr, rbox, kp17=kp17)
            cy1 = crop_origin[1]
            use_rtmw_dup = frame_iterator is None and (target_fps <= 0.0 or target_fps >= 12.0)
            reused_rtmw = False
            if use_rtmw_dup and prev_rtmw_key is not None and prev_rtmw_res is not None:
                p_shape, p_lbox, p_ds = prev_rtmw_key
                if (
                    rcrop.shape == p_shape
                    and max(abs(a - b) for a, b in zip(local_bbox, p_lbox, strict=False)) < 2.0
                ):
                    cur_ds = rcrop[::8, ::8].astype(np.int16)
                    if cur_ds.shape == p_ds.shape and float(np.mean(np.abs(cur_ds - p_ds))) < 0.04:
                        kp133, sc133 = prev_rtmw_res
                        reused_rtmw = True
            if not reused_rtmw:
                k_all, s_all = rtmw_wholebody.pose_model(rcrop, bboxes=[local_bbox])
                rtmw_calls += 1
                last_rtmw_ts = ts
                if len(k_all) == 0:
                    prev_rtmw_key = None
                    prev_rtmw_res = None
                    continue
                kp133, sc133 = k_all[0], s_all[0]
                if use_rtmw_dup:
                    prev_rtmw_key = (rcrop.shape, tuple(local_bbox), rcrop[::8, ::8].astype(np.int16))
                    prev_rtmw_res = (kp133, sc133)
            else:
                last_rtmw_ts = ts
            ch, cw = rcrop.shape[:2]

            post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
            if post.posture == "crossed_overhead_x":
                ox1 = crop_origin[0]
                lw_fx = ox1 + float(kp133[9, 0])
                rw_fx = ox1 + float(kp133[10, 0])
                sh_dx_px = abs(float(kp133[5, 0]) - float(kp133[6, 0]))
                torso_h_px = max(
                    20.0,
                    abs(
                        0.5 * (float(kp133[11, 1]) + float(kp133[12, 1]))
                        - 0.5 * (float(kp133[5, 1]) + float(kp133[6, 1]))
                    ),
                )
                wrist_sep_px = float(np.hypot(kp133[9, 0] - kp133[10, 0], kp133[9, 1] - kp133[10, 1]))
                both_vis = (
                    min(float(sc133[9]), float(sc133[10])) >= 0.45
                    and min(float(sc133[7]), float(sc133[8])) >= 0.40
                    and 6.0 <= lw_fx <= w - 6.0
                    and 6.0 <= rw_fx <= w - 6.0
                    and sh_dx_px >= 0.38 * torso_h_px
                    and wrist_sep_px >= 0.12 * torso_h_px
                )
                if not both_vis:
                    best_arm = "right" if float(sc133[10]) >= float(sc133[9]) else "left"
                    post = post.model_copy(update={"posture": "vertical_raise", "signaling_arm": best_arm})
            if (
                post.posture == "vertical_raise"
                and post.signaling_arm in ("left", "right", "both")
                and float(sc133[0]) >= 0.40
                and float(kp133[0, 1]) > 1.0
            ):
                # Suppress face/earpiece/collar-adjust false positives where wrist rests next to cheek/ear.
                sh_y_c = 0.5 * (float(kp133[5, 1]) + float(kp133[6, 1]))
                sh_w_c = max(12.0, float(np.hypot(kp133[5, 0] - kp133[6, 0], kp133[5, 1] - kp133[6, 1])))
                nose_x, nose_y = float(kp133[0, 0]), float(kp133[0, 1])
                if (sh_y_c - nose_y) > 0.18 * sh_w_c:
                    ear_pts = [
                        (float(kp133[ei, 0]), float(kp133[ei, 1]))
                        for ei in (3, 4)
                        if float(sc133[ei]) >= 0.35 and float(kp133[ei, 1]) > 1.0
                    ]

                    def _is_face_touch(
                        arm_name: str,
                        allow_ear_collar: bool,
                        kp_c: np.ndarray = kp133,
                        nx_c: float = nose_x,
                        ny_c: float = nose_y,
                        sw_c: float = sh_w_c,
                        ears_c: list[tuple[float, float]] = ear_pts,
                    ) -> bool:
                        w_idx = 10 if arm_name == "right" else 9
                        wx_c, wy_c = float(kp_c[w_idx, 0]), float(kp_c[w_idx, 1])
                        dn = float(np.hypot(wx_c - nx_c, wy_c - ny_c))
                        if dn < 0.55 * sw_c and wy_c > ny_c - 0.18 * sw_c:
                            return True
                        if allow_ear_collar and wy_c > ny_c - 0.05 * sw_c:
                            de = min((float(np.hypot(wx_c - ex_c, wy_c - ey_c)) for ex_c, ey_c in ears_c), default=1e9)
                            if dn < 0.95 * sw_c or de < 0.65 * sw_c:
                                return True
                        return False

                    if post.signaling_arm == "both":
                        l_sup = _is_face_touch("left", True)
                        r_sup = _is_face_touch("right", True)
                        both_low = (
                            float(kp133[9, 1]) > nose_y - 0.20 * sh_w_c
                            and float(kp133[10, 1]) > nose_y - 0.20 * sh_w_c
                        )
                        if (l_sup and r_sup) or ((l_sup or r_sup) and both_low):
                            post = post.model_copy(update={"posture": "neutral", "signaling_arm": "none"})
                        elif l_sup:
                            post = post.model_copy(update={"signaling_arm": "right"})
                        elif r_sup:
                            post = post.model_copy(update={"signaling_arm": "left"})
                    elif _is_face_touch(post.signaling_arm, False):
                        post = post.model_copy(update={"posture": "neutral", "signaling_arm": "none"})
            if post.posture in ("neutral", "occluded"):
                if active_posture is not None and (ts - burst_end) > 0.35:
                    _flush_burst()
                continue

            if post.posture == "vertical_raise":
                sig_arm = post.signaling_arm
                if sig_arm == "both":
                    sig_arm = (
                        active_arm
                        if active_arm in ("left", "right")
                        else ("right" if float(sc133[10]) >= float(sc133[9]) else "left")
                    )
                    post = post.model_copy(update={"signaling_arm": sig_arm})
                p_key = f"vertical_{sig_arm}"
            elif post.posture == "horizontal_extend":
                p_key = f"horizontal_{post.signaling_arm}"
            else:
                p_key = post.posture

            if p_key == active_posture and (ts - burst_end) <= 0.45:
                burst_end = ts
            else:
                _flush_burst()
                active_posture = p_key
                active_arm = post.signaling_arm
                burst_start = ts
                burst_end = ts
                burst_samples = []

            arm_ang = (
                float(post.right_arm_angle_deg or 0.0)
                if post.signaling_arm == "right"
                else float(post.left_arm_angle_deg or 0.0)
            )
            sample_item = {
                "sharp": _laplacian_var_bgr(rcrop),
                "rcrop": rcrop.copy(),
                "kp133": kp133,
                "sc133": sc133,
                "arm": post.signaling_arm,
                "arm_angle": arm_ang,
                "crop_at_top": cy1 == 0,
                "low_res": h < 720,
            }
            max_burst_samples = 48 if h < 720 else 120
            if len(burst_samples) < max_burst_samples:
                burst_samples.append(sample_item)
            else:
                # Keep memory bounded and preserve chronological order while retaining sharpest frames.
                min_idx = min(range(len(burst_samples)), key=lambda i: burst_samples[i]["sharp"])
                if sample_item["sharp"] > burst_samples[min_idx]["sharp"]:
                    burst_samples.pop(min_idx)
                    burst_samples.append(sample_item)

        batch_frames.clear()
        batch_ts.clear()

    if frame_iterator is not None:
        raw_stream = frame_iterator()
        if active_windows is not None:
            stream = (
                (ts, f_raw)
                for ts, f_raw in raw_stream
                if any(w0 <= ts <= w1 for w0, w1 in active_windows)
            )
        else:
            stream = raw_stream
        for ts, f_raw in stream:
            f_use = mask_instructional_overlays(f_raw) if mask_overlays else f_raw
            batch_frames.append(f_use)
            batch_ts.append(ts)
            if len(batch_frames) >= batch_size:
                _process_batch()
        _process_batch()
    else:
        raw_cv_stream = (
            _iter_cv2_windows(video_path, active_windows, target_fps)
            if active_windows is not None
            else _iter_cv2_frames(video_path, start_sec, end_sec, target_fps)
        )
        for pf_frames, pf_ts in _iter_prefetched_batches(
            raw_cv_stream,
            batch_size=batch_size,
            mask_overlays=mask_overlays,
        ):
            batch_frames = pf_frames
            batch_ts = pf_ts
            _process_batch()
    _flush_burst()

    wb_arm = wb_votes.most_common(1)[0][0] if wb_votes else "right"
    if coarse_to_fine and scout_frames > 0:
        vis_pct = 100.0 * scout_ref_visible / max(1, scout_frames)
        total_frames_processed = scout_frames + frames_processed
    else:
        vis_pct = 100.0 * ref_visible_frames / max(1, frames_processed)
        total_frames_processed = frames_processed
    is_frozen = bool(
        scout_stats.get("frozen_camera_feed", False)
        or (dense_thumb_pairs >= 20 and (dense_static_pairs / dense_thumb_pairs) >= 0.85)
    )
    return filter_and_tally_ibjjf_events(
        raw_events,
        wristband_arm_observed=wb_arm,
        ref_visible_pct=vis_pct,
        frames_processed=total_frames_processed,
        rtmw_calls=rtmw_calls,
        frame_states=stage1_frame_states,
        has_uncounted_back_turned=has_uncounted_back_turned,
        occluded_frames=occluded_frames,
        active_window_frames=frames_processed,
        frozen_camera_feed=is_frozen,
    )
