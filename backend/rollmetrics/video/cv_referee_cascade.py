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


def _resize_bgr(bgr: np.ndarray, width: int, height: int, *, bicubic: bool = False) -> np.ndarray:
    resample = Image.Resampling.BICUBIC if bicubic else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(bgr).resize((width, height), resample=resample), dtype=np.uint8)


def _laplacian_var_bgr(bgr: np.ndarray) -> float:
    """Pure NumPy discrete Laplacian variance on grayscale luminance."""
    if bgr.size == 0 or bgr.shape[0] < 3 or bgr.shape[1] < 3:
        return 0.0
    gray = 0.114 * bgr[:, :, 0].astype(np.float64) + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]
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


def compute_referee_attire_ratios(torso_bgr: np.ndarray) -> tuple[float, float, float]:
    """Returns `(dark_suit_ratio, white_gi_ratio, blue_gi_ratio)` on a referee/athlete torso patch."""
    if torso_bgr.size == 0 or torso_bgr.shape[0] < 4 or torso_bgr.shape[1] < 4:
        return 0.0, 0.0, 0.0
    hsv = _bgr_to_opencv_hsv(torso_bgr)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    dark_suit = (v_ch < 92) & (s_ch < 115)
    white_gi = (v_ch > 165) & (s_ch < 55)
    blue_gi = (h_ch >= 98) & (h_ch <= 132) & (s_ch >= 145) & (v_ch >= 35)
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

    for i in range(n_cands):
        if boxes_conf is not None and i < len(boxes_conf) and float(boxes_conf[i]) < 0.45:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        # Must be standing-scale person with feet on the mat horizon; allow bh/bw >= 0.75 for T-pose (PAROU!)
        if bh < h * 0.21 or (bh / bw) < 0.75 or y2 < h * 0.48:
            continue

        kp = kpts_xy[i]
        kc = kpts_conf[i]
        if len(kp) < 17 or min(float(kc[5]), float(kc[6]), float(kc[11]), float(kc[12])) < 0.30:
            continue

        sh_x = 0.5 * (float(kp[5][0]) + float(kp[6][0]))
        sh_y = 0.5 * (float(kp[5][1]) + float(kp[6][1]))
        hip_x = 0.5 * (float(kp[11][0]) + float(kp[12][0]))
        hip_y = 0.5 * (float(kp[11][1]) + float(kp[12][1]))
        torso_dy = hip_y - sh_y
        torso_dx = abs(hip_x - sh_x)
        if torso_dy < h * 0.075 or torso_dy < torso_dx * 1.35:
            continue

        # Keypoint-anchored IBJJF dark-attire gate: sample strictly between shoulders & hips
        # so extended horizontal/T-pose arms never widen the sample onto a blue mat wall.
        attire_bonus = 0.0
        if frame_bgr is not None:
            pad_x = max(4.0, abs(float(kp[5][0]) - float(kp[6][0])) * 0.15)
            tx1 = max(0, int(min(float(kp[5][0]), float(kp[6][0]), float(kp[11][0]), float(kp[12][0])) - pad_x))
            tx2 = min(w, int(max(float(kp[5][0]), float(kp[6][0]), float(kp[11][0]), float(kp[12][0])) + pad_x))
            ty1 = max(0, int(sh_y + torso_dy * 0.12))
            ty2 = min(h, int(hip_y))
            dark_r, white_r, blue_r = compute_referee_attire_ratios(frame_bgr[ty1:ty2, tx1:tx2])
            if require_dark_attire and (dark_r < 0.25 or white_r >= 0.30 or blue_r >= 0.30):
                continue
            attire_bonus = dark_r * 1.6

        # Standing legs vs seated corner-judge disambiguation
        leg_bonus = 0.0
        seated_pen = 0.0
        if max(float(kc[15]), float(kc[16])) >= 0.28:
            ank_y = max(float(kp[15][1]), float(kp[16][1]))
            leg_ext = (ank_y - hip_y) / max(1.0, torso_dy)
            if leg_ext >= 0.85:
                leg_bonus = 0.55
            elif leg_ext < 0.65:
                seated_pen = 0.85

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        cx_n = cx / w
        # Corner referees sit near left/right mat edges; center referee stands closer to center
        edge_pen = 0.65 if (cx_n < 0.12 or cx_n > 0.88) else (0.25 if (cx_n < 0.18 or cx_n > 0.82) else 0.0)

        track_bonus = 0.0
        if prev_center is not None:
            dist_n = float(np.hypot((cx - prev_center[0]) / w, (cy - prev_center[1]) / h))
            track_bonus = max(-0.60, 0.65 - dist_n * 2.2)

        upright = min(4.0, torso_dy / max(0.02 * h, torso_dx + 0.015 * h))
        aspect = min(3.2, bh / bw)
        score = (
            (torso_dy / h) * upright * 2.5
            + aspect * 0.35
            + attire_bonus
            + leg_bonus
            + track_bonus
            - seated_pen
            - edge_pen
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
    return crop, (cx1, cy1, cx2, cy2), [lx1, ly1, lx2, ly2]


def is_referee_arm_active(kp17: np.ndarray) -> bool:
    """Stage 4 fast prefilter: True if either wrist is lifted above mid-torso or extended outward."""
    if len(kp17) < 13:
        return True
    ls, rs = kp17[5], kp17[6]
    lw, rw = kp17[9], kp17[10]
    lh, rh = kp17[11], kp17[12]
    sh_y = 0.5 * (float(ls[1]) + float(rs[1]))
    hip_y = 0.5 * (float(lh[1]) + float(rh[1]))
    torso_h = max(12.0, hip_y - sh_y)
    sh_w = max(10.0, abs(float(ls[0]) - float(rs[0])))
    waist_thresh = hip_y - torso_h * 0.32
    lifted = float(lw[1]) < waist_thresh or float(rw[1]) < waist_thresh
    extended = abs(float(lw[0]) - float(ls[0])) > sh_w * 0.48 or abs(float(rw[0]) - float(rs[0])) > sh_w * 0.48
    return lifted or extended


def normalize_hand_21_px(hand_xy: np.ndarray) -> list[tuple[float, float]]:
    """Normalizes 21 pixel-space hand keypoints into [0, 1] square coordinates."""
    xs = hand_xy[:, 0]
    ys = hand_xy[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    span = max(8.0, max_x - min_x, max_y - min_y)
    return [((float(x) - min_x) / span, (float(y) - min_y) / span) for x, y in hand_xy]


def classify_hand_ibjjf(hand_lms: list[Any]) -> tuple[str, int]:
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
        if (spread / palm_len) < 0.27:
            return RefGestureKind.POINT_DEDUCTION.value, 4
    if res.gesture_kind != RefGestureKind.NONE:
        return res.gesture_kind.value, res.finger_count
    return "none", res.finger_count


def extract_zoomed_hand_rgb(ref_crop_bgr: np.ndarray, kp133: np.ndarray, arm: str) -> np.ndarray | None:
    """Extracts and upscales (`>=224px`) the signaling hand ROI with edge-padding for top-of-frame hands."""
    ch, cw = ref_crop_bgr.shape[:2]
    h_slice = kp133[112:133] if arm == "right" else kp133[91:112]
    xs, ys = h_slice[:, 0], h_slice[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    span = max(24.0, max_x - min_x, max_y - min_y)
    pad = span * 0.50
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
    if min(rgb.shape[:2]) < 224:
        sc = 224.0 / float(min(rgb.shape[:2]))
        rgb = _resize_bgr(rgb, int(rgb.shape[1] * sc), int(rgb.shape[0] * sc), bicubic=True)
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


def filter_and_tally_ibjjf_events(
    raw_events: list[CascadedRefEvent],
    *,
    wristband_arm_observed: str = "right",
    ref_visible_pct: float = 0.0,
    frames_processed: int = 0,
    rtmw_calls: int = 0,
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
    last_adv_ts: dict[str, float] = {"right": -99.0, "left": -99.0}
    last_pen_ts: dict[str, float] = {"right": -99.0, "left": -99.0}

    for idx, ev in enumerate(filtered):
        kind = ev.kind
        arm = ev.arm
        ts = ev.t_start
        if kind == RefGestureKind.MATCH_END_X_ARMS.value:
            dq = True
            # IBJJF Art. 2.1: Match End / DQ crossed forearms terminates the match immediately;
            # subsequent post-match belt-pointing or winner wrist-raising cannot score.
            break
        if kind == RefGestureKind.PAROU_STOP.value:
            parou_count += 1
            continue
        if arm not in ("right", "left"):
            continue
        opp = "left" if arm == "right" else "right"

        if kind in GESTURE_POINTS_MAP:
            val = GESTURE_POINTS_MAP[kind]
            prev = last_pt[arm]
            if prev is not None and (ts - prev[0]) < 4.0 and prev[1] == val:
                continue
            pts[arm] += val
            last_pt[arm] = (ts, val)
        elif kind == RefGestureKind.POINT_DEDUCTION.value:
            deduction_count += 1
            prev = last_pt[arm]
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
            elif pen[arm] == 3:
                has_phys_2pt = any(
                    o.arm == opp
                    and o.kind == RefGestureKind.TWO_FINGERS_VERTICAL.value
                    and abs(o.t_start - ts) <= 6.5
                    for o in filtered[max(0, idx - 2) : idx + 3]
                )
                if not has_phys_2pt:
                    pts[opp] += 2
            elif pen[arm] >= 4:
                dq = True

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
    stride = 1 if target_fps <= 0.0 or native_fps <= target_fps * 1.05 else max(1, round(native_fps / target_fps))
    start_f = max(0, round(start_sec * native_fps))
    end_f = round(end_sec * native_fps) if end_sec is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 10**9)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    fi = start_f
    while fi < end_f:
        if not cap.grab():
            break
        if (fi - start_f) % stride == 0:
            ok, f_raw = cap.retrieve()
            if not ok:
                break
            yield (fi / native_fps, f_raw)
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
    stride = 1 if target_fps <= 0.0 or native_fps <= target_fps * 1.05 else max(1, round(native_fps / target_fps))
    for w_start, w_end in windows:
        start_f = max(0, round(w_start * native_fps))
        end_f = min(total_frames, max(start_f + 1, round(w_end * native_fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        fi = start_f
        while fi < end_f:
            if not cap.grab():
                break
            if (fi - start_f) % stride == 0:
                ok, f_raw = cap.retrieve()
                if not ok:
                    break
                yield (fi / native_fps, f_raw)
            fi += 1
    cap.release()


def scout_active_referee_windows(
    video_path: Path,
    *,
    yolo_pose: Any,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    scout_fps: float = 2.0,
    batch_size: int = 16,
    device: str = "mps",
    window_pad_before: float = 1.0,
    window_pad_after: float = 1.5,
    merge_gap_sec: float = 0.75,
    mask_overlays: bool = False,
    frame_iterator: Callable[[], Iterator[tuple[float, np.ndarray]]] | None = None,
) -> tuple[list[tuple[float, float]], int, int]:
    """Pass 1 GPU scout: scans at low FPS (e.g. 2 fps) using Stage 1-3 only to locate active gesture windows."""
    raw_windows: list[tuple[float, float]] = []
    prev_center: tuple[float, float] | None = None
    prev_thumb: np.ndarray | None = None
    scout_frames = 0
    scout_ref_visible = 0
    batch_frames: list[np.ndarray] = []
    batch_ts: list[float] = []

    def _run_scout_batch() -> None:
        nonlocal prev_center, prev_thumb, scout_frames, scout_ref_visible
        if not batch_frames:
            return
        y_results = yolo_pose.predict(batch_frames, device=device, imgsz=640, conf=0.30, verbose=False)
        scout_frames += len(batch_frames)
        for f_bgr, ts, yres in zip(batch_frames, batch_ts, y_results, strict=False):
            thumb = _resize_bgr(f_bgr, 160, 90)
            if prev_thumb is not None:
                diff = float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
                if diff > 26.0:
                    prev_center = None
            prev_thumb = thumb
            if is_graphic_slide_frame(thumb):
                prev_center = None
                continue
            h, w = f_bgr.shape[:2]
            if yres.boxes is None or yres.keypoints is None or len(yres.boxes) == 0:
                continue
            picked = isolate_center_referee_coco17(
                yres.boxes.xyxy.cpu().numpy(),
                yres.keypoints.xy.cpu().numpy(),
                yres.keypoints.conf.cpu().numpy(),
                w,
                h,
                prev_center=prev_center,
                frame_bgr=f_bgr,
                boxes_conf=yres.boxes.conf.cpu().numpy() if yres.boxes.conf is not None else None,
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
            if is_referee_arm_active(kp17):
                w0 = max(float(start_sec), float(ts) - window_pad_before)
                w1 = float(ts) + window_pad_after
                if end_sec is not None:
                    w1 = min(float(end_sec), w1)
                raw_windows.append((w0, w1))
        batch_frames.clear()
        batch_ts.clear()

    stream = (
        frame_iterator()
        if frame_iterator is not None
        else _iter_cv2_frames(video_path, start_sec, end_sec, scout_fps)
    )
    for ts, f_raw in stream:
        f_use = mask_instructional_overlays(f_raw) if mask_overlays else f_raw
        batch_frames.append(f_use)
        batch_ts.append(ts)
        if len(batch_frames) >= batch_size:
            _run_scout_batch()
    _run_scout_batch()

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
    batch_size: int = 16,
    device: str = "mps",
    min_burst_sec: float = 0.35,
    mask_overlays: bool = False,
    coarse_to_fine: bool = False,
    scout_fps: float = 2.0,
    window_pad_before: float = 1.0,
    window_pad_after: float = 1.5,
    frame_iterator: Callable[[], Iterator[tuple[float, np.ndarray]]] | None = None,
    scout_frame_iterator: Callable[[], Iterator[tuple[float, np.ndarray]]] | None = None,
) -> CascadedMatchTally:
    """Runs the complete 6-stage local CV referee scorer on `[start_sec, end_sec]`.

    When `coarse_to_fine=True`, Pass 1 runs GPU-only Stage 1-3 scouting at `scout_fps`
    (e.g. `2.0 fps`) and Pass 2 runs full `target_fps` (e.g. `24.0 fps`) `RTMW + MediaPipe`
    strictly inside the merged candidate windows where an active referee arm was observed.
    """
    scout_frames = 0
    scout_ref_visible = 0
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
        )
        if not active_windows:
            vis_pct = 100.0 * scout_ref_visible / max(1, scout_frames)
            return filter_and_tally_ibjjf_events(
                [],
                wristband_arm_observed="right",
                ref_visible_pct=vis_pct,
                frames_processed=scout_frames,
                rtmw_calls=0,
            )
    raw_events: list[CascadedRefEvent] = []
    wb_votes: Counter[str] = Counter()
    prev_center: tuple[float, float] | None = None
    prev_thumb: np.ndarray | None = None
    frames_processed = 0
    ref_visible_frames = 0
    rtmw_calls = 0

    active_posture: str | None = None
    active_arm: str = "none"
    burst_start = 0.0
    burst_end = 0.0
    burst_samples: list[dict[str, Any]] = []

    def _flush_burst() -> None:
        nonlocal active_posture, active_arm, burst_start, burst_end, burst_samples
        if active_posture is None:
            return
        dur = burst_end - burst_start
        if dur < min_burst_sec:
            active_posture = None
            burst_samples = []
            return

        kind = active_posture
        votes: Counter[str] = Counter()
        wb_hit = False

        if active_posture.startswith("vertical_") and burst_samples:
            # Trim first 20% arm-raising & last 15% arm-lowering frames across the full burst
            cands = burst_samples
            if len(cands) >= 6:
                t_head = max(1, int(len(cands) * 0.20))
                t_tail = max(1, int(len(cands) * 0.15))
                cands = cands[t_head : len(cands) - t_tail]
            top_cands = sorted(cands, key=lambda s: s["sharp"], reverse=True)[:9]
            for s in top_cands:
                arm = s["arm"]
                if arm not in ("left", "right"):
                    continue
                hcrop = extract_zoomed_hand_rgb(s["rcrop"], s["kp133"], arm)
                mp_ok = False
                if hcrop is not None:
                    mp_res = mp_hand_landmarker.detect(mp_image_cls(image_format=mp_srgb_format, data=hcrop))
                    if mp_res.hand_landmarks:
                        g_kind, _ = classify_hand_ibjjf(mp_res.hand_landmarks[0])
                        if g_kind != "none":
                            votes[g_kind] += 1
                            mp_ok = True
                if not mp_ok:
                    h_s, h_e = (112, 133) if arm == "right" else (91, 112)
                    if float(np.mean(s["sc133"][h_s:h_e])) >= 0.42:
                        g_kind, _ = classify_hand_ibjjf(normalize_hand_21_px(s["kp133"][h_s:h_e]))
                        if g_kind != "none":
                            votes[g_kind] += 1

                wpatch = extract_wristband_patch_rgb(s["rcrop"], s["kp133"], arm)
                if wpatch is not None and detect_green_yellow_wristband_hsv(wpatch).has_green_yellow_wristband:
                    wb_hit = True
                    wb_votes[arm] += 1

            kind = votes.most_common(1)[0][0] if votes else "vertical_arm_uncounted"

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

        raw_events.append(
            CascadedRefEvent(
                t_start=round(burst_start, 2),
                t_end=round(burst_end, 2),
                duration_sec=round(dur, 2),
                kind=kind,
                arm=active_arm,
                votes=dict(votes),
                wristband_detected=wb_hit,
            )
        )
        active_posture = None
        burst_samples = []

    batch_frames: list[np.ndarray] = []
    batch_ts: list[float] = []

    def _process_batch() -> None:
        nonlocal prev_center, prev_thumb, frames_processed, ref_visible_frames, rtmw_calls
        nonlocal active_posture, active_arm, burst_start, burst_end, burst_samples
        if not batch_frames:
            return

        y_results = yolo_pose.predict(batch_frames, device=device, imgsz=640, conf=0.30, verbose=False)
        frames_processed += len(batch_frames)

        for f_bgr, ts, yres in zip(batch_frames, batch_ts, y_results, strict=False):
            thumb = _resize_bgr(f_bgr, 160, 90)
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
                if active_posture is not None and (ts - burst_end) > 0.35:
                    _flush_burst()
                continue

            picked = isolate_center_referee_coco17(
                yres.boxes.xyxy.cpu().numpy(),
                yres.keypoints.xy.cpu().numpy(),
                yres.keypoints.conf.cpu().numpy(),
                w,
                h,
                prev_center=prev_center,
                frame_bgr=f_bgr,
                boxes_conf=yres.boxes.conf.cpu().numpy() if yres.boxes.conf is not None else None,
            )
            if picked is None:
                if active_posture is not None and (ts - burst_end) > 0.35:
                    _flush_burst()
                continue

            ref_visible_frames += 1
            _, rbox, kp17 = picked
            rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
            prev_center = (
                (rcx, rcy)
                if prev_center is None
                else (0.72 * prev_center[0] + 0.28 * rcx, 0.72 * prev_center[1] + 0.28 * rcy)
            )

            # Stage 4 fast lossless prefilter
            if active_posture is None and not is_referee_arm_active(kp17):
                continue

            rcrop, _, local_bbox = crop_referee_for_wholebody(f_bgr, rbox)
            k_all, s_all = rtmw_wholebody.pose_model(rcrop, bboxes=[local_bbox])
            rtmw_calls += 1
            if len(k_all) == 0:
                continue
            kp133, sc133 = k_all[0], s_all[0]
            ch, cw = rcrop.shape[:2]

            post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
            if post.posture in ("neutral", "occluded"):
                if active_posture is not None and (ts - burst_end) > 0.35:
                    _flush_burst()
                continue

            if post.posture == "vertical_raise":
                p_key = f"vertical_{post.signaling_arm}"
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
            if len(burst_samples) < 120:
                burst_samples.append(
                    {
                        "sharp": _laplacian_var_bgr(rcrop),
                        "rcrop": rcrop.copy(),
                        "kp133": kp133,
                        "sc133": sc133,
                        "arm": post.signaling_arm,
                        "arm_angle": arm_ang,
                    }
                )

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
    elif active_windows is not None:
        stream = _iter_cv2_windows(video_path, active_windows, target_fps)
    else:
        stream = _iter_cv2_frames(video_path, start_sec, end_sec, target_fps)

    for ts, f_raw in stream:
        f_use = mask_instructional_overlays(f_raw) if mask_overlays else f_raw
        batch_frames.append(f_use)
        batch_ts.append(ts)
        if len(batch_frames) >= batch_size:
            _process_batch()

    _process_batch()
    _flush_burst()

    wb_arm = wb_votes.most_common(1)[0][0] if wb_votes else "right"
    if coarse_to_fine and scout_frames > 0:
        vis_pct = 100.0 * scout_ref_visible / max(1, scout_frames)
        total_frames_processed = scout_frames + frames_processed
    else:
        vis_pct = 100.0 * ref_visible_frames / max(1, frames_processed)
        total_frames_processed = frames_processed
    return filter_and_tally_ibjjf_events(
        raw_events,
        wristband_arm_observed=wb_arm,
        ref_visible_pct=vis_pct,
        frames_processed=total_frames_processed,
        rtmw_calls=rtmw_calls,
    )
