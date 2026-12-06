#!/usr/bin/env python3
"""Prototype runner comparing RollMetrics' current CV cascade vs. the target low-latency stack.

Runs BOTH pipelines on the exact same real match clip and exports:
  1. Real stage-by-stage visual frames (PNG) + exact JSON payloads + measured latencies.
  2. An animated GIF of the target stack (YOLO26-seg + BoT-SORT + selective RTMW/RTMPose +
     causal 12-frame IBJJF Rulebook PDF v6.1 gesture classifier).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image
from rtmlib import Body, Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.cv_referee_cascade import (
    classify_hand_ibjjf,
    compute_referee_attire_ratios,
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
    isolate_center_referee_coco17,
    normalize_hand_21_px,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture

MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"

BODY_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (12, 14),
    (13, 15), (14, 16),
]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

# ---------------------------------------------------------------------------
# IBJJF Rulebook PDF v6.1 (Art. 1.4, pp. 8-14) Biomechanical Gesture Features
# ---------------------------------------------------------------------------

IBJJF_GESTURE_CLASSES = [
    "NONE",
    "2_PTS",
    "3_PTS",
    "4_PTS",
    "ADVANTAGE",
    "PENALTY_FIST",
    "POINT_DEDUCTION",
    "PAROU",
    "DQ_X",
]


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    cos_v = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_v)))


def _finger_ext_ratios(hand21: np.ndarray | None) -> dict[str, float]:
    """Extracts 5 per-finger extension ratios + fist compactness from 21 hand landmarks.

    Directly encodes IBJJF Rulebook PDF v6.1 pp. 9-11:
      - 2 pts (p.10): pointer + middle extended
      - 3 pts (p.11): pointer + middle + ring extended
      - 4 pts (p.11): pointer + middle + ring + pinkie extended
      - Penalty fist (p.9): clenched fist (all tips curled close to palm)
      - Point deduction (p.11): open palm flat at shoulder height
    """
    if hand21 is None or len(hand21) < 21:
        return {
            "thumb_ext": 0.0,
            "index_ext": 0.0,
            "middle_ext": 0.0,
            "ring_ext": 0.0,
            "pinky_ext": 0.0,
            "fist_compactness": 0.0,
            "hand_valid": 0.0,
        }
    wrist = hand21[0, :2]
    mid_mcp = hand21[9, :2]
    palm_scale = float(np.linalg.norm(mid_mcp - wrist)) + 1e-6

    def _ratio(mcp_i: int, pip_i: int, tip_i: int) -> float:
        d_tip = float(np.linalg.norm(hand21[tip_i, :2] - wrist))
        d_pip = float(np.linalg.norm(hand21[pip_i, :2] - wrist))
        d_mcp = float(np.linalg.norm(hand21[mcp_i, :2] - wrist))
        # Normalized extension score in [0, 1]
        raw = (d_tip - d_pip) / (0.45 * palm_scale)
        # Bonus if tip is clearly further from wrist than MCP
        span = (d_tip - d_mcp) / (0.85 * palm_scale)
        return float(np.clip(0.55 * raw + 0.45 * span, 0.0, 1.0))

    idx_e = _ratio(5, 6, 8)
    mid_e = _ratio(9, 10, 12)
    rng_e = _ratio(13, 14, 16)
    pnk_e = _ratio(17, 18, 20)
    # Thumb extension relative to index MCP
    th_tip_d = float(np.linalg.norm(hand21[4, :2] - hand21[5, :2])) / palm_scale
    th_e = float(np.clip((th_tip_d - 0.35) / 0.65, 0.0, 1.0))

    mean_tip_r = float(
        np.mean([np.linalg.norm(hand21[i, :2] - wrist) / palm_scale for i in (8, 12, 16, 20)])
    )
    fist_comp = float(np.clip((1.55 - mean_tip_r) / 0.70, 0.0, 1.0))

    return {
        "thumb_ext": round(th_e, 3),
        "index_ext": round(idx_e, 3),
        "middle_ext": round(mid_e, 3),
        "ring_ext": round(rng_e, 3),
        "pinky_ext": round(pnk_e, 3),
        "fist_compactness": round(fist_comp, 3),
        "hand_valid": 1.0,
    }


def extract_ibjjf_rulebook_features(
    kp133: np.ndarray,
    sc133: np.ndarray,
    active_hand21: np.ndarray | None = None,
) -> dict[str, float]:
    """Computes scale-invariant IBJJF Rulebook v6.1 (pp. 8-14) referee gesture features."""
    sh_l, sh_r = kp133[5, :2], kp133[6, :2]
    el_l, el_r = kp133[7, :2], kp133[8, :2]
    wr_l, wr_r = kp133[9, :2], kp133[10, :2]
    hip_l, hip_r = kp133[11, :2], kp133[12, :2]
    nose = kp133[0, :2]

    sh_w = float(np.linalg.norm(sh_r - sh_l)) + 1e-6
    torso_h = float(np.linalg.norm(0.5 * (hip_l + hip_r) - 0.5 * (sh_l + sh_r))) + 1e-6

    r_elbow = _angle_deg(sh_r, el_r, wr_r)
    l_elbow = _angle_deg(sh_l, el_l, wr_l)
    # Positive = wrist above shoulder (image y increases downward)
    r_wr_above = float((sh_r[1] - wr_r[1]) / torso_h)
    l_wr_above = float((sh_l[1] - wr_l[1]) / torso_h)
    r_horiz = float(abs(wr_r[0] - sh_r[0]) / sh_w)
    l_horiz = float(abs(wr_l[0] - sh_l[0]) / sh_w)

    # Overhead crossed forearms (DQ p.10)
    wr_dist_sh = float(np.linalg.norm(wr_r - wr_l) / sh_w)
    both_above_head = float((wr_r[1] < nose[1]) and (wr_l[1] < nose[1]))
    dq_cross = float(both_above_head * np.clip(1.2 - wr_dist_sh, 0.0, 1.0))

    # T-pose PAROU! (p.8): both arms extended horizontally near shoulder level
    parou_score = float(
        np.clip((min(r_horiz, l_horiz) - 0.85) / 0.65, 0.0, 1.0)
        * np.clip(1.0 - max(abs(r_wr_above), abs(l_wr_above)) / 0.45, 0.0, 1.0)
    )

    # Pick signaling arm (higher wrist or greater horizontal extension)
    right_active = (r_wr_above + 0.35 * r_horiz) >= (l_wr_above + 0.35 * l_horiz)
    sig_elbow = r_elbow if right_active else l_elbow
    sig_wr_above = r_wr_above if right_active else l_wr_above
    sig_horiz = r_horiz if right_active else l_horiz
    other_horiz = l_horiz if right_active else r_horiz

    # Fallback to RTMW 21-pt hand if zoomed MediaPipe hand was not provided
    if active_hand21 is None:
        h_slice = kp133[112:133, :2] if right_active else kp133[91:112, :2]
        h_sc = sc133[112:133] if right_active else sc133[91:112]
        if float(np.mean(h_sc)) > 0.25:
            active_hand21 = h_slice

    hand_feats = _finger_ext_ratios(active_hand21)

    return {
        "sig_arm_is_right": 1.0 if right_active else 0.0,
        "sig_elbow_deg": round(sig_elbow, 1),
        "sig_wr_above_sh": round(sig_wr_above, 3),
        "sig_horiz_ext": round(sig_horiz, 3),
        "other_horiz_ext": round(other_horiz, 3),
        "parou_geom": round(parou_score, 3),
        "dq_cross_geom": round(dq_cross, 3),
        **hand_feats,
    }


@dataclass
class CausalIBJJFGestureHead:
    """Causal 12-frame sliding-window IBJJF PDF v6.1 gesture classifier (zero lookahead)."""

    window_size: int = 12
    ema_alpha: float = 0.38
    history: deque[dict[str, float]] = field(default_factory=lambda: deque(maxlen=12))
    ema_probs: np.ndarray = field(
        default_factory=lambda: np.array([1.0] + [0.0] * (len(IBJJF_GESTURE_CLASSES) - 1), dtype=np.float32)
    )

    def _frame_logits(
        self,
        f: dict[str, float],
        mp_kind: str | None = None,
        cls_probs: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Scores a single frame against IBJJF PDF v6.1 geometry + optional YOLO26n-cls hand probs."""
        logits = np.full(len(IBJJF_GESTURE_CLASSES), -2.5, dtype=np.float32)
        wr_up = f["sig_wr_above_sh"]
        horiz = f["sig_horiz_ext"]
        elbow = f["sig_elbow_deg"]
        idx_e, mid_e, rng_e, pnk_e = f["index_ext"], f["middle_ext"], f["ring_ext"], f["pinky_ext"]
        fist = f["fist_compactness"]

        # NONE baseline when arm is relaxed below shoulder
        if wr_up < 0.05 and horiz < 0.85 and f["parou_geom"] < 0.4:
            logits[0] = 3.2
        else:
            logits[0] = -0.8

        # PAROU! (PDF p.8: both arms horizontal at shoulder height)
        logits[7] = -2.0 + 6.5 * f["parou_geom"]

        # DQ_X (PDF p.10: forearms crossed overhead)
        logits[8] = -2.0 + 6.5 * f["dq_cross_geom"]

        # ADVANTAGE (PDF p.10: single arm horizontal parallel to mat, elbow straight > 135 deg)
        adv_geom = (
            float(np.clip((horiz - 0.85) / 0.55, 0.0, 1.0))
            * float(np.clip((elbow - 125.0) / 45.0, 0.0, 1.0))
            * float(np.clip(1.0 - abs(wr_up) / 0.45, 0.0, 1.0))
            * float(1.0 - f["parou_geom"])
        )
        logits[4] = -1.5 + 5.8 * adv_geom
        if cls_probs and adv_geom > 0.35:
            logits[4] += 2.2 * float(cls_probs.get("open_palm", 0.0))

        # Raised arm scoring / penalty window (PDF pp. 9-11: wrist above shoulder)
        if wr_up > 0.08:
            raise_gate = float(np.clip((wr_up - 0.05) / 0.45, 0.25, 1.0))
            # Match finger extension templates from IBJJF PDF pp. 10-11
            s2 = (idx_e + mid_e + (1.0 - rng_e) + (1.0 - pnk_e)) / 4.0
            s3 = (idx_e + mid_e + rng_e + (1.0 - pnk_e)) / 4.0
            s4 = (idx_e + mid_e + rng_e + pnk_e) / 4.0
            logits[1] = -1.5 + 5.2 * raise_gate * s2
            logits[2] = -1.5 + 5.2 * raise_gate * s3
            logits[3] = -1.5 + 5.4 * raise_gate * s4
            logits[5] = -1.5 + 5.0 * raise_gate * fist
            logits[6] = -2.0 + 3.8 * raise_gate * (s4 * float(abs(wr_up) < 0.30))

            # Dual-signal fusion: pixel hand classifier (YOLO26n-cls) + keypoint hand landmarks
            if cls_probs:
                logits[1] += 2.8 * float(cls_probs.get("2_fingers", 0.0))
                logits[2] += 2.8 * float(cls_probs.get("3_fingers", 0.0))
                logits[3] += 2.8 * float(cls_probs.get("4_fingers", 0.0))
                logits[5] += 2.6 * float(cls_probs.get("clenched_fist", 0.0))
                logits[6] += 2.4 * float(cls_probs.get("open_palm", 0.0))
            boost = {
                "two_fingers_vertical": 1,
                "three_fingers_vertical": 2,
                "four_fingers_vertical": 3,
                "penalty_fist": 5,
                "point_deduction": 6,
            }
            if mp_kind in boost:
                logits[boost[mp_kind]] += 2.2

        return logits

    def update(
        self,
        feats: dict[str, float],
        mp_kind: str | None = None,
        cls_probs: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        self.history.append(feats)
        logits = self._frame_logits(feats, mp_kind=mp_kind, cls_probs=cls_probs)
        ex = np.exp(logits - float(np.max(logits)))
        probs = ex / float(np.sum(ex))
        self.ema_probs = (1.0 - self.ema_alpha) * self.ema_probs + self.ema_alpha * probs
        top_i = int(np.argmax(self.ema_probs))
        top_cls = IBJJF_GESTURE_CLASSES[top_i]
        top_conf = float(self.ema_probs[top_i])
        return {
            "top_class": top_cls,
            "confidence": round(top_conf, 3),
            "probs": {
                IBJJF_GESTURE_CLASSES[i]: round(float(self.ema_probs[i]), 3)
                for i in np.argsort(self.ema_probs)[::-1][:4]
            },
        }


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------

def _draw_skeleton(img: np.ndarray, kp: np.ndarray, sc: np.ndarray, color: tuple[int, int, int], thick: int = 2) -> None:
    for a, b in BODY_EDGES:
        if a < len(kp) and b < len(kp) and sc[a] > 0.25 and sc[b] > 0.25:
            p1 = (int(kp[a][0]), int(kp[a][1]))
            p2 = (int(kp[b][0]), int(kp[b][1]))
            cv2.line(img, p1, p2, color, thick, cv2.LINE_AA)
    for i in range(min(17, len(kp))):
        if sc[i] > 0.25:
            cv2.circle(img, (int(kp[i][0]), int(kp[i][1])), 3, color, -1, cv2.LINE_AA)


def _draw_hand(img: np.ndarray, hand21: np.ndarray, color: tuple[int, int, int] = (0, 215, 255)) -> None:
    for a, b in HAND_EDGES:
        p1 = (int(hand21[a][0]), int(hand21[a][1]))
        p2 = (int(hand21[b][0]), int(hand21[b][1]))
        cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
    for pt in hand21:
        cv2.circle(img, (int(pt[0]), int(pt[1])), 3, (255, 255, 255), -1, cv2.LINE_AA)


def _overlay_mask(img: np.ndarray, poly: np.ndarray, color: tuple[int, int, int], alpha: float = 0.36) -> None:
    if poly is None or len(poly) < 3:
        return
    pts = poly.astype(np.int32).reshape((-1, 1, 2))
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)


def _put(img: np.ndarray, txt: str, xy: tuple[int, int], scale: float = 0.50, col: tuple[int, int, int] = (248, 250, 252), thick: int = 1) -> None:
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def run_comparison(video_path: Path, start_sec: float, end_sec: float, out_dir: Path, sample_fps: float = 8.0) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stages_dir = out_dir / "real_stages"
    stages_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading models for {video_path.name} [{start_sec}s .. {end_sec}s]...")
    yolo_pose = YOLO(str(MODEL_DIR / "yolo11s-pose.pt"))
    yolo_seg = YOLO(str(MODEL_DIR / "yolo26s-seg.pt"))
    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    rtmpose_body = Body(mode="lightweight", backend="onnxruntime", device="cpu")
    mp_hand = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.22,
            min_hand_presence_confidence=0.22,
        )
    )

    cap = cv2.VideoCapture(str(video_path))
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, round(native_fps / sample_fps))
    start_f = max(0, round(start_sec * native_fps))
    end_f = round(end_sec * native_fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    frames: list[tuple[float, np.ndarray]] = []
    fi = start_f
    while fi < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (fi - start_f) % stride == 0:
            frames.append((fi / native_fps, frame))
        fi += 1
    cap.release()
    print(f"Extracted {len(frames)} frames at ~{sample_fps} fps ({frames[0][1].shape[1]}x{frames[0][1].shape[0]}).")

    # Track-level referee role voting (persistent across frames)
    track_ref_votes: dict[int, list[float]] = {}
    track_trails: dict[int, deque[tuple[int, int]]] = {}
    gesture_head = CausalIBJJFGestureHead()

    # Timings accumulator
    timings = {
        "cur_yolo11_ms": [],
        "cur_rtmw_mp_ms": [],
        "tgt_yolo26_botsort_ms": [],
        "tgt_selective_pose_ms": [],
        "tgt_causal_head_ms": [],
    }

    best_snapshot: dict[str, Any] | None = None
    best_score = -1.0
    gif_frames: list[Image.Image] = []
    prev_center_cur: tuple[float, float] | None = None
    cur_gesture_votes: Counter[str] = Counter()

    for idx, (t_sec, bgr) in enumerate(frames):
        h, w = bgr.shape[:2]

        # =========================================================
        # A. CURRENT STACK: YOLO11s-Pose + Heuristic Ref + RTMW + MP
        # =========================================================
        t0 = time.perf_counter()
        y11 = yolo_pose.predict(bgr, classes=[0], conf=0.25, verbose=False)[0]
        t_y11 = (time.perf_counter() - t0) * 1000.0
        timings["cur_yolo11_ms"].append(t_y11)

        boxes11 = y11.boxes.xyxy.cpu().numpy() if y11.boxes is not None else np.zeros((0, 4))
        bconf11 = y11.boxes.conf.cpu().numpy() if (y11.boxes is not None and y11.boxes.conf is not None) else None
        kps11 = y11.keypoints.xy.cpu().numpy() if y11.keypoints is not None else np.zeros((0, 17, 2))
        scs11 = y11.keypoints.conf.cpu().numpy() if (y11.keypoints is not None and y11.keypoints.conf is not None) else np.zeros((0, 17))

        picked_cur = (
            isolate_center_referee_coco17(
                boxes11, kps11, scs11, w, h, prev_center=prev_center_cur, frame_bgr=bgr, boxes_conf=bconf11
            )
            if len(boxes11) > 0
            else None
        )
        ref_i_cur = picked_cur[0] if picked_cur is not None else None
        cur_ref_box = picked_cur[1] if picked_cur is not None else None
        cur_dark_ratio = None
        if cur_ref_box is not None:
            rcx, rcy = 0.5 * (cur_ref_box[0] + cur_ref_box[2]), 0.5 * (cur_ref_box[1] + cur_ref_box[3])
            prev_center_cur = (rcx, rcy) if prev_center_cur is None else (0.7 * prev_center_cur[0] + 0.3 * rcx, 0.7 * prev_center_cur[1] + 0.3 * rcy)
            rx0, ry0, rx1, ry1 = [int(v) for v in cur_ref_box]
            dr, _, _ = compute_referee_attire_ratios(bgr[max(0, ry0):min(h, ry1), max(0, rx0):min(w, rx1)])
            cur_dark_ratio = round(float(dr), 2)

        t1 = time.perf_counter()
        cur_mp_kind = "none"
        cur_arm_posture = "none"
        cur_hand_crop_img = None
        cur_mp_lms = None
        cur_kp133 = None
        cur_sc133 = None
        cur_rcrop = None
        if cur_ref_box is not None:
            rcrop, _, local_box = crop_referee_for_wholebody(bgr, cur_ref_box)
            cur_rcrop = rcrop
            k_all, s_all = rtmw.pose_model(rcrop, bboxes=[local_box])
            if len(k_all) > 0:
                cur_kp133, cur_sc133 = k_all[0], s_all[0]
                ch, cw = rcrop.shape[:2]
                post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in cur_kp133[:17]], layout="coco17")
                cur_arm_posture = f"{post.posture}:{post.signaling_arm}"
                sig_arm = post.signaling_arm if post.signaling_arm in ("left", "right") else ("right" if cur_kp133[10][1] < cur_kp133[9][1] else "left")
                h_rgb = extract_zoomed_hand_rgb(rcrop, cur_kp133, sig_arm)
                if h_rgb is not None:
                    cur_hand_crop_img = h_rgb[:, :, ::-1].copy()
                    mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(h_rgb)))
                    if mp_res.hand_landmarks:
                        cur_mp_lms = mp_res.hand_landmarks[0]
                        cur_mp_kind, _ = classify_hand_ibjjf(cur_mp_lms)
                        if cur_mp_kind != "none":
                            cur_gesture_votes[cur_mp_kind] += 1
        t_cur_pose = (time.perf_counter() - t1) * 1000.0
        timings["cur_rtmw_mp_ms"].append(t_cur_pose)

        # =========================================================
        # B. TARGET STACK: YOLO26s-seg + BoT-SORT + Selective Pose + Causal IBJJF Head
        # =========================================================
        t2 = time.perf_counter()
        y26 = yolo_seg.track(bgr, classes=[0], conf=0.25, tracker="botsort.yaml", persist=True, verbose=False)[0]
        t_y26 = (time.perf_counter() - t2) * 1000.0
        timings["tgt_yolo26_botsort_ms"].append(t_y26)

        boxes26 = y26.boxes.xyxy.cpu().numpy() if y26.boxes is not None else np.zeros((0, 4))
        ids26 = (
            y26.boxes.id.int().cpu().numpy().tolist()
            if (y26.boxes is not None and y26.boxes.id is not None)
            else list(range(1, len(boxes26) + 1))
        )
        polys26 = y26.masks.xy if y26.masks is not None else [None] * len(boxes26)

        # Track-level referee role scoring (persistent across frames)
        for bi, tid in enumerate(ids26):
            x0, y0, x1, y1 = boxes26[bi]
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            upright = float(np.clip((bh / bw - 0.9) / 1.4, 0.0, 1.0))
            crop_b = bgr[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))]
            dark_r = float(compute_referee_attire_ratios(crop_b)[0]) if crop_b.size > 0 else 0.0
            area_norm = (bw * bh) / float(w * h)
            # Center-mat foreground bias (reject tiny background crowd)
            fg_gate = 1.0 if area_norm > 0.015 else 0.0
            score = fg_gate * (0.60 * dark_r + 0.40 * upright)
            track_ref_votes.setdefault(tid, []).append(score)
            cx, cy = int(0.5 * (x0 + x1)), int(0.5 * (y0 + y1))
            track_trails.setdefault(tid, deque(maxlen=14)).append((cx, cy))

        # Assign roles: highest mean ref-score track -> referee; next 2 largest foreground tracks -> athlete_a, athlete_b
        ref_tid = None
        if ids26:
            ref_tid = max(ids26, key=lambda tid: float(np.mean(track_ref_votes.get(tid, [0.0]))))
        non_ref = [
            (bi, tid, (boxes26[bi][2] - boxes26[bi][0]) * (boxes26[bi][3] - boxes26[bi][1]))
            for bi, tid in enumerate(ids26)
            if tid != ref_tid
        ]
        non_ref.sort(key=lambda x: x[2], reverse=True)
        role_map: dict[int, str] = {}
        if ref_tid is not None:
            role_map[ref_tid] = "referee"
        if len(non_ref) >= 1:
            role_map[non_ref[0][1]] = "athlete_a"
        if len(non_ref) >= 2:
            role_map[non_ref[1][1]] = "athlete_b"

        # Stage 3: Selective Pose (RTMW-133 on referee + RTMPose-17 on athlete_a & athlete_b)
        t3 = time.perf_counter()
        tgt_ref_kp133, tgt_ref_sc133 = None, None
        tgt_ref_crop_box = None
        tgt_ath_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        ref_bi = next((bi for bi, tid in enumerate(ids26) if tid == ref_tid), None)
        if ref_bi is not None:
            tgt_ref_crop_box = boxes26[ref_bi]
            rcrop2, crop_meta2, local_box2 = crop_referee_for_wholebody(bgr, tgt_ref_crop_box)
            ox, oy = float(crop_meta2[0]), float(crop_meta2[1])
            scale_x = float(crop_meta2[2] - crop_meta2[0]) / max(1.0, float(rcrop2.shape[1])) if len(crop_meta2) >= 4 else 1.0
            scale_y = float(crop_meta2[3] - crop_meta2[1]) / max(1.0, float(rcrop2.shape[0])) if len(crop_meta2) >= 4 else 1.0
            k2, s2 = rtmw.pose_model(rcrop2, bboxes=[local_box2])
            if len(k2) > 0:
                tgt_ref_kp133 = k2[0].copy()
                tgt_ref_kp133[:, 0] = tgt_ref_kp133[:, 0] * scale_x + ox
                tgt_ref_kp133[:, 1] = tgt_ref_kp133[:, 1] * scale_y + oy
                tgt_ref_sc133 = s2[0]

        ath_boxes = []
        ath_roles = []
        for bi, tid in enumerate(ids26):
            rname = role_map.get(tid)
            if rname in ("athlete_a", "athlete_b"):
                ath_boxes.append(boxes26[bi].tolist())
                ath_roles.append(rname)
        if ath_boxes:
            ak, asc = rtmpose_body.pose_model(bgr, bboxes=ath_boxes)
            for ri, rname in enumerate(ath_roles):
                if ri < len(ak):
                    tgt_ath_poses[rname] = (ak[ri], asc[ri])
        t_tgt_pose = (time.perf_counter() - t3) * 1000.0
        timings["tgt_selective_pose_ms"].append(t_tgt_pose)

        # Stage 4: Causal 12-frame IBJJF Rulebook PDF v6.1 Gesture Head
        t4 = time.perf_counter()
        ibjjf_feats: dict[str, float] = {}
        causal_out = {"top_class": "NONE", "confidence": 1.0, "probs": {"NONE": 1.0}}
        if tgt_ref_kp133 is not None and tgt_ref_sc133 is not None:
            # Use zoomed MP hand landmarks if available on same frame, else RTMW 21-pt
            hand21_px = None
            if cur_mp_lms is not None:
                hand21_px = np.array([[lm.x * 200.0, lm.y * 200.0] for lm in cur_mp_lms], dtype=np.float32)
            ibjjf_feats = extract_ibjjf_rulebook_features(tgt_ref_kp133, tgt_ref_sc133, active_hand21=hand21_px)
            causal_out = gesture_head.update(ibjjf_feats, mp_kind=cur_mp_kind if cur_mp_kind != "none" else None)
        t_causal = (time.perf_counter() - t4) * 1000.0
        timings["tgt_causal_head_ms"].append(t_causal)

        # Build live animated frame for target stack GIF (960x540)
        vis_gif = cv2.resize(bgr, (960, 540))
        sx, sy = 960.0 / w, 540.0 / h
        role_colors = {
            "athlete_a": (235, 99, 37),    # BGR for Blue #2563EB
            "athlete_b": (237, 58, 124),   # BGR for Purple #7C3AED
            "referee": (11, 158, 245),     # BGR for Amber #F59E0B
        }
        for bi, tid in enumerate(ids26):
            rname = role_map.get(tid)
            if rname is None:
                continue
            col = role_colors[rname]
            if polys26[bi] is not None and len(polys26[bi]) >= 3:
                spoly = polys26[bi].copy()
                spoly[:, 0] *= sx
                spoly[:, 1] *= sy
                _overlay_mask(vis_gif, spoly, col, alpha=0.34)
            x0, y0, x1, y1 = [int(v) for v in (boxes26[bi][0] * sx, boxes26[bi][1] * sy, boxes26[bi][2] * sx, boxes26[bi][3] * sy)]
            cv2.rectangle(vis_gif, (x0, max(16, y0 - 20)), (x0 + 115, max(36, y0)), (15, 20, 30), -1)
            _put(vis_gif, f"#{tid} {rname.upper()}", (x0 + 4, max(30, y0 - 5)), 0.42, col, 1)
            # Draw trail
            tr = list(track_trails.get(tid, []))
            for ti in range(1, len(tr)):
                p1 = (int(tr[ti - 1][0] * sx), int(tr[ti - 1][1] * sy))
                p2 = (int(tr[ti][0] * sx), int(tr[ti][1] * sy))
                cv2.line(vis_gif, p1, p2, col, 2, cv2.LINE_AA)

        for rname, (akp, asc_v) in tgt_ath_poses.items():
            skp = akp.copy()
            skp[:, 0] *= sx
            skp[:, 1] *= sy
            _draw_skeleton(vis_gif, skp, asc_v, role_colors[rname], thick=2)
        if tgt_ref_kp133 is not None and tgt_ref_sc133 is not None:
            rkp = tgt_ref_kp133.copy()
            rkp[:, 0] *= sx
            rkp[:, 1] *= sy
            _draw_skeleton(vis_gif, rkp, tgt_ref_sc133, (129, 185, 16), thick=2)
            # Draw RTMW 21-pt active hand on referee
            h_s = 112 if ibjjf_feats.get("sig_arm_is_right", 1.0) > 0.5 else 91
            _draw_hand(vis_gif, rkp[h_s : h_s + 21], (11, 210, 255))

        # Top HUD bar on GIF
        cv2.rectangle(vis_gif, (0, 0), (960, 42), (11, 14, 19), -1)
        _put(vis_gif, f"TARGET STREAMING CASCADE | t={t_sec:.2f}s | YOLO26-seg + BoT-SORT + Selective RTMW + IBJJF PDF Head", (14, 26), 0.48, (248, 250, 252), 1)
        # Bottom-right causal probability panel
        cv2.rectangle(vis_gif, (660, 395), (948, 528), (11, 14, 19), -1)
        cv2.rectangle(vis_gif, (660, 395), (948, 528), (50, 64, 89), 1)
        _put(vis_gif, f"CAUSAL 12F IBJJF HEAD: {causal_out['top_class']}", (670, 416), 0.44, (129, 230, 160), 1)
        py = 438
        for cname, prob in list(causal_out["probs"].items())[:4]:
            _put(vis_gif, f"{cname:<12} {prob:.2f}", (670, py), 0.40, (203, 213, 225), 1)
            bw = int(prob * 115)
            bar_col = (129, 185, 16) if cname == causal_out["top_class"] and cname != "NONE" else (100, 116, 139)
            cv2.rectangle(vis_gif, (820, py - 10), (820 + bw, py + 2), bar_col, -1)
            py += 21

        gif_frames.append(Image.fromarray(vis_gif[:, :, ::-1]).quantize(colors=128, method=Image.Quantize.FASTOCTREE))

        # Score this frame to pick the clearest real scoring gesture snapshot for the comparison diagram!
        snap_score = 0.0
        if causal_out["top_class"] in ("2_PTS", "3_PTS", "4_PTS") and len(tgt_ath_poses) >= 2:
            snap_score = causal_out["confidence"] + (0.3 if cur_mp_kind != "none" else 0.0) + (0.2 if causal_out["top_class"] == "4_PTS" else 0.0)
        elif ref_bi is not None and len(tgt_ath_poses) >= 1 and best_snapshot is None:
            snap_score = 0.1

        if snap_score > best_score:
            best_score = snap_score
            # Save all individual real stage images at this exact peak frame!
            cv2.imwrite(str(stages_dir / "00_raw.png"), bgr)

            # Current Stage 1: YOLO11s-Pose boxes + 17-pt
            c1 = bgr.copy()
            for bi in range(len(boxes11)):
                x0, y0, x1, y1 = [int(v) for v in boxes11[bi]]
                col = (11, 158, 245) if bi == ref_i_cur else (148, 163, 184)
                cv2.rectangle(c1, (x0, y0), (x1, y1), col, 2)
                _draw_skeleton(c1, kps11[bi], scs11[bi], col, thick=2)
            cv2.imwrite(str(stages_dir / "cur_1_yolo11.png"), c1)

            # Current Stage 2-3: Ref crop + athlete centroid
            c2 = bgr.copy()
            if cur_ref_box is not None:
                x0, y0, x1, y1 = [int(v) for v in cur_ref_box]
                cv2.rectangle(c2, (x0, y0), (x1, y1), (11, 158, 245), 3)
            other_boxes = [boxes11[bi] for bi in range(len(boxes11)) if bi != ref_i_cur]
            if other_boxes:
                cx_p = int(np.mean([0.5 * (b[0] + b[2]) for b in other_boxes]))
                cy_p = int(np.mean([0.5 * (b[1] + b[3]) for b in other_boxes]))
                cv2.circle(c2, (cx_p, cy_p), 28, (148, 163, 184), 2)
                cv2.circle(c2, (cx_p, cy_p), 5, (248, 250, 252), -1)
            cv2.imwrite(str(stages_dir / "cur_2_ref_gate.png"), c2)

            # Current Stage 4-5: RTMW crop + zoomed MP hand side-by-side
            if cur_rcrop is not None:
                c4 = cur_rcrop.copy()
                if cur_kp133 is not None and cur_sc133 is not None:
                    _draw_skeleton(c4, cur_kp133, cur_sc133, (248, 189, 56), thick=2)
                c4 = cv2.resize(c4, (240, 240))
                if cur_hand_crop_img is not None:
                    hc = cv2.resize(cur_hand_crop_img, (240, 240))
                    if cur_mp_lms is not None:
                        pts21 = np.array([[lm.x * 240, lm.y * 240] for lm in cur_mp_lms], dtype=np.float32)
                        _draw_hand(hc, pts21, (129, 230, 160))
                    c4 = np.hstack([c4, hc])
                cv2.imwrite(str(stages_dir / "cur_3_rtmw_mp.png"), c4)

            # Target Stage 1: YOLO26-seg pixel masks
            t1_img = bgr.copy()
            for bi, tid in enumerate(ids26):
                rname = role_map.get(tid)
                if rname and polys26[bi] is not None:
                    _overlay_mask(t1_img, polys26[bi], role_colors[rname], alpha=0.45)
            cv2.imwrite(str(stages_dir / "tgt_1_yolo26_seg.png"), t1_img)

            # Target Stage 2: BoT-SORT persistent IDs + trails
            t2_img = bgr.copy()
            for bi, tid in enumerate(ids26):
                rname = role_map.get(tid)
                if not rname:
                    continue
                col = role_colors[rname]
                x0, y0, x1, y1 = [int(v) for v in boxes26[bi]]
                cv2.rectangle(t2_img, (x0, y0), (x1, y1), col, 2)
                cv2.rectangle(t2_img, (x0, max(0, y0 - 26)), (x0 + 155, max(26, y0)), (11, 14, 19), -1)
                _put(t2_img, f"ID#{tid} {rname.upper()}", (x0 + 6, max(19, y0 - 7)), 0.55, col, 2)
                tr = list(track_trails.get(tid, []))
                for ti in range(1, len(tr)):
                    cv2.line(t2_img, tr[ti - 1], tr[ti], col, 3, cv2.LINE_AA)
            cv2.imwrite(str(stages_dir / "tgt_2_botsort.png"), t2_img)

            # Target Stage 3: Selective RTMW-133 + RTMPose-17 skeletons
            t3_img = bgr.copy()
            for rname, (akp, asc_v) in tgt_ath_poses.items():
                _draw_skeleton(t3_img, akp, asc_v, role_colors[rname], thick=3)
            if tgt_ref_kp133 is not None and tgt_ref_sc133 is not None:
                _draw_skeleton(t3_img, tgt_ref_kp133, tgt_ref_sc133, (129, 185, 16), thick=3)
                h_s = 112 if ibjjf_feats.get("sig_arm_is_right", 1.0) > 0.5 else 91
                _draw_hand(t3_img, tgt_ref_kp133[h_s : h_s + 21], (11, 210, 255))
            cv2.imwrite(str(stages_dir / "tgt_3_selective_pose.png"), t3_img)

            best_snapshot = {
                "video": video_path.name,
                "t_sec": round(t_sec, 2),
                "frame_shape": [w, h],
                "current": {
                    "boxes_detected": int(len(boxes11)),
                    "ref_idx": int(ref_i_cur) if ref_i_cur is not None else None,
                    "ref_dark_ratio": cur_dark_ratio,
                    "arm_posture": cur_arm_posture,
                    "mp_hand_kind": cur_mp_kind,
                    "burst_votes_so_far": dict(cur_gesture_votes),
                },
                "target": {
                    "masks_segmented": int(sum(1 for p in polys26 if p is not None)),
                    "tracked_roles": {f"id_{tid}": role for tid, role in role_map.items()},
                    "athlete_skeletons": list(tgt_ath_poses.keys()),
                    "ibjjf_pdf_features": ibjjf_feats,
                    "causal_head": causal_out,
                },
            }

    # Save animated GIF of the target stack
    gif_path = out_dir / "real_target_cascade_demo.gif"
    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=int(1000 / sample_fps),
            loop=0,
            optimize=True,
        )
        print(f"Saved real target cascade GIF ({len(gif_frames)} frames) -> {gif_path}")

    summary = {
        "timings_ms_mean": {k: round(float(np.mean(v)), 1) for k, v in timings.items() if v},
        "best_snapshot": best_snapshot,
    }
    (out_dir / "real_comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real current vs. target CV cascade comparison.")
    parser.add_argument(
        "--video",
        type=Path,
        default=REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist" / "NkB3me-Vdqw.mp4",
    )
    parser.add_argument("--start-sec", type=float, default=20.5)
    parser.add_argument("--end-sec", type=float, default=28.2)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    run_comparison(args.video, args.start_sec, args.end_sec, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
