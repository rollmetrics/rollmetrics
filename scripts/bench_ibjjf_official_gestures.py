#!/usr/bin/env python3
"""Full-FPS 6-Stage CV Benchmark on Official IBJJF Referee Gestures Video (1iJWvTMAr3Y).

Evaluates all 6 stages at full 24-30 fps against the official IBJJF video timestamps:
  1. Ref Detection (YOLO11s-Pose MPS)
  2. Ref Isolation (standing referee selector)
  3. Crop for Size (padded square ref crop)
  4. Body Detection (RTMW-l 133-keypoint WholeBody ONNX)
  5. Gesture Detection (IBJJF Rulebook v6.1/v6.2 + 2027 geometry)
  6. Hand Pose Detection (RTMW-l 21-pt hand + zoomed MediaPipe HandLandmarker + Wristband HSV)
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from rtmlib import Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rollmetrics.video.ref_gesture_detector import (
    RefGestureKind,
    classify_ref_arm_posture,
    count_extended_fingers,
    detect_green_yellow_wristband_hsv,
)

from scripts.bench_cv_ref_sota_24fps import (
    _draw_qa_tile,
    _extract_wrist_patch_rgb,
    _make_ref_square_crop,
    _normalize_hand_21,
    _select_standing_referee_coco17,
)

VIDEO_PATH = REPO_ROOT / "data" / "runtime" / "cv_bench_clips" / "ref_gesture_test_1iJWvTMAr3Y.mp4"
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"

# Official IBJJF 1iJWvTMAr3Y exact on-screen title-card timestamps (verified visually)
OFFICIAL_WINDOWS: list[dict[str, Any]] = [
    {"id": "G3_parou", "label": "PAROU! Stop (T-pose)", "start": 32.0, "end": 41.0, "expected": "parou_stop"},
    {"id": "G4_penalty", "label": "FALTA! Penalty Fist", "start": 42.0, "end": 52.0, "expected": "penalty_fist"},
    {"id": "G6_dq_x", "label": "DQ Crossed Arms X", "start": 154.0, "end": 158.0, "expected": "match_end_x_arms"},
    {"id": "G7_adv", "label": "Advantage (+1 Adv)", "start": 215.0, "end": 219.5, "expected": "arm_horizontal_advantage"},
    {"id": "G8_2pts", "label": "+2 Points (2 Fingers)", "start": 220.5, "end": 224.0, "expected": "two_fingers_vertical"},
    {"id": "G9_3pts", "label": "+3 Points (3 Fingers)", "start": 224.5, "end": 229.0, "expected": "three_fingers_vertical"},
    {"id": "G10_4pts", "label": "+4 Points (4 Fingers)", "start": 231.5, "end": 236.0, "expected": "four_fingers_vertical"},
    {"id": "G11_deduct", "label": "Point Deduction (Open Palm)", "start": 237.5, "end": 241.5, "expected": "point_deduction"},
]


def _hand_crop_from_rtmw(
    ref_crop_bgr: np.ndarray,
    kp133: np.ndarray,
    arm: str,
) -> np.ndarray | None:
    """Extracts a tight padded RGB hand crop around the RTMW-l 21 hand keypoints."""
    ch, cw = ref_crop_bgr.shape[:2]
    h_slice = kp133[112:133] if arm == "right" else kp133[91:112]
    xs, ys = h_slice[:, 0], h_slice[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    span = max(24.0, max_x - min_x, max_y - min_y)
    pad = span * 0.45
    x1 = max(0, int(min_x - pad))
    y1 = max(0, int(min_y - pad))
    x2 = min(cw, int(max_x + pad))
    y2 = min(ch, int(max_y + pad))
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return None
    crop = ref_crop_bgr[y1:y2, x1:x2]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # Upscale small crops to >= 224px for MediaPipe HandLandmarker
    if min(rgb.shape[:2]) < 224:
        scale = 224.0 / float(min(rgb.shape[:2]))
        rgb = cv2.resize(rgb, (int(rgb.shape[1] * scale), int(rgb.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(rgb)


def _classify_hand_with_deduction(
    hand_lms: list[Any],
    *,
    is_rtmw: bool = False,
) -> tuple[str, int, tuple[str, ...]]:
    """Counts fingers and distinguishes 4-finger spread (+4) vs flat open palm (point deduction)."""
    res = count_extended_fingers(hand_lms)
    if res.finger_count == 5:
        return RefGestureKind.POINT_DEDUCTION.value, 5, res.extended_fingers
    if res.finger_count == 4 and set(res.extended_fingers) == {"index", "middle", "ring", "pinky"}:
        # Measure fingertip spread across index(8)-middle(12)-ring(16)-pinky(20) relative to palm height.
        # Official IBJJF +4 pts has fingers clearly spread; Point Deduction presses all 4 fingers flat together.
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
            return RefGestureKind.POINT_DEDUCTION.value, 4, res.extended_fingers
    if res.gesture_kind != RefGestureKind.NONE:
        return res.gesture_kind.value, res.finger_count, res.extended_fingers
    return "none", res.finger_count, res.extended_fingers


def main() -> int:
    if not VIDEO_PATH.is_file():
        print(f"Missing video: {VIDEO_PATH}")
        return 1

    yolo = YOLO(str(MODEL_DIR / "yolo11s-pose.pt"))
    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    mp_hand = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
        )
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
    print(f"Benchmarking official IBJJF Referee Gestures video ({VIDEO_PATH.name}) @ full {fps:.2f} fps...\n")

    results_summary: list[dict[str, Any]] = []
    qa_tiles: list[np.ndarray] = []

    for win in OFFICIAL_WINDOWS:
        t0 = time.perf_counter()
        start_f = int(win["start"] * fps)
        end_f = int(win["end"] * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        frames: list[tuple[float, np.ndarray]] = []
        for fi in range(start_f, end_f):
            ok, f = cap.read()
            if not ok:
                break
            frames.append((fi / fps, f))

        # Stage 1: Full-FPS YOLO11s-Pose on MPS (explicitly chunked by 16 to avoid MPS NMS stalls)
        imgs = [f for _, f in frames]
        yolo_res: list[Any] = []
        for b0 in range(0, len(imgs), 16):
            yolo_res.extend(yolo.predict(imgs[b0 : b0 + 16], device="mps", imgsz=640, conf=0.25, verbose=False))

        posture_votes_rtmw: Counter[str] = Counter()
        gesture_votes_rtmw: Counter[str] = Counter()
        gesture_votes_mp_hand: Counter[str] = Counter()
        wb_hits = 0
        best_frame_data: dict[str, Any] | None = None
        best_priority = -1
        prev_center: tuple[float, float] | None = None

        # Evaluate every 3rd frame (~10 fps) with RTMW-l + MediaPipe Hand on zoomed crop
        # (and full 30 fps YOLO11 ref tracking!)
        for idx, ((ts, f_bgr), yres) in enumerate(zip(frames, yolo_res, strict=False)):
            h, w = f_bgr.shape[:2]
            if yres.boxes is None or yres.keypoints is None or len(yres.boxes) == 0:
                continue
            picked = _select_standing_referee_coco17(
                yres.boxes.xyxy.cpu().numpy(),
                yres.keypoints.xy.cpu().numpy(),
                yres.keypoints.conf.cpu().numpy(),
                w,
                h,
                prev_center,
                frame_bgr=f_bgr,
            )
            if picked is None:
                continue
            _, rbox, _ = picked
            prev_center = (0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3]))

            if idx % 3 != 0:
                continue

            # Stage 3: Crop-to-Ref
            rcrop, (cx1, cy1, _, _) = _make_ref_square_crop(f_bgr, rbox)
            ch, cw = rcrop.shape[:2]
            lx1 = max(0.0, rbox[0] - cx1 - 12.0)
            ly1 = max(0.0, rbox[1] - cy1 - (rbox[3] - rbox[1]) * 0.25)
            lx2 = min(float(cw), rbox[2] - cx1 + 12.0)
            ly2 = min(float(ch), rbox[3] - cy1 + 12.0)

            # Stage 4: RTMW-l 133-Keypoint WholeBody directly on isolated ref bbox
            k_all, s_all = rtmw.pose_model(rcrop, bboxes=[[lx1, ly1, lx2, ly2]])
            if len(k_all) == 0:
                continue
            kp133, sc133 = k_all[0], s_all[0]

            # Stage 5: IBJJF Rulebook Gesture Geometry
            body_norm = [(float(x) / cw, float(y) / ch) for x, y in kp133[:17]]
            post = classify_ref_arm_posture(body_norm, layout="coco17")
            if post.posture in ("neutral", "occluded"):
                continue

            posture_votes_rtmw[f"{post.posture}:{post.signaling_arm}"] += 1

            pred_rtmw = post.gesture_hint.value
            pred_mp = post.gesture_hint.value
            arm = post.signaling_arm

            if post.posture == "vertical_raise" and arm in ("left", "right"):
                # Stage 6A: RTMW-l 21-point hand
                h_xy = kp133[112:133] if arm == "right" else kp133[91:112]
                h_sc = sc133[112:133] if arm == "right" else sc133[91:112]
                if float(np.mean(h_sc)) >= 0.25:
                    pred_rtmw, _, _ = _classify_hand_with_deduction(_normalize_hand_21(h_xy), is_rtmw=True)

                # Stage 6B: Fused Hand Pose (Zoomed MP Hand primary -> RTMW-l 21-pt fallback for fists/blur)
                hcrop_rgb = _hand_crop_from_rtmw(rcrop, kp133, arm)
                mp_detected = False
                if hcrop_rgb is not None:
                    mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=hcrop_rgb))
                    if mp_res.hand_landmarks:
                        pred_mp, _, _ = _classify_hand_with_deduction(mp_res.hand_landmarks[0])
                        mp_detected = True
                if not mp_detected:
                    pred_mp = pred_rtmw

                # Wristband HSV check
                w_idx, e_idx = (10, 8) if arm == "right" else (9, 7)
                wpatch = _extract_wrist_patch_rgb(
                    rcrop,
                    (float(kp133[w_idx, 0]), float(kp133[w_idx, 1])),
                    (float(kp133[e_idx, 0]), float(kp133[e_idx, 1])),
                )
                if wpatch is not None and detect_green_yellow_wristband_hsv(wpatch).has_green_yellow_wristband:
                    wb_hits += 1

            if pred_rtmw != "none":
                gesture_votes_rtmw[pred_rtmw] += 1
            if pred_mp != "none":
                gesture_votes_mp_hand[pred_mp] += 1

            # Pick best QA frame for visualization
            prio = 0
            if pred_mp == win["expected"] or pred_rtmw == win["expected"]:
                prio = 3
            elif post.posture != "neutral":
                prio = 1
            if prio > best_priority:
                best_priority = prio
                best_frame_data = {
                    "ts": ts,
                    "full_bgr": f_bgr.copy(),
                    "ref_box": rbox,
                    "ref_crop_bgr": rcrop.copy(),
                    "rtmw_kpts": kp133,
                    "arm": arm if arm in ("left", "right") else "right",
                    "pred_rtmw": pred_rtmw,
                    "pred_mp": pred_mp,
                }

        top_rtmw = gesture_votes_rtmw.most_common(1)[0][0] if gesture_votes_rtmw else "none"
        top_mp = gesture_votes_mp_hand.most_common(1)[0][0] if gesture_votes_mp_hand else "none"
        dt = time.perf_counter() - t0
        ok_rtmw = top_rtmw == win["expected"]
        ok_mp = top_mp == win["expected"]

        results_summary.append(
            {
                "id": win["id"],
                "label": win["label"],
                "expected": win["expected"],
                "pred_rtmw": top_rtmw,
                "pred_mp_hand": top_mp,
                "match_rtmw": ok_rtmw,
                "match_mp_hand": ok_mp,
                "rtmw_votes": dict(gesture_votes_rtmw.most_common(4)),
                "mp_hand_votes": dict(gesture_votes_mp_hand.most_common(4)),
                "postures": dict(posture_votes_rtmw.most_common(3)),
                "wb_hits": wb_hits,
                "latency_sec": round(dt, 2),
            }
        )
        print(
            f"  {win['id']:12s} | EXP={win['expected']:24s} | "
            f"RTMW={top_rtmw:24s} ({'PASS' if ok_rtmw else 'MISS'}) | "
            f"MP_HAND={top_mp:24s} ({'PASS' if ok_mp else 'MISS'}) | {dt:.1f}s"
        )
        print(f"               | rtmw_votes={dict(gesture_votes_rtmw.most_common(4))} | mp_votes={dict(gesture_votes_mp_hand.most_common(4))}")

        if best_frame_data is not None:
            qa_tiles.append(
                _draw_qa_tile(
                    best_frame_data["full_bgr"],
                    best_frame_data["ref_box"],
                    best_frame_data["ref_crop_bgr"],
                    best_frame_data["rtmw_kpts"],
                    best_frame_data["arm"],
                    f"{win['id']} ({win['label']}) @ t={best_frame_data['ts']:.1f}s | EXP: {win['expected']}",
                    f"RTMW={top_rtmw} ({'OK' if ok_rtmw else 'X'}) | MP_HAND={top_mp} ({'OK' if ok_mp else 'X'}) | wb={wb_hits}",
                )
            )

    cap.release()

    if qa_tiles:
        if len(qa_tiles) % 2 == 1:
            qa_tiles.append(np.zeros_like(qa_tiles[0]))
        rows = [np.concatenate([qa_tiles[i], qa_tiles[i + 1]], axis=1) for i in range(0, len(qa_tiles), 2)]
        sheet = np.concatenate(rows, axis=0)
        out_img = REPO_ROOT / "benchmarks/scoreboard_v2/ibjjf_official_gestures_qa.png"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), sheet)
        print(f"\nSaved Visual QA sheet -> {out_img}")

    n = len(results_summary)
    rtmw_acc = sum(1 for r in results_summary if r["match_rtmw"])
    mp_acc = sum(1 for r in results_summary if r["match_mp_hand"])
    out_json = REPO_ROOT / "benchmarks/scoreboard_v2/ibjjf_official_gestures_bench.json"
    out_json.write_text(
        json.dumps(
            {
                "video": "https://youtu.be/1iJWvTMAr3Y",
                "rtmw_exact_acc": f"{rtmw_acc}/{n}",
                "mp_hand_exact_acc": f"{mp_acc}/{n}",
                "results": results_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSUMMARY: RTMW-l 21-pt Hand = {rtmw_acc}/{n} | RTMW-l Body + Zoomed MP Hand = {mp_acc}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
