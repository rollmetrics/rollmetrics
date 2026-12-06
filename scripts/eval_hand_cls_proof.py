#!/usr/bin/env python3
"""Zero-leakage held-out proof benchmark for YOLO26n-cls hand gesture fusion on unseen NkB3me-Vdqw.mp4."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from rtmlib import Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from prototype_target_cascade import CausalIBJJFGestureHead, extract_ibjjf_rulebook_features
from train_ref_hand_cls import _preprocess_hand_crop_anti_shortcut
from rollmetrics.video.cv_referee_cascade import (
    classify_hand_ibjjf,
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
    isolate_center_referee_coco17,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture

MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"
VIDEO_PATH = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist" / "NkB3me-Vdqw.mp4"

# Held-out unseen scoring windows in NkB3me-Vdqw.mp4 (NEVER used in training!)
HELD_OUT_WINDOWS = [
    ("cumul1_sweep_2pt", 21.5, 23.6, "2_PTS"),
    ("cumul1_mount_4pt", 25.0, 27.6, "4_PTS"),
    ("cumul2_sweep_2pt_L", 35.0, 37.5, "2_PTS"),
    ("cumul2_mount_4pt_L", 40.5, 43.2, "4_PTS"),
    ("cumul3_back_4pt_R", 55.5, 58.8, "4_PTS"),
    ("cumul4_sweep_2pt_L", 75.5, 79.5, "2_PTS"),
]


def main() -> int:
    yolo_pose = YOLO(str(MODEL_DIR / "yolo11s-pose.pt"))
    hand_cls = YOLO(str(MODEL_DIR / "ref_hand_yolo26n_cls.pt"))
    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    mp_hand = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.22,
            min_hand_presence_confidence=0.22,
        )
    )

    mp_to_cls = {
        "two_fingers_vertical": "2_PTS",
        "three_fingers_vertical": "3_PTS",
        "four_fingers_vertical": "4_PTS",
        "penalty_fist": "PENALTY_FIST",
        "point_deduction": "POINT_DEDUCTION",
    }

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, round(fps / 8.0))

    results_summary = []
    cls_latencies_ms = []
    mp_correct = geom_correct = fused_correct = total_active_frames = 0
    t2583_trace = None

    for name, s_sec, e_sec, gt_label in HELD_OUT_WINDOWS:
        sf, ef = round(s_sec * fps), round(e_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
        prev_center = None
        head_geom = CausalIBJJFGestureHead()
        head_fused = CausalIBJJFGestureHead()
        win_mp = Counter()
        win_geom = Counter()
        win_fused = Counter()
        n_active = 0

        fi = sf
        while fi < ef:
            ok, bgr = cap.read()
            if not ok:
                break
            t_sec = fi / fps
            if (fi - sf) % stride != 0:
                fi += 1
                continue
            fi += 1

            h, w = bgr.shape[:2]
            yres = yolo_pose.predict(bgr, classes=[0], conf=0.25, verbose=False)[0]
            if yres.boxes is None or yres.keypoints is None or len(yres.boxes) == 0:
                continue
            bxy = yres.boxes.xyxy.cpu().numpy()
            kxy = yres.keypoints.xy.cpu().numpy()
            kcf = yres.keypoints.conf.cpu().numpy()
            bcf = yres.boxes.conf.cpu().numpy() if yres.boxes.conf is not None else None
            picked = isolate_center_referee_coco17(
                bxy, kxy, kcf, w, h, prev_center=prev_center, frame_bgr=bgr, boxes_conf=bcf
            )
            if picked is None:
                continue
            _, rbox, _ = picked
            rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
            prev_center = (rcx, rcy) if prev_center is None else (0.7 * prev_center[0] + 0.3 * rcx, 0.7 * prev_center[1] + 0.3 * rcy)

            rcrop, _, lbox = crop_referee_for_wholebody(bgr, rbox)
            k_all, s_all = rtmw.pose_model(rcrop, bboxes=[lbox])
            if len(k_all) == 0:
                continue
            kp133, sc133 = k_all[0], s_all[0]
            ch, cw = rcrop.shape[:2]
            post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
            if post.posture != "vertical_raise":
                continue

            arm = post.signaling_arm if post.signaling_arm in ("left", "right") else "right"
            h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, arm)
            if h_rgb is None or h_rgb.size == 0:
                continue

            # 1. MediaPipe single-frame
            mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(h_rgb)))
            mp_lms = mp_res.hand_landmarks[0] if mp_res.hand_landmarks else None
            mp_kind = classify_hand_ibjjf(mp_lms)[0] if mp_lms is not None else "none"
            mp_pred = mp_to_cls.get(mp_kind, "NONE")

            # 2. YOLO26n-cls on 96x96 anti-shortcut preprocessed zoomed hand
            h96_rgb = _preprocess_hand_crop_anti_shortcut(h_rgb)
            h96_bgr = h96_rgb[:, :, ::-1].copy()
            t0 = time.perf_counter()
            cres = hand_cls.predict(h96_bgr, imgsz=96, verbose=False)[0]
            cls_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            cls_probs = {cres.names[i]: round(float(cres.probs.data[i]), 3) for i in range(len(cres.names))}

            # 3. Geometry-only vs Fused causal head (with MediaPipe + YOLO26n-cls dual fusion)
            hand21_px = np.array([[lm.x * 200.0, lm.y * 200.0] for lm in mp_lms], dtype=np.float32) if mp_lms is not None else None
            feats = extract_ibjjf_rulebook_features(kp133, sc133, active_hand21=hand21_px)
            out_geom = head_geom.update(feats, mp_kind=mp_kind if mp_kind != "none" else None, cls_probs=None)
            out_fused = head_fused.update(feats, mp_kind=mp_kind if mp_kind != "none" else None, cls_probs=cls_probs)

            n_active += 1
            total_active_frames += 1
            win_mp[mp_pred] += 1
            win_geom[out_geom["top_class"]] += 1
            win_fused[out_fused["top_class"]] += 1

            if mp_pred == gt_label:
                mp_correct += 1
            if out_geom["top_class"] == gt_label:
                geom_correct += 1
            if out_fused["top_class"] == gt_label:
                fused_correct += 1

            if abs(t_sec - 25.83) < 0.15:
                t2583_trace = {
                    "t_sec": round(t_sec, 2),
                    "ground_truth": gt_label,
                    "mediapipe_pred": mp_pred,
                    "yolo26n_cls_probs": cls_probs,
                    "geom_only_causal": out_geom,
                    "fused_causal": out_fused,
                }

        results_summary.append({
            "window": name,
            "gt": gt_label,
            "active_frames": n_active,
            "mp_top": win_mp.most_common(1)[0][0] if win_mp else "NONE",
            "geom_top": win_geom.most_common(1)[0][0] if win_geom else "NONE",
            "fused_top": win_fused.most_common(1)[0][0] if win_fused else "NONE",
            "mp_votes": dict(win_mp),
            "fused_votes": dict(win_fused),
        })

    cap.release()
    report = {
        "unseen_test_video": VIDEO_PATH.name,
        "total_active_frames": total_active_frames,
        "yolo26n_cls_mean_ms": round(float(np.mean(cls_latencies_ms)), 2) if cls_latencies_ms else 0.0,
        "frame_accuracy": {
            "mediapipe_only": round(mp_correct / max(1, total_active_frames), 3),
            "ibjjf_geom_only": round(geom_correct / max(1, total_active_frames), 3),
            "fused_yolo26n_cls_plus_geom": round(fused_correct / max(1, total_active_frames), 3),
        },
        "window_majority_accuracy": {
            "mediapipe_only": f"{sum(1 for r in results_summary if r['mp_top'] == r['gt'])}/{len(results_summary)}",
            "ibjjf_geom_only": f"{sum(1 for r in results_summary if r['geom_top'] == r['gt'])}/{len(results_summary)}",
            "fused_yolo26n_cls_plus_geom": f"{sum(1 for r in results_summary if r['fused_top'] == r['gt'])}/{len(results_summary)}",
        },
        "t2583_blurred_pinky_frame": t2583_trace,
        "per_window": results_summary,
    }
    print(json.dumps(report, indent=2))
    out_p = Path("/Users/redacted/.gemini/antigravity-cli/brain/6484d308-7f5d-433b-a17f-3baecdcb2bfd/real_demo/hand_cls_proof.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
