#!/usr/bin/env python3
"""Harvests zoomed 96x96 IBJJF referee hand crops and trains a YOLO26n-cls hand gesture model.

Strict zero-leakage split:
  - TRAIN: official IBJJF gesture/rules videos (1iJWvTMAr3Y, S3cSBABL9LQ, iGbn75D1ma0,
           _Us_4765FBo, v8OYKn3XtGM, auXdi3HBJrk).
  - HELD-OUT VAL/TEST: NkB3me-Vdqw.mp4 (never seen during training).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from rtmlib import Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.cv_referee_cascade import (
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
    isolate_center_referee_coco17,
)
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture

MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
PLAYLIST_DIR = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist"

# Labeled training windows (STRICTLY EXCLUDING NkB3me-Vdqw.mp4)
TRAIN_WINDOWS: list[tuple[str, float, float, str, str]] = [
    # (video_id, start_sec, end_sec, label, required_posture_prefix)
    ("1iJWvTMAr3Y", 221.0, 223.8, "2_fingers", "vertical"),
    ("S3cSBABL9LQ", 118.0, 129.0, "2_fingers", "vertical"),
    ("1iJWvTMAr3Y", 225.2, 228.8, "3_fingers", "vertical"),
    ("1iJWvTMAr3Y", 232.0, 235.8, "4_fingers", "vertical"),
    ("1iJWvTMAr3Y", 238.0, 241.2, "open_palm", "vertical"),
    ("1iJWvTMAr3Y", 215.5, 219.2, "open_palm", "horizontal"),
    ("v8OYKn3XtGM", 150.0, 159.5, "open_palm", "horizontal"),
    ("1iJWvTMAr3Y", 44.5, 50.5, "clenched_fist", "vertical"),
    ("iGbn75D1ma0", 171.0, 180.0, "clenched_fist", "vertical"),
    ("iGbn75D1ma0", 264.0, 269.5, "clenched_fist", "vertical"),
    ("_Us_4765FBo", 27.0, 35.5, "clenched_fist", "vertical"),
    ("v8OYKn3XtGM", 162.0, 172.0, "neutral", "any"),
    ("auXdi3HBJrk", 43.2, 45.8, "neutral", "any"),
]


def _preprocess_hand_crop_anti_shortcut(rgb: np.ndarray) -> np.ndarray:
    """Strips color/wristband shortcuts so YOLO26n-cls learns pure finger silhouettes.

    1. Masks out the bottom 26% (where the IBJJF green/yellow wristband sits).
    2. Converts to 3-channel grayscale + CLAHE local contrast so shirt/wall/skin color
       cannot leak class identity across arms or venues.
    """
    crop = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    eq = clahe.apply(gray)
    # Mask bottom 26% wrist zone to neutral gray so green/yellow wristband cannot be memorized
    eq[71:, :] = 128
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)


def _augment_blur_and_lowres(rgb: np.ndarray, rng: random.Random) -> list[np.ndarray]:
    """Generates realistic distant-camera & motion-blur variants of a 96x96 hand crop."""
    base = _preprocess_hand_crop_anti_shortcut(rgb)
    out = [base]
    # 1. Simulated distant-camera downscale -> upscale
    s = rng.choice([28, 36, 44])
    low = cv2.resize(cv2.resize(base, (s, s), interpolation=cv2.INTER_AREA), (96, 96), interpolation=cv2.INTER_LINEAR)
    out.append(low)
    # 2. Horizontal / vertical motion blur kernel
    k = rng.choice([5, 7])
    kern = np.zeros((k, k), dtype=np.float32)
    if rng.random() < 0.5:
        kern[k // 2, :] = 1.0 / k
    else:
        kern[:, k // 2] = 1.0 / k
    blurred = cv2.filter2D(base, -1, kern)
    out.append(blurred)
    # 3. Slight brightness/contrast jitter + mild Gaussian blur
    alpha = rng.uniform(0.82, 1.18)
    beta = rng.uniform(-16, 16)
    jit = np.clip(base.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    jit = cv2.GaussianBlur(jit, (3, 3), 0)
    out.append(jit)
    return out


def harvest_dataset(dataset_dir: Path, sample_fps: float = 12.0) -> dict[str, int]:
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    yolo_pose = YOLO(str(MODEL_DIR / "yolo11s-pose.pt"))
    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    rng = random.Random(42)
    counts: dict[str, int] = {}

    for vid_id, s_sec, e_sec, label, req_posture in TRAIN_WINDOWS:
        vpath = PLAYLIST_DIR / f"{vid_id}.mp4"
        if not vpath.is_file():
            print(f"[skip] missing {vpath}")
            continue
        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        stride = max(1, round(fps / sample_fps))
        sf, ef = max(0, round(s_sec * fps)), round(e_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, sf)

        prev_center = None
        saved_here = 0
        raw_crops: list[np.ndarray] = []

        fi = sf
        while fi < ef:
            ok, bgr = cap.read()
            if not ok:
                break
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
            k_all, _ = rtmw.pose_model(rcrop, bboxes=[lbox])
            if len(k_all) == 0:
                continue
            kp133 = k_all[0]
            ch, cw = rcrop.shape[:2]
            post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")

            if req_posture == "vertical" and post.posture != "vertical_raise":
                continue
            if req_posture == "horizontal" and post.posture != "horizontal_extend":
                continue
            if req_posture == "any" and post.posture in ("vertical_raise", "horizontal_extend"):
                continue

            arm = post.signaling_arm if post.signaling_arm in ("left", "right") else "right"
            h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, arm)
            if h_rgb is None or h_rgb.size == 0:
                continue
            raw_crops.append(cv2.resize(h_rgb, (96, 96), interpolation=cv2.INTER_AREA))

        cap.release()
        if not raw_crops:
            print(f"[warn] 0 crops for {vid_id} [{s_sec}..{e_sec}] ({label})")
            continue

        # 80/20 temporal split inside training videos for internal val (NkB3me-Vdqw remains 100% unseen!)
        split_idx = max(1, int(0.8 * len(raw_crops)))
        for idx, crop96 in enumerate(raw_crops):
            split = "train" if idx < split_idx else "val"
            out_cls_dir = dataset_dir / split / label
            out_cls_dir.mkdir(parents=True, exist_ok=True)
            variants = _augment_blur_and_lowres(crop96, rng) if split == "train" else [_preprocess_hand_crop_anti_shortcut(crop96)]
            for vi, img_rgb in enumerate(variants):
                fname = out_cls_dir / f"{vid_id}_{int(s_sec)}_{idx:04d}_v{vi}.jpg"
                cv2.imwrite(str(fname), img_rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved_here += 1
        counts[label] = counts.get(label, 0) + saved_here
        print(f"Harvested {len(raw_crops)} raw ({saved_here} saved) for {vid_id} [{s_sec}..{e_sec}] -> {label}")

    print("Dataset class totals:", json.dumps(counts, indent=2))
    return counts


def train_model(dataset_dir: Path, out_weights: Path, epochs: int = 25) -> None:
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training YOLO26n-cls on {device} for {epochs} epochs...")
    model = YOLO(str(MODEL_DIR / "yolo26n-cls.pt"))
    res = model.train(
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=96,
        batch=32,
        device=device,
        project=str(dataset_dir / "runs"),
        name="ref_hand_cls",
        exist_ok=True,
        fliplr=0.5,
        erasing=0.1,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.30,
        degrees=12.0,
        scale=0.25,
        verbose=False,
    )
    best_pt = Path(res.save_dir) / "weights" / "best.pt"
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_weights)
    print(f"Saved trained hand gesture classifier -> {out_weights}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest IBJJF referee hand crops & train YOLO26n-cls.")
    parser.add_argument("--dataset-dir", type=Path, default=MODEL_DIR / "hand_cls_dataset")
    parser.add_argument("--out-weights", type=Path, default=MODEL_DIR / "ref_hand_yolo26n_cls.pt")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    harvest_dataset(args.dataset_dir)
    train_model(args.dataset_dir, args.out_weights, epochs=args.epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
