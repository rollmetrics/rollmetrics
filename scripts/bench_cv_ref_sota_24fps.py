#!/usr/bin/env python3
"""Full-24fps 6-Stage Local CV IBJJF Referee Scorer Benchmark ($0 API cost).

Architecture grounded in IBJJF Rulebook v6.1/v6.2 (pp. 6-14) + 2027 Rule Changes:
  1. Ref Detection:   YOLO11s-Pose batched on Apple Silicon MPS at full 24 fps.
  2. Isolation:       Standing upright referee filter + smooth temporal bbox tracker.
  3. Crop for Size:   Generous padded square referee crop (extra headroom for raised arms).
  4. Body Detection:  RTMW-l 133-keypoint WholeBody ONNX on zoomed ref crops.
  5. Gesture Detect:  IBJJF Rulebook geometry (90-deg bent-elbow scoring raise pp.10-11,
                      single-arm horizontal advantage p.10, T-pose PAROU! stop p.8,
                      crossed overhead X DQ/stop p.10).
  6. Hand Pose:       RTMW-l 21-point hand keypoints (L=91:112, R=112:133) + peak-sharpness
                      temporal voting + Green/Yellow wristband HSV (Art. 1.3.3).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from rtmlib import Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.ref_gesture_detector import (
    RefGestureKind,
    classify_ref_arm_posture,
    count_extended_fingers,
    detect_green_yellow_wristband_hsv,
)

V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
SNAP_PATH = V2_DIR / "snapshots" / "v2.2" / "dataset.jsonl"
CLIP_CACHE_DIR = REPO_ROOT / "data" / "runtime" / "cv_bench_clips"
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"


def _ensure_gcloud_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [
        "/opt/homebrew/bin",
        "/opt/homebrew/share/google-cloud-sdk/bin",
        str(Path.home() / "google-cloud-sdk" / "bin"),
        "/usr/local/bin",
    ]
    env["PATH"] = ":".join(extra + [env.get("PATH", "")])
    return env


def _download_gcs_cached(uri: str, dest: Path) -> bool:
    if dest.is_file() and dest.stat().st_size > 10_000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["gcloud", "storage", "cp", uri, str(dest)],
        capture_output=True,
        check=False,
        env=_ensure_gcloud_env(),
    )
    return proc.returncode == 0 and dest.is_file()


def _select_standing_referee_coco17(
    boxes_xyxy: np.ndarray,
    kpts_xy: np.ndarray,
    kpts_conf: np.ndarray,
    w: int,
    h: int,
    prev_center: tuple[float, float] | None,
    frame_bgr: np.ndarray | None = None,
    boxes_conf: np.ndarray | None = None,
) -> tuple[int, tuple[float, float, float, float], np.ndarray] | None:
    """Stage 2: Isolates the standing foreground referee from grounded athletes, logos & spectators."""
    if len(boxes_xyxy) == 0 or len(kpts_xy) == 0:
        return None

    best_idx = -1
    best_score = -1e9
    for i in range(min(len(boxes_xyxy), len(kpts_xy))):
        if boxes_conf is not None and i < len(boxes_conf) and float(boxes_conf[i]) < 0.45:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        # Reject tiny logos/background specks, horizontal grounded athletes, and crowd behind barrier
        if bh < h * 0.20 or (bh / bw) < 1.15 or y2 < h * 0.48:
            continue
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        kp = kpts_xy[i]
        kc = kpts_conf[i]
        if len(kp) < 17:
            continue
        # Require visible shoulders & hips
        if min(float(kc[5]), float(kc[6]), float(kc[11]), float(kc[12])) < 0.30:
            continue

        sh_x = 0.5 * (float(kp[5][0]) + float(kp[6][0]))
        sh_y = 0.5 * (float(kp[5][1]) + float(kp[6][1]))
        hip_x = 0.5 * (float(kp[11][0]) + float(kp[12][0]))
        hip_y = 0.5 * (float(kp[11][1]) + float(kp[12][1]))
        torso_dy = hip_y - sh_y
        torso_dx = abs(hip_x - sh_x)
        # Strict upright standing torso gate (eliminates grounded grapplers & bent-over athletes)
        if torso_dy < h * 0.075 or torso_dy < torso_dx * 1.35:
            continue

        # Standing uprightness: vertical torso + tall aspect ratio + standing legs
        upright = min(4.0, torso_dy / max(0.02 * h, torso_dx + 0.015 * h))
        aspect = min(3.0, bh / bw)
        leg_bonus = 0.0
        if max(float(kc[15]), float(kc[16])) >= 0.25:
            ank_y = max(float(kp[15][1]), float(kp[16][1]))
            if (ank_y - hip_y) > torso_dy * 0.65:
                leg_bonus = 0.40

        # Mat arena zone prior (penalize extreme top/side spectator edges)
        cx_n = cx / w
        cy_n = cy / h
        edge_pen = 0.0
        if cx_n < 0.06 or cx_n > 0.94 or cy_n < 0.12:
            edge_pen = 0.60

        # Temporal smoothness bonus to stay locked on the same referee
        track_bonus = 0.0
        if prev_center is not None:
            dist_n = float(np.hypot((cx - prev_center[0]) / w, (cy - prev_center[1]) / h))
            track_bonus = max(-0.80, 0.70 - dist_n * 2.5)

        # IBJJF Referee dark-attire prior (black suit / black polo vs white/blue gis)
        attire_bonus = 0.0
        if frame_bgr is not None:
            tx1 = max(0, int(x1 + bw * 0.25))
            tx2 = min(w, int(x2 - bw * 0.25))
            ty1 = max(0, int(y1 + bh * 0.20))
            ty2 = min(h, int(y1 + bh * 0.60))
            if (tx2 - tx1) >= 6 and (ty2 - ty1) >= 6:
                patch = frame_bgr[ty1:ty2, tx1:tx2]
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                dark_ratio = float(((hsv[:, :, 2] < 85) & (hsv[:, :, 1] < 110)).mean())
                attire_bonus = dark_ratio * 1.60

        score = (torso_dy / h) * upright * 2.5 + aspect * 0.35 + leg_bonus + attire_bonus + track_bonus - edge_pen
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        return None
    b = boxes_xyxy[best_idx]
    return best_idx, (float(b[0]), float(b[1]), float(b[2]), float(b[3])), kpts_xy[best_idx]


def _make_ref_square_crop(
    frame_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Stage 3: Crops a generous square around the isolated referee with raised-arm headroom."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bh = max(80.0, y2 - y1)
    bw = max(50.0, x2 - x1)
    cx = 0.5 * (x1 + x2)
    cy = y1 + bh * 0.42  # shift slightly up so overhead/90-deg raised hands never clip
    side = int(min(max(bh * 1.45, bw * 2.0, 224.0), min(w, h)))
    cx1 = max(0, min(w - side, int(cx - side / 2)))
    cy1 = max(0, min(h - side, int(cy - side / 2)))
    cx2 = min(w, cx1 + side)
    cy2 = min(h, cy1 + side)
    return frame_bgr[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2)


def _laplacian_sharpness(img_bgr: np.ndarray) -> float:
    if img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _normalize_hand_21(hand_xy: np.ndarray) -> list[tuple[float, float]]:
    """Normalizes pixel-space 21 hand keypoints into [0, 1] square coordinates for finger counting."""
    xs = hand_xy[:, 0]
    ys = hand_xy[:, 1]
    min_x, max_x = float(xs.min()), float(xs.max())
    min_y, max_y = float(ys.min()), float(ys.max())
    span = max(8.0, max_x - min_x, max_y - min_y)
    return [((float(x) - min_x) / span, (float(y) - min_y) / span) for x, y in hand_xy]


def _extract_wrist_patch_rgb(
    crop_bgr: np.ndarray,
    wrist_xy: tuple[float, float],
    elbow_xy: tuple[float, float],
) -> np.ndarray | None:
    """Extracts a small RGB patch on the forearm/wrist to check for the IBJJF green/yellow wristband."""
    ch, cw = crop_bgr.shape[:2]
    wx, wy = wrist_xy
    ex, ey = elbow_xy
    # Wristband sits just slightly proximal to wrist along wrist->elbow
    px = wx + (ex - wx) * 0.18
    py = wy + (ey - wy) * 0.18
    rad = max(10, int(np.hypot(wx - ex, wy - ey) * 0.25))
    x1, y1 = max(0, int(px - rad)), max(0, int(py - rad))
    x2, y2 = min(cw, int(px + rad)), min(ch, int(py + rad))
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return None
    return cv2.cvtColor(crop_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)


def _pick_rtmw_primary_person(kpts: np.ndarray, scores: np.ndarray, crop_w: int, crop_h: int) -> int:
    """Picks the centered referee inside the zoomed ref crop."""
    if len(kpts) == 0:
        return -1
    if len(kpts) == 1:
        return 0
    best_i = 0
    best_s = -1e9
    cx0, cy0 = crop_w * 0.5, crop_h * 0.5
    for i in range(len(kpts)):
        body = kpts[i, :17]
        sc = float(np.mean(scores[i, :17]))
        cx = float(np.mean(body[:, 0]))
        cy = float(np.mean(body[:, 1]))
        dist = float(np.hypot((cx - cx0) / crop_w, (cy - cy0) / crop_h))
        val = sc - dist * 1.2
        if val > best_s:
            best_s = val
            best_i = i
    return best_i


def _draw_qa_tile(
    full_bgr: np.ndarray,
    ref_box: tuple[float, float, float, float],
    ref_crop_bgr: np.ndarray,
    rtmw_kpts: np.ndarray | None,
    signaling_arm: str,
    title_line: str,
    sub_line: str,
) -> np.ndarray:
    """Renders a 3-panel visual QA tile: [Full Mat + Ref Box | Zoomed Ref + RTMW-l | Zoomed Hand]."""
    tile_h = 260
    # Panel 1: Full mat with ref box (340x260)
    p1 = full_bgr.copy()
    x1, y1, x2, y2 = [int(v) for v in ref_box]
    cv2.rectangle(p1, (x1, y1), (x2, y2), (0, 230, 120), 3)
    p1 = cv2.resize(p1, (340, tile_h), interpolation=cv2.INTER_AREA)

    # Panel 2: Zoomed ref crop with RTMW-l body + hand skeleton (260x260)
    p2 = ref_crop_bgr.copy()
    ch, cw = p2.shape[:2]
    hand_crop = np.zeros((tile_h, tile_h, 3), dtype=np.uint8)
    if rtmw_kpts is not None and len(rtmw_kpts) >= 133:
        # Draw COCO-17 body edges
        edges = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
        for a, b in edges:
            pa = (int(rtmw_kpts[a, 0]), int(rtmw_kpts[a, 1]))
            pb = (int(rtmw_kpts[b, 0]), int(rtmw_kpts[b, 1]))
            cv2.line(p2, pa, pb, (255, 200, 0), 2)
        h_slice = rtmw_kpts[112:133] if signaling_arm == "right" else rtmw_kpts[91:112]
        # Draw hand keypoints on p2
        for x, y in h_slice:
            cv2.circle(p2, (int(x), int(y)), 2, (0, 255, 140), -1)
        # Extract zoomed hand crop (Panel 3)
        hx1 = max(0, int(h_slice[:, 0].min()) - 20)
        hy1 = max(0, int(h_slice[:, 1].min()) - 20)
        hx2 = min(cw, int(h_slice[:, 0].max()) + 20)
        hy2 = min(ch, int(h_slice[:, 1].max()) + 20)
        if (hx2 - hx1) >= 12 and (hy2 - hy1) >= 12:
            hc = ref_crop_bgr[hy1:hy2, hx1:hx2].copy()
            # Draw 21 hand skeleton on upscaled hand crop
            scale_x = tile_h / float(hx2 - hx1)
            scale_y = tile_h / float(hy2 - hy1)
            hand_crop = cv2.resize(hc, (tile_h, tile_h), interpolation=cv2.INTER_CUBIC)
            hand_edges = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20),
            ]
            for a, b in hand_edges:
                pa = (int((h_slice[a, 0] - hx1) * scale_x), int((h_slice[a, 1] - hy1) * scale_y))
                pb = (int((h_slice[b, 0] - hx1) * scale_x), int((h_slice[b, 1] - hy1) * scale_y))
                cv2.line(hand_crop, pa, pb, (0, 220, 255), 2)
            for idx_k, (x, y) in enumerate(h_slice):
                px = int((x - hx1) * scale_x)
                py = int((y - hy1) * scale_y)
                col = (0, 80, 255) if idx_k in (4, 8, 12, 16, 20) else (0, 255, 120)
                cv2.circle(hand_crop, (px, py), 4, col, -1)

    p2 = cv2.resize(p2, (tile_h, tile_h), interpolation=cv2.INTER_AREA)
    body = np.concatenate([p1, p2, hand_crop], axis=1)
    header = np.full((46, body.shape[1], 3), (18, 22, 28), dtype=np.uint8)
    cv2.putText(header, title_line, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(header, sub_line, (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 230, 165), 1, cv2.LINE_AA)
    return np.concatenate([header, body], axis=0)


def scan_bout_sota_24fps(
    video_path: Path,
    *,
    yolo_pose: YOLO,
    rtmw: Wholebody,
    device: str = "mps",
    target_fps: float = 24.0,
    batch_size: int = 32,
    min_burst_sec: float = 0.25,
    capture_qa_samples: list[dict[str, Any]] | None = None,
    match_id: str = "",
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Runs the full 6-stage 24fps local CV pipeline on one match video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], {}
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 0.0:
        native_fps = 30.0
    stride = 1 if target_fps <= 0.0 or native_fps <= target_fps * 1.05 else max(1, round(native_fps / target_fps))
    eff_fps = native_fps / stride

    t_start = time.perf_counter()
    t_yolo = 0.0
    t_rtmw = 0.0
    frames_processed = 0

    prev_ref_center: tuple[float, float] | None = None
    events: list[dict[str, Any]] = []

    active_posture: str | None = None
    active_arm: str = "none"
    burst_start_sec = 0.0
    burst_end_sec = 0.0
    # Store candidate tuples: (sharpness, ts, full_bgr, ref_box, ref_crop_bgr, crop_origin_xy, arm)
    burst_frames: list[
        tuple[float, float, np.ndarray, tuple[float, float, float, float], np.ndarray, tuple[int, int], str]
    ] = []

    def _flush_burst() -> None:
        nonlocal active_posture, active_arm, burst_start_sec, burst_end_sec, burst_frames, t_rtmw
        if active_posture is None:
            return
        dur = burst_end_sec - burst_start_sec
        if dur < min_burst_sec:
            active_posture = None
            burst_frames = []
            return

        t_mid = round(0.5 * (burst_start_sec + burst_end_sec), 2)
        kind = active_posture
        finger_votes: Counter[int] = Counter()
        wb_hits = 0
        best_qa_data: dict[str, Any] | None = None

        # Stage 4 + 5 + 6: Run RTMW-l 133-keypoint WholeBody directly on isolated ref bbox (bypassing YOLOX!)
        if active_posture.startswith("vertical_") and burst_frames:
            top_cands = sorted(burst_frames, key=lambda x: x[0], reverse=True)[:5]
            rtmw_vert_confirm = 0
            for sharp, ts_c, full_f, rbox, rcrop, (cx1, cy1), arm_c in top_cands:
                ch, cw = rcrop.shape[:2]
                # Map YOLO11 ref bbox into rcrop local coords with top headroom for raised hands
                lx1 = max(0.0, rbox[0] - cx1 - 8.0)
                ly1 = max(0.0, rbox[1] - cy1 - (rbox[3] - rbox[1]) * 0.25)
                lx2 = min(float(cw), rbox[2] - cx1 + 8.0)
                ly2 = min(float(ch), rbox[3] - cy1 + 8.0)
                t0_r = time.perf_counter()
                kpts_all, sc_all = rtmw.pose_model(rcrop, bboxes=[[lx1, ly1, lx2, ly2]])
                t_rtmw += time.perf_counter() - t0_r
                if len(kpts_all) == 0:
                    continue
                kp133 = kpts_all[0]
                sc133 = sc_all[0]

                # Stage 5 confirmation with exact IBJJF Rulebook geometry on RTMW-l body
                body_norm = [(float(x) / cw, float(y) / ch) for x, y in kp133[:17]]
                p_rtmw = classify_ref_arm_posture(body_norm, layout="coco17")
                use_arm = p_rtmw.signaling_arm if p_rtmw.signaling_arm in ("left", "right") else arm_c
                if p_rtmw.posture == "vertical_raise":
                    rtmw_vert_confirm += 1
                if use_arm not in ("left", "right"):
                    continue

                # Stage 6: Hand Pose from RTMW-l 21 hand keypoints (L=91:112, R=112:133)
                h_start, h_end = (112, 133) if use_arm == "right" else (91, 112)
                hand_xy = kp133[h_start:h_end]
                hand_sc = sc133[h_start:h_end]
                mean_h_sc = float(np.mean(hand_sc))
                if mean_h_sc >= 0.20:
                    norm_21 = _normalize_hand_21(hand_xy)
                    f_res = count_extended_fingers(norm_21)
                    if f_res.finger_count in (0, 2, 3, 4):
                        finger_votes[f_res.finger_count] += 1

                # Wristband HSV check (IBJJF Art. 1.3.3: Right arm = Green/Yellow wristband)
                w_idx, e_idx = (10, 8) if use_arm == "right" else (9, 7)
                wpatch = _extract_wrist_patch_rgb(
                    rcrop,
                    (float(kp133[w_idx, 0]), float(kp133[w_idx, 1])),
                    (float(kp133[e_idx, 0]), float(kp133[e_idx, 1])),
                )
                if wpatch is not None and detect_green_yellow_wristband_hsv(wpatch).has_green_yellow_wristband:
                    wb_hits += 1

                if best_qa_data is None:
                    best_qa_data = {
                        "full_bgr": full_f,
                        "ref_box": rbox,
                        "ref_crop_bgr": rcrop,
                        "rtmw_kpts": kp133,
                        "arm": use_arm,
                        "ts": ts_c,
                    }

            if finger_votes:
                top_f = finger_votes.most_common(1)[0][0]
                fmap = {
                    0: RefGestureKind.PENALTY_FIST.value,
                    2: RefGestureKind.TWO_FINGERS_VERTICAL.value,
                    3: RefGestureKind.THREE_FINGERS_VERTICAL.value,
                    4: RefGestureKind.FOUR_FINGERS_VERTICAL.value,
                }
                kind = fmap[top_f]
            else:
                kind = "vertical_arm_uncounted"

        elif active_posture == "horizontal_both":
            kind = RefGestureKind.PAROU_STOP.value
        elif active_posture.startswith("horizontal_"):
            kind = RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value
        elif active_posture == "crossed_overhead_x":
            kind = RefGestureKind.MATCH_END_X_ARMS.value

        ev = {
            "t_start": round(burst_start_sec, 2),
            "t_end": round(burst_end_sec, 2),
            "t_mid": t_mid,
            "duration_sec": round(dur, 2),
            "posture": active_posture,
            "arm": active_arm,
            "kind": kind,
            "wristband_detected": wb_hits > 0,
            "finger_votes": dict(finger_votes),
        }
        events.append(ev)

        if capture_qa_samples is not None and best_qa_data is not None and kind in (
            "two_fingers_vertical",
            "three_fingers_vertical",
            "four_fingers_vertical",
            "vertical_arm_uncounted",
        ):
            capture_qa_samples.append({"match_id": match_id, "event": ev, **best_qa_data})

        active_posture = None
        burst_frames = []

    batch_imgs: list[np.ndarray] = []
    batch_ts: list[float] = []
    frame_idx = 0

    def _process_batch() -> None:
        nonlocal prev_ref_center, active_posture, active_arm, burst_start_sec, burst_end_sec, burst_frames, t_yolo, frames_processed
        if not batch_imgs:
            return
        t0_y = time.perf_counter()
        results = yolo_pose.predict(
            batch_imgs,
            device=device,
            imgsz=640,
            conf=0.25,
            verbose=False,
        )
        t_yolo += time.perf_counter() - t0_y
        frames_processed += len(batch_imgs)

        for img_bgr, ts, res in zip(batch_imgs, batch_ts, results, strict=False):
            h, w = img_bgr.shape[:2]
            if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
                continue
            boxes_np = res.boxes.xyxy.cpu().numpy()
            kpts_xy = res.keypoints.xy.cpu().numpy()
            kpts_cf = (
                res.keypoints.conf.cpu().numpy()
                if res.keypoints.conf is not None
                else np.ones((len(kpts_xy), 17), dtype=np.float32)
            )

            picked = _select_standing_referee_coco17(boxes_np, kpts_xy, kpts_cf, w, h, prev_ref_center)
            if picked is None:
                continue
            _, rbox, kp17 = picked
            rcx = 0.5 * (rbox[0] + rbox[2])
            rcy = 0.5 * (rbox[1] + rbox[3])
            if prev_ref_center is None:
                prev_ref_center = (rcx, rcy)
            else:
                prev_ref_center = (
                    0.75 * prev_ref_center[0] + 0.25 * rcx,
                    0.75 * prev_ref_center[1] + 0.25 * rcy,
                )

            # Stage 5 fast trigger on full-24fps COCO-17 skeleton using IBJJF Rulebook geometry
            kp_norm = [(float(x) / w, float(y) / h) for x, y in kp17]
            posture = classify_ref_arm_posture(kp_norm, layout="coco17")

            if posture.posture in ("neutral", "occluded"):
                if active_posture is not None and (ts - burst_end_sec) > 0.30:
                    _flush_burst()
                continue

            if posture.posture == "vertical_raise":
                p_key = f"vertical_{posture.signaling_arm}"
            elif posture.posture == "horizontal_extend":
                p_key = f"horizontal_{posture.signaling_arm}"
            else:
                p_key = posture.posture

            if p_key == active_posture and (ts - burst_end_sec) <= 0.40:
                burst_end_sec = ts
            else:
                _flush_burst()
                active_posture = p_key
                active_arm = posture.signaling_arm
                burst_start_sec = ts
                burst_end_sec = ts
                burst_frames = []

            if p_key.startswith("vertical_"):
                rcrop, (cx1, cy1, _, _) = _make_ref_square_crop(img_bgr, rbox)
                sharp = _laplacian_sharpness(rcrop)
                # Keep top-12 sharpest candidate frames in memory per burst
                if len(burst_frames) < 12:
                    burst_frames.append(
                        (sharp, ts, img_bgr.copy(), rbox, rcrop.copy(), (cx1, cy1), posture.signaling_arm)
                    )
                else:
                    min_i = min(range(len(burst_frames)), key=lambda idx_b: burst_frames[idx_b][0])
                    if sharp > burst_frames[min_i][0]:
                        burst_frames[min_i] = (
                            sharp,
                            ts,
                            img_bgr.copy(),
                            rbox,
                            rcrop.copy(),
                            (cx1, cy1),
                            posture.signaling_arm,
                        )

        batch_imgs.clear()
        batch_ts.clear()

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            batch_imgs.append(frame_bgr)
            batch_ts.append(frame_idx / native_fps)
            if len(batch_imgs) >= batch_size:
                _process_batch()
        frame_idx += 1

    _process_batch()
    _flush_burst()
    cap.release()

    total_dt = time.perf_counter() - t_start
    stats = {
        "frames_processed": float(frames_processed),
        "effective_fps": round(eff_fps, 1),
        "throughput_fps": round(frames_processed / max(0.01, total_dt), 1),
        "total_sec": round(total_dt, 2),
        "yolo_sec": round(t_yolo, 2),
        "rtmw_sec": round(t_rtmw, 2),
    }
    return events, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 24fps 6-Stage YOLO11-Pose + RTMW-l CV Referee Scorer.")
    parser.add_argument("--per-template", type=int, default=4)
    parser.add_argument("--target-fps", type=float, default=24.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-burst-sec", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "benchmarks/scoreboard_v2/cv_ref_sota_24fps_bench.json",
    )
    parser.add_argument(
        "--qa-sheet",
        type=Path,
        default=REPO_ROOT / "benchmarks/scoreboard_v2/cv_ref_sota_24fps_qa_sheet.png",
    )
    args = parser.parse_args()

    snap = [json.loads(line) for line in SNAP_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_tpl: dict[str, list[dict[str, Any]]] = {}
    for r in snap:
        evs = [e for e in (r["ground_truth"].get("timeline_events") or []) if int(e.get("pts_delta") or 0) in (2, 3, 4)]
        if evs and r.get("gcs_masked_uri"):
            by_tpl.setdefault(str(r.get("hud_template") or "unknown"), []).append(r)

    selected: list[dict[str, Any]] = []
    for tpl in sorted(by_tpl):
        cands = sorted(
            by_tpl[tpl],
            key=lambda x: -min(
                5,
                len([e for e in (x["ground_truth"].get("timeline_events") or []) if int(e.get("pts_delta") or 0) in (2, 3, 4)]),
            ),
        )
        selected.extend(cands[: args.per_template])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    yolo_pose = YOLO(str(MODEL_DIR / "yolo11s-pose.pt"))
    rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")

    g2p = {"two_fingers_vertical": 2, "three_fingers_vertical": 3, "four_fingers_vertical": 4}
    print(f"Running 6-Stage SOTA 24fps CV (YOLO11s-Pose [{args.device}] + RTMW-l 133) on {len(selected)} bouts...")

    per_bout: list[dict[str, Any]] = []
    tot_gt = rec_any = rec_vert = rec_finger_any = rec_exact = 0
    kind_counts: Counter[str] = Counter()
    qa_tiles: list[np.ndarray] = []

    for idx, r in enumerate(selected, start=1):
        mid = str(r["match_id"])
        tpl = str(r.get("hud_template") or "unknown")
        mp4 = CLIP_CACHE_DIR / f"{mid}.mp4"
        if not _download_gcs_cached(str(r["gcs_masked_uri"]), mp4):
            print(f"  [SKIP] download failed for {mid}")
            continue

        qa_cands: list[dict[str, Any]] = []
        evs, stats = scan_bout_sota_24fps(
            mp4,
            yolo_pose=yolo_pose,
            rtmw=rtmw,
            device=args.device,
            target_fps=args.target_fps,
            batch_size=args.batch_size,
            min_burst_sec=args.min_burst_sec,
            capture_qa_samples=qa_cands if len(qa_tiles) < 12 else None,
            match_id=mid,
        )

        gt_evs = [
            e for e in (r["ground_truth"].get("timeline_events") or [])
            if int(e.get("pts_delta") or 0) in (2, 3, 4)
        ]
        b_any = b_vert = b_fing = b_exact = 0
        for ge in gt_evs:
            g_ts = float(ge.get("match_elapsed_sec") or 0.0)
            if g_ts > float(r.get("duration_sec") or 900.0):
                g_ts = max(0.0, g_ts - float(r.get("start_sec") or 0.0))
            g_pts = int(ge.get("pts_delta") or 0)
            near = [e for e in evs if (g_ts - 10.0) <= float(e["t_mid"]) <= (g_ts + 4.0)]
            if near:
                b_any += 1
            if any(str(e["posture"]).startswith("vertical_") for e in near):
                b_vert += 1
            if any(e["kind"] in g2p for e in near):
                b_fing += 1
            if any(g2p.get(e["kind"]) == g_pts for e in near):
                b_exact += 1

            # Capture up to 1 matched QA tile per bout (up to 12 total)
            if len(qa_tiles) < 12 and qa_cands:
                matched_qa = [
                    q for q in qa_cands
                    if (g_ts - 10.0) <= float(q["event"]["t_mid"]) <= (g_ts + 4.0)
                ]
                if matched_qa:
                    # Prefer one with counted fingers
                    matched_qa.sort(key=lambda q: (q["event"]["kind"] in g2p, g2p.get(q["event"]["kind"]) == g_pts), reverse=True)
                    q = matched_qa[0]
                    ev_q = q["event"]
                    qa_tiles.append(
                        _draw_qa_tile(
                            q["full_bgr"],
                            q["ref_box"],
                            q["ref_crop_bgr"],
                            q["rtmw_kpts"],
                            q["arm"],
                            f"{tpl} | {mid[-18:]} @ t={q['ts']:.1f}s (GT +{g_pts} @ {g_ts:.1f}s)",
                            f"CV: {ev_q['kind']} | arm={ev_q['arm']} | votes={ev_q['finger_votes']} | wb={ev_q['wristband_detected']}",
                        )
                    )
                    qa_cands.clear()

        for e in evs:
            kind_counts[e["kind"]] += 1

        tot_gt += len(gt_evs)
        rec_any += b_any
        rec_vert += b_vert
        rec_finger_any += b_fing
        rec_exact += b_exact

        per_bout.append(
            {
                "match_id": mid,
                "hud_template": tpl,
                "gt_pts": len(gt_evs),
                "cv_bursts": len(evs),
                "rec_any": b_any,
                "rec_vert": b_vert,
                "rec_finger_any": b_fing,
                "rec_exact": b_exact,
                **stats,
            }
        )
        print(
            f"  [{idx:2d}/{len(selected)}] {tpl:20s} | {mid:36s} | "
            f"bursts={len(evs):2d} | any={b_any}/{len(gt_evs)} | vert={b_vert}/{len(gt_evs)} | "
            f"finger={b_fing}/{len(gt_evs)} | exact={b_exact}/{len(gt_evs)} | "
            f"{stats['total_sec']:.1f}s ({stats['throughput_fps']:.0f} fps)"
        )

    if qa_tiles:
        # Stack 2 columns x N rows contact sheet
        if len(qa_tiles) % 2 == 1:
            qa_tiles.append(np.zeros_like(qa_tiles[0]))
        rows_img = [np.concatenate([qa_tiles[i], qa_tiles[i + 1]], axis=1) for i in range(0, len(qa_tiles), 2)]
        sheet = np.concatenate(rows_img, axis=0)
        args.qa_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.qa_sheet), sheet)
        print(f"Saved Visual QA contact sheet ({len(qa_tiles)} tiles) -> {args.qa_sheet}")

    summary = {
        "bouts": len(per_bout),
        "pipeline": "6-stage YOLO11s-Pose (MPS) + RTMW-l 133 WholeBody + IBJJF Rulebook v6.1/2027",
        "target_fps": args.target_fps,
        "min_burst_sec": args.min_burst_sec,
        "total_gt_point_events": tot_gt,
        "any_gesture_recall_pct": round(100.0 * rec_any / max(1, tot_gt), 1),
        "vertical_arm_recall_pct": round(100.0 * rec_vert / max(1, tot_gt), 1),
        "finger_detected_recall_pct": round(100.0 * rec_finger_any / max(1, tot_gt), 1),
        "exact_finger_pts_recall_pct": round(100.0 * rec_exact / max(1, tot_gt), 1),
        "mean_latency_sec": round(sum(b["total_sec"] for b in per_bout) / max(1, len(per_bout)), 1),
        "mean_throughput_fps": round(sum(b["throughput_fps"] for b in per_bout) / max(1, len(per_bout)), 1),
        "api_cost_usd": 0.0,
        "kind_counts": dict(kind_counts),
        "per_bout": per_bout,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== 6-STAGE SOTA 24FPS CV REFEREE BENCHMARK SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_bout"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
