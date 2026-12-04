#!/usr/bin/env python3
"""Full-Playlist 6-Stage CV Benchmark on the Official IBJJF Rules Course (11 Match Demo Videos).

Runs our 100%-local ($0 API cost) 6-stage referee pipeline across every scoring,
penalty, foul, and decision video in the official IBJJF playlist:
  1. Ref Detection:   YOLO11s-Pose (Apple Silicon MPS, chunked batch=16)
  2. Ref Isolation:   Standing uprightness + dark-attire IBJJF ref prior + smooth tracker
  3. Crop for Size:   Generous padded square crop around referee
  4. Body Detection:  RTMW-l 133-keypoint WholeBody ONNX directly on isolated ref bbox
  5. Gesture Detect:  IBJJF Rulebook v6.1/v6.2 + 2027 geometry
  6. Hand Pose:       Zoomed MediaPipe HandLandmarker on RTMW-l hand ROI + Wristband HSV
"""

from __future__ import annotations

import argparse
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
    detect_green_yellow_wristband_hsv,
)

from scripts.bench_cv_ref_sota_24fps import (
    _draw_qa_tile,
    _extract_wrist_patch_rgb,
    _laplacian_sharpness,
    _make_ref_square_crop,
    _normalize_hand_21,
    _select_standing_referee_coco17,
)
from scripts.bench_ibjjf_official_gestures import (
    _classify_hand_with_deduction,
    _hand_crop_from_rtmw,
)

PLAYLIST_DIR = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist"
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"

PLAYLIST_SPECS: list[dict[str, Any]] = [
    {"id": "bjg_LwKKja4", "title": "3. Takedown", "expected_primary": ["two_fingers_vertical"]},
    {"id": "-ZCXlsP-bZE", "title": "4. Guard Pass", "expected_primary": ["three_fingers_vertical"]},
    {"id": "5stRpzfX2P4", "title": "5. Knee on Belly", "expected_primary": ["two_fingers_vertical"]},
    {"id": "vOXo06x1qaE", "title": "6. Mount", "expected_primary": ["four_fingers_vertical"]},
    {"id": "AQfy0Kfxq7Y", "title": "7. Back Control", "expected_primary": ["four_fingers_vertical"]},
    {"id": "S3cSBABL9LQ", "title": "8. Sweep", "expected_primary": ["two_fingers_vertical"]},
    {
        "id": "NkB3me-Vdqw",
        "title": "9. Cumulative Points",
        "expected_primary": ["two_fingers_vertical", "three_fingers_vertical", "four_fingers_vertical"],
    },
    {"id": "iGbn75D1ma0", "title": "12. Lack of Combativeness", "expected_primary": ["penalty_fist"]},
    {"id": "_Us_4765FBo", "title": "13. Serious Foul", "expected_primary": ["penalty_fist"]},
    {"id": "9Bc6FTevca4", "title": "14. Severe Foul (DQ)", "expected_primary": ["match_end_x_arms"]},
    {"id": "HxXVhWRK7zc", "title": "15. Rendering a Decision", "expected_primary": ["match_end_x_arms", "parou_stop"]},
]


def scan_official_video(
    video_path: Path,
    *,
    yolo: YOLO,
    rtmw: Wholebody,
    mp_hand: Any,
    sample_fps: float = 6.0,
    min_burst_sec: float = 0.25,
    expected_primary: list[str],
    title: str,
) -> tuple[list[dict[str, Any]], np.ndarray | None, dict[str, float]]:
    """Scans a full official IBJJF instructional video with the 6-stage CV pipeline."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], None, {}
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
    stride = max(1, round(native_fps / max(1.0, sample_fps)))
    t0 = time.perf_counter()

    # Pass 1: Read sampled frames & run chunked YOLO11s-Pose on MPS
    sampled: list[tuple[float, np.ndarray]] = []
    fi = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if fi % stride == 0:
            sampled.append((fi / native_fps, f))
        fi += 1
    cap.release()

    yolo_res: list[Any] = []
    imgs = [f for _, f in sampled]
    for b0 in range(0, len(imgs), 16):
        yolo_res.extend(yolo.predict(imgs[b0 : b0 + 16], device="mps", imgsz=640, conf=0.25, verbose=False))

    events: list[dict[str, Any]] = []
    prev_center: tuple[float, float] | None = None
    active_posture: str | None = None
    active_arm: str = "none"
    burst_start = 0.0
    burst_end = 0.0
    burst_samples: list[dict[str, Any]] = []
    best_qa_tile: np.ndarray | None = None
    best_qa_prio = -1

    def _flush_burst() -> None:
        nonlocal active_posture, active_arm, burst_start, burst_end, burst_samples, best_qa_tile, best_qa_prio
        if active_posture is None:
            return
        dur = burst_end - burst_start
        if dur < min_burst_sec:
            active_posture = None
            burst_samples = []
            return

        kind = active_posture
        votes: Counter[str] = Counter()
        wb_hits = 0
        best_sample = None

        if active_posture.startswith("vertical_") and burst_samples:
            top_cands = sorted(burst_samples, key=lambda x: x["sharp"], reverse=True)[:5]
            best_sample = top_cands[0]
            for s in top_cands:
                arm = s["arm"]
                if arm not in ("left", "right"):
                    continue
                hcrop_rgb = _hand_crop_from_rtmw(s["rcrop"], s["kp133"], arm)
                mp_detected = False
                if hcrop_rgb is not None:
                    mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=hcrop_rgb))
                    if mp_res.hand_landmarks:
                        g_kind, _, _ = _classify_hand_with_deduction(mp_res.hand_landmarks[0])
                        if g_kind != "none":
                            votes[g_kind] += 1
                            mp_detected = True
                if not mp_detected:
                    h_xy = s["kp133"][112:133] if arm == "right" else s["kp133"][91:112]
                    g_kind, _, _ = _classify_hand_with_deduction(_normalize_hand_21(h_xy), is_rtmw=True)
                    if g_kind != "none":
                        votes[g_kind] += 1
                w_idx, e_idx = (10, 8) if arm == "right" else (9, 7)
                wpatch = _extract_wrist_patch_rgb(
                    s["rcrop"],
                    (float(s["kp133"][w_idx, 0]), float(s["kp133"][w_idx, 1])),
                    (float(s["kp133"][e_idx, 0]), float(s["kp133"][e_idx, 1])),
                )
                if wpatch is not None and detect_green_yellow_wristband_hsv(wpatch).has_green_yellow_wristband:
                    wb_hits += 1
            kind = votes.most_common(1)[0][0] if votes else "vertical_arm_uncounted"
        elif active_posture == "horizontal_both":
            kind = RefGestureKind.PAROU_STOP.value
            best_sample = burst_samples[len(burst_samples) // 2] if burst_samples else None
        elif active_posture.startswith("horizontal_"):
            kind = RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value
            best_sample = burst_samples[len(burst_samples) // 2] if burst_samples else None
        elif active_posture == "crossed_overhead_x":
            kind = RefGestureKind.MATCH_END_X_ARMS.value
            best_sample = burst_samples[len(burst_samples) // 2] if burst_samples else None

        ev = {
            "t_start": round(burst_start, 2),
            "t_end": round(burst_end, 2),
            "duration_sec": round(dur, 2),
            "posture": active_posture,
            "arm": active_arm,
            "kind": kind,
            "votes": dict(votes),
            "wb": wb_hits > 0,
        }
        events.append(ev)

        if best_sample is not None:
            prio = 3 if kind in expected_primary else (1 if kind != "vertical_arm_uncounted" else 0)
            if prio > best_qa_prio:
                best_qa_prio = prio
                best_qa_tile = _draw_qa_tile(
                    best_sample["full_bgr"],
                    best_sample["rbox"],
                    best_sample["rcrop"],
                    best_sample["kp133"],
                    best_sample["arm"] if best_sample["arm"] in ("left", "right") else "right",
                    f"{title} @ t={best_sample['ts']:.1f}s | EXP: {','.join(expected_primary)}",
                    f"CV: {kind} ({dur:.1f}s) | arm={active_arm} | votes={dict(votes)} | wb={wb_hits > 0}",
                )

        active_posture = None
        burst_samples = []

    for (ts, f_bgr), yres in zip(sampled, yolo_res, strict=False):
        h, w = f_bgr.shape[:2]
        if yres.boxes is None or yres.keypoints is None or len(yres.boxes) == 0:
            if active_posture is not None and (ts - burst_end) > 0.45:
                _flush_burst()
            continue

        picked = _select_standing_referee_coco17(
            yres.boxes.xyxy.cpu().numpy(),
            yres.keypoints.xy.cpu().numpy(),
            yres.keypoints.conf.cpu().numpy(),
            w,
            h,
            prev_center,
            frame_bgr=f_bgr,
            boxes_conf=yres.boxes.conf.cpu().numpy() if yres.boxes.conf is not None else None,
        )
        if picked is None:
            continue
        _, rbox, _ = picked
        rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
        prev_center = (rcx, rcy) if prev_center is None else (0.7 * prev_center[0] + 0.3 * rcx, 0.7 * prev_center[1] + 0.3 * rcy)

        # Stage 3 & 4: Crop-to-Ref -> RTMW-l 133-keypoint WholeBody
        rcrop, (cx1, cy1, _, _) = _make_ref_square_crop(f_bgr, rbox)
        ch, cw = rcrop.shape[:2]
        lx1 = max(0.0, rbox[0] - cx1 - 12.0)
        ly1 = max(0.0, rbox[1] - cy1 - (rbox[3] - rbox[1]) * 0.25)
        lx2 = min(float(cw), rbox[2] - cx1 + 12.0)
        ly2 = min(float(ch), rbox[3] - cy1 + 12.0)
        k_all, _ = rtmw.pose_model(rcrop, bboxes=[[lx1, ly1, lx2, ly2]])
        if len(k_all) == 0:
            continue
        kp133 = k_all[0]

        body_norm = [(float(x) / cw, float(y) / ch) for x, y in kp133[:17]]
        post = classify_ref_arm_posture(body_norm, layout="coco17")
        if post.posture in ("neutral", "occluded"):
            if active_posture is not None and (ts - burst_end) > 0.45:
                _flush_burst()
            continue

        if post.posture == "vertical_raise":
            p_key = f"vertical_{post.signaling_arm}"
        elif post.posture == "horizontal_extend":
            p_key = f"horizontal_{post.signaling_arm}"
        else:
            p_key = post.posture

        if p_key == active_posture and (ts - burst_end) <= 0.55:
            burst_end = ts
        else:
            _flush_burst()
            active_posture = p_key
            active_arm = post.signaling_arm
            burst_start = ts
            burst_end = ts
            burst_samples = []

        if len(burst_samples) < 10:
            burst_samples.append(
                {
                    "ts": ts,
                    "sharp": _laplacian_sharpness(rcrop),
                    "full_bgr": f_bgr,
                    "rbox": rbox,
                    "rcrop": rcrop,
                    "kp133": kp133,
                    "arm": post.signaling_arm,
                }
            )

    _flush_burst()
    dt = time.perf_counter() - t0
    return events, best_qa_tile, {"frames": float(len(sampled)), "latency_sec": round(dt, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 6-stage CV on all 11 official IBJJF playlist videos.")
    parser.add_argument("--sample-fps", type=float, default=6.0)
    args = parser.parse_args()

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

    print(f"Benchmarking ALL {len(PLAYLIST_SPECS)} Official IBJJF Playlist Videos @ {args.sample_fps} fps RTMW-l + Zoomed MP Hand...\n")
    rows_out: list[dict[str, Any]] = []
    qa_tiles: list[np.ndarray] = []
    passed = 0

    for spec in PLAYLIST_SPECS:
        vid = PLAYLIST_DIR / f"{spec['id']}.mp4"
        if not vid.is_file():
            print(f"  [MISSING] {spec['title']} ({vid})")
            continue
        evs, qa_tile, stats = scan_official_video(
            vid,
            yolo=yolo,
            rtmw=rtmw,
            mp_hand=mp_hand,
            sample_fps=args.sample_fps,
            expected_primary=spec["expected_primary"],
            title=spec["title"],
        )
        counts = Counter(e["kind"] for e in evs)
        hit_all = all(counts.get(k, 0) > 0 for k in spec["expected_primary"])
        # For single-point scoring videos, check dominant scoring finger count purity
        score_counts = {k: counts[k] for k in ("two_fingers_vertical", "three_fingers_vertical", "four_fingers_vertical") if counts[k] > 0}
        if hit_all:
            passed += 1
        if qa_tile is not None:
            qa_tiles.append(qa_tile)

        rows_out.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "expected_primary": spec["expected_primary"],
                "passed": hit_all,
                "total_bursts": len(evs),
                "kind_counts": dict(counts),
                "score_counts": score_counts,
                **stats,
            }
        )
        status = "PASS" if hit_all else "MISS"
        print(
            f"  [{status}] {spec['title']:26s} | bursts={len(evs):2d} | "
            f"EXP={spec['expected_primary']} | counts={dict(counts.most_common(5))} | {stats['latency_sec']:.1f}s"
        )

    if qa_tiles:
        if len(qa_tiles) % 2 == 1:
            qa_tiles.append(np.zeros_like(qa_tiles[0]))
        grid_rows = [np.concatenate([qa_tiles[i], qa_tiles[i + 1]], axis=1) for i in range(0, len(qa_tiles), 2)]
        sheet = np.concatenate(grid_rows, axis=0)
        out_img = REPO_ROOT / "benchmarks/scoreboard_v2/ibjjf_playlist_qa_sheet.png"
        cv2.imwrite(str(out_img), sheet)
        print(f"\nSaved Visual QA sheet ({len(qa_tiles)} tiles) -> {out_img}")

    out_json = REPO_ROOT / "benchmarks/scoreboard_v2/ibjjf_playlist_full_bench.json"
    out_json.write_text(
        json.dumps(
            {
                "playlist": "https://youtube.com/playlist?list=PLndFOMjO-W27bcQWzJbHMhul7llTclJpB",
                "videos_passed": f"{passed}/{len(rows_out)}",
                "results": rows_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nPLAYLIST SUMMARY: {passed}/{len(rows_out)} official IBJJF videos matched expected primary gestures!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
