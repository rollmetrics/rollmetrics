#!/usr/bin/env python3
"""Full-FPS Two-Stage Crop-to-Ref -> Crop-to-Hand MediaPipe CV Referee Scorer Benchmark.

Runs purely local ($0 API cost) in memory via cv2.VideoCapture:
1. Full-frame multi-person PoseLandmarker locates the standing referee every 2s.
2. High-FPS PoseLandmarker runs directly on a smoothed, zoomed Crop-to-Ref box
   (with extra headroom for raised arms) to detect continuous >=0.35s arm-raise bursts.
3. For each vertical arm-raise burst, selects the top-5 sharpest Crop-to-Hand frames
   (Laplacian variance, extrapolated past elbow->wrist onto palm/fingers) and runs
   both MediaPipe HandLandmarker (21-landmark finger count) + GestureRecognizer
   with temporal majority voting.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.ref_gesture_detector import (
    _select_standing_referee_pose,
    classify_ref_arm_posture,
    count_extended_fingers,
)

V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
SNAP_PATH = V2_DIR / "snapshots" / "v2.2" / "dataset.jsonl"
MP_DIR = REPO_ROOT / "data" / "runtime" / "models" / "mediapipe"


def _download_gcs(uri: str, dest: Path) -> bool:
    proc = subprocess.run(["gcloud", "storage", "cp", uri, str(dest)], capture_output=True, check=False)
    return proc.returncode == 0 and dest.is_file()


def _pose_to_ref_box(lms: Any, w: int, h: int) -> tuple[int, int, int, int]:
    """Computes a generous square Crop-to-Ref box with extra headroom for raised arms."""
    xs = [float(lms[i].x) * w for i in (11, 12, 23, 24, 15, 16) if i < len(lms)]
    ys = [float(lms[i].y) * h for i in (0, 11, 12, 23, 24, 27, 28) if i < len(lms)]
    if not xs or not ys:
        return (0, 0, w, h)
    cx = 0.5 * (min(xs) + max(xs))
    top_y = min(ys)
    bot_y = max(ys)
    body_h = max(80.0, bot_y - top_y)
    # Square crop sized 1.6x body height, shifted upward so raised arms never clip
    side = int(min(max(body_h * 1.75, 220.0), min(w, h)))
    cy = top_y + body_h * 0.35
    x1 = max(0, min(w - side, int(cx - side / 2)))
    y1 = max(0, min(h - side, int(cy - side / 2)))
    return (x1, y1, min(w, x1 + side), min(h, y1 + side))


def _extrapolated_hand_crop(
    crop_rgb: np.ndarray,
    lms: Any,
    arm: str,
) -> np.ndarray | None:
    """Crops tightly around the raised hand by extrapolating elbow->wrist onto the palm/fingers."""
    ch, cw = crop_rgb.shape[:2]
    elbow_idx, wrist_idx = (14, 16) if arm == "right" else (13, 15)
    if len(lms) <= max(elbow_idx, wrist_idx):
        return None
    ex, ey = float(lms[elbow_idx].x) * cw, float(lms[elbow_idx].y) * ch
    wx, wy = float(lms[wrist_idx].x) * cw, float(lms[wrist_idx].y) * ch
    dx, dy = wx - ex, wy - ey
    arm_len = max(18.0, float(np.hypot(dx, dy)))
    # Center 0.35 arm-lengths past the wrist (right on the fingers!)
    hx = wx + dx * 0.35
    hy = wy + dy * 0.35
    half = int(max(36.0, arm_len * 0.75))
    x1 = max(0, int(hx - half))
    y1 = max(0, int(hy - half))
    x2 = min(cw, int(hx + half))
    y2 = min(ch, int(hy + half))
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return None
    hand = crop_rgb[y1:y2, x1:x2]
    # Upscale + gentle unsharp mask for MediaPipe HandLandmarker / GestureRecognizer
    up = cv2.resize(hand, (256, 256), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 1.5)
    sharp = cv2.addWeighted(up, 1.35, blur, -0.35, 0)
    return np.ascontiguousarray(sharp)


def _laplacian_sharpness(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def scan_bout_fullfps(
    mp4_path: Path,
    *,
    full_pose: Any,
    crop_pose: Any,
    hand_lm: Any,
    gest_rec: Any,
    target_fps: float = 15.0,
    min_burst_sec: float = 0.35,
) -> list[dict[str, Any]]:
    """Runs full/high-FPS Crop-to-Ref -> Crop-to-Hand CV tracking on one bout MP4."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return []
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 1.0:
        native_fps = 30.0
    stride = max(1, round(native_fps / target_fps)) if target_fps > 0 else 1
    eff_fps = native_fps / stride

    ref_box: tuple[int, int, int, int] | None = None
    last_relock_sec = -999.0
    frame_idx = 0

    # Active burst state
    active_posture: str | None = None
    active_arm: str = "none"
    burst_start_sec: float = 0.0
    burst_end_sec: float = 0.0
    burst_hand_crops: list[tuple[float, np.ndarray]] = []
    events: list[dict[str, Any]] = []

    def _flush_burst() -> None:
        nonlocal active_posture, active_arm, burst_hand_crops
        if active_posture is None:
            return
        dur = burst_end_sec - burst_start_sec
        if dur >= min_burst_sec:
            votes: Counter[str] = Counter()
            # Evaluate top-5 sharpest hand crops during vertical arm-raise bursts
            if active_posture.startswith("vertical_") and burst_hand_crops:
                top_crops = sorted(burst_hand_crops, key=lambda x: -x[0])[:5]
                for _sharp, hcrop in top_crops:
                    mp_h = mp.Image(image_format=mp.ImageFormat.SRGB, data=hcrop)
                    # 1. 21-landmark finger count
                    hres = hand_lm.detect(mp_h)
                    if hres.hand_landmarks:
                        fc = count_extended_fingers(hres.hand_landmarks[0])
                        if fc.gesture_kind.value != "none":
                            votes[fc.gesture_kind.value] += 1
                    # 2. GestureRecognizer
                    gres = gest_rec.recognize(mp_h)
                    if gres.gestures and gres.gestures[0]:
                        top_g = gres.gestures[0][0].category_name
                        if top_g == "Victory":
                            votes["two_fingers_vertical"] += 1
                        elif top_g == "Closed_Fist":
                            votes["penalty_fist"] += 1
                        elif top_g == "Open_Palm":
                            votes["four_fingers_vertical"] += 1
            if active_posture.startswith("vertical_"):
                kind = votes.most_common(1)[0][0] if votes else "vertical_arm_uncounted"
            elif active_posture.startswith("horizontal_"):
                kind = "arm_horizontal_advantage"
            else:
                kind = "match_end_x_arms"

            events.append(
                {
                    "t_start": round(burst_start_sec, 2),
                    "t_end": round(burst_end_sec, 2),
                    "t_mid": round(0.5 * (burst_start_sec + burst_end_sec), 2),
                    "dur": round(dur, 2),
                    "posture": active_posture,
                    "arm": active_arm,
                    "kind": kind,
                    "hand_votes": dict(votes),
                }
            )
        active_posture = None
        active_arm = "none"
        burst_hand_crops = []

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame_idx % stride != 0:
            frame_idx += 1
            continue
        ts = frame_idx / native_fps
        frame_idx += 1

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        # Re-lock standing referee on full frame every 2.0s or when lost
        if ref_box is None or (ts - last_relock_sec) >= 2.0:
            mp_full = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            fres = full_pose.detect(mp_full)
            if fres.pose_landmarks:
                ref_lms = _select_standing_referee_pose(fres.pose_landmarks)
                if ref_lms is not None:
                    new_box = _pose_to_ref_box(ref_lms, w, h)
                    if ref_box is None:
                        ref_box = new_box
                    else:
                        a = 0.35
                        ref_box = tuple(int(a * nb + (1 - a) * ob) for nb, ob in zip(new_box, ref_box, strict=True))  # type: ignore[assignment]
                    last_relock_sec = ts

        if ref_box is None:
            _flush_burst()
            continue

        x1, y1, x2, y2 = ref_box
        ref_crop = np.ascontiguousarray(rgb[y1:y2, x1:x2])
        if ref_crop.size == 0:
            _flush_burst()
            continue

        mp_crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=ref_crop)
        cres = crop_pose.detect(mp_crop)
        if not cres.pose_landmarks:
            _flush_burst()
            ref_box = None
            continue

        lms = cres.pose_landmarks[0]
        posture = classify_ref_arm_posture(lms)

        if posture.posture in ("neutral", "occluded"):
            # Allow a 1-frame grace gap before flushing burst
            if active_posture is not None and (ts - burst_end_sec) > (2.0 / max(1.0, eff_fps)):
                _flush_burst()
            continue

        p_key = posture.posture
        if active_posture == p_key and (ts - burst_end_sec) <= 0.6:
            burst_end_sec = ts
        else:
            _flush_burst()
            active_posture = p_key
            active_arm = posture.signaling_arm
            burst_start_sec = ts
            burst_end_sec = ts
            burst_hand_crops = []

        if p_key.startswith("vertical_") and posture.signaling_arm in ("left", "right"):
            hcrop = _extrapolated_hand_crop(ref_crop, lms, posture.signaling_arm)
            if hcrop is not None:
                burst_hand_crops.append((_laplacian_sharpness(hcrop), hcrop))

    _flush_burst()
    cap.release()
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark full-FPS Crop-to-Ref -> Crop-to-Hand CV Referee Scorer.")
    parser.add_argument("--per-template", type=int, default=4)
    parser.add_argument("--target-fps", type=float, default=15.0, help="Target FPS (0 = full native 30fps).")
    parser.add_argument("--min-burst-sec", type=float, default=0.35)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/scoreboard_v2/cv_ref_gesture_fullfps_bench.json")
    args = parser.parse_args()

    snap = [json.loads(l) for l in SNAP_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_tpl: dict[str, list[dict[str, Any]]] = {}
    for r in snap:
        evs = [e for e in (r["ground_truth"].get("timeline_events") or []) if int(e.get("pts_delta") or 0) in (2, 3, 4)]
        if evs and r.get("gcs_masked_uri"):
            by_tpl.setdefault(str(r.get("hud_template") or "unknown"), []).append(r)

    selected: list[dict[str, Any]] = []
    for tpl in sorted(by_tpl):
        cands = sorted(
            by_tpl[tpl],
            key=lambda x: -min(5, len([e for e in (x["ground_truth"].get("timeline_events") or []) if int(e.get("pts_delta") or 0) in (2, 3, 4)])),
        )
        selected.extend(cands[: args.per_template])

    full_pose = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "pose_landmarker_lite.task")),
            num_poses=4,
            min_pose_detection_confidence=0.30,
            min_pose_presence_confidence=0.30,
        )
    )
    crop_pose = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "pose_landmarker_lite.task")),
            num_poses=1,
            min_pose_detection_confidence=0.30,
            min_pose_presence_confidence=0.30,
        )
    )
    hand_lm = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
            num_hands=1,
            min_hand_detection_confidence=0.20,
            min_hand_presence_confidence=0.20,
        )
    )
    gest_rec = mp_vision.GestureRecognizer.create_from_options(
        mp_vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_DIR / "gesture_recognizer.task")),
            num_hands=1,
            min_hand_detection_confidence=0.20,
            min_hand_presence_confidence=0.20,
        )
    )

    g2p = {"two_fingers_vertical": 2, "three_fingers_vertical": 3, "four_fingers_vertical": 4}
    print(f"Running High-FPS ({args.target_fps} fps) Crop-to-Ref -> Crop-to-Hand CV benchmark on {len(selected)} bouts...")

    per_bout: list[dict[str, Any]] = []
    tot_gt = rec_any = rec_vert = rec_finger_any = rec_exact = 0
    kind_counts: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(prefix="rm_cv_full_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, r in enumerate(selected, start=1):
            mid = str(r["match_id"])
            tpl = str(r.get("hud_template") or "unknown")
            mp4 = tmp_dir / f"{mid}.mp4"
            t0 = time.perf_counter()
            if not _download_gcs(str(r["gcs_masked_uri"]), mp4):
                continue
            evs = scan_bout_fullfps(
                mp4,
                full_pose=full_pose,
                crop_pose=crop_pose,
                hand_lm=hand_lm,
                gest_rec=gest_rec,
                target_fps=args.target_fps,
                min_burst_sec=args.min_burst_sec,
            )
            elapsed = round(time.perf_counter() - t0, 1)
            mp4.unlink(missing_ok=True)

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
                    "latency_sec": elapsed,
                }
            )
            print(
                f"  [{idx:2d}/{len(selected)}] {tpl:20s} | {mid:36s} | "
                f"bursts={len(evs):2d} | any={b_any}/{len(gt_evs)} | vert={b_vert}/{len(gt_evs)} | "
                f"finger={b_fing}/{len(gt_evs)} | exact={b_exact}/{len(gt_evs)} | {elapsed:.1f}s"
            )

    summary = {
        "bouts": len(per_bout),
        "target_fps": args.target_fps,
        "min_burst_sec": args.min_burst_sec,
        "total_gt_point_events": tot_gt,
        "any_gesture_recall_pct": round(100.0 * rec_any / max(1, tot_gt), 1),
        "vertical_arm_recall_pct": round(100.0 * rec_vert / max(1, tot_gt), 1),
        "finger_detected_recall_pct": round(100.0 * rec_finger_any / max(1, tot_gt), 1),
        "exact_finger_pts_recall_pct": round(100.0 * rec_exact / max(1, tot_gt), 1),
        "mean_latency_sec": round(sum(b["latency_sec"] for b in per_bout) / max(1, len(per_bout)), 1),
        "api_cost_usd": 0.0,
        "kind_counts": dict(kind_counts),
        "per_bout": per_bout,
    }
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== HIGH-FPS CROP-TO-REF -> CROP-TO-HAND CV SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_bout"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
