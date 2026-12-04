#!/usr/bin/env python3
"""Local Apple Silicon (M3) GPU/CPU Pipelined Batch Runner for the 6-Stage CV Cascade.

Decouples GPU and CPU stages to avoid Apple MPS contention:
  - Main process (1 MPS GPU producer): downloads clips (prefetched in threads) and runs
    Stage 1-3 (`YOLO11s-Pose` + referee isolation + arm prefilter) with 2-Pass Coarse-to-Fine
    (`2.0 fps` scout -> `24.0 fps` candidate windows) to produce cropped referee frames.
  - Worker pool (`--cpu-workers 4` CPU consumers): each process loads `RTMW-l` (ONNX CPU)
    + `MediaPipe HandLandmarker` once and executes Stage 4-6 + IBJJF temporal tallying in parallel.

Outputs idempotent per-bout JSON shards compatible with `rollmetrics.video.cv_batch_job`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.cv_batch_job import (
    aggregate_shard_results,
    evaluate_bout_result,
    load_split_bouts,
)
from rollmetrics.video.cv_referee_cascade import (
    CascadedRefEvent,
    _iter_cv2_windows,
    _laplacian_var_bgr,
    _resize_bgr,
    classify_hand_ibjjf,
    crop_referee_for_wholebody,
    extract_wristband_patch_rgb,
    extract_zoomed_hand_rgb,
    filter_and_tally_ibjjf_events,
    is_graphic_slide_frame,
    is_referee_arm_active,
    isolate_center_referee_coco17,
    normalize_hand_21_px,
    scout_active_referee_windows,
)
from rollmetrics.video.ref_gesture_detector import (
    RefGestureKind,
    classify_ref_arm_posture,
    detect_green_yellow_wristband_hsv,
)

# Per-CPU-worker globals initialized once per process
_W_RTMW: Any = None
_W_MP_HAND: Any = None
_W_MP_IMG: Any = None
_W_MP_SRGB: Any = None


def _init_cpu_worker(model_dir_str: str) -> None:
    global _W_RTMW, _W_MP_HAND, _W_MP_IMG, _W_MP_SRGB
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from rtmlib import Wholebody

    model_dir = Path(model_dir_str)
    _W_RTMW = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    _W_MP_HAND = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_dir / "mediapipe" / "hand_landmarker.task")
            ),
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
        )
    )
    _W_MP_IMG = mp.Image
    _W_MP_SRGB = mp.ImageFormat.SRGB


def _cpu_score_bout_crops(payload: dict[str, Any]) -> dict[str, Any]:
    """CPU worker entrypoint: runs Stage 4-6 (`RTMW + MediaPipe + Temporal Filter`) on GPU-extracted crops."""
    t0 = time.perf_counter()
    row = payload["row"]
    crops: list[tuple[float, np.ndarray, list[float], bool]] = payload["crops"]
    scout_frames: int = payload["scout_frames"]
    scout_ref_visible: int = payload["scout_ref_visible"]
    pass2_frames: int = payload["pass2_frames"]
    gpu_sec: float = payload["gpu_sec"]
    target_fps: float = payload["target_fps"]
    min_burst_sec: float = payload["min_burst_sec"]

    raw_events: list[CascadedRefEvent] = []
    wb_votes: Counter[str] = Counter()
    rtmw_calls = 0

    active_posture: str | None = None
    active_arm = "none"
    burst_start = 0.0
    burst_end = 0.0
    burst_samples: list[dict[str, Any]] = []

    def _flush() -> None:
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
            cands = burst_samples
            if len(cands) >= 6:
                t_head = max(1, int(len(cands) * 0.20))
                t_tail = max(1, int(len(cands) * 0.15))
                cands = cands[t_head : len(cands) - t_tail]
            for s in sorted(cands, key=lambda x: x["sharp"], reverse=True)[:9]:
                arm = s["arm"]
                if arm not in ("left", "right"):
                    continue
                hcrop = extract_zoomed_hand_rgb(s["rcrop"], s["kp133"], arm)
                mp_ok = False
                if hcrop is not None:
                    mp_res = _W_MP_HAND.detect(_W_MP_IMG(image_format=_W_MP_SRGB, data=hcrop))
                    if mp_res.hand_landmarks:
                        gk, _ = classify_hand_ibjjf(mp_res.hand_landmarks[0])
                        if gk != "none":
                            votes[gk] += 1
                            mp_ok = True
                if not mp_ok:
                    hs, he = (112, 133) if arm == "right" else (91, 112)
                    if float(np.mean(s["sc133"][hs:he])) >= 0.42:
                        gk, _ = classify_hand_ibjjf(normalize_hand_21_px(s["kp133"][hs:he]))
                        if gk != "none":
                            votes[gk] += 1
                wpatch = extract_wristband_patch_rgb(s["rcrop"], s["kp133"], arm)
                if wpatch is not None and detect_green_yellow_wristband_hsv(wpatch).has_green_yellow_wristband:
                    wb_hit = True
                    wb_votes[arm] += 1
            kind = votes.most_common(1)[0][0] if votes else "vertical_arm_uncounted"
        elif active_posture == "horizontal_both":
            kind = RefGestureKind.PAROU_STOP.value
        elif active_posture.startswith("horizontal_"):
            mean_ang = float(np.mean([s["arm_angle"] for s in burst_samples])) if burst_samples else 0.0
            kind = (
                RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value
                if -25.0 <= mean_ang <= 25.0
                else "vertical_arm_uncounted"
            )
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

    for ts, rcrop, local_bbox, arm_active in crops:
        if active_posture is None and not arm_active:
            continue
        k_all, s_all = _W_RTMW.pose_model(rcrop, bboxes=[local_bbox])
        rtmw_calls += 1
        if len(k_all) == 0:
            continue
        kp133, sc133 = k_all[0], s_all[0]
        ch, cw = rcrop.shape[:2]
        post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
        if post.posture in ("neutral", "occluded"):
            if active_posture is not None and (ts - burst_end) > 0.35:
                _flush()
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
            _flush()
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
                    "rcrop": rcrop,
                    "kp133": kp133,
                    "sc133": sc133,
                    "arm": post.signaling_arm,
                    "arm_angle": arm_ang,
                }
            )
    _flush()

    wb_arm = wb_votes.most_common(1)[0][0] if wb_votes else "right"
    vis_pct = 100.0 * scout_ref_visible / max(1, scout_frames)
    tally = filter_and_tally_ibjjf_events(
        raw_events,
        wristband_arm_observed=wb_arm,
        ref_visible_pct=vis_pct,
        frames_processed=scout_frames + pass2_frames,
        rtmw_calls=rtmw_calls,
    )
    cpu_sec = time.perf_counter() - t0
    return evaluate_bout_result(
        row,
        tally,
        wall_sec=gpu_sec + cpu_sec,
        target_fps=target_fps,
        coarse_to_fine=True,
    )


def _gpu_extract_candidate_crops(
    video_path: Path,
    *,
    yolo_pose: Any,
    device: str,
    scout_fps: float,
    target_fps: float,
    batch_size: int = 16,
) -> tuple[list[tuple[float, np.ndarray, list[float], bool]], int, int, int]:
    """Runs Pass 1 (`2 fps`) + Pass 2 (`24 fps` windows) on MPS GPU, returning cropped referee frames."""
    windows, scout_frames, scout_ref_visible = scout_active_referee_windows(
        video_path,
        yolo_pose=yolo_pose,
        scout_fps=scout_fps,
        batch_size=batch_size,
        device=device,
    )
    if not windows:
        return [], scout_frames, scout_ref_visible, 0

    crops: list[tuple[float, np.ndarray, list[float], bool]] = []
    prev_center: tuple[float, float] | None = None
    prev_thumb: np.ndarray | None = None
    pass2_frames = 0
    b_frames: list[np.ndarray] = []
    b_ts: list[float] = []

    def _run_batch() -> None:
        nonlocal prev_center, prev_thumb, pass2_frames
        if not b_frames:
            return
        y_res = yolo_pose.predict(b_frames, device=device, imgsz=640, conf=0.30, verbose=False)
        pass2_frames += len(b_frames)
        for f_bgr, ts, yr in zip(b_frames, b_ts, y_res, strict=False):
            thumb = _resize_bgr(f_bgr, 160, 90)
            if (
                prev_thumb is not None
                and float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32)))) > 26.0
            ):
                prev_center = None
            prev_thumb = thumb
            if is_graphic_slide_frame(thumb):
                prev_center = None
                continue
            h, w = f_bgr.shape[:2]
            if yr.boxes is None or yr.keypoints is None or len(yr.boxes) == 0:
                continue
            picked = isolate_center_referee_coco17(
                yr.boxes.xyxy.cpu().numpy(),
                yr.keypoints.xy.cpu().numpy(),
                yr.keypoints.conf.cpu().numpy(),
                w,
                h,
                prev_center=prev_center,
                frame_bgr=f_bgr,
                boxes_conf=yr.boxes.conf.cpu().numpy() if yr.boxes.conf is not None else None,
            )
            if picked is None:
                continue
            _, rbox, kp17 = picked
            rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
            prev_center = (
                (rcx, rcy)
                if prev_center is None
                else (0.72 * prev_center[0] + 0.28 * rcx, 0.72 * prev_center[1] + 0.28 * rcy)
            )
            rcrop, _, local_bbox = crop_referee_for_wholebody(f_bgr, rbox)
            crops.append((ts, rcrop, local_bbox, is_referee_arm_active(kp17)))
        b_frames.clear()
        b_ts.clear()

    for ts, f_raw in _iter_cv2_windows(video_path, windows, target_fps):
        b_frames.append(f_raw)
        b_ts.append(ts)
        if len(b_frames) >= batch_size:
            _run_batch()
    _run_batch()
    return crops, scout_frames, scout_ref_visible, pass2_frames


def _prefetch_video(row: dict[str, Any], tmp_dir: Path) -> tuple[dict[str, Any], Path | None, bool]:
    mid = str(row["match_id"])
    uri = str(row.get("gcs_masked_uri") or row.get("gcs_video_uri") or "")
    if not uri:
        return row, None, False
    if not uri.startswith("gs://"):
        p = Path(uri)
        return row, (p if p.is_file() else None), False
    dst = tmp_dir / f"{mid}.mp4"
    env = dict(os.environ)
    env["PATH"] = (
        f"/opt/homebrew/bin:/opt/homebrew/share/google-cloud-sdk/bin:"
        f"{Path.home() / 'google-cloud-sdk/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    )
    proc = subprocess.run(["gcloud", "storage", "cp", uri, str(dst)], env=env, capture_output=True, check=False)
    return row, (dst if proc.returncode == 0 and dst.is_file() else None), True


def main() -> int:
    parser = argparse.ArgumentParser(description="Local M3 GPU/CPU Pipelined CV Batch Runner")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--split", type=str, default="calibration")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "data" / "runtime" / "models")
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--target-fps", type=float, default=24.0)
    parser.add_argument("--scout-fps", type=float, default=2.0)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--hud", type=str, default="")
    parser.add_argument("--max-bouts", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    args.output_dir.mkdir(parents=True, exist_ok=True)
    huds = {h.strip() for h in args.hud.split(",") if h.strip()} or None
    bouts = load_split_bouts(
        args.dataset,
        splits_path=args.splits,
        split_name=args.split,
        hud_templates=huds,
        max_bouts=args.max_bouts,
    )
    yolo = YOLO(str(args.model_dir / "yolo11s-pose.pt"))

    pending: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    for r in bouts:
        shard_p = args.output_dir / f"{r['match_id']}.json"
        if not args.no_resume and shard_p.is_file():
            completed.append(json.loads(shard_p.read_text(encoding="utf-8")))
        else:
            pending.append(r)

    print(
        f"[local_pipeline] total={len(bouts)}, resumed={len(completed)}, pending={len(pending)}, "
        f"device={args.device}, cpu_workers={args.cpu_workers}",
        flush=True,
    )
    t_wall0 = time.perf_counter()

    with (
        tempfile.TemporaryDirectory(prefix="rm_local_cv_") as tmp_s,
        ThreadPoolExecutor(max_workers=4) as dl_pool,
        ProcessPoolExecutor(
            max_workers=max(1, args.cpu_workers),
            initializer=_init_cpu_worker,
            initargs=(str(args.model_dir),),
        ) as cpu_pool,
    ):
        tmp_dir = Path(tmp_s)
        dl_futs = [dl_pool.submit(_prefetch_video, r, tmp_dir) for r in pending]
        cpu_futs: list[tuple[str, Future[dict[str, Any]]]] = []

        for dfut in dl_futs:
            row, mp4_path, is_tmp = dfut.result()
            mid = str(row["match_id"])
            if mp4_path is None:
                continue
            tg0 = time.perf_counter()
            crops, s_frames, s_vis, p2_frames = _gpu_extract_candidate_crops(
                mp4_path,
                yolo_pose=yolo,
                device=args.device,
                scout_fps=args.scout_fps,
                target_fps=args.target_fps,
            )
            gpu_sec = time.perf_counter() - tg0
            if is_tmp:
                mp4_path.unlink(missing_ok=True)
            fut = cpu_pool.submit(
                _cpu_score_bout_crops,
                {
                    "row": row,
                    "crops": crops,
                    "scout_frames": s_frames,
                    "scout_ref_visible": s_vis,
                    "pass2_frames": p2_frames,
                    "gpu_sec": gpu_sec,
                    "target_fps": args.target_fps,
                    "min_burst_sec": 0.35,
                },
            )
            cpu_futs.append((mid, fut))

        for mid, cfut in cpu_futs:
            rec = cfut.result()
            completed.append(rec)
            (args.output_dir / f"{mid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            print(
                f"  [done] {mid:32s} | GT={rec['gt_pts']} CV={rec['cv_pts']} "
                f"MAE={rec['pts_mae_best_side']} refVis={rec['ref_visible_pct']}% | {rec['wall_sec']}s",
                flush=True,
            )

    summary = aggregate_shard_results(completed)
    summary["wall_clock_sec"] = round(time.perf_counter() - t_wall0, 1)
    summary_p = args.output_dir / "_summary.json"
    summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
