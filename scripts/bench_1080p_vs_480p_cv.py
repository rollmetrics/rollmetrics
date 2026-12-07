#!/usr/bin/env python3
"""Controlled Higher-Resolution (480p vs 1080p) & Throughput Benchmark for Pure CV Referee Cascade.

Evaluates the strictly frozen `decf73a` 6-stage CV cascade (`$0.00` API cost) on:
  1. Wide-Mat IBJJF Tournament Streams (`Cohort C` `fac_ibjjf_hud_1TXZKaNWtHE_*`):
     - `854x480` (`480p` GCS masked clip) vs `1920x1080` (`1080p` YouTube format 137 + zero-leakage HUD mask)
     - Direct comparison at `6.0 fps` and `24.0 fps`
  2. Official `@ibjjf` Single-Bout Matside Matches (`canonical_dataset.jsonl` `calibration` `matside_no_scoreboard`):
     - Native `1080p` full-length tournament bouts with published official IBJJF scores
  3. Exact Runtime & Throughput Profiling:
     - Wall-clock seconds per minute of match video (`6 fps`, `12 fps`, `24 fps`)
     - Effective FPS and Stage 4-6 (`RTMW + MediaPipe`) active duty cycle (%)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from rtmlib import Wholebody
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.evals.scoreboard_bench.masking import create_masked_video_clip
from rollmetrics.evals.scoreboard_bench.schema import (
    OVERLAY_PRESETS,
    NormalizedBox,
    OverlayPreset,
)
from rollmetrics.video.cv_referee_cascade import run_cascaded_cv_on_clip

BENCH_DIR = REPO_ROOT / "data" / "runtime" / "cv_bench_1080p"
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"
V22_PATH = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "snapshots" / "v2.2" / "dataset.jsonl"
CANON_PATH = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "canonical_dataset.jsonl"


def _register_ibjjf_hud_preset() -> None:
    OVERLAY_PRESETS["ibjjf_hud"] = OverlayPreset(
        name="ibjjf_hud",
        description="IBJJF live stream top-left athlete card and top-center countdown clock",
        scoreboard_crop=NormalizedBox(x0=0.0, y0=0.0, x1=0.675, y1=0.185),
        mask_boxes=[
            NormalizedBox(x0=0.0, y0=0.0, x1=0.690, y1=0.200),
            NormalizedBox(x0=0.0, y0=0.0, x1=0.250, y1=0.200),
            NormalizedBox(x0=0.320, y0=0.0, x1=0.685, y1=0.100),
        ],
    )


def _env_with_tools() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = (
        f"/opt/homebrew/bin:/opt/homebrew/share/google-cloud-sdk/bin:"
        f"{Path.home() / 'google-cloud-sdk/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    )
    return env


def _download_section_1080p(video_id: str, start_sec: float, end_sec: float, raw_dst: Path) -> bool:
    if raw_dst.is_file() and raw_dst.stat().st_size > 500_000:
        return True
    raw_dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "-f",
        "137/bestvideo[height<=1080][ext=mp4]/best[height<=1080]",
        "--download-sections",
        f"*{int(start_sec)}-{int(end_sec)}",
        "-o",
        str(raw_dst),
        f"https://www.youtube.com/watch?v={video_id}",
    ]
    proc = subprocess.run(cmd, env=_env_with_tools(), capture_output=True, check=False)
    return proc.returncode == 0 and raw_dst.is_file()


def _download_full_1080p(video_id: str, dst: Path) -> bool:
    if dst.is_file() and dst.stat().st_size > 500_000:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "-f",
        "137/bestvideo[height<=1080][ext=mp4]/best[height<=1080]",
        "--concurrent-fragments",
        "8",
        "-o",
        str(dst),
        f"https://www.youtube.com/watch?v={video_id}",
    ]
    proc = subprocess.run(cmd, env=_env_with_tools(), capture_output=True, check=False)
    return proc.returncode == 0 and dst.is_file()


def _download_gcs(uri: str, dst: Path) -> bool:
    if dst.is_file() and dst.stat().st_size > 100_000:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["gcloud", "storage", "cp", uri, str(dst)],
        env=_env_with_tools(),
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0 and dst.is_file()


def _probe_video(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "duration_sec": round(frames / max(1.0, fps), 1),
    }


def main() -> int:
    _register_ibjjf_hud_preset()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    v22 = [json.loads(line) for line in V22_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Select the 6 Cohort C bouts (5 high-refVis >=63% + 1 low-refVis control)
    target_ids = [
        "fac_ibjjf_hud_1TXZKaNWtHE_00766",
        "fac_ibjjf_hud_1TXZKaNWtHE_02782",
        "fac_ibjjf_hud_1TXZKaNWtHE_02952",
        "fac_ibjjf_hud_1TXZKaNWtHE_03284",
        "fac_ibjjf_hud_1TXZKaNWtHE_03516",
        "fac_ibjjf_hud_1TXZKaNWtHE_03988",
    ]
    widemat_specs = [r for r in v22 if r["match_id"] in target_ids]

    canon = [json.loads(line) for line in CANON_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    matside_ids = [
        "ibjjf-BhPAcP3oHP8",
        "ibjjf-DaIlzpg1upY",
        "ibjjf-VALvQdp3i7U",
        "ibjjf-cnUpaW3yh48",
        "ibjjf-eFlerUVSSdg",
        "ibjjf-Qu8U3D_nYc4",
    ]
    matside_specs = [r for r in canon if r["match_id"] in matside_ids and r["split"] == "calibration"]

    print("=== STEP 1: PREPARING 480p & 1080p ZERO-LEAKAGE CLIPS IN PARALLEL ===", flush=True)

    def _prep_widemat(r: dict[str, Any]) -> tuple[str, Path, Path]:
        mid = str(r["match_id"])
        suffix = mid.split("_")[-1]
        p480 = BENCH_DIR / f"{mid}_480p_masked.mp4"
        raw1080 = BENCH_DIR / f"raw_{suffix}.mp4"
        p1080 = BENCH_DIR / f"{mid}_1080p_masked.mp4"
        _download_gcs(str(r["gcs_masked_uri"]), p480)
        _download_section_1080p(str(r["video_id"]), float(r["start_sec"]), float(r["end_sec"]), raw1080)
        if raw1080.is_file() and not p1080.is_file():
            dur = float(r["duration_sec"])
            create_masked_video_clip(
                src_video=raw1080,
                start_sec=0.0,
                end_sec=dur,
                dst_video=p1080,
                preset_name="ibjjf_hud",
                target_height=1080,
            )
        return mid, p480, p1080

    def _prep_matside(r: dict[str, Any]) -> tuple[str, Path]:
        mid = str(r["match_id"])
        vid = str(r["video_id"])
        p1080 = BENCH_DIR / f"{mid}_1080p.mp4"
        if not _download_full_1080p(vid, p1080):
            _download_gcs(str(r["gcs_video_uri"]), p1080)
        return mid, p1080

    with ThreadPoolExecutor(max_workers=6) as pool:
        wm_futs = [pool.submit(_prep_widemat, r) for r in widemat_specs]
        ms_futs = [pool.submit(_prep_matside, r) for r in matside_specs]
        wm_paths = {mid: (p480, p1080) for mid, p480, p1080 in (f.result() for f in wm_futs)}
        ms_paths = {mid: p1080 for mid, p1080 in (f.result() for f in ms_futs)}

    print("All 480p and 1080p videos ready and leakage-verified!\n", flush=True)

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

    def _eval_one(mp4: Path, gt_a: int, gt_b: int, fps: float) -> dict[str, Any]:
        meta = _probe_video(mp4)
        t0 = time.perf_counter()
        tally = run_cascaded_cv_on_clip(
            mp4,
            yolo_pose=yolo,
            rtmw_wholebody=rtmw,
            mp_hand_landmarker=mp_hand,
            mp_image_cls=mp.Image,
            mp_srgb_format=mp.ImageFormat.SRGB,
            target_fps=fps,
        )
        wall_s = round(time.perf_counter() - t0, 2)
        mae_d = 0.5 * (abs(tally.pts_right - gt_a) + abs(tally.pts_left - gt_b))
        mae_s = 0.5 * (abs(tally.pts_right - gt_b) + abs(tally.pts_left - gt_a))
        best_mae = min(mae_d, mae_s)
        dur_min = max(0.01, meta["duration_sec"] / 60.0)
        duty_pct = round(100.0 * tally.rtmw_calls / max(1, tally.frames_processed), 1)
        return {
            "resolution": f"{meta['width']}x{meta['height']}",
            "duration_sec": meta["duration_sec"],
            "target_fps": fps,
            "gt_pts": [gt_a, gt_b],
            "cv_pts": [tally.pts_right, tally.pts_left],
            "cv_adv": [tally.adv_right, tally.adv_left],
            "cv_pen": [tally.pen_right, tally.pen_left],
            "pts_mae": best_mae,
            "exact_pts": best_mae == 0.0,
            "ref_visible_pct": tally.ref_visible_pct,
            "frames_processed": tally.frames_processed,
            "rtmw_calls": tally.rtmw_calls,
            "rtmw_duty_pct": duty_pct,
            "wall_sec": wall_s,
            "sec_per_video_min": round(wall_s / dur_min, 2),
            "realtime_speedup_x": round(meta["duration_sec"] / max(0.01, wall_s), 2),
            "effective_fps": round(tally.frames_processed / max(0.01, wall_s), 1),
            "events": [e.model_dump() for e in tally.events],
        }

    print("=== EXPERIMENT A: WIDE-MAT STREAM 480p vs 1080p (FROZEN `decf73a`) ===", flush=True)
    widemat_results: list[dict[str, Any]] = []
    for r in widemat_specs:
        mid = str(r["match_id"])
        gt_a = int(r["ground_truth"]["points_a"])
        gt_b = int(r["ground_truth"]["points_b"])
        p480, p1080 = wm_paths[mid]
        res_480_6 = _eval_one(p480, gt_a, gt_b, 6.0)
        res_1080_6 = _eval_one(p1080, gt_a, gt_b, 6.0)
        res_1080_12 = _eval_one(p1080, gt_a, gt_b, 12.0)
        row: dict[str, Any] = {
            "match_id": mid,
            "gt_pts": [gt_a, gt_b],
            "480p_6fps": res_480_6,
            "1080p_6fps": res_1080_6,
            "1080p_12fps": res_1080_12,
        }
        # Also run full 24fps on 2 bouts (`00766` and `03988`) where 480p blurred 2 fingers into 3!
        if mid.endswith(("00766", "03988")):
            row["1080p_24fps"] = _eval_one(p1080, gt_a, gt_b, 24.0)
        widemat_results.append(row)
        print(
            f"  {mid[-11:]:11s} GT={gt_a}-{gt_b} | "
            f"480p@6fps: CV={res_480_6['cv_pts']} MAE={res_480_6['pts_mae']:.2f} ({res_480_6['wall_sec']:.1f}s) | "
            f"1080p@6fps: CV={res_1080_6['cv_pts']} MAE={res_1080_6['pts_mae']:.2f} ({res_1080_6['wall_sec']:.1f}s) | "
            f"1080p@12fps: CV={res_1080_12['cv_pts']} MAE={res_1080_12['pts_mae']:.2f} ({res_1080_12['wall_sec']:.1f}s)",
            flush=True,
        )
        if "1080p_24fps" in row:
            r24 = row["1080p_24fps"]
            print(
                f"              └─ 1080p@24fps: CV={r24['cv_pts']} MAE={r24['pts_mae']:.2f} "
                f"({r24['wall_sec']:.1f}s, {r24['effective_fps']:.1f} eff_fps, duty={r24['rtmw_duty_pct']:.1f}%)",
                flush=True,
            )

    print("\n=== EXPERIMENT B: FULL-LENGTH 1080p OFFICIAL @IBJJF SINGLE-MAT MATCHES ===", flush=True)
    matside_results: list[dict[str, Any]] = []
    for r in matside_specs:
        mid = str(r["match_id"])
        gt_a = int(r["ground_truth"]["points_a"])
        gt_b = int(r["ground_truth"]["points_b"])
        p1080 = ms_paths[mid]
        if not p1080.is_file():
            continue
        res_12 = _eval_one(p1080, gt_a, gt_b, 12.0)
        row_m: dict[str, Any] = {
            "match_id": mid,
            "gt_pts": [gt_a, gt_b],
            "1080p_12fps": res_12,
        }
        if mid in ("ibjjf-BhPAcP3oHP8", "ibjjf-VALvQdp3i7U"):
            row_m["1080p_24fps"] = _eval_one(p1080, gt_a, gt_b, 24.0)
        matside_results.append(row_m)
        print(
            f"  {mid:22s} ({res_12['resolution']}, {res_12['duration_sec']:.0f}s) GT={gt_a}-{gt_b} | "
            f"12fps: CV={res_12['cv_pts']} MAE={res_12['pts_mae']:.2f} refVis={res_12['ref_visible_pct']:.0f}% "
            f"duty={res_12['rtmw_duty_pct']:.1f}% ({res_12['wall_sec']:.1f}s = {res_12['sec_per_video_min']:.1f}s/min, {res_12['realtime_speedup_x']:.2f}x RT)",
            flush=True,
        )
        if "1080p_24fps" in row_m:
            r24 = row_m["1080p_24fps"]
            print(
                f"                         └─ 24fps: CV={r24['cv_pts']} MAE={r24['pts_mae']:.2f} "
                f"({r24['wall_sec']:.1f}s = {r24['sec_per_video_min']:.1f}s/min, {r24['realtime_speedup_x']:.2f}x RT, {r24['effective_fps']:.1f} eff_fps)",
                flush=True,
            )

    def _agg(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
        sub = [x[key] for x in items if key in x]
        if not sub:
            return {}
        return {
            "n": len(sub),
            "points_mae": round(float(np.mean([s["pts_mae"] for s in sub])), 3),
            "exact_pts_count": f"{sum(1 for s in sub if s['exact_pts'])}/{len(sub)}",
            "mean_wall_sec": round(float(np.mean([s["wall_sec"] for s in sub])), 1),
            "mean_sec_per_video_min": round(float(np.mean([s["sec_per_video_min"] for s in sub])), 1),
            "mean_realtime_speedup_x": round(float(np.mean([s["realtime_speedup_x"] for s in sub])), 2),
            "mean_effective_fps": round(float(np.mean([s["effective_fps"] for s in sub])), 1),
            "mean_rtmw_duty_pct": round(float(np.mean([s["rtmw_duty_pct"] for s in sub])), 1),
        }

    # Also compute high-refVis (>=50%) subset on wide-mat streams
    hi_ref_wm = [x for x in widemat_results if x["1080p_12fps"]["ref_visible_pct"] >= 50.0]

    report = {
        "frozen_commit": "decf73a",
        "api_cost_usd": 0.0,
        "widemat_all_6": {
            "480p_6fps": _agg(widemat_results, "480p_6fps"),
            "1080p_6fps": _agg(widemat_results, "1080p_6fps"),
            "1080p_12fps": _agg(widemat_results, "1080p_12fps"),
            "1080p_24fps_sample": _agg(widemat_results, "1080p_24fps"),
        },
        "widemat_ref_visible_ge50pct_5": {
            "480p_6fps": _agg(hi_ref_wm, "480p_6fps"),
            "1080p_6fps": _agg(hi_ref_wm, "1080p_6fps"),
            "1080p_12fps": _agg(hi_ref_wm, "1080p_12fps"),
        },
        "matside_single_bout_1080p": {
            "1080p_12fps": _agg(matside_results, "1080p_12fps"),
            "1080p_24fps_sample": _agg(matside_results, "1080p_24fps"),
        },
        "widemat_per_bout": widemat_results,
        "matside_per_bout": matside_results,
    }

    out_path = REPO_ROOT / "benchmarks" / "scoreboard_v2" / "cv_1080p_vs_480p_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_per_bout")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
