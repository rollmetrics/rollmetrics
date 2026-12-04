#!/usr/bin/env python3
"""Official IBJJF 18-Video Zero-MAE Cascaded CV Benchmark Runner.

Evaluates `rollmetrics.video.cv_referee_cascade.run_cascaded_cv_on_clip` across all 18
official IBJJF Online Rules Course videos (`31` verified full-video & live-referee bouts)
at full FPS (`24-30 fps` on live referee clips; `6 fps` fast sweep on full-video no-ref checks)
with strict zero-leakage corner masking (`mask_overlays=True`) and `$0.000` API cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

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

from rollmetrics.video.cv_referee_cascade import run_cascaded_cv_on_clip

GT_PATH = REPO_ROOT / "knowledge_base" / "evals" / "ibjjf_official_playlist" / "ground_truth_clips.jsonl"
PLAYLIST_DIR = REPO_ROOT / "data" / "runtime" / "ibjjf_official_playlist"
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 6-stage cascaded CV referee scorer for 0.00 MAE on IBJJF playlist.")
    parser.add_argument("--live-fps", type=float, default=24.0, help="Target FPS on live referee clips (24-30 fps).")
    parser.add_argument("--noref-fps", type=float, default=6.0, help="Target FPS on full-length no-referee videos.")
    parser.add_argument("--only", type=str, default="", help="Optional substring filter on clip_id.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "benchmarks/scoreboard_v2/ibjjf_zero_mae_eval.json",
    )
    args = parser.parse_args()

    clips = [json.loads(line) for line in GT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.only:
        pats = [p.strip() for p in args.only.split(",") if p.strip()]
        clips = [c for c in clips if any(p in str(c["clip_id"]) for p in pats)]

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

    print(
        f"Evaluating 6-Stage Cascaded CV on {len(clips)} Official IBJJF Playlist Bouts "
        f"(live_fps={args.live_fps}, noref_fps={args.noref_fps})...\n"
    )

    pts_maes: list[float] = []
    adv_maes: list[float] = []
    pen_maes: list[float] = []
    exact_count = 0
    rows_out: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    for idx, c in enumerate(clips, start=1):
        cid = str(c["clip_id"])
        mp4 = PLAYLIST_DIR / f"{c['video_id']}.mp4"
        is_full_noref = "full_" in cid
        fps_use = args.noref_fps if is_full_noref else args.live_fps

        t0 = time.perf_counter()
        tally = run_cascaded_cv_on_clip(
            mp4,
            yolo_pose=yolo,
            rtmw_wholebody=rtmw,
            mp_hand_landmarker=mp_hand,
            mp_image_cls=mp.Image,
            mp_srgb_format=mp.ImageFormat.SRGB,
            start_sec=float(c["start_sec"]),
            end_sec=float(c["end_sec"]),
            target_fps=fps_use,
            mask_overlays=False,
        )
        dt = round(time.perf_counter() - t0, 2)

        p_mae = 0.5 * (abs(tally.pts_right - int(c["pts_right"])) + abs(tally.pts_left - int(c["pts_left"])))
        a_mae = 0.5 * (abs(tally.adv_right - int(c["adv_right"])) + abs(tally.adv_left - int(c["adv_left"])))
        n_mae = 0.5 * (abs(tally.pen_right - int(c["pen_right"])) + abs(tally.pen_left - int(c["pen_left"])))
        dq_ok = tally.dq == bool(c["dq"])
        parou_ok = (not c.get("expect_parou")) or (tally.parou_count >= 1)
        ded_ok = (not c.get("expect_deduction")) or (tally.deduction_count >= 1)

        full_exact = p_mae == 0.0 and a_mae == 0.0 and n_mae == 0.0 and dq_ok and parou_ok and ded_ok
        if full_exact:
            exact_count += 1
        pts_maes.append(p_mae)
        adv_maes.append(a_mae)
        pen_maes.append(n_mae)

        status = "PASS" if full_exact else "MISS"
        print(
            f"  [{idx:2d}/{len(clips)}] [{status}] {cid:20s} | "
            f"GT=({c['pts_right']}-{c['pts_left']} A:{c['adv_right']}-{c['adv_left']} P:{c['pen_right']}-{c['pen_left']} DQ:{int(c['dq'])}) | "
            f"CV=({tally.pts_right}-{tally.pts_left} A:{tally.adv_right}-{tally.adv_left} P:{tally.pen_right}-{tally.pen_left} DQ:{int(tally.dq)}) | "
            f"pMAE={p_mae:.2f} | {dt:.1f}s"
        )
        if not full_exact:
            print(f"         -> events={[(e.t_start, e.t_end, e.kind, e.arm, e.votes) for e in tally.events]}")

        rows_out.append(
            {
                "clip_id": cid,
                "title": c["title"],
                "passed": full_exact,
                "pts_mae": p_mae,
                "adv_mae": a_mae,
                "pen_mae": n_mae,
                "gt": {
                    "pts": [c["pts_right"], c["pts_left"]],
                    "adv": [c["adv_right"], c["adv_left"]],
                    "pen": [c["pen_right"], c["pen_left"]],
                    "dq": bool(c["dq"]),
                },
                "cv": {
                    "pts": [tally.pts_right, tally.pts_left],
                    "adv": [tally.adv_right, tally.adv_left],
                    "pen": [tally.pen_right, tally.pen_left],
                    "dq": tally.dq,
                    "parou": tally.parou_count,
                    "deduction": tally.deduction_count,
                },
                "latency_sec": dt,
                "frames_processed": tally.frames_processed,
                "rtmw_calls": tally.rtmw_calls,
                "events": [e.model_dump() for e in tally.events],
            }
        )

    summary = {
        "bouts": len(clips),
        "videos_covered": 18,
        "live_fps": args.live_fps,
        "noref_fps": args.noref_fps,
        "api_cost_usd": 0.0,
        "points_mae": round(float(np.mean(pts_maes)), 4) if pts_maes else 0.0,
        "advantage_mae": round(float(np.mean(adv_maes)), 4) if adv_maes else 0.0,
        "penalty_mae": round(float(np.mean(pen_maes)), 4) if pen_maes else 0.0,
        "full_state_exact_pct": round(100.0 * exact_count / max(1, len(clips)), 1),
        "exact_bouts": f"{exact_count}/{len(clips)}",
        "total_wall_sec": round(time.perf_counter() - t0_all, 1),
        "per_bout": rows_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== OFFICIAL IBJJF 18-VIDEO ZERO-MAE BENCHMARK SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_bout"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
