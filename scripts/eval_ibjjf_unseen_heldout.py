#!/usr/bin/env python3
"""Zero-Tuning Out-of-Sample Generalization Evaluation on Unseen @ibjjf Videos.

Runs the STRICTLY FROZEN `decf73a` `cv_referee_cascade.run_cascaded_cv_on_clip`
(zero hyperparameter or code changes) across 3 unseen @ibjjf cohorts:
  Cohort A (8 clips): Unseen older/other @ibjjf Rules, 2021 Severe Foul (white slides),
                      2025 First Tournament venue guide, & 2012 Muzio De Angelis lecture.
  Cohort B (4 clips): Brand-new 2026 @ibjjf 1080p Open matside uploads (Toronto Open Gi,
                      Balneario Camboriu Open Gi & Black-Gi, and No-Gi black rashguards).
  Cohort C (10 bouts): Full-length unseen @ibjjf `ibjjf_hud` wide-mat stream bouts (480p)
                       with exact verified scoreboard ground truth.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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

UNSEEN_DIR = REPO_ROOT / "data" / "runtime" / "ibjjf_unseen_heldout"
V22_PATH = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "snapshots" / "v2.2" / "dataset.jsonl"
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"

# Pre-registered ground truth locked BEFORE running frozen `decf73a` CV
COHORT_A_CLIPS: list[dict[str, Any]] = [
    {"id": "unseen_tut_fqKb6_pen1", "cohort": "A_unseen_ibjjf_tutorials", "video": "fqKb6EZw6f0.mp4", "start": 126.0, "end": 138.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 1, "dq": False, "fps": 24.0},
    {"id": "unseen_tut_fqKb6_pen2", "cohort": "A_unseen_ibjjf_tutorials", "video": "fqKb6EZw6f0.mp4", "start": 209.0, "end": 220.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 1, "pen_l": 0, "dq": False, "fps": 24.0},
    {"id": "unseen_tut_nTT_dq1", "cohort": "A_unseen_ibjjf_tutorials", "video": "nTT-OrtbOwU.mp4", "start": 35.0, "end": 50.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": True, "fps": 24.0},
    {"id": "unseen_tut_nTT_reap_dq", "cohort": "A_unseen_ibjjf_tutorials", "video": "nTT-OrtbOwU.mp4", "start": 310.0, "end": 325.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": True, "fps": 24.0},
    {"id": "unseen_tut_nTT_whiteslides", "cohort": "A_unseen_ibjjf_tutorials", "video": "nTT-OrtbOwU.mp4", "start": 252.0, "end": 280.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "fps": 6.0},
    {"id": "unseen_tut_nTT_nogi_legal", "cohort": "A_unseen_ibjjf_tutorials", "video": "nTT-OrtbOwU.mp4", "start": 210.0, "end": 222.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "fps": 24.0},
    {"id": "unseen_venue_OwuW9_full", "cohort": "A_unseen_ibjjf_tutorials", "video": "OwuW9LwB4EM.mp4", "start": 0.0, "end": 115.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "fps": 6.0},
    {"id": "unseen_2012_muzio_full", "cohort": "A_unseen_ibjjf_tutorials", "video": "jPsAKF5YQCs.mp4", "start": 0.0, "end": 96.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "fps": 6.0},
]

COHORT_B_CLIPS: list[dict[str, Any]] = [
    {"id": "open26_BC_gi_oob_parou", "cohort": "B_open2026_1080p_live", "video": "ULftHMZ48VY.mp4", "start": 168.0, "end": 177.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "expect_parou": True, "fps": 24.0},
    {"id": "open26_BC_blackgi_parou", "cohort": "B_open2026_1080p_live", "video": "sCI6b3YnWK4.mp4", "start": 157.0, "end": 165.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "expect_parou": True, "fps": 24.0},
    {"id": "open26_TOR_gi_scramble", "cohort": "B_open2026_1080p_live", "video": "22GlU4Wtr1o.mp4", "start": 135.0, "end": 165.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "fps": 12.0},
    {"id": "open26_BC_nogi_standup", "cohort": "B_open2026_1080p_live", "video": "a2olyRv5XBw.mp4", "start": 70.0, "end": 105.0, "pts_r": 0, "pts_l": 0, "adv_r": 0, "adv_l": 0, "pen_r": 0, "pen_l": 0, "dq": False, "fps": 12.0},
]


def _download_gcs(uri: str, dest: Path) -> bool:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:/opt/homebrew/share/google-cloud-sdk/bin:{Path.home() / 'google-cloud-sdk/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    proc = subprocess.run(["gcloud", "storage", "cp", uri, str(dest)], capture_output=True, check=False, env=env)
    return proc.returncode == 0 and dest.is_file()


def main() -> int:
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

    all_rows: list[dict[str, Any]] = []

    print("=== RUNNING FROZEN `decf73a` ZERO-TUNING HELDOUT GENERALIZATION TEST ===\n")
    for spec in COHORT_A_CLIPS + COHORT_B_CLIPS:
        mp4 = UNSEEN_DIR / spec["video"]
        t0 = time.perf_counter()
        tally = run_cascaded_cv_on_clip(
            mp4,
            yolo_pose=yolo,
            rtmw_wholebody=rtmw,
            mp_hand_landmarker=mp_hand,
            mp_image_cls=mp.Image,
            mp_srgb_format=mp.ImageFormat.SRGB,
            start_sec=float(spec["start"]),
            end_sec=float(spec["end"]),
            target_fps=float(spec["fps"]),
        )
        dt = round(time.perf_counter() - t0, 1)
        p_mae = 0.5 * (abs(tally.pts_right - spec["pts_r"]) + abs(tally.pts_left - spec["pts_l"]))
        a_mae = 0.5 * (abs(tally.adv_right - spec["adv_r"]) + abs(tally.adv_left - spec["adv_l"]))
        n_mae = 0.5 * (abs(tally.pen_right - spec["pen_r"]) + abs(tally.pen_left - spec["pen_l"]))
        dq_ok = tally.dq == spec["dq"]
        parou_ok = (not spec.get("expect_parou")) or (tally.parou_count >= 1)
        exact = p_mae == 0.0 and a_mae == 0.0 and n_mae == 0.0 and dq_ok and parou_ok

        print(
            f"  [{'PASS' if exact else 'DIFF'}] {spec['id']:28s} | "
            f"GT=({spec['pts_r']}-{spec['pts_l']} A:{spec['adv_r']}-{spec['adv_l']} P:{spec['pen_r']}-{spec['pen_l']} DQ:{int(spec['dq'])}) | "
            f"CV=({tally.pts_right}-{tally.pts_left} A:{tally.adv_right}-{tally.adv_left} P:{tally.pen_right}-{tally.pen_left} DQ:{int(tally.dq)} parou:{tally.parou_count}) | "
            f"pMAE={p_mae:.2f} | {dt:.1f}s"
        )
        if not exact:
            print(f"         -> events={[(e.t_start, e.t_end, e.kind, e.arm) for e in tally.events]}")
        all_rows.append(
            {
                "id": spec["id"],
                "cohort": spec["cohort"],
                "exact": exact,
                "pts_mae_best_side": p_mae,
                "adv_mae": a_mae,
                "pen_mae": n_mae,
                "dq_ok": dq_ok,
                "gt_pts": [spec["pts_r"], spec["pts_l"]],
                "cv_pts": [tally.pts_right, tally.pts_left],
                "events": [e.model_dump() for e in tally.events],
                "latency_sec": dt,
            }
        )

    # Cohort C: 8 unseen full-length @ibjjf `ibjjf_hud` wide-mat stream bouts (480p)
    v22 = [
        json.loads(line)
        for line in V22_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ibjjf_bouts = [r for r in v22 if r.get("hud_template") == "ibjjf_hud" and r.get("gcs_masked_uri")][:8]
    with tempfile.TemporaryDirectory(prefix="rm_unseen_c_") as tmp_s:
        tmp_d = Path(tmp_s)
        for r in ibjjf_bouts:
            mid = str(r["match_id"])
            mp4 = tmp_d / f"{mid}.mp4"
            if not _download_gcs(str(r["gcs_masked_uri"]), mp4):
                continue
            t0 = time.perf_counter()
            tally = run_cascaded_cv_on_clip(
                mp4,
                yolo_pose=yolo,
                rtmw_wholebody=rtmw,
                mp_hand_landmarker=mp_hand,
                mp_image_cls=mp.Image,
                mp_srgb_format=mp.ImageFormat.SRGB,
                target_fps=6.0,
            )
            dt = round(time.perf_counter() - t0, 1)
            mp4.unlink(missing_ok=True)
            gt_a = int(r["ground_truth"]["points_a"])
            gt_b = int(r["ground_truth"]["points_b"])
            mae_d = 0.5 * (abs(tally.pts_right - gt_a) + abs(tally.pts_left - gt_b))
            mae_s = 0.5 * (abs(tally.pts_right - gt_b) + abs(tally.pts_left - gt_a))
            p_mae = min(mae_d, mae_s)
            exact = p_mae == 0.0
            print(
                f"  [{'PASS' if exact else 'DIFF'}] {mid:28s} | "
                f"GT=({gt_a}-{gt_b}) | CV(R-L)=({tally.pts_right}-{tally.pts_left}) | "
                f"best_pMAE={p_mae:.2f} | refVis={tally.ref_visible_pct:.0f}% | {dt:.1f}s"
            )
            all_rows.append(
                {
                    "id": mid,
                    "cohort": "C_ibjjf_widemat_480p_streams",
                    "exact": exact,
                    "pts_mae_best_side": p_mae,
                    "gt_pts": [gt_a, gt_b],
                    "cv_pts": [tally.pts_right, tally.pts_left],
                    "ref_visible_pct": tally.ref_visible_pct,
                    "latency_sec": dt,
                }
            )

    by_cohort: dict[str, Any] = {}
    for coh in sorted({x["cohort"] for x in all_rows}):
        sub = [x for x in all_rows if x["cohort"] == coh]
        by_cohort[coh] = {
            "n": len(sub),
            "points_mae": round(float(np.mean([x["pts_mae_best_side"] for x in sub])), 3),
            "exact_pct": round(100.0 * sum(1 for x in sub if x["exact"]) / len(sub), 1),
            "exact_count": f"{sum(1 for x in sub if x['exact'])}/{len(sub)}",
        }

    summary = {
        "frozen_commit": "decf73a",
        "tuning_applied": False,
        "total_unseen_bouts": len(all_rows),
        "by_cohort": by_cohort,
        "per_item": all_rows,
    }
    out_p = REPO_ROOT / "benchmarks" / "scoreboard_v2" / "ibjjf_unseen_heldout_generalization.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== UNSEEN @IBJJF GENERALIZATION SUMMARY (FROZEN `decf73a`) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_item"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
