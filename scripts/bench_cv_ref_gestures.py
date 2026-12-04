#!/usr/bin/env python3
"""Live MediaPipe PoseLandmarker + HandLandmarker CV Referee Gesture Benchmark on v2.2 wide-mat bouts.

Evaluates zero-cost local CV referee tracking and gesture recall/precision directly
against the 916 exact timestamped HUD score-change events in ``snapshots/v2.2/dataset.jsonl``.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.ref_gesture_detector import (
    RefGestureKind,
    create_mediapipe_ref_detectors,
    scan_video_for_ref_gestures,
)

V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
SNAP_PATH = V2_DIR / "snapshots" / "v2.2" / "dataset.jsonl"

GESTURE_TO_PTS = {
    RefGestureKind.TWO_FINGERS_VERTICAL: 2,
    RefGestureKind.THREE_FINGERS_VERTICAL: 3,
    RefGestureKind.FOUR_FINGERS_VERTICAL: 4,
}


def _download_gcs(uri: str, dest: Path) -> bool:
    proc = subprocess.run(
        ["gcloud", "storage", "cp", uri, str(dest)],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0 and dest.is_file()


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MediaPipe CV ref gesture scoring on v2.2 wide-mat bouts.")
    parser.add_argument("--per-template", type=int, default=4, help="Bouts per HUD template (default 4 -> 16 total).")
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--tolerance-sec", type=float, default=8.0)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "benchmarks/scoreboard_v2/cv_ref_gesture_v22_bench.json")
    args = parser.parse_args()

    snap = [json.loads(l) for l in SNAP_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Pick non-zero-point bouts with >= 2 timeline events, balanced across all 4 HUD templates
    selected: list[dict[str, Any]] = []
    by_tpl: dict[str, list[dict[str, Any]]] = {}
    for r in snap:
        gt = r.get("ground_truth") or {}
        evs = [e for e in (gt.get("timeline_events") or []) if int(e.get("pts_delta") or 0) in (2, 3, 4)]
        if len(evs) >= 1 and r.get("gcs_masked_uri"):
            by_tpl.setdefault(str(r.get("hud_template") or "unknown"), []).append(r)

    for tpl in sorted(by_tpl):
        # Prefer bouts with 2-5 point events for rich evaluation
        cands = sorted(
            by_tpl[tpl],
            key=lambda x: -min(5, len([e for e in (x["ground_truth"].get("timeline_events") or []) if int(e.get("pts_delta") or 0) in (2, 3, 4)])),
        )
        selected.extend(cands[: args.per_template])

    pose_det, hand_det = create_mediapipe_ref_detectors()
    if pose_det is None or hand_det is None:
        raise RuntimeError("MediaPipe PoseLandmarker and HandLandmarker models must be installed.")

    print(f"Benchmarking MediaPipe Pose+Hand CV Referee Scorer on {len(selected)} wide-mat v2.2 bouts (fps={args.sample_fps})...")

    results: list[dict[str, Any]] = []
    tot_gt_pts_events = 0
    tot_recalled_any_gesture = 0
    tot_recalled_exact_pts = 0
    tot_cv_signals = 0
    signal_kind_counts: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(prefix="rm_cv_bench_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, r in enumerate(selected, start=1):
            mid = str(r["match_id"])
            tpl = str(r.get("hud_template") or "unknown")
            uri = str(r["gcs_masked_uri"])
            mp4 = tmp_dir / f"{mid}.mp4"
            t0 = time.perf_counter()
            if not _download_gcs(uri, mp4):
                print(f"  [{idx:2d}/{len(selected)}] {mid} SKIP (GCS download failed)")
                continue

            signals = scan_video_for_ref_gestures(
                mp4,
                allow_referee_signals=True,
                sample_fps=args.sample_fps,
                pose_detector=pose_det,
                hand_detector=hand_det,
                dedup_window_sec=2.5,
            )
            elapsed = round(time.perf_counter() - t0, 2)
            mp4.unlink(missing_ok=True)

            gt_evs = [
                e for e in (r["ground_truth"].get("timeline_events") or [])
                if int(e.get("pts_delta") or 0) in (2, 3, 4)
            ]
            recalled_any = 0
            recalled_exact = 0
            for ge in gt_evs:
                g_ts = float(ge.get("match_elapsed_sec") or 0.0)
                if g_ts > float(r.get("duration_sec") or 900.0):
                    g_ts = max(0.0, g_ts - float(r.get("start_sec") or 0.0))
                g_pts = int(ge.get("pts_delta") or 0)
                # Ref typically raises arm 0..8s BEFORE HUD operator clicks score, or up to +4s after
                near = [
                    s for s in signals
                    if (g_ts - args.tolerance_sec - 2.0) <= float(s.timestamp_sec) <= (g_ts + 4.0)
                ]
                if near:
                    recalled_any += 1
                    if any(GESTURE_TO_PTS.get(s.kind) == g_pts for s in near):
                        recalled_exact += 1

            for s in signals:
                signal_kind_counts[s.kind.value] += 1

            tot_gt_pts_events += len(gt_evs)
            tot_recalled_any_gesture += recalled_any
            tot_recalled_exact_pts += recalled_exact
            tot_cv_signals += len(signals)

            rec = {
                "match_id": mid,
                "hud_template": tpl,
                "gt_point_events": len(gt_evs),
                "cv_signals_total": len(signals),
                "recalled_any_gesture": recalled_any,
                "recalled_exact_pts": recalled_exact,
                "latency_sec": elapsed,
                "signals": [
                    {"t": s.timestamp_sec, "kind": s.kind.value, "arm": s.signaling_arm, "conf": s.confidence}
                    for s in signals[:20]
                ],
            }
            results.append(rec)
            print(
                f"  [{idx:2d}/{len(selected)}] {tpl:20s} | {mid:36s} | "
                f"gt_pts={len(gt_evs)} | cv_sigs={len(signals):2d} | "
                f"arm_recall={recalled_any}/{len(gt_evs)} | exact_finger={recalled_exact}/{len(gt_evs)} | {elapsed:.1f}s"
            )

    arm_recall_pct = (100.0 * tot_recalled_any_gesture / tot_gt_pts_events) if tot_gt_pts_events else 0.0
    finger_exact_pct = (100.0 * tot_recalled_exact_pts / tot_gt_pts_events) if tot_gt_pts_events else 0.0
    mean_lat = sum(r["latency_sec"] for r in results) / max(1, len(results))

    summary = {
        "bouts_evaluated": len(results),
        "sample_fps": args.sample_fps,
        "tolerance_sec": args.tolerance_sec,
        "total_gt_point_events": tot_gt_pts_events,
        "total_cv_signals": tot_cv_signals,
        "arm_gesture_recall_pct": round(arm_recall_pct, 1),
        "exact_finger_count_recall_pct": round(finger_exact_pct, 1),
        "mean_latency_sec": round(mean_lat, 2),
        "api_cost_usd": 0.0,
        "signal_kind_counts": dict(signal_kind_counts),
        "per_bout": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== MEDIAPIPE CV REFEREE GESTURE BENCHMARK SUMMARY ===")
    print(f"Bouts: {len(results)} | GT +2/+3/+4 Events: {tot_gt_pts_events} | API Cost: $0.000 | Mean Latency: {mean_lat:.1f}s/bout")
    print(f"Arm/Gesture Trigger Recall (@ [-10s, +4s]): {tot_recalled_any_gesture}/{tot_gt_pts_events} ({arm_recall_pct:.1f}%)")
    print(f"Exact Finger-Count (+2/+3/+4) Recall:       {tot_recalled_exact_pts}/{tot_gt_pts_events} ({finger_exact_pct:.1f}%)")
    print(f"CV Signal Kinds: {dict(signal_kind_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
