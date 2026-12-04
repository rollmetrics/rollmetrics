#!/usr/bin/env python3
"""Pure Local CV ($0 API cost) Referee Gesture Match Scorer Benchmark.

Runs our 6-stage CV pipeline (YOLO11s-Pose MPS -> Standing + Dark-Attire Ref Isolation
-> Crop-to-Ref -> RTMW-l 133-Keypoint WholeBody -> IBJJF Rulebook v6.1/2027 Geometry
-> Zoomed MediaPipe Hand + RTMW-l Fist Fallback) standalone across:
  - canonical `calibration` (51 verified broadcast bouts)
  - canonical `heldout`     (65 locked verified broadcast bouts; strictly aggregate-only output)
  - `v22_widemat`           (32 verified wide-mat tournament bouts across all 4 HUD templates)
"""

from __future__ import annotations

import argparse
import json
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
)

from scripts.bench_cv_ref_sota_24fps import (
    _download_gcs_cached,
    _laplacian_sharpness,
    _make_ref_square_crop,
    _normalize_hand_21,
    _select_standing_referee_coco17,
)
from scripts.bench_ibjjf_official_gestures import (
    _classify_hand_with_deduction,
    _hand_crop_from_rtmw,
)

V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
CANONICAL_PATH = V2_DIR / "canonical_dataset.jsonl"
V22_SNAP_PATH = V2_DIR / "snapshots" / "v2.2" / "dataset.jsonl"
MODEL_DIR = REPO_ROOT / "data" / "runtime" / "models"
MP_DIR = MODEL_DIR / "mediapipe"

GESTURE_TO_PTS: dict[str, int] = {
    RefGestureKind.TWO_FINGERS_VERTICAL.value: 2,
    RefGestureKind.THREE_FINGERS_VERTICAL.value: 3,
    RefGestureKind.FOUR_FINGERS_VERTICAL.value: 4,
}


def _arm_above_waist_prefilter(kp17: np.ndarray) -> bool:
    """Fast lossless prefilter: True if either wrist is lifted to/above chest or extended wide."""
    if len(kp17) < 13:
        return True
    ls, rs = kp17[5], kp17[6]
    lw, rw = kp17[9], kp17[10]
    lh, rh = kp17[11], kp17[12]
    sh_y = 0.5 * (float(ls[1]) + float(rs[1]))
    hip_y = 0.5 * (float(lh[1]) + float(rh[1]))
    torso_h = max(12.0, hip_y - sh_y)
    sh_w = max(10.0, abs(float(ls[0]) - float(rs[0])))
    chest_thresh = sh_y + torso_h * 0.35
    lifted = float(lw[1]) < chest_thresh or float(rw[1]) < chest_thresh
    extended = abs(float(lw[0]) - float(ls[0])) > sh_w * 0.65 or abs(float(rw[0]) - float(rs[0])) > sh_w * 0.65
    return lifted or extended


def tally_ibjjf_score_from_gestures(events: list[dict[str, Any]]) -> dict[str, int]:
    """Deterministically tallies IBJJF Right-arm vs Left-arm points, advantages, and penalties."""
    pts = {"right": 0, "left": 0}
    adv = {"right": 0, "left": 0}
    pen = {"right": 0, "left": 0}
    last_pt_event: dict[str, tuple[float, int] | None] = {"right": None, "left": None}

    for ev in events:
        kind = str(ev.get("kind") or "")
        arm = str(ev.get("arm") or "none")
        ts = float(ev.get("t_start") or 0.0)
        if arm not in ("right", "left"):
            continue
        opp = "left" if arm == "right" else "right"

        if kind in GESTURE_TO_PTS:
            val = GESTURE_TO_PTS[kind]
            # Deduplicate identical point gesture repeated within 4.5s on the same arm
            prev = last_pt_event[arm]
            if prev is not None and (ts - prev[0]) < 4.5 and prev[1] == val:
                continue
            pts[arm] += val
            last_pt_event[arm] = (ts, val)
        elif kind == RefGestureKind.POINT_DEDUCTION.value:
            prev = last_pt_event[arm]
            if prev is not None and (ts - prev[0]) <= 12.0:
                pts[arm] = max(0, pts[arm] - prev[1])
                last_pt_event[arm] = None
        elif kind == RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value:
            adv[arm] += 1
        elif kind == RefGestureKind.PENALTY_FIST.value:
            pen[arm] += 1
            # Deterministic IBJJF 4-step penalty cascade (2nd -> +1 adv opp, 3rd -> +2 pts opp)
            if pen[arm] == 2:
                adv[opp] += 1
            elif pen[arm] == 3:
                pts[opp] += 2

    return {
        "pts_right": pts["right"],
        "pts_left": pts["left"],
        "adv_right": adv["right"],
        "adv_left": adv["left"],
        "pen_right": pen["right"],
        "pen_left": pen["left"],
    }


def score_match_pure_cv(
    video_path: Path,
    *,
    yolo: YOLO,
    rtmw: Wholebody,
    mp_hand: Any,
    sample_fps: float = 3.0,
    min_burst_sec: float = 0.50,
    min_finger_votes: int = 2,
) -> dict[str, Any]:
    """Scores a full match purely from local 6-stage CV referee gesture detection ($0 API cost)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": "open_failed"}
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if native_fps <= 0.0:
        native_fps = 30.0
    stride = max(1, round(native_fps / max(1.0, sample_fps)))
    t0 = time.perf_counter()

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

    if not sampled:
        return {"error": "no_frames"}

    # Stage 1: Chunked YOLO11s-Pose on MPS
    imgs = [f for _, f in sampled]
    yolo_res: list[Any] = []
    for b0 in range(0, len(imgs), 16):
        yolo_res.extend(yolo.predict(imgs[b0 : b0 + 16], device="mps", imgsz=640, conf=0.25, verbose=False))

    ref_visible_frames = 0
    rtmw_calls = 0
    events: list[dict[str, Any]] = []
    prev_center: tuple[float, float] | None = None
    active_posture: str | None = None
    active_arm: str = "none"
    burst_start = 0.0
    burst_end = 0.0
    burst_samples: list[dict[str, Any]] = []

    def _flush_burst() -> None:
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
        if active_posture.startswith("vertical_") and burst_samples:
            top_cands = sorted(burst_samples, key=lambda x: x["sharp"], reverse=True)[:5]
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
                    h_start, h_end = (112, 133) if arm == "right" else (91, 112)
                    h_xy = s["kp133"][h_start:h_end]
                    h_sc = s["sc133"][h_start:h_end]
                    if float(np.mean(h_sc)) >= 0.45:
                        g_kind, _, _ = _classify_hand_with_deduction(_normalize_hand_21(h_xy), is_rtmw=True)
                        if g_kind != "none":
                            votes[g_kind] += 1
            if votes and votes.most_common(1)[0][1] >= min_finger_votes:
                kind = votes.most_common(1)[0][0]
            else:
                kind = "vertical_arm_uncounted"
        elif active_posture == "horizontal_both":
            kind = RefGestureKind.PAROU_STOP.value
        elif active_posture.startswith("horizontal_"):
            kind = RefGestureKind.ARM_HORIZONTAL_ADVANTAGE.value
        elif active_posture == "crossed_overhead_x":
            kind = RefGestureKind.MATCH_END_X_ARMS.value

        events.append(
            {
                "t_start": round(burst_start, 2),
                "t_end": round(burst_end, 2),
                "duration_sec": round(dur, 2),
                "posture": active_posture,
                "arm": active_arm,
                "kind": kind,
            }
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
            if active_posture is not None and (ts - burst_end) > 0.45:
                _flush_burst()
            continue

        ref_visible_frames += 1
        _, rbox, kp17 = picked
        rcx, rcy = 0.5 * (rbox[0] + rbox[2]), 0.5 * (rbox[1] + rbox[3])
        prev_center = (rcx, rcy) if prev_center is None else (0.7 * prev_center[0] + 0.3 * rcx, 0.7 * prev_center[1] + 0.3 * rcy)

        # Fast lossless prefilter: skip RTMW-l when both arms are hanging down at sides
        if not _arm_above_waist_prefilter(kp17):
            if active_posture is not None and (ts - burst_end) > 0.45:
                _flush_burst()
            continue

        # Stage 3 & 4: Crop-to-Ref -> RTMW-l 133-keypoint WholeBody
        rcrop, (cx1, cy1, _, _) = _make_ref_square_crop(f_bgr, rbox)
        ch, cw = rcrop.shape[:2]
        lx1 = max(0.0, rbox[0] - cx1 - 12.0)
        ly1 = max(0.0, rbox[1] - cy1 - (rbox[3] - rbox[1]) * 0.25)
        lx2 = min(float(cw), rbox[2] - cx1 + 12.0)
        ly2 = min(float(ch), rbox[3] - cy1 + 12.0)
        k_all, s_all = rtmw.pose_model(rcrop, bboxes=[[lx1, ly1, lx2, ly2]])
        rtmw_calls += 1
        if len(k_all) == 0:
            continue
        kp133 = k_all[0]
        sc133 = s_all[0]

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

        if len(burst_samples) < 8:
            burst_samples.append(
                {
                    "sharp": _laplacian_sharpness(rcrop),
                    "rcrop": rcrop,
                    "kp133": kp133,
                    "sc133": sc133,
                    "arm": post.signaling_arm,
                }
            )

    _flush_burst()
    dt = time.perf_counter() - t0
    tally = tally_ibjjf_score_from_gestures(events)
    return {
        "frames_sampled": len(sampled),
        "ref_visible_pct": round(100.0 * ref_visible_frames / max(1, len(sampled)), 1),
        "rtmw_calls": rtmw_calls,
        "bursts_count": len(events),
        "kind_counts": dict(Counter(e["kind"] for e in events)),
        "latency_sec": round(dt, 1),
        **tally,
    }


def _load_split_records(split: str, *, widemat_per_template: int = 8) -> list[dict[str, Any]]:
    if split in ("calibration", "heldout"):
        rows = [json.loads(line) for line in CANONICAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        out: list[dict[str, Any]] = []
        for r in rows:
            gt = r.get("ground_truth") or {}
            if r.get("split") == split and gt.get("verified_gold") is True and r.get("gcs_video_uri"):
                out.append(
                    {
                        "match_id": str(r["match_id"]),
                        "gcs_uri": str(r["gcs_video_uri"]),
                        "gt_a": int(gt["points_a"]),
                        "gt_b": int(gt["points_b"]),
                        "winner": str(gt.get("winner") or ""),
                    }
                )
        return out

    if split == "v22_widemat":
        rows = [json.loads(line) for line in V22_SNAP_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_tpl: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            gt = r.get("ground_truth") or {}
            if r.get("gcs_masked_uri") and gt.get("points_a") is not None and gt.get("points_b") is not None:
                by_tpl.setdefault(str(r.get("hud_template") or "unknown"), []).append(r)
        out = []
        for tpl in sorted(by_tpl):
            # Take evenly spaced bouts (mix of 0-pt and multi-pt bouts)
            cands = by_tpl[tpl]
            step = max(1, len(cands) // widemat_per_template)
            for r in cands[::step][:widemat_per_template]:
                gt = r["ground_truth"]
                out.append(
                    {
                        "match_id": str(r["match_id"]),
                        "gcs_uri": str(r["gcs_masked_uri"]),
                        "gt_a": int(gt["points_a"]),
                        "gt_b": int(gt["points_b"]),
                        "winner": str(gt.get("winner") or ""),
                    }
                )
        return out
    raise ValueError(f"Unknown split: {split}")


def run_split(
    split: str,
    *,
    yolo: YOLO,
    rtmw: Wholebody,
    mp_hand: Any,
    sample_fps: float,
    limit: int = 0,
    widemat_per_template: int = 8,
) -> dict[str, Any]:
    records = _load_split_records(split, widemat_per_template=widemat_per_template)
    if limit > 0:
        records = records[:limit]
    is_heldout = split == "heldout"
    print(f"\n=== Running Pure-CV ($0) Benchmark on `{split}` ({len(records)} bouts @ {sample_fps} fps) ===")

    strict_maes: list[float] = []
    best_side_maes: list[float] = []
    total_pts_maes: list[float] = []
    exact_strict = 0
    exact_best_side = 0
    exact_total = 0
    win_correct = 0
    win_total = 0
    ref_vis_pcts: list[float] = []
    any_gesture_bouts = 0
    any_point_gesture_bouts = 0
    latencies: list[float] = []
    kind_totals: Counter[str] = Counter()
    per_bout_public: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"rm_cv_{split}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, rec in enumerate(records, start=1):
            mid = rec["match_id"]
            mp4 = tmp_dir / f"{mid}.mp4"
            if not _download_gcs_cached(rec["gcs_uri"], mp4):
                continue
            res = score_match_pure_cv(mp4, yolo=yolo, rtmw=rtmw, mp_hand=mp_hand, sample_fps=sample_fps)
            mp4.unlink(missing_ok=True)
            if "error" in res:
                continue

            gt_a, gt_b = rec["gt_a"], rec["gt_b"]
            p_r, p_l = int(res["pts_right"]), int(res["pts_left"])

            mae_direct = 0.5 * (abs(p_r - gt_a) + abs(p_l - gt_b))
            mae_swapped = 0.5 * (abs(p_r - gt_b) + abs(p_l - gt_a))
            mae_best = min(mae_direct, mae_swapped)
            mae_tot = float(abs((p_r + p_l) - (gt_a + gt_b)))

            strict_maes.append(mae_direct)
            best_side_maes.append(mae_best)
            total_pts_maes.append(mae_tot)
            if mae_direct == 0.0:
                exact_strict += 1
            if mae_best == 0.0:
                exact_best_side += 1
            if mae_tot == 0.0:
                exact_total += 1

            # Winner accuracy (strict right->A, left->B on bouts with a score winner)
            if gt_a != gt_b:
                win_total += 1
                gt_w = "A" if gt_a > gt_b else "B"
                if p_r != p_l:
                    pred_w = "A" if p_r > p_l else "B"
                elif res["adv_right"] != res["adv_left"]:
                    pred_w = "A" if res["adv_right"] > res["adv_left"] else "B"
                else:
                    pred_w = "TIE"
                if pred_w == gt_w:
                    win_correct += 1

            ref_vis_pcts.append(float(res["ref_visible_pct"]))
            if res["bursts_count"] > 0:
                any_gesture_bouts += 1
            if (p_r + p_l) > 0:
                any_point_gesture_bouts += 1
            latencies.append(float(res["latency_sec"]))
            for k, v in res["kind_counts"].items():
                kind_totals[k] += int(v)

            if not is_heldout:
                per_bout_public.append(
                    {
                        "match_id": mid,
                        "gt": [gt_a, gt_b],
                        "pred_rl": [p_r, p_l],
                        "mae_best_side": mae_best,
                        "mae_total": mae_tot,
                        "ref_visible_pct": res["ref_visible_pct"],
                        "bursts": res["bursts_count"],
                        "latency_sec": res["latency_sec"],
                    }
                )
                print(
                    f"  [{idx:2d}/{len(records)}] {mid:36s} | GT={gt_a:2d}-{gt_b:2d} | CV(R-L)={p_r:2d}-{p_l:2d} | "
                    f"bestMAE={mae_best:.1f} | refVis={res['ref_visible_pct']:4.1f}% | {res['latency_sec']:.1f}s"
                )
            elif idx % 10 == 0 or idx == len(records):
                print(f"  [heldout sealed progress] {idx}/{len(records)} bouts evaluated...")

    n = max(1, len(strict_maes))
    summary: dict[str, Any] = {
        "split": split,
        "bouts": len(strict_maes),
        "sample_fps": sample_fps,
        "api_cost_usd": 0.0,
        "points_mae_strict": round(float(np.mean(strict_maes)), 3) if strict_maes else None,
        "points_mae_best_side": round(float(np.mean(best_side_maes)), 3) if best_side_maes else None,
        "total_match_pts_mae": round(float(np.mean(total_pts_maes)), 3) if total_pts_maes else None,
        "exact_strict_pct": round(100.0 * exact_strict / n, 1),
        "exact_best_side_pct": round(100.0 * exact_best_side / n, 1),
        "exact_total_pts_pct": round(100.0 * exact_total / n, 1),
        "winner_acc_strict_pct": round(100.0 * win_correct / max(1, win_total), 1) if win_total else None,
        "ref_visible_frame_pct": round(float(np.mean(ref_vis_pcts)), 1) if ref_vis_pcts else 0.0,
        "bouts_with_any_gesture_pct": round(100.0 * any_gesture_bouts / n, 1),
        "bouts_with_point_gesture_pct": round(100.0 * any_point_gesture_bouts / n, 1),
        "mean_latency_sec": round(float(np.mean(latencies)), 1) if latencies else 0.0,
        "kind_counts": dict(kind_totals),
    }
    if not is_heldout:
        summary["per_bout"] = per_bout_public
    print(f"SUMMARY [{split}]:", json.dumps({k: v for k, v in summary.items() if k != "per_bout"}, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run standalone pure-CV referee scorer on calibration, heldout, and wide-mat splits.")
    parser.add_argument("--splits", nargs="+", default=["calibration", "heldout", "v22_widemat"])
    parser.add_argument("--sample-fps", type=float, default=3.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--widemat-per-template", type=int, default=8)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "benchmarks/scoreboard_v2/pure_cv_cal_heldout_bench.json",
    )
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

    all_results: dict[str, Any] = {}
    for sp in args.splits:
        all_results[sp] = run_split(
            sp,
            yolo=yolo,
            rtmw=rtmw,
            mp_hand=mp_hand,
            sample_fps=args.sample_fps,
            limit=args.limit,
            widemat_per_template=args.widemat_per_template,
        )
        # Checkpoint after each split completes
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved full pure-CV benchmark report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
