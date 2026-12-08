"""Sharded parallel batch runner for the 6-stage CV referee cascade (Local & Cloud Run Jobs).

Designed to run identically on:
  - Cloud Run Jobs (`CLOUD_RUN_TASK_INDEX`, `CLOUD_RUN_TASK_COUNT`, e.g. `--tasks=50 --parallelism=50`)
  - Local machines (`--task-index 0 --task-count 1`)

Each shard downloads its assigned bouts from GCS (or reads local cached MP4s), runs
`run_cascaded_cv_on_clip(..., coarse_to_fine=True)` at `$0.00` API cost, and writes
one idempotent JSON result per bout so interrupted runs resume cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from rollmetrics.video.cv_referee_cascade import CascadedMatchTally, run_cascaded_cv_on_clip
from rollmetrics.video.streaming_state_cascade import run_streaming_state_cascade_on_clip


def select_shard_items(
    items: list[dict[str, Any]],
    task_index: int,
    task_count: int,
) -> list[dict[str, Any]]:
    """Deterministic round-robin sharding that balances bout durations across tasks."""
    if task_count <= 0:
        raise ValueError("task_count must be >= 1")
    if task_index < 0 or task_index >= task_count:
        raise ValueError(f"task_index {task_index} out of range for task_count={task_count}")
    return [row for idx, row in enumerate(items) if idx % task_count == task_index]


def load_split_bouts(
    dataset_path: Path,
    *,
    splits_path: Path | None = None,
    split_name: str = "calibration",
    hud_templates: set[str] | None = None,
    max_bouts: int | None = None,
) -> list[dict[str, Any]]:
    """Loads dataset rows filtered by split (from splits.json if given) and optional HUD family."""
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    allowed_ids: set[str] | None = None
    if splits_path is not None and splits_path.is_file():
        sp = json.loads(splits_path.read_text(encoding="utf-8"))
        key = f"{split_name}_match_ids"
        if key in sp:
            allowed_ids = set(sp[key])

    selected: list[dict[str, Any]] = []
    for row in rows:
        mid = str(row.get("match_id") or "")
        if allowed_ids is not None:
            if mid not in allowed_ids:
                continue
        elif split_name and str(row.get("split") or "") != split_name:
            continue
        if hud_templates:
            ht = str(row.get("hud_template") or row.get("footage_type") or "")
            if ht not in hud_templates:
                continue
        selected.append(row)
        if max_bouts is not None and len(selected) >= max_bouts:
            break
    return selected


def evaluate_bout_result(
    row: dict[str, Any],
    tally: CascadedMatchTally,
    *,
    wall_sec: float,
    target_fps: float,
    coarse_to_fine: bool,
) -> dict[str, Any]:
    """Formats a per-bout CV shard record with best-side Points MAE against ground truth."""
    gt = row.get("ground_truth") or {}
    gt_a = gt.get("points_a")
    gt_b = gt.get("points_b")
    pts_mae: float | None = None
    exact_pts: bool | None = None
    if gt_a is not None and gt_b is not None:
        ga, gb = int(gt_a), int(gt_b)
        mae_direct = 0.5 * (abs(tally.pts_right - ga) + abs(tally.pts_left - gb))
        mae_swapped = 0.5 * (abs(tally.pts_right - gb) + abs(tally.pts_left - ga))
        pts_mae = round(min(mae_direct, mae_swapped), 4)
        exact_pts = pts_mae == 0.0

    dur_sec = float(row.get("duration_sec") or 0.0)
    sec_per_min = round(wall_sec / max(0.01, dur_sec / 60.0), 2) if dur_sec > 0 else None

    raw_flags = list(getattr(tally, "uncertainty_flags", []) or [])
    ser_flags = [
        f.model_dump() if hasattr(f, "model_dump") else dict(f)
        for f in raw_flags
        if isinstance(f, dict) or hasattr(f, "model_dump")
    ]
    u_codes = list(getattr(tally, "uncertainty_codes", []) or [])
    if not u_codes and ser_flags:
        u_codes = sorted({str(f.get("code") or "") for f in ser_flags if f.get("code")})
    state_transitions = list(getattr(tally, "state_transitions", []) or [])

    return {
        "match_id": str(row.get("match_id") or ""),
        "video_id": str(row.get("video_id") or ""),
        "hud_template": str(row.get("hud_template") or row.get("footage_type") or "unknown"),
        "uniform": str(row.get("uniform") or "unknown"),
        "duration_sec": dur_sec,
        "gt_pts": [int(gt_a), int(gt_b)] if gt_a is not None and gt_b is not None else None,
        "cv_pts": [tally.pts_right, tally.pts_left],
        "cv_adv": [tally.adv_right, tally.adv_left],
        "cv_pen": [tally.pen_right, tally.pen_left],
        "dq": tally.dq,
        "parou_count": tally.parou_count,
        "pts_mae_best_side": pts_mae,
        "exact_pts": exact_pts,
        "ref_visible_pct": tally.ref_visible_pct,
        "frames_processed": tally.frames_processed,
        "rtmw_calls": tally.rtmw_calls,
        "wall_sec": round(wall_sec, 2),
        "sec_per_video_min": sec_per_min,
        "target_fps": target_fps,
        "coarse_to_fine": coarse_to_fine,
        "api_cost_usd": 0.0,
        "uncertainty_codes": u_codes,
        "uncertainty_flags": ser_flags,
        "state_transitions": state_transitions,
        "events": [e.model_dump() for e in tally.events],
    }


def aggregate_shard_results(shards: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates per-bout CV shard JSON records into overall and per-family benchmark metrics."""
    def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        scored = [x for x in items if x.get("pts_mae_best_side") is not None]
        n = len(items)
        n_scored = len(scored)
        mae = round(sum(float(x["pts_mae_best_side"]) for x in scored) / max(1, n_scored), 4) if n_scored else None
        exact = sum(1 for x in scored if x.get("exact_pts"))
        mean_wall = round(sum(float(x.get("wall_sec") or 0.0) for x in items) / max(1, n), 2)
        mean_ref = round(sum(float(x.get("ref_visible_pct") or 0.0) for x in items) / max(1, n), 1)
        total_wall = round(sum(float(x.get("wall_sec") or 0.0) for x in items), 1)
        u_counts: dict[str, int] = defaultdict(int)
        for x in items:
            for c in x.get("uncertainty_codes") or []:
                if c:
                    u_counts[str(c)] += 1
        return {
            "bouts": n,
            "scored_bouts": n_scored,
            "points_mae": mae,
            "exact_pts_count": f"{exact}/{n_scored}",
            "exact_pts_pct": round(100.0 * exact / max(1, n_scored), 1) if n_scored else 0.0,
            "mean_ref_visible_pct": mean_ref,
            "mean_wall_sec": mean_wall,
            "total_compute_sec": total_wall,
            "api_cost_usd": 0.0,
            "uncertainty_flag_counts": dict(sorted(u_counts.items())),
        }

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in shards:
        by_family[str(s.get("hud_template") or "unknown")].append(s)

    return {
        "overall": _summarize(shards),
        "by_family": {k: _summarize(v) for k, v in sorted(by_family.items())},
    }


def compact_shard_summary(rec: dict[str, Any]) -> dict[str, Any]:
    """Strips heavy per-frame event payloads so multi-bout batch shards stay memory-bounded."""
    return {
        k: v
        for k, v in rec.items()
        if k not in ("events", "frame_states")
    }


def aggregate_shard_directory(output_dir: Path) -> dict[str, Any]:
    """Streams shard JSON files from disk without retaining raw event payloads in RAM."""
    summaries: list[dict[str, Any]] = []
    for p in sorted(output_dir.glob("*.json")):
        if p.name.startswith("_"):
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(rec, dict) and "match_id" in rec:
            summaries.append(compact_shard_summary(rec))
    return aggregate_shard_results(summaries)


def _gcs_cp(src: str, dst: str) -> bool:  # pragma: no cover
    proc = subprocess.run(["gcloud", "storage", "cp", src, dst], capture_output=True, check=False)
    return proc.returncode == 0


def _gcs_exists(uri: str) -> bool:  # pragma: no cover
    proc = subprocess.run(["gcloud", "storage", "ls", uri], capture_output=True, check=False)
    return proc.returncode == 0


def _load_cv_models(
    model_dir: Path,
    device: str,
    *,
    pipeline: str = "legacy",
) -> tuple[Any, Any, Any, Any, Any, Any]:  # pragma: no cover
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from rtmlib import Body, Wholebody
    from ultralytics import YOLO

    yolo_file = "yolo26s-seg.pt" if pipeline == "streaming" else "yolo11s-pose.pt"
    yolo_path = model_dir / yolo_file
    yolo = YOLO(str(yolo_path if yolo_path.is_file() else yolo_file))
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            print(
                f"[cv_batch_job] CUDA active: {torch.cuda.get_device_name(0)} "
                f"(VRAM={torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GiB)",
                flush=True,
            )
    rtmw_device = "cuda" if device.startswith("cuda") else "cpu"
    try:
        rtmw = Wholebody(mode="balanced", backend="onnxruntime", device=rtmw_device)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[cv_batch_job] RTMW {rtmw_device} init failed ({exc}); falling back to cpu", flush=True)
        rtmw = Wholebody(mode="balanced", backend="onnxruntime", device="cpu")
    rtmpose_body = None
    if pipeline == "streaming":
        try:
            rtmpose_body = Body(mode="lightweight", backend="onnxruntime", device=rtmw_device)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[cv_batch_job] RTMPose-Body {rtmw_device} init failed ({exc}); falling back to cpu", flush=True)
            rtmpose_body = Body(mode="lightweight", backend="onnxruntime", device="cpu")
    mp_hand = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_dir / "mediapipe" / "hand_landmarker.task")
            ),
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
        )
    )
    return yolo, rtmw, rtmpose_body, mp_hand, mp.Image, mp.ImageFormat.SRGB


def run_batch_shard(
    *,
    dataset_path: Path,
    splits_path: Path | None,
    split_name: str,
    output_prefix: str,
    model_dir: Path,
    task_index: int = 0,
    task_count: int = 1,
    target_fps: float = 24.0,
    scout_fps: float = 2.0,
    coarse_to_fine: bool = True,
    device: str = "cpu",
    yolo_imgsz: int | None = None,
    batch_size: int = 32,
    hud_templates: set[str] | None = None,
    max_bouts: int | None = None,
    resume: bool = True,
    pipeline: str = "legacy",
) -> list[dict[str, Any]]:  # pragma: no cover
    """Executes one Cloud Run Job or local shard and persists per-bout JSON outputs."""
    all_bouts = load_split_bouts(
        dataset_path,
        splits_path=splits_path,
        split_name=split_name,
        hud_templates=hud_templates,
        max_bouts=max_bouts,
    )
    my_bouts = select_shard_items(all_bouts, task_index=task_index, task_count=task_count)
    print(
        f"[cv_batch_job] shard {task_index}/{task_count}: {len(my_bouts)}/{len(all_bouts)} bouts "
        f"(split={split_name}, device={device}, c2f={coarse_to_fine}, fps={target_fps}, imgsz={yolo_imgsz or 'auto'})",
        flush=True,
    )
    if not my_bouts:
        return []

    is_gcs_out = output_prefix.startswith("gs://")
    out_dir = Path(output_prefix)
    if not is_gcs_out:
        out_dir.mkdir(parents=True, exist_ok=True)

    yolo, rtmw, rtmpose_body, mp_hand, mp_image_cls, mp_srgb_format = _load_cv_models(
        model_dir, device, pipeline=pipeline
    )
    hand_student = None
    if pipeline == "streaming":
        from rollmetrics.video.hand_student import load_hand_student_from_env

        hand_student = load_hand_student_from_env(model_dir, device)
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"rm_cv_shard_{task_index}_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for row in my_bouts:
            mid = str(row["match_id"])
            shard_dst = f"{output_prefix.rstrip('/')}/{mid}.json" if is_gcs_out else str(out_dir / f"{mid}.json")
            if resume:
                if is_gcs_out and _gcs_exists(shard_dst):
                    continue
                if not is_gcs_out and Path(shard_dst).is_file():
                    results.append(compact_shard_summary(json.loads(Path(shard_dst).read_text(encoding="utf-8"))))
                    continue

            video_uri = str(row.get("gcs_masked_uri") or row.get("gcs_video_uri") or "")
            if not video_uri:
                continue
            local_mp4 = tmp_dir / f"{mid}.mp4"
            if video_uri.startswith("gs://"):
                if not _gcs_cp(video_uri, str(local_mp4)):
                    print(f"[cv_batch_job] skip {mid}: failed download {video_uri}", flush=True)
                    continue
            else:
                local_mp4 = Path(video_uri)
                if not local_mp4.is_file():
                    continue

            t0 = time.perf_counter()
            dump_root = os.environ.get("ROLLMETRICS_HAND_STUDENT_DUMP", "").strip()
            if hand_student is not None and dump_root:
                hand_student.dump_dir = tmp_dir / "student_dump" / mid
            if pipeline == "streaming":
                sam2_model = None
                if os.environ.get("ROLLMETRICS_USE_SAM2", "").strip().lower() in ("1", "true", "yes"):
                    from ultralytics import SAM

                    sam_p = model_dir / "sam2.1_t.pt"
                    sam2_model = SAM(str(sam_p if sam_p.is_file() else "sam2.1_t.pt"))
                tally = run_streaming_state_cascade_on_clip(
                    local_mp4,
                    yolo_seg=yolo,
                    rtmw_wholebody=rtmw,
                    rtmpose_body=rtmpose_body,
                    mp_hand=mp_hand,
                    sam2_model=sam2_model,
                    target_fps=target_fps if target_fps > 0 else 6.0,
                    yolo_imgsz=yolo_imgsz or 960,
                    device=device,
                    hand_student=hand_student,
                )
            else:
                tally = run_cascaded_cv_on_clip(
                    local_mp4,
                    yolo_pose=yolo,
                    rtmw_wholebody=rtmw,
                    mp_hand_landmarker=mp_hand,
                    mp_image_cls=mp_image_cls,
                    mp_srgb_format=mp_srgb_format,
                    target_fps=target_fps,
                    batch_size=batch_size,
                    device=device,
                    coarse_to_fine=coarse_to_fine,
                    scout_fps=scout_fps,
                    yolo_imgsz=yolo_imgsz,
                )
            wall_sec = time.perf_counter() - t0
            if video_uri.startswith("gs://"):
                local_mp4.unlink(missing_ok=True)

            rec = evaluate_bout_result(
                row,
                tally,
                wall_sec=wall_sec,
                target_fps=target_fps,
                coarse_to_fine=coarse_to_fine,
            )
            if hand_student is not None:
                rec["hand_student"] = {
                    "backend": hand_student.backend,
                    "value_threshold": hand_student.value_threshold,
                    "nonpoints_threshold": hand_student.nonpoints_threshold,
                    **hand_student.last_clip_stats,
                }
                if hand_student.dump_dir is not None and hand_student.dump_dir.is_dir():
                    dst = f"{dump_root.rstrip('/')}/{mid}"
                    if dst.startswith("gs://"):
                        subprocess.run(
                            ["gcloud", "storage", "cp", "-r", f"{hand_student.dump_dir}/*", dst + "/"],
                            capture_output=True,
                            check=False,
                        )
                    else:
                        shutil.copytree(hand_student.dump_dir, dst, dirs_exist_ok=True)
                    shutil.rmtree(hand_student.dump_dir, ignore_errors=True)
                    hand_student.dump_dir = None
            payload_txt = json.dumps(rec, indent=2) + "\n"
            summary_rec = compact_shard_summary(rec)
            results.append(summary_rec)
            if is_gcs_out:
                tmp_json = tmp_dir / f"{mid}.json"
                tmp_json.write_text(payload_txt, encoding="utf-8")
                _gcs_cp(str(tmp_json), shard_dst)
                tmp_json.unlink(missing_ok=True)
            else:
                Path(shard_dst).write_text(payload_txt, encoding="utf-8")
            print(
                f"  [shard {task_index}] {mid:32s} | GT={summary_rec['gt_pts']} CV={summary_rec['cv_pts']} "
                f"MAE={summary_rec['pts_mae_best_side']} refVis={summary_rec['ref_visible_pct']}% | {summary_rec['wall_sec']}s",
                flush=True,
            )
            del rec, tally
            gc.collect()

    return results


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    parser = argparse.ArgumentParser(description="RollMetrics Sharded CV Referee Batch Job")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--split", type=str, default="calibration")
    parser.add_argument("--output", type=str, required=True, help="Local directory or gs://bucket/prefix")
    parser.add_argument("--model-dir", type=Path, default=Path("data/runtime/models"))
    parser.add_argument(
        "--task-index",
        type=int,
        default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")),
    )
    parser.add_argument(
        "--task-count",
        type=int,
        default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")),
    )
    parser.add_argument("--target-fps", type=float, default=24.0)
    parser.add_argument("--scout-fps", type=float, default=2.0)
    parser.add_argument("--yolo-imgsz", type=int, default=int(os.environ.get("ROLLMETRICS_YOLO_IMGSZ", "0")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("ROLLMETRICS_BATCH_SIZE", "32")))
    parser.add_argument("--no-coarse-to-fine", action="store_true")
    parser.add_argument("--device", type=str, default=os.environ.get("ROLLMETRICS_CV_DEVICE", "cpu"))
    parser.add_argument("--hud", type=str, default="", help="Comma-separated HUD template filter")
    parser.add_argument("--max-bouts", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--pipeline",
        type=str,
        choices=["legacy", "streaming"],
        default=os.environ.get("ROLLMETRICS_CV_PIPELINE", "legacy"),
        help="CV cascade pipeline: legacy (YOLO11s-Pose) or streaming (YOLO26s-seg + BoT-SORT + State Graph)",
    )
    args = parser.parse_args(argv)

    huds = {h.strip() for h in args.hud.split(",") if h.strip()} or None
    results = run_batch_shard(
        dataset_path=args.dataset,
        splits_path=args.splits,
        split_name=args.split,
        output_prefix=args.output,
        model_dir=args.model_dir,
        task_index=args.task_index,
        task_count=args.task_count,
        target_fps=args.target_fps,
        scout_fps=args.scout_fps,
        coarse_to_fine=not args.no_coarse_to_fine,
        device=args.device,
        yolo_imgsz=args.yolo_imgsz if args.yolo_imgsz > 0 else None,
        batch_size=args.batch_size,
        hud_templates=huds,
        max_bouts=args.max_bouts,
        resume=not args.no_resume,
        pipeline=args.pipeline,
    )
    print(json.dumps(aggregate_shard_results(results), indent=2), flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    _mode = os.environ.get("ROLLMETRICS_JOB_MODE", "").strip()
    if _mode == "harvest_hands":
        from rollmetrics.video.hand_crop_harvest import main as harvest_main

        raise SystemExit(harvest_main())
    if _mode == "feature_extract":
        from rollmetrics.video.feature_extractor import main as fx_main

        raise SystemExit(fx_main())
    if _mode == "feature_parity":
        from rollmetrics.video.feature_cache_parity import main as parity_main

        raise SystemExit(parity_main())
    raise SystemExit(main())
