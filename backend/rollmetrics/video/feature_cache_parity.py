"""Parity check: live streaming cascade vs extract-once + score_from_cache on the same bouts and model settings.

For each bout: run run_streaming_state_cascade_on_clip (the production scorer, per-frame models) and, separately,
extract_bout_features (batched) followed by score_from_cache. Both use the same YOLO26s-seg / RTMW mode / RTMPose /
MediaPipe / student checkpoint and thresholds. Reports tally and event agreement per bout.

  python -m rollmetrics.video.feature_cache_parity --dataset ... --only id1,id2 --output gs://.../parity_run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from rollmetrics.video.cv_batch_job import evaluate_bout_result, load_split_bouts
from rollmetrics.video.feature_cache import CachedScorerSettings, compare_tallies, score_from_cache


def _gcs_cp(src: str, dst: str) -> bool:
    return subprocess.run(["gcloud", "storage", "cp", src, dst], capture_output=True, check=False).returncode == 0


class _TraceRegistry:
    """Records the inputs of every CoupledMatchStateMachine.step call (first FSM per run = the main FSM)."""

    def __init__(self) -> None:
        self.runs: list[list[list[tuple[Any, ...]]]] = []

    def new_run(self) -> None:
        self.runs.append([])

    def install(self) -> None:
        import rollmetrics.video.feature_cache as fc
        import rollmetrics.video.streaming_state_cascade as ssc

        base = ssc.CoupledMatchStateMachine
        reg = self

        class _Recording(base):  # type: ignore[misc, valid-type]
            def __init__(self, *a: Any, **k: Any) -> None:
                super().__init__(*a, **k)
                if reg.runs:
                    reg.runs[-1].append([])
                    self._trace = reg.runs[-1][-1]
                else:
                    self._trace = []

            def step(self, t_sec: float, obs: Any, ref_signal: str, ref_conf: float, ref_arm: str) -> Any:
                self._trace.append((round(t_sec, 3), obs.both_upright, obs.both_seated, obs.top_athlete,
                                    obs.facing_same_dir, ref_signal, round(float(ref_conf), 3), ref_arm))
                return super().step(t_sec, obs, ref_signal, ref_conf, ref_arm)

        ssc.CoupledMatchStateMachine = _Recording
        fc.CoupledMatchStateMachine = _Recording


def first_divergence(a: list[tuple[Any, ...]], b: list[tuple[Any, ...]]) -> dict[str, Any] | None:
    diffs = [i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y]
    if not diffs and len(a) == len(b):
        return None
    i = diffs[0] if diffs else min(len(a), len(b))
    return {"frame": i, "n_diff_frames": len(diffs), "live": a[i] if i < len(a) else None,
            "cached": b[i] if i < len(b) else None,
            "fields_differing": sorted({j for k in diffs for j in range(len(a[k])) if a[k][j] != b[k][j]})}


def run_parity(args: argparse.Namespace) -> list[dict[str, Any]]:  # pragma: no cover - needs models + video
    from rollmetrics.video.cv_batch_job import _load_cv_models
    from rollmetrics.video.feature_extractor import ExtractorModels, extract_bout_features, write_bout
    from rollmetrics.video.hand_student import HandStudentClassifier
    from rollmetrics.video.streaming_state_cascade import run_streaming_state_cascade_on_clip

    bouts = load_split_bouts(args.dataset, splits_path=args.splits, split_name="calibration")
    keep = [m for m in args.only.replace(";", ",").split(",") if m]
    bouts = [b for b in bouts if str(b["match_id"]) in keep] if keep else bouts[: args.max_bouts]
    if args.task_count > 1:
        bouts = [b for i, b in enumerate(bouts) if i % args.task_count == args.task_index]
    model_dir = Path(args.model_dir)
    student_pt = model_dir / "hand_student_v1" / "student_final.onnx"
    yolo, rtmw, body, mp_hand, _, _ = _load_cv_models(model_dir, args.device, pipeline="streaming")
    if args.rtmw_mode == "performance":
        from rtmlib import Wholebody

        rtmw = Wholebody(mode="performance", backend="onnxruntime", device="cuda" if args.device.startswith("cuda") else "cpu")
    sam_live = None
    if args.sam2:
        from ultralytics import SAM

        sp = model_dir / "sam2.1_t.pt"
        sam_live = SAM(str(sp if sp.is_file() else "sam2.1_t.pt"))
    student = HandStudentClassifier(student_pt, device=args.device)
    student.shadow_baseline = True
    fx_models = ExtractorModels(model_dir, args.device, rtmw_mode=args.rtmw_mode, use_sam2=args.sam2, student=True,
                                yolo_imgsz=args.yolo_imgsz)
    settings = CachedScorerSettings(value_threshold=student.value_threshold, nonpoints_threshold=student.nonpoints_threshold,
                                    abstain_signals=student.abstain_signals, shadow_baseline=True)
    out: list[dict[str, Any]] = []
    tmp = Path(tempfile.mkdtemp(prefix="fx_parity_"))
    trace = _TraceRegistry()
    trace.install()
    for row in bouts:
        mid = str(row["match_id"])
        uri = str(row.get("gcs_masked_uri") or "")
        mp4 = tmp / f"{mid}.mp4"
        if uri.startswith("gs://"):
            if not _gcs_cp(uri, str(mp4)):
                print(f"[parity] download failed {uri}", flush=True)
                continue
        else:
            mp4 = Path(uri)
        trace.new_run()
        t0 = time.perf_counter()
        live = run_streaming_state_cascade_on_clip(
            mp4, yolo_seg=yolo, rtmw_wholebody=rtmw, rtmpose_body=body, mp_hand=mp_hand, sam2_model=sam_live,
            target_fps=args.fps, yolo_imgsz=args.yolo_imgsz, device=args.device, hand_student=student,
            end_sec=args.end_sec,
        )
        t_live = time.perf_counter() - t0
        rec_live = evaluate_bout_result(row, live, wall_sec=t_live, target_fps=args.fps, coarse_to_fine=False)
        rec_live["baseline"] = student.last_clip_stats.get("baseline")
        t0 = time.perf_counter()
        bf, timing = extract_bout_features(mp4, fx_models, match_id=mid, mask_version="parity", target_fps=args.fps,
                                           end_sec=args.end_sec, batch_frames=args.batch_frames)
        t_ext = time.perf_counter() - t0
        trace.new_run()
        t0 = time.perf_counter()
        cached, extras = score_from_cache(bf, settings)
        t_score = time.perf_counter() - t0
        rec_cached = evaluate_bout_result(row, cached, wall_sec=t_score, target_fps=args.fps, coarse_to_fine=False)
        cmp = compare_tallies(rec_live, rec_cached)
        base_cmp = None
        if rec_live.get("baseline") and extras.get("baseline"):
            bl, bc = rec_live["baseline"], extras["baseline"]
            base_cmp = all(bl[k] == bc[k] for k in ("pts_right", "pts_left", "adv_right", "adv_left", "pen_right", "pen_left"))
        res = {"match_id": mid, **cmp, "baseline_equal": base_cmp, "live_sec": round(t_live, 1),
               "extract_sec": round(t_ext, 1), "score_sec": round(t_score, 3), "frames": bf.n_frames,
               "student_stats_live": {k: v for k, v in student.last_clip_stats.items() if k != "baseline"},
               "student_stats_cached": extras.get("student_stats"), "posture_mismatch": extras.get("posture_mismatch"),
               "fsm_input_divergence": first_divergence(trace.runs[-2][0], trace.runs[-1][0]),
               "extract_timing": timing, "live_events": rec_live["events"], "cached_events": rec_cached["events"]}
        print(f"[parity] {mid}: tally_equal={cmp['tally_equal']} events {cmp['events_matched']}/{cmp['events_live']} "
              f"(cached {cmp['events_cached']}) live={cmp['live']['cv_pts']} cached={cmp['cached']['cv_pts']} "
              f"baseline_equal={base_cmp} div={res['fsm_input_divergence']} live {t_live:.0f}s extract {t_ext:.0f}s score {t_score * 1000:.0f}ms", flush=True)
        out.append(res)
        if args.cache_output:
            write_bout(args.cache_output, mid, bf, tmp)
        if uri.startswith("gs://"):
            mp4.unlink(missing_ok=True)
        if args.output:
            p = tmp / f"{mid}.json"
            p.write_text(json.dumps(res, indent=1, default=str))
            if args.output.startswith("gs://"):
                _gcs_cp(str(p), f"{args.output.rstrip('/')}/{mid}.json")
            else:
                Path(args.output).mkdir(parents=True, exist_ok=True)
                (Path(args.output) / f"{mid}.json").write_text(p.read_text())
    return out


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--max-bouts", type=int, default=5)
    ap.add_argument("--model-dir", default=os.environ.get("ROLLMETRICS_MODEL_DIR", "data/runtime/models"))
    ap.add_argument("--device", default=os.environ.get("ROLLMETRICS_CV_DEVICE", "cpu"))
    ap.add_argument("--rtmw-mode", default="balanced", choices=["balanced", "performance"])
    ap.add_argument("--sam2", action="store_true")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--yolo-imgsz", type=int, default=960)
    ap.add_argument("--batch-frames", type=int, default=16)
    ap.add_argument("--end-sec", type=float, default=None)
    ap.add_argument("--output", default="")
    ap.add_argument("--cache-output", default="", help="also write the extracted features here (prefix incl. versions)")
    ap.add_argument("--task-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    ap.add_argument("--task-count", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    args = ap.parse_args(argv)
    res = run_parity(args)
    ok = sum(1 for r in res if r["tally_equal"])
    print(f"[parity] tally equal on {ok}/{len(res)} bouts; events equal on {sum(1 for r in res if r['events_equal'])}/{len(res)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
