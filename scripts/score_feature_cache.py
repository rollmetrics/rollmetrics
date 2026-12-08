#!/usr/bin/env python3
"""Score every cached bout with the streaming scorer logic (CPU only, no video) and write benchmark shards.

Reads features.npz per bout from a local mirror of the feature cache (syncs from GCS first when --gcs is given),
runs rollmetrics.video.feature_cache.score_from_cache in a process pool, and writes cv_batch_job-style shard JSONs
plus summary.json, so scripts/eval_event_level.py and scripts/score_student_run.py work unchanged.

Usage:
  .venv/bin/python scripts/score_feature_cache.py \
      --extractor-version fx1-rtmwperf-sam2-st1-6fps \
      --dataset knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl \
      --splits knowledge_base/evals/scoreboard_v2/snapshots/v2.3/splits.json \
      --run-tag cache_v23_student [--no-student] [--value-thr 0.7781] [--nonpoints-thr 0.5] [--shadow]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from rollmetrics.video.cv_batch_job import aggregate_shard_results, evaluate_bout_result, load_split_bouts
from rollmetrics.video.feature_cache import (
    DEFAULT_CACHE_ROOT,
    BoutFeatures,
    CachedScorerSettings,
    score_from_cache,
)
from rollmetrics.video.feature_extractor import mask_version_for_uri

LOCAL_ROOT = REPO / "data/runtime/feature_cache"


def sync_from_gcs(gcs_root: str, ev: str, mask_versions: set[str], local_root: Path) -> None:
    for mv in sorted(mask_versions):
        dst = local_root / ev / mv
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcloud", "storage", "rsync", "-r", "-x", r".*_tasks/.*", f"{gcs_root.rstrip('/')}/{ev}/{mv}", str(dst)],
                       check=False, capture_output=True)


def write_manifests(gcs_root: str, ev: str, mask_versions: set[str], local_root: Path) -> dict[str, int]:
    """manifest.jsonl per (extractor_version, mask_version): one line per cached bout from its meta.json."""
    counts: dict[str, int] = {}
    for mv in sorted(mask_versions):
        d = local_root / ev / mv
        lines = []
        for m in sorted(d.glob("*/meta.json")):
            meta = json.loads(m.read_text())
            lines.append(json.dumps({k: meta.get(k) for k in (
                "match_id", "mask_version", "extractor_version", "fps", "native_fps", "frame_hw", "n_frames",
                "n_raise_frames", "n_dense_raise_frames", "features_bytes", "features_sha256", "video_uri", "created_utc")}
                | {"wall_sec": (meta.get("timing") or {}).get("wall_sec")}, sort_keys=True))
        if not lines:
            continue
        (d / "manifest.jsonl").write_text("\n".join(lines) + "\n")
        counts[mv] = len(lines)
        if gcs_root:
            subprocess.run(["gcloud", "storage", "cp", str(d / "manifest.jsonl"), f"{gcs_root.rstrip('/')}/{ev}/{mv}/manifest.jsonl"],
                           check=False, capture_output=True)
    return counts


def _score_one(job: tuple[dict[str, Any], str, dict[str, Any]]) -> dict[str, Any] | None:
    row, path, skw = job
    if not Path(path).is_file():
        return None
    t0 = time.perf_counter()
    bf = BoutFeatures.load(path)
    t_load = time.perf_counter() - t0
    settings = CachedScorerSettings(**skw)
    tally, extras = score_from_cache(bf, settings)
    wall = time.perf_counter() - t0
    rec = evaluate_bout_result(row, tally, wall_sec=wall, target_fps=float(bf.meta.get("fps", 6.0)), coarse_to_fine=False)
    rec["cache"] = {"extractor_version": bf.meta.get("extractor_version"), "mask_version": bf.meta.get("mask_version"),
                    "load_sec": round(t_load, 3), "score_sec": round(wall - t_load, 3),
                    "posture_mismatch": extras.get("posture_mismatch")}
    if settings.student:
        rec["hand_student"] = {"backend": "feature_cache", "value_threshold": settings.value_threshold,
                               "nonpoints_threshold": settings.nonpoints_threshold, **(extras.get("student_stats") or {})}
        if "baseline" in extras:
            rec["hand_student"]["baseline"] = extras["baseline"]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor-version", required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=None)
    ap.add_argument("--split", default="calibration")
    ap.add_argument("--mask-version", default="auto")
    ap.add_argument("--gcs", default=DEFAULT_CACHE_ROOT, help="sync from this root first ('' to skip)")
    ap.add_argument("--local-root", type=Path, default=LOCAL_ROOT)
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--student", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--value-thr", type=float, default=None)
    ap.add_argument("--nonpoints-thr", type=float, default=None)
    ap.add_argument("--suppress-unusable", action="store_true")
    ap.add_argument("--shadow", action="store_true", help="also score the student-off baseline in the same pass")
    ap.add_argument("--no-mediapipe", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ids-from", type=Path, default=REPO / "benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards",
                    help="restrict to the match_ids that have a shard here (default: the 254 live-video bouts); '' for all")
    args = ap.parse_args()

    rows = load_split_bouts(args.dataset, splits_path=args.splits, split_name=args.split)
    if args.ids_from and Path(args.ids_from).is_dir():
        keep = {p.stem for p in Path(args.ids_from).glob("*.json")}
        rows = [r for r in rows if r["match_id"] in keep]
    for r in rows:
        r["_mv"] = mask_version_for_uri(str(r.get("gcs_masked_uri") or "")) if args.mask_version == "auto" else args.mask_version
    t0 = time.perf_counter()
    if args.gcs:
        sync_from_gcs(args.gcs, args.extractor_version, {r["_mv"] for r in rows}, args.local_root)
    t_sync = time.perf_counter() - t0
    manifests = write_manifests(args.gcs, args.extractor_version, {r["_mv"] for r in rows}, args.local_root)

    meta_path = REPO / "data/runtime/models/hand_student_v1/student_final.json"
    settings = CachedScorerSettings.from_student_meta(meta_path, student=args.student, shadow_baseline=args.shadow,
                                                      use_mediapipe=not args.no_mediapipe)
    if args.value_thr is not None:
        settings.value_threshold = args.value_thr
    if args.nonpoints_thr is not None:
        settings.nonpoints_threshold = args.nonpoints_thr
    if args.suppress_unusable:
        settings.abstain_signals = frozenset()
    skw = {"student": settings.student, "value_threshold": settings.value_threshold,
           "nonpoints_threshold": settings.nonpoints_threshold, "abstain_signals": settings.abstain_signals,
           "shadow_baseline": settings.shadow_baseline, "use_mediapipe": settings.use_mediapipe}
    jobs = [(r, str(args.local_root / args.extractor_version / r["_mv"] / r["match_id"] / "features.npz"), skw) for r in rows]

    out_dir = REPO / "benchmarks/scoreboard_v2/cloud_runs" / args.run_tag
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    recs: list[dict[str, Any]] = []
    missing: list[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for (row, _, _), rec in zip(jobs, ex.map(_score_one, jobs, chunksize=4), strict=True):
            if rec is None:
                missing.append(row["match_id"])
                continue
            for k in ("_mv",):
                rec.pop(k, None)
            (shard_dir / f"{rec['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n")
            recs.append(rec)
    t_score = time.perf_counter() - t1
    agg = aggregate_shard_results(recs)
    agg["cache"] = {"extractor_version": args.extractor_version, "settings": {**skw, "abstain_signals": sorted(skw["abstain_signals"])},
                    "bouts_scored": len(recs), "bouts_missing": missing, "manifest_bouts": manifests, "sync_sec": round(t_sync, 1),
                    "score_wall_sec": round(t_score, 1), "workers": args.workers}
    (out_dir / "summary.json").write_text(json.dumps(agg, indent=2) + "\n")
    o = agg["overall"]
    print(f"scored {len(recs)} bouts from cache in {t_score:.1f}s (sync {t_sync:.1f}s), missing {len(missing)}: "
          f"Points MAE {o['points_mae']} exact {o['exact_pts_count']}")
    for fam, s in agg["by_family"].items():
        print(f"  {fam:22s} MAE {s['points_mae']} exact {s['exact_pts_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
