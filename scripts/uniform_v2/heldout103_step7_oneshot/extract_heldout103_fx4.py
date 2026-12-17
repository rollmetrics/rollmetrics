#!/usr/bin/env python3
"""Stage 1A (Cloud Run 1x L4 GPU): Frozen Fast-CV v4 extraction on 103 masked Heldout-103 matches.

Reuses FastCVModelsV4 and extract_bout_fast_v4 byte-for-byte from step5_fast_cv_v4/fast_cv_extractor_v4.py.

Hard Invariants:
  - Processes strictly split_manifest_v2.json["heldout_locked_match_ids"] (103 matches, 6 unseen streams).
  - Asserts 0 Train-322 / Dev-Val-87 / quarantined overlap and 100% masked GCS URIs.
  - Strips audio (-an) and deletes every local temporary MP4 in finally:.
  - Prints ONLY split-blind progress counters (never prints per-match Heldout-103 match IDs).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = (
    Path(__file__).resolve().parents[5]
    if len(Path(__file__).resolve().parents) > 5
    else Path(__file__).resolve().parent
)
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"

for _p in (
    REPO_ROOT / "backend",
    STEP5_DIR,
    Path("/tmp/p5ho/code/backend"),
    Path("/tmp/p5ho/code/data/runtime/score_cycles/uniform_v2/step5_fast_cv_v4"),
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fast_cv_extractor_v4 import (
    FastCVModelsV4,
    GCSHttpHelper,
    _serialize_npz_compressed,
    _serialize_npz_uncompressed,
    assert_masked_uri,
    extract_bout_fast_v4,
)


def run_heldout_extraction(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sp = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    non_held_ids = set(sp["train_match_ids"]) | set(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    quarantined = set(sp.get("quarantined_corrupt_ids") or [])
    assert len(held_ids) == 103
    assert not (held_ids & non_held_ids)
    assert not (held_ids & quarantined)

    rows: list[dict[str, Any]] = []
    for r in manifest:
        mid = str(r["match_id"])
        assert mid in held_ids, "Non-heldout match blocked"
        assert mid not in non_held_ids, "Train/Dev match blocked"
        assert mid not in quarantined, "Quarantined match blocked"
        assert_masked_uri(str(r["gcs_masked_uri"]))
        rows.append(r)

    rows.sort(key=lambda x: str(x["match_id"]))
    assert len(rows) == 103, f"Expected 103 Heldout-103 rows, got {len(rows)}"
    shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]

    gcs = GCSHttpHelper()
    existing = (
        gcs.list_existing_matches(args.gcs_output_prefix)
        if (args.gcs_output_prefix and not args.overwrite)
        else set()
    )
    todo = [r for r in shard_rows if str(r["match_id"]) not in existing]
    print(
        f"[fx4_ho shard {args.shard_idx}/{args.num_shards}] total_shard={len(shard_rows)}, "
        f"already_done={len(shard_rows) - len(todo)}, todo={len(todo)}",
        flush=True,
    )
    if not todo:
        gcs.close()
        return 0

    models = FastCVModelsV4(
        args.yolo_onnx,
        device=args.device,
        rtmw_mode=args.rtmw_mode,
        student_v4_dir=None,
    )

    dl_q: queue.Queue[tuple[dict[str, Any], Path | None] | None] = queue.Queue(maxsize=2)
    up_pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    up_futs: list[concurrent.futures.Future[Any]] = []

    def _downloader() -> None:
        for idx_dl, r in enumerate(todo, start=1):
            tmp_mp4 = Path(tempfile.mktemp(prefix=f"rm_fx4ho_{args.shard_idx}_{idx_dl}_", suffix=".mp4"))
            try:
                gcs.download_to_file(str(r["gcs_masked_uri"]), tmp_mp4)
                dl_q.put((r, tmp_mp4))
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[fx4_ho s{args.shard_idx}] download failed item={idx_dl}/{len(todo)}: {type(exc).__name__}",
                    flush=True,
                )
                with contextlib.suppress(OSError):
                    if tmp_mp4.exists():
                        tmp_mp4.unlink()
                dl_q.put((r, None))
        dl_q.put(None)

    dl_thr = threading.Thread(target=_downloader, daemon=True)
    dl_thr.start()

    def _upload_match(mid: str, feat_bytes: bytes, crops_bytes: bytes | None, meta_bytes: bytes) -> None:
        base = f"{args.gcs_output_prefix.rstrip('/')}/{mid}"
        gcs.upload_bytes(f"{base}/features.npz", feat_bytes)
        if crops_bytes is not None:
            gcs.upload_bytes(f"{base}/crops.npz", crops_bytes)
        gcs.upload_bytes(f"{base}/meta.json", meta_bytes)

    timings: list[dict[str, Any]] = []
    t_job0 = time.perf_counter()
    n_failed = 0
    try:
        idx_done = 0
        while True:
            item = dl_q.get()
            if item is None:
                break
            row, tmp_mp4 = item
            mid = str(row["match_id"])
            if tmp_mp4 is None:
                n_failed += 1
                continue
            try:
                bf, crops_dict, timing = extract_bout_fast_v4(
                    tmp_mp4,
                    models,
                    match_id=mid,
                    mask_version=str(row.get("mask_version") or "hudmask_v2"),
                    batch_frames=args.batch_frames,
                    save_crops=True,
                )
            finally:
                with contextlib.suppress(OSError):
                    if tmp_mp4.exists():
                        tmp_mp4.unlink()

            timings.append(dict(timing))
            idx_done += 1

            feat_bytes = _serialize_npz_compressed(bf.arrays)
            crops_bytes = _serialize_npz_uncompressed(crops_dict) if crops_dict is not None else None
            meta_bytes = (json.dumps(bf.meta, indent=2) + "\n").encode("utf-8")

            if args.gcs_output_prefix:
                up_futs.append(up_pool.submit(_upload_match, mid, feat_bytes, crops_bytes, meta_bytes))
                if len(up_futs) >= 6:
                    up_futs[0].result()
                    up_futs.pop(0)

            if idx_done % 5 == 0 or idx_done == len(todo):
                mean_w = float(np.mean([x["wall_sec"] for x in timings]))
                mean_fps = float(np.mean([x["fps_processed"] for x in timings]))
                print(
                    f"[fx4_ho s{args.shard_idx}] {idx_done}/{len(todo)} | last={timing['wall_sec']:.1f}s "
                    f"({timing['fps_processed']:.1f}fps, gate={timing['raised_gate_pct']:.1f}%) | "
                    f"mean={mean_w:.2f}s ({mean_fps:.1f}fps) | elapsed={time.perf_counter() - t_job0:.1f}s",
                    flush=True,
                )

        for f in up_futs:
            f.result()
        dl_thr.join(timeout=10)

        if n_failed > 0:
            raise RuntimeError(f"Shard {args.shard_idx} had {n_failed} failed downloads")

        if timings and args.gcs_output_prefix:
            summary_payload = (
                json.dumps(
                    {
                        "shard_idx": args.shard_idx,
                        "num_shards": args.num_shards,
                        "n_extracted": len(timings),
                        "mean_wall_sec": round(float(np.mean([x["wall_sec"] for x in timings])), 3),
                        "p50_wall_sec": round(float(np.percentile([x["wall_sec"] for x in timings], 50)), 3),
                        "p90_wall_sec": round(float(np.percentile([x["wall_sec"] for x in timings], 90)), 3),
                        "mean_fps": round(float(np.mean([x["fps_processed"] for x in timings])), 2),
                    },
                    indent=2,
                )
                + "\n"
            ).encode("utf-8")
            gcs.upload_bytes(
                f"{args.gcs_output_prefix.rstrip('/')}/_shard_timings/shard_{args.shard_idx:02d}.json",
                summary_payload,
            )
    finally:
        up_pool.shutdown(wait=True)
        gcs.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--yolo-onnx", type=Path, required=True)
    ap.add_argument("--gcs-output-prefix", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--rtmw-mode", choices=("balanced", "performance"), default="balanced")
    ap.add_argument("--batch-frames", type=int, default=32)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    return run_heldout_extraction(args)


if __name__ == "__main__":
    raise SystemExit(main())
