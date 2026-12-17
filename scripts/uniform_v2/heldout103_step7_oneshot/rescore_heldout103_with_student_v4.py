#!/usr/bin/env python3
"""Stage 1B (Cloud Run 1x L4 GPU): Rescore 103 Heldout-103 Fast-CV v4 matches with frozen Hand Student v4 FP16 ONNX.

Reuses HandStudentV4ONNXRunner and _decode_one_match byte-for-byte from step5_fast_cv_v4/rescore_409_with_student_v4.py.

Hard Invariants:
  - Rescores strictly split_manifest_v2.json["heldout_locked_match_ids"] (103 matches).
  - Asserts 0 overlap with Train-322 / Dev-Val-87 / quarantined IDs.
  - Prints ONLY split-blind progress counters and stores ONLY aggregate timing statistics (0 match IDs).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import queue
import sys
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
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP5_DIR,
    Path("/tmp/p5ho/code/backend"),
    Path("/tmp/p5ho/code/scripts"),
    Path("/tmp/p5ho/code/data/runtime/score_cycles/uniform_v2/step5_fast_cv_v4"),
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rescore_409_with_student_v4 import (
    EMBED_DIM,
    GCSHttpHelper,
    HandStudentV4ONNXRunner,
    _decode_one_match,
    group_raise_episodes,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--gcs-raw-fx4-prefix", type=str, required=True)
    ap.add_argument("--gcs-out-fx4-prefix", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    args = ap.parse_args()

    sp = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    non_held = set(sp["train_match_ids"]) | set(sp["dev_val_match_ids"])
    quarantined = set(sp.get("quarantined_corrupt_ids") or [])
    held_all = sorted(set(sp["heldout_locked_match_ids"]))
    assert len(held_all) == 103
    assert not (set(held_all) & non_held)
    assert not (set(held_all) & quarantined)

    shard_mids = [m for i, m in enumerate(held_all) if (i % args.num_shards) == args.shard_idx]

    runner = HandStudentV4ONNXRunner(args.model_dir, device=args.device)
    gcs = GCSHttpHelper()
    print(
        f"[rescore_v4_ho s{args.shard_idx}/{args.num_shards}] rescoring {len(shard_mids)} Heldout-103 matches on {runner.provider}...",
        flush=True,
    )

    def _fetch_decode(mid: str) -> dict[str, Any]:
        base = f"{args.gcs_raw_fx4_prefix.rstrip('/')}/{mid}"
        fb = gcs.download_bytes(f"{base}/features.npz")
        cb = gcs.download_bytes(f"{base}/crops.npz")
        return _decode_one_match(mid, fb, cb)

    in_q: queue.Queue[str | None] = queue.Queue()
    for m in shard_mids:
        in_q.put(m)
    for _ in range(max(1, args.workers)):
        in_q.put(None)
    out_q: queue.Queue[dict[str, Any] | Exception] = queue.Queue(maxsize=4)

    def _prefetch_worker() -> None:
        while True:
            mid_w = in_q.get()
            if mid_w is None:
                return
            try:
                out_q.put(_fetch_decode(mid_w))
            except Exception as exc:  # noqa: BLE001
                out_q.put(exc)

    dl_threads = [
        threading.Thread(target=_prefetch_worker, daemon=True) for _ in range(max(1, args.workers))
    ]
    for t in dl_threads:
        t.start()

    up_pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    up_futs: list[concurrent.futures.Future[Any]] = []
    timings: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    try:
        for idx_m in range(1, len(shard_mids) + 1):
            item_or_err = out_q.get()
            if isinstance(item_or_err, Exception):
                raise item_or_err
            item = item_or_err
            mid = item["match_id"]
            t0 = time.perf_counter()
            all_h = item["uniq_hands"]
            all_t = item["uniq_torsos"]
            embs_all, atts_all = runner.encode_frames(all_h, all_t, batch_size=args.batch_size)

            # 6fps raise pooling
            n_r = item["n_r"]
            r_emb_f = np.zeros((n_r, EMBED_DIM), dtype=np.float32)
            r_att = np.zeros(n_r, dtype=np.float32)
            if item["r_valid_idx"]:
                r_emb_f[item["r_valid_idx"]] = embs_all[item["r_uid"]]
                r_att[item["r_valid_idx"]] = atts_all[item["r_uid"]]
            r_eps = group_raise_episodes(item["r_t"], item["r_arm"], item["r_ok"], gap_sec=1.2)
            r_pv, r_ps, r_ph, r_emb_p = runner.pool_windows(r_emb_f, r_eps, n_r, window_k=7)

            # 15fps dense raise pooling
            n_dr = item["n_dr"]
            dr_emb_f = np.zeros((n_dr, EMBED_DIM), dtype=np.float32)
            dr_att = np.zeros(n_dr, dtype=np.float32)
            if item["dr_valid_idx"]:
                dr_emb_f[item["dr_valid_idx"]] = embs_all[item["dr_uid"]]
                dr_att[item["dr_valid_idx"]] = atts_all[item["dr_uid"]]
            dr_eps = group_raise_episodes(
                item["dr_t"], item["dr_arm"], item["dr_ok"], episode_ids=item["dr_ep"], gap_sec=1.2
            )
            dr_pv, dr_ps, dr_ph, dr_emb_p = runner.pool_windows(dr_emb_f, dr_eps, n_dr, window_k=7)
            st_sec = time.perf_counter() - t0

            arrs = item["feat_arrays"]
            arrs["r_pv"] = r_pv
            arrs["r_ps"] = r_ps
            arrs["r_phand"] = r_ph
            arrs["r_emb"] = r_emb_p
            arrs["r_attn_logit"] = r_att
            arrs["dr_pv"] = dr_pv
            arrs["dr_ps"] = dr_ps
            arrs["dr_phand"] = dr_ph
            arrs["dr_emb"] = dr_emb_p
            arrs["dr_attn_logit"] = dr_att

            meta = json.loads(bytes(arrs["meta_json"]).decode("utf-8"))
            meta.setdefault("timing", {})["student_v4_rescore_sec"] = round(st_sec, 3)
            meta["timing"]["total_end_to_end_sec"] = round(
                float(meta["timing"].get("wall_sec", 0.0)) + st_sec, 3
            )
            arrs["meta_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)

            buf = io.BytesIO()
            np.savez_compressed(buf, **arrs)
            payload = buf.getvalue()
            up_futs.append(
                up_pool.submit(
                    gcs.upload_bytes,
                    f"{args.gcs_out_fx4_prefix.rstrip('/')}/{mid}/features.npz",
                    payload,
                )
            )
            if len(up_futs) >= 6:
                up_futs[0].result()
                up_futs.pop(0)

            timings.append(
                {
                    "n_crops": len(all_h),
                    "student_v4_sec": round(st_sec, 3),
                    "extract_wall_sec": float(meta["timing"].get("wall_sec", 0.0)),
                    "total_e2e_sec": float(meta["timing"]["total_end_to_end_sec"]),
                    "frames": int(meta["timing"].get("frames", 0)),
                }
            )
            if idx_m % 10 == 0 or idx_m == len(shard_mids):
                mean_st = float(np.mean([x["student_v4_sec"] for x in timings]))
                mean_e2e = float(np.mean([x["total_e2e_sec"] for x in timings]))
                print(
                    f"[rescore_v4_ho s{args.shard_idx}] {idx_m}/{len(shard_mids)} | "
                    f"mean_student_v4={mean_st:.2f}s | mean_e2e={mean_e2e:.2f}s | "
                    f"elapsed={time.perf_counter() - t_all:.1f}s",
                    flush=True,
                )

        for t in dl_threads:
            t.join(timeout=10)
        for f in up_futs:
            f.result()

        summary = {
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "n_matches": len(timings),
            "mean_student_v4_sec": round(float(np.mean([x["student_v4_sec"] for x in timings])), 3),
            "p90_student_v4_sec": round(float(np.percentile([x["student_v4_sec"] for x in timings], 90)), 3),
            "mean_extract_wall_sec": round(float(np.mean([x["extract_wall_sec"] for x in timings])), 3),
            "mean_total_e2e_sec": round(float(np.mean([x["total_e2e_sec"] for x in timings])), 3),
            "p90_total_e2e_sec": round(float(np.percentile([x["total_e2e_sec"] for x in timings], 90)), 3),
            "mean_e2e_fps": round(
                float(np.sum([x["frames"] for x in timings]))
                / max(1e-6, float(np.sum([x["total_e2e_sec"] for x in timings]))),
                2,
            ),
        }
        gcs.upload_bytes(
            f"{args.gcs_out_fx4_prefix.rstrip('/')}/_rescore_v4_ho_shard_{args.shard_idx:02d}.json",
            (json.dumps(summary, indent=2) + "\n").encode("utf-8"),
        )
        print(
            f"[rescore_v4_ho s{args.shard_idx}] COMPLETE: mean_student_v4={summary['mean_student_v4_sec']}s, "
            f"mean_e2e={summary['mean_total_e2e_sec']}s, mean_e2e_fps={summary['mean_e2e_fps']}",
            flush=True,
        )
    finally:
        up_pool.shutdown(wait=True)
        gcs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
