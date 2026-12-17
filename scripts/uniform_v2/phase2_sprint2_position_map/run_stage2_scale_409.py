#!/usr/bin/env python3
"""Stage 2: Scale Ref-Blind BJJ Position Mapping Across All 409/409 Matches (Train-322 + Dev-Val-87).

Runs `extract_athlete_crops` + whole-match `gemini-decision-2` (resolution="medium",
384x384 ref-blind athlete-pair crops, 11 canonical positions + dominant_athlete +
per-frame submission_noul + match_end_submission_noul) concurrently across all
409 active matches and caches atomically into `cache_409/<match_id>.json`.

Hard Invariants:
  - Asserts 0 Heldout-103 and 0 quarantined match access everywhere.
  - NEVER logs or prints Dev-Val-87 match IDs, predictions, or per-match diagnostics
    (aggregate split-blind progress counters ONLY).
  - Enforces hard cumulative API spend cap <= $8.50 (strictly below $10.00 overall cap)
    via thread-safe UnifiedCycleBudgetGuard.
  - Uses ONLY 100% masked GCS MP4s ("masked" in uri and "raw.mp4" not in uri), -an,
    zero persistent temp videos (fallback temp files deleted inside finally:).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import threading
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from classify_positions_d2 import Decision2PositionRunner
from common_sprint2 import (
    CACHE_409_DIR,
    STAGE2_MAX_BUDGET_USD,
    GCSHelper,
    UnifiedCycleBudgetGuard,
    atomic_write_json,
    load_allowed_gold_records,
    load_gemini_api_key,
    load_strict_split,
)
from extract_athlete_crops import extract_match_athlete_crops


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ffmpeg-sem", type=int, default=5)
    ap.add_argument("--crop-size", type=int, default=384)
    ap.add_argument("--max-frames", type=int, default=108)
    ap.add_argument("--resolution", type=str, default="medium")
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--max-budget-usd", type=float, default=STAGE2_MAX_BUDGET_USD)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    CACHE_409_DIR.mkdir(parents=True, exist_ok=True)
    sp = load_strict_split()
    gold = load_allowed_gold_records(sp)

    train_set = sp["train_set"]
    dev_set = sp["dev_set"]
    heldout_set = sp["heldout_set"]
    quarantined_set = sp["quarantined_set"]
    allowed_ids = sp["allowed_ids"]
    assert len(allowed_ids) == 409
    assert not (set(allowed_ids) & heldout_set)
    assert not (set(allowed_ids) & quarantined_set)

    pending = [mid for mid in allowed_ids if not (CACHE_409_DIR / f"{mid}.json").is_file()]
    if args.limit > 0:
        pending = pending[: args.limit]

    guard = UnifiedCycleBudgetGuard(max_budget_usd=float(args.max_budget_usd))
    print(
        f"[stage2] Active matches=409 | cached={409 - len(pending)} | pending={len(pending)} "
        f"| prior_spend=${guard.spent_usd:.4f} | cap=${guard.max_budget_usd:.2f} "
        f"| workers={args.workers} | ffmpeg_sem={args.ffmpeg_sem}",
        flush=True,
    )
    if not pending:
        print("[stage2] All 409 matches already cached!", flush=True)
        return 0

    runner = Decision2PositionRunner(load_gemini_api_key(), guard)
    gcs = GCSHelper()
    ffmpeg_sem = threading.Semaphore(max(1, args.ffmpeg_sem))
    lock = threading.Lock()

    done_cnt = 0
    failed_cnt = 0
    ext_secs: list[float] = []
    api_ms_list: list[float] = []
    frame_cnts: list[int] = []
    ref_mask_pcts: list[float] = []
    t_wall0 = time.perf_counter()

    def _process_one(mid: str) -> None:
        nonlocal done_cnt, failed_cnt
        assert mid not in heldout_set, "HELDOUT-103 ACCESS BLOCKED"
        assert mid not in quarantined_set, "QUARANTINED MATCH BLOCKED"
        split_v2 = "train" if mid in train_set else "dev_val"
        assert (split_v2 == "train" and mid in train_set) or (
            split_v2 == "dev_val" and mid in dev_set
        )

        rec = gold[mid]
        uri = str(rec["gcs_masked_uri"])

        with ffmpeg_sem:
            ext = extract_match_athlete_crops(
                mid,
                uri,
                gcs,
                crop_size=args.crop_size,
                max_frames=args.max_frames,
                threads=2,
            )

        d2 = runner.score_match_crops(
            ext["crops"],
            ext["frames_meta"],
            resolution=args.resolution,
            chunk_size=args.chunk_size,
            context_overlap=2,
            ask_submission_noul=True,
            tag="stage2_409",
            split_v2=split_v2,
            jpeg_quality=85,
        )

        doc: dict[str, Any] = {
            "match_id": mid,
            "split": split_v2,
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_sec": ext["duration_sec"],
            "frame_hw": ext["frame_hw"],
            "crop_size": ext["crop_size"],
            "io_mode": ext["io_mode"],
            "extract_sec": ext["extract_sec"],
            "n_requested": ext["n_requested"],
            "n_frames": d2["n_frames"],
            "n_chunks": d2["n_chunks"],
            "n_questions": d2["n_questions"],
            "ref_in_crop_pct": ext["ref_in_crop_pct"],
            "ref_masked_pct": ext["ref_masked_pct"],
            "ref_masked_given_in_crop_pct": ext["ref_masked_given_in_crop_pct"],
            "model": d2["model"],
            "resolution": d2["resolution"],
            "total_input_tokens": d2["total_input_tokens"],
            "total_output_tokens": d2["total_output_tokens"],
            "cost_usd": d2["cost_usd"],
            "api_latency_ms": d2["api_latency_ms"],
            "prohibited_fallback": d2["prohibited_fallback"],
            "prohibited_skipped": d2["prohibited_skipped"],
            "match_end_submission_noul": d2["match_end_submission_noul"],
            "match_end_submission_confidence": d2["match_end_submission_confidence"],
            "frames": d2["frames"],
        }
        atomic_write_json(CACHE_409_DIR / f"{mid}.json", doc)

        with lock:
            done_cnt += 1
            ext_secs.append(float(ext["extract_sec"]))
            api_ms_list.append(float(d2["api_latency_ms"]))
            frame_cnts.append(int(d2["n_frames"]))
            ref_mask_pcts.append(float(ext["ref_masked_pct"]))
            if done_cnt % 25 == 0 or done_cnt == len(pending):
                el = time.perf_counter() - t_wall0
                rate = done_cnt / max(0.1, el)
                eta_min = (len(pending) - done_cnt) / max(0.01, rate) / 60.0
                print(
                    f"  [stage2] {done_cnt}/{len(pending)} done | "
                    f"mean_frames={np.mean(frame_cnts):.1f} | "
                    f"ref_mask={np.mean(ref_mask_pcts):.1f}% | "
                    f"ext={np.mean(ext_secs):.1f}s | api={np.mean(api_ms_list):.0f}ms | "
                    f"cum_spend=${guard.spent_usd:.4f} | elapsed={el:.0f}s | eta={eta_min:.1f}m",
                    flush=True,
                )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_process_one, mid) for mid in pending]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    fut.result()
                except Exception as exc:
                    with lock:
                        failed_cnt += 1
                    print(
                        f"  [stage2][WARN] Worker error (count={failed_cnt}): {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    if "BudgetExceededError" in type(exc).__name__:
                        raise
    finally:
        gcs.close()

    # Aggregate-only final audit across cached 409 JSONs (ZERO Dev-Val per-match inspection!)
    n_cached = 0
    n_train = 0
    n_dev = 0
    tot_in_tok = 0
    tot_cost = 0.0
    all_n_frames: list[int] = []
    all_ref_in: list[float] = []
    all_ref_mask: list[float] = []
    all_ref_mask_given: list[float] = []
    all_ext: list[float] = []
    all_api: list[float] = []
    n_prohib = 0
    n_fallback_io = 0

    for mid in allowed_ids:
        fp = CACHE_409_DIR / f"{mid}.json"
        if not fp.is_file():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        assert d["match_id"] not in heldout_set
        n_cached += 1
        if mid in train_set:
            n_train += 1
        else:
            n_dev += 1
        tot_in_tok += int(d.get("total_input_tokens", 0))
        tot_cost += float(d.get("cost_usd", 0.0))
        all_n_frames.append(int(d.get("n_frames", 0)))
        all_ref_in.append(float(d.get("ref_in_crop_pct", 0.0)))
        all_ref_mask.append(float(d.get("ref_masked_pct", 0.0)))
        all_ref_mask_given.append(float(d.get("ref_masked_given_in_crop_pct", 0.0)))
        all_ext.append(float(d.get("extract_sec", 0.0)))
        all_api.append(float(d.get("api_latency_ms", 0.0)))
        if d.get("prohibited_fallback"):
            n_prohib += 1
        if d.get("io_mode") != "http_pipe":
            n_fallback_io += 1

    summary = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_cached": n_cached,
        "n_train_cached": n_train,
        "n_dev_cached": n_dev,
        "failed_cnt": failed_cnt,
        "stage2_input_tokens": tot_in_tok,
        "stage2_cost_usd": round(tot_cost, 6),
        "mean_cost_per_match_usd": round(tot_cost / max(1, n_cached), 6),
        "cumulative_ledger_usd": guard.spent_usd,
        "mean_frames_per_match": round(float(np.mean(all_n_frames)), 2) if all_n_frames else 0.0,
        "mean_ref_in_crop_pct": round(float(np.mean(all_ref_in)), 2) if all_ref_in else 0.0,
        "mean_ref_masked_pct": round(float(np.mean(all_ref_mask)), 2) if all_ref_mask else 0.0,
        "mean_ref_masked_given_in_crop_pct": round(
            float(np.mean(all_ref_mask_given)), 2
        )
        if all_ref_mask_given
        else 0.0,
        "mean_extract_sec": round(float(np.mean(all_ext)), 2) if all_ext else 0.0,
        "mean_api_latency_ms": round(float(np.mean(all_api)), 1) if all_api else 0.0,
        "p50_api_latency_ms": round(float(np.median(all_api)), 1) if all_api else 0.0,
        "prohibited_fallback_matches": n_prohib,
        "temp_mp4_fallback_matches": n_fallback_io,
        "wall_sec": round(time.perf_counter() - t_wall0, 1),
    }
    atomic_write_json(CACHE_409_DIR / "_stage2_summary.json", summary)
    print(
        f"\n[stage2] COMPLETE: {n_cached}/409 cached (train={n_train}, dev={n_dev}, failed={failed_cnt}) | "
        f"stage2_cost=${tot_cost:.4f} (${summary['mean_cost_per_match_usd']:.5f}/match) | "
        f"ledger=${guard.spent_usd:.4f} | mean_frames={summary['mean_frames_per_match']} | "
        f"ref_masked={summary['mean_ref_masked_pct']}% (given_in_crop={summary['mean_ref_masked_given_in_crop_pct']}%) | "
        f"wall={summary['wall_sec']}s",
        flush=True,
    )
    return 0 if n_cached == 409 else 1


if __name__ == "__main__":
    raise SystemExit(main())
