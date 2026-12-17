#!/usr/bin/env python3
"""Stage 1: 5-Match Train-322 Visual Smoke Test for Ref-Blind BJJ Position Mapping.

Runs strictly on 5 diverse Train-322 matches under <= $0.40 USD budget cap:
  1. Gi guard-pass + mount blowout (15-2)
  2. Gi back-take + submission (0-9 sub)
  3. Gi sweep / takedown + mount (8-2)
  4. Gi 0-0 tactical guard battle (advantages)
  5. NoGi scoring + submission (0-9 sub)

Produces visual QA contact sheets (`smoke_crops_*.jpg`) for direct image inspection.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import cv2
from classify_positions_d2 import Decision2PositionRunner
from common_sprint2 import (
    SMOKE_DIR,
    SMOKE_MAX_BUDGET_USD,
    SMOKE_TRAIN322_MATCH_IDS,
    GCSHelper,
    UnifiedCycleBudgetGuard,
    atomic_write_json,
    load_allowed_gold_records,
    load_gemini_api_key,
    load_strict_split,
)
from extract_athlete_crops import extract_match_athlete_crops, render_contact_sheet


def main() -> int:
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    sp = load_strict_split()
    gold = load_allowed_gold_records(sp)

    for mid in SMOKE_TRAIN322_MATCH_IDS:
        assert mid in sp["train_set"], f"Smoke match not in Train-322: {mid}"
        assert mid not in sp["dev_set"] and mid not in sp["heldout_set"]

    guard = UnifiedCycleBudgetGuard(max_budget_usd=SMOKE_MAX_BUDGET_USD)
    runner = Decision2PositionRunner(load_gemini_api_key(), guard)
    gcs = GCSHelper()

    summary: list[dict[str, Any]] = []
    t_all0 = time.perf_counter()

    try:
        for idx, mid in enumerate(SMOKE_TRAIN322_MATCH_IDS, start=1):
            rec = gold[mid]
            ext = extract_match_athlete_crops(
                mid,
                str(rec["gcs_masked_uri"]),
                gcs,
                crop_size=384,
                max_frames=108,
                threads=2,
            )
            d2 = runner.score_match_crops(
                ext["crops"],
                ext["frames_meta"],
                resolution="medium",
                chunk_size=120,
                context_overlap=2,
                ask_submission_noul=True,
                tag="stage1_smoke5",
                split_v2="train",
                jpeg_quality=85,
            )

            # Save contact sheet for visual verification
            moms = rec.get("scoring_moments") or []
            pts_moms = [m for m in moms if m.get("kind") == "points"]
            title = (
                f"Smoke #{idx}: {mid} ({rec.get('uniform')}, "
                f"{rec.get('final_points_a')}-{rec.get('final_points_b')} {rec.get('end_method')}) | "
                f"ref_masked={ext['ref_masked_pct']:.0f}%"
            )
            sheet = render_contact_sheet(
                ext["crops"],
                ext["frames_meta"],
                title=title,
                predictions=d2["frames"],
                gold_moments=pts_moms,
                cols=6,
                max_tiles=24,
                tile_size=240,
            )
            sheet_path = SMOKE_DIR / f"smoke_crops_{idx}_{mid}.jpg"
            cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            doc = {
                "match_id": mid,
                "split": "train",
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "duration_sec": ext["duration_sec"],
                "frame_hw": ext["frame_hw"],
                "crop_size": ext["crop_size"],
                "io_mode": ext["io_mode"],
                "extract_sec": ext["extract_sec"],
                "n_frames": d2["n_frames"],
                "n_chunks": d2["n_chunks"],
                "n_questions": d2["n_questions"],
                "ref_in_crop_pct": ext["ref_in_crop_pct"],
                "ref_masked_pct": ext["ref_masked_pct"],
                "ref_masked_given_in_crop_pct": ext["ref_masked_given_in_crop_pct"],
                "total_input_tokens": d2["total_input_tokens"],
                "total_output_tokens": d2["total_output_tokens"],
                "cost_usd": d2["cost_usd"],
                "api_latency_ms": d2["api_latency_ms"],
                "model": d2["model"],
                "resolution": d2["resolution"],
                "prohibited_fallback": d2["prohibited_fallback"],
                "prohibited_skipped": d2["prohibited_skipped"],
                "frames": d2["frames"],
            }
            atomic_write_json(SMOKE_DIR / f"{mid}.json", doc)

            # Check tail submission signal and position distribution
            dur = float(ext["duration_sec"])
            tail_subs = [
                f["submission_noul"]
                for f in d2["frames"]
                if float(f["t_sec"]) >= dur - 18.0
            ]
            pos_counts: dict[str, int] = {}
            for f in d2["frames"]:
                p = f["position_choice"]
                pos_counts[p] = pos_counts.get(p, 0) + 1

            row = {
                "idx": idx,
                "match_id": mid,
                "uniform": rec.get("uniform"),
                "score": f"{rec.get('final_points_a')}-{rec.get('final_points_b')}",
                "end_method": rec.get("end_method"),
                "n_pts_moms": len(pts_moms),
                "n_frames": d2["n_frames"],
                "extract_sec": ext["extract_sec"],
                "api_ms": d2["api_latency_ms"],
                "in_tokens": d2["total_input_tokens"],
                "cost_usd": d2["cost_usd"],
                "ref_in_crop_pct": ext["ref_in_crop_pct"],
                "ref_masked_pct": ext["ref_masked_pct"],
                "tail_sub_max": round(max(tail_subs) if tail_subs else 0.0, 3),
                "pos_counts": pos_counts,
                "sheet_path": str(sheet_path),
            }
            summary.append(row)
            print(
                f"[smoke {idx}/5] {mid} ({row['uniform']} {row['score']} {row['end_method']}) | "
                f"n={row['n_frames']} ext={row['extract_sec']}s api={row['api_ms']:.0f}ms "
                f"cost=${row['cost_usd']:.5f} ref_mask={row['ref_masked_pct']:.1f}% "
                f"tail_sub_max={row['tail_sub_max']:.3f}",
                flush=True,
            )
            print(f"    positions: {pos_counts}", flush=True)
    finally:
        gcs.close()

    tot_cost = sum(r["cost_usd"] for r in summary)
    mean_cost = tot_cost / max(1, len(summary))
    proj_409 = mean_cost * 409.0
    out_summary = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_sec": round(time.perf_counter() - t_all0, 2),
        "smoke5_cost_usd": round(tot_cost, 6),
        "mean_cost_per_match_usd": round(mean_cost, 6),
        "projected_409_cost_usd": round(proj_409, 2),
        "cumulative_ledger_usd": guard.spent_usd,
        "matches": summary,
    }
    atomic_write_json(SMOKE_DIR / "smoke5_summary.json", out_summary)
    print(
        f"\n[smoke5] DONE in {out_summary['wall_sec']}s | smoke5_cost=${tot_cost:.4f} "
        f"| mean=${mean_cost:.5f}/match | projected_409=${proj_409:.2f} | "
        f"ledger_total=${guard.spent_usd:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
