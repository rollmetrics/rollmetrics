#!/usr/bin/env python3
"""Evaluate Pure CV (v4 + fx2) + Gemini 4 Neon Agentic Video Hybrid on v2.4 Clean 216 Calibration.

Stages:
  smoke  : Run 2 pilot bouts (Mode B + Mode C) to verify API, token usage, latency, and cost.
  pilot  : Run 36-match stratified calibration pilot across Modes A, B, C, and D.
  scale  : Scale winning CV + Neon Agentic mode across all 216 clean v2.4 calibration matches.
  report : Recompute fusion ablations, Mode D Pareto curves, summary.json, and report.md from cache.

Safety invariants:
  - Strictly calibration v2.4 Gold 216 (`gold_hd_singlecam_ocr_clean == True`). Zero heldout access.
  - Strictly verified masked URIs (`"masked" in uri and "raw.mp4" not in uri`), audio stripped (`-an`).
  - Hard USD budget circuit breaker (`--max-budget-usd 25.0`).
  - Immediate atomic JSON caching per match; temp MP4s and Gemini Files always deleted in finally.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    BudgetGuard,
    CVMatchEvidence,
    aggregate_metrics,
    compute_match_score_metrics,
    evaluate_confidence_gated_cascade,
    fuse_cv_and_neon,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    run_batch_hybrid_async,
    sanitize_neon_events,
    select_stratified_pilot_36,
)

logger = logging.getLogger(__name__)

DEFAULT_DATASET = (
    REPO_ROOT
    / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
)
DEFAULT_SHARDS = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v4_combo_studentv2_trn55/shards"
)
DEFAULT_FX2 = REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_OUT = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24"

FUSION_MODES: tuple[str, ...] = (
    "neon_raw",
    "ref_confirmed",
    "cv_student_veto",
    "arm_enforced",
    "neon_verified",
    "prob_fusion",
)


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _build_cv_eval_row(rec: dict[str, Any], cv_ev: CVMatchEvidence) -> dict[str, Any]:
    gt_a = int(rec["in_clip_verified_points_a"])
    gt_b = int(rec["in_clip_verified_points_b"])
    m = compute_match_score_metrics(gt_a, gt_b, cv_ev.cv_pts_a, cv_ev.cv_pts_b)
    return {
        "match_id": cv_ev.match_id,
        "video_id": str(rec.get("video_id") or cv_ev.match_id),
        "hud_template": cv_ev.hud_template,
        "uniform": cv_ev.uniform,
        "duration_sec": cv_ev.duration_sec,
        "gt_pts": [gt_a, gt_b],
        "pred_pts": [cv_ev.cv_pts_a, cv_ev.cv_pts_b],
        "uncertainty_score": cv_ev.uncertainty_score,
        "latency_sec": 0.45,
        "estimated_cost_usd": 0.0,
        "pricing_table_cost_usd": 0.0,
        **m,
    }


def _build_neon_eval_row(
    rec: dict[str, Any],
    cv_ev: CVMatchEvidence,
    cached: dict[str, Any],
    fusion_mode: str = "neon_raw",
) -> dict[str, Any]:
    gt_a = int(rec["in_clip_verified_points_a"])
    gt_b = int(rec["in_clip_verified_points_b"])
    raw_parsed = cached.get("raw_parsed") or {}
    sanitized = sanitize_neon_events(raw_parsed, cv_ev.duration_sec)
    (pa, pb), _fused_evs = fuse_cv_and_neon(cv_ev, sanitized, mode=fusion_mode)
    m = compute_match_score_metrics(gt_a, gt_b, pa, pb)
    return {
        "match_id": cv_ev.match_id,
        "video_id": str(rec.get("video_id") or cv_ev.match_id),
        "hud_template": cv_ev.hud_template,
        "uniform": cv_ev.uniform,
        "duration_sec": cv_ev.duration_sec,
        "gt_pts": [gt_a, gt_b],
        "pred_pts": [pa, pb],
        "cv_pts": [cv_ev.cv_pts_a, cv_ev.cv_pts_b],
        "uncertainty_score": cv_ev.uncertainty_score,
        "latency_sec": round(float(cached.get("latency_ms", 0.0)) / 1000.0, 2),
        "input_tokens": int(cached.get("input_tokens", 0)),
        "output_tokens": int(cached.get("output_tokens", 0)),
        "thought_tokens": int(cached.get("thought_tokens", 0)),
        "estimated_cost_usd": float(cached.get("estimated_cost_usd", 0.0)),
        "pricing_table_cost_usd": float(cached.get("pricing_table_cost_usd", 0.0)),
        **m,
    }


def _load_cached_mode_results(cache_dir: Path, mode: str) -> dict[str, dict[str, Any]]:
    mode_dir = cache_dir / mode
    out: dict[str, dict[str, Any]] = {}
    if not mode_dir.is_dir():
        return out
    for p in sorted(mode_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("match_id"):
                out[str(data["match_id"])] = data
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Skipping corrupt cache file %s: %s", p.name, exc)
            continue
    return out


def _evaluate_subset(
    records: list[dict[str, Any]],
    cv_by_id: dict[str, CVMatchEvidence],
    mode_b_cache: dict[str, dict[str, Any]],
    mode_c_cache: dict[str, dict[str, Any]],
    mode_b_v2_cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cv_rows = [_build_cv_eval_row(r, cv_by_id[r["match_id"]]) for r in records]
    summary: dict[str, Any] = {
        "n_matches": len(records),
        "mode_a_pure_cv": aggregate_metrics(cv_rows),
    }

    for label, cache_map in (
        ("mode_b_full_neon", mode_b_cache),
        ("mode_b_v2_full_neon", mode_b_v2_cache or {}),
        ("mode_c_targeted_clips", mode_c_cache),
    ):
        covered = [r for r in records if r["match_id"] in cache_map]
        if not covered:
            continue
        fusions: dict[str, Any] = {}
        best_f_name = "neon_raw"
        best_f_mae = 1e9
        best_rows_by_id: dict[str, dict[str, Any]] = {}

        for fmode in FUSION_MODES:
            rows_f = [
                _build_neon_eval_row(r, cv_by_id[r["match_id"]], cache_map[r["match_id"]], fmode)
                for r in covered
            ]
            agg = aggregate_metrics(rows_f)
            fusions[fmode] = agg
            if agg["mean_mae_best"] < best_f_mae:
                best_f_mae = agg["mean_mae_best"]
                best_f_name = fmode
                best_rows_by_id = {row["match_id"]: row for row in rows_f}

        # Score buckets for best fusion
        buckets: dict[str, Any] = {}
        for bname, lo, hi in (("low_0_2", 0, 2), ("mid_3_7", 3, 7), ("high_8p", 8, 999)):
            sub_rows = [
                best_rows_by_id[r["match_id"]]
                for r in covered
                if lo <= (int(r["in_clip_verified_points_a"]) + int(r["in_clip_verified_points_b"])) <= hi
            ]
            if sub_rows:
                buckets[bname] = aggregate_metrics(sub_rows)

        # Mode D Confidence-Gated Cascade on covered subset
        covered_cv_rows = [_build_cv_eval_row(r, cv_by_id[r["match_id"]]) for r in covered]
        pareto = evaluate_confidence_gated_cascade(
            covered_cv_rows,
            best_rows_by_id,
            escalation_fracs=(0.0, 0.25, 0.30, 0.50, 0.72, 0.80, 1.0),
        )

        # Error taxonomy (top 10 worst bouts)
        worst = sorted(best_rows_by_id.values(), key=lambda x: (-x["err_best"], x["match_id"]))[:10]

        summary[label] = {
            "covered_n": len(covered),
            "best_fusion": best_f_name,
            "fusions": fusions,
            "best_score_buckets": buckets,
            "mode_d_cascade_pareto": pareto,
            "worst_bouts": [
                {
                    "match_id": w["match_id"],
                    "hud_template": w["hud_template"],
                    "gt_pts": w["gt_pts"],
                    "cv_pts": w["cv_pts"],
                    "pred_pts": w["pred_pts"],
                    "err_best": w["err_best"],
                    "err_exact": w["err_exact"],
                    "cost_usd": w["estimated_cost_usd"],
                }
                for w in worst
            ],
        }
    return summary


def _fmt_metrics_row(name: str, m: dict[str, Any]) -> str:
    return (
        f"| {name} | {m.get('n', 0)} | **{m.get('mean_mae_best', 0):.3f}** | "
        f"{m.get('mean_mae_exact_side', 0):.3f} | {m.get('median_err', 0):.2f} | "
        f"{m.get('p75_err', 0):.2f} | {m.get('p90_err', 0):.2f} | {m.get('p95_err', 0):.2f} | "
        f"{m.get('exact_match_pct', 0):.1f}% | {m.get('le_1pt_pct', 0):.1f}% | "
        f"{m.get('le_2pt_pct', 0):.1f}% | {m.get('side_consistency_pct', 0):.1f}% | "
        f"{m.get('mean_latency_sec', 0):.1f}s | ${m.get('mean_cost_usd_pricing_table', 0):.4f} "
        f"(${m.get('mean_cost_usd_conservative', 0):.4f}) |"
    )


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# RollMetrics CV (v4 + fx2) + Gemini 4 Neon Agentic Video Hybrid Benchmark (v2.4 Clean 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## Safety & Evaluation Guarantees",
        "- **Zero Scoreboard Leakage**: 100% of uploaded videos come strictly from verified `gcs_masked_uri` (`masked_v2.mp4` or `masked.mp4`, `leakage_check_passed == True`) with audio stripped (`-an`) prior to Gemini Files upload.",
        "- **Zero Heldout Access**: Strictly `split == \"calibration\"` (`v2.4` Gold `216` single-camera clean matches). Heldout split was never read.",
        "- **Dual Tariff Cost Reporting**: Cost columns show `pricing.py` tariff (`$1.50/$10.00` per 1M input/output tokens) followed in parentheses by conservative `gemini_cloud.py` tariff (`$3.00/$15.00` per 1M tokens). The `$25.00` hard budget circuit breaker enforced the conservative ceiling.",
        "- **Zero Disk / Remote File Bloat**: All temporary MP4s and Gemini Files API uploads were deleted in `finally:` blocks.",
        "",
    ]

    for sec_key, sec_title in (
        ("pilot_36", "Stage 1: 36-Match Stratified Calibration Pilot (9 per Broadcast Family)"),
        ("full_216", "Stage 2: Full 216 Clean v2.4 Calibration Evaluation"),
    ):
        sec = summary.get(sec_key)
        if not sec:
            continue
        lines.append(f"## {sec_title}")
        lines.append("")
        lines.append(
            "| Mode | N | Mean MAE (Best) | Mean MAE (Exact Side) | Median | p75 | p90 | p95 | "
            "Exact (0.0) | <=1 pt | <=2 pts | Side Cons. | Mean Lat. | Mean $/Match (Cons.) |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        lines.append(_fmt_metrics_row("Mode A: Pure CV v4 ($0)", sec["mode_a_pure_cv"]))

        for mkey, mlabel in (
            ("mode_b_full_neon", "Mode B: Full-Match CV+Neon Agentic"),
            ("mode_b_v2_full_neon", "Mode B v2: Full-Match CV+Neon Agentic (Combo V2)"),
            ("mode_c_targeted_clips", "Mode C: Targeted CV-Triggered Neon Clips"),
        ):
            mblk = sec.get(mkey)
            if not mblk:
                continue
            bf = mblk["best_fusion"]
            lines.append(_fmt_metrics_row(f"{mlabel} (`{bf}`)", mblk["fusions"][bf]))
            for fname, fagg in mblk["fusions"].items():
                if fname != bf:
                    lines.append(_fmt_metrics_row(f"  - fusion `{fname}`", fagg))

        lines.append("")

        # Find primary winning Neon block (highest coverage, then lowest MAE)
        win_key = None
        for cand in ("mode_b_v2_full_neon", "mode_b_full_neon", "mode_c_targeted_clips"):
            if cand not in sec or sec[cand].get("covered_n", 0) <= 0:
                continue
            if win_key is None:
                win_key = cand
                continue
            c_n = sec[cand]["covered_n"]
            w_n = sec[win_key]["covered_n"]
            c_mae = sec[cand]["fusions"][sec[cand]["best_fusion"]]["mean_mae_best"]
            w_mae = sec[win_key]["fusions"][sec[win_key]["best_fusion"]]["mean_mae_best"]
            if (c_n > w_n) or (c_n == w_n and c_mae < w_mae):
                win_key = cand

        if win_key:
            wblk = sec[win_key]
            bf = wblk["best_fusion"]
            wagg = wblk["fusions"][bf]

            lines.append(f"### Per-Broadcast Breakdown (`{win_key}` / `{bf}` vs Pure CV v4)")
            lines.append("")
            lines.append(
                "| Broadcast Family | N | CV v4 MAE | Hybrid MAE | CV Exact % | Hybrid Exact % | Hybrid <=1 pt | Hybrid <=2 pts | Hybrid p90 |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            cv_fams = sec["mode_a_pure_cv"].get("by_family", {})
            hy_fams = wagg.get("by_family", {})
            for fam in BROADCAST_FAMILIES:
                cf = cv_fams.get(fam, {})
                hf = hy_fams.get(fam, {})
                if not hf:
                    continue
                lines.append(
                    f"| `{fam}` | {hf['n']} | {cf.get('mean_mae_best', 0):.3f} | "
                    f"**{hf['mean_mae_best']:.3f}** | {cf.get('exact_match_pct', 0):.1f}% | "
                    f"**{hf['exact_match_pct']:.1f}%** | {hf['le_1pt_pct']:.1f}% | "
                    f"{hf['le_2pt_pct']:.1f}% | {hf['p90_err']:.2f} |"
                )
            lines.append("")

            if wblk.get("best_score_buckets"):
                lines.append(f"### Score Bucket Breakdown (`{win_key}` / `{bf}`)")
                lines.append("")
                lines.append("| GT Score Bucket | N | Mean MAE | Median | p90 | Exact % | <=1 pt | <=2 pts |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for bname in ("low_0_2", "mid_3_7", "high_8p"):
                    bm = wblk["best_score_buckets"].get(bname)
                    if bm:
                        lines.append(
                            f"| `{bname}` | {bm['n']} | **{bm['mean_mae_best']:.3f}** | "
                            f"{bm['median_err']:.2f} | {bm['p90_err']:.2f} | {bm['exact_match_pct']:.1f}% | "
                            f"{bm['le_1pt_pct']:.1f}% | {bm['le_2pt_pct']:.1f}% |"
                        )
                lines.append("")

            lines.append(f"### Mode D: Confidence-Gated Hybrid Cascade Pareto Curve (Out-of-Fold, `{win_key}`)")
            lines.append("")
            lines.append(
                "| Escalation Tier | Escalated N (%) | Mean MAE (Best) | Median | p90 | Exact % | <=1 pt | <=2 pts | Mean $/Match (Cons.) |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for pt in wblk.get("mode_d_cascade_pareto", []):
                lines.append(
                    f"| Target {pt['target_escalation_pct']:.0f}% | {pt['actual_escalated']} ({pt['actual_escalation_pct']:.1f}%) | "
                    f"**{pt['mean_mae_best']:.3f}** | {pt['median_err']:.2f} | {pt['p90_err']:.2f} | "
                    f"{pt['exact_match_pct']:.1f}% | {pt['le_1pt_pct']:.1f}% | {pt['le_2pt_pct']:.1f}% | "
                    f"${pt['mean_cost_usd_pricing_table']:.4f} (${pt['mean_cost_usd_conservative']:.4f}) |"
                )
            lines.append("")

            if wblk.get("worst_bouts"):
                lines.append(f"### Top Remaining Errors (`{win_key}` / `{bf}`)")
                lines.append("")
                lines.append("| Match ID | Broadcast | GT | CV v4 | Hybrid | Best Err | Exact-Side Err |")
                lines.append("| --- | --- | --- | --- | --- | ---: | ---: |")
                for wb in wblk["worst_bouts"][:10]:
                    lines.append(
                        f"| `{wb['match_id']}` | `{wb['hud_template']}` | {wb['gt_pts']} | "
                        f"{wb['cv_pts']} | {wb['pred_pts']} | {wb['err_best']:.1f} | {wb['err_exact']:.1f} |"
                    )
                lines.append("")

    if summary.get("total_spend"):
        ts = summary["total_spend"]
        lines.append("## Total API Spend Summary (All Cached Calls)")
        lines.append(
            f"- Calls cached across modes: `{ts['total_cached_calls']}` "
            f"(Mode B: `{ts['mode_b_calls']}`, Mode B v2: `{ts['mode_b_v2_calls']}`, Mode C: `{ts['mode_c_calls']}`)"
        )
        lines.append(
            f"- Total input tokens: `{ts['total_input_tokens']:,}`, output tokens: `{ts['total_output_tokens']:,}`, "
            f"thought tokens: `{ts['total_thought_tokens']:,}`"
        )
        lines.append(
            f"- Total USD (`pricing.py` $1.50/$10.00): **${ts['total_cost_pricing_table_usd']:.4f}**"
        )
        lines.append(
            f"- Total USD (`gemini_cloud.py` conservative $3.00/$15.00): **${ts['total_cost_conservative_usd']:.4f}**"
        )
        lines.append("")

    return "\n".join(lines)


def _compute_total_spend_from_cache(cache_dir: Path) -> dict[str, Any]:
    tot_in = tot_out = tot_th = 0
    tot_cons = tot_tbl = 0.0
    counts = {}
    for m in ("mode_b", "mode_b_v2", "mode_c"):
        cmap = _load_cached_mode_results(cache_dir, m)
        counts[m] = len(cmap)
        for d in cmap.values():
            tot_in += int(d.get("input_tokens", 0))
            tot_out += int(d.get("output_tokens", 0))
            tot_th += int(d.get("thought_tokens", 0))
            tot_cons += float(d.get("estimated_cost_usd", 0.0))
            tot_tbl += float(d.get("pricing_table_cost_usd", 0.0))
    return {
        "total_cached_calls": sum(counts.values()),
        "mode_b_calls": counts["mode_b"],
        "mode_b_v2_calls": counts["mode_b_v2"],
        "mode_c_calls": counts["mode_c"],
        "total_input_tokens": tot_in,
        "total_output_tokens": tot_out,
        "total_thought_tokens": tot_th,
        "total_cost_conservative_usd": round(tot_cons, 4),
        "total_cost_pricing_table_usd": round(tot_tbl, 4),
    }


def write_reports(
    out_dir: Path,
    all_records: list[dict[str, Any]],
    pilot_records: list[dict[str, Any]],
    cv_by_id: dict[str, CVMatchEvidence],
) -> dict[str, Any]:
    cache_dir = out_dir / "cache"
    mb = _load_cached_mode_results(cache_dir, "mode_b")
    mb2 = _load_cached_mode_results(cache_dir, "mode_b_v2")
    mc = _load_cached_mode_results(cache_dir, "mode_c")

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET.relative_to(REPO_ROOT)),
        "clean_calibration_count": len(all_records),
        "pilot_36_match_ids": [r["match_id"] for r in pilot_records],
        "pilot_36": _evaluate_subset(pilot_records, cv_by_id, mb, mc, mb2),
        "full_216": _evaluate_subset(all_records, cv_by_id, mb, mc, mb2),
        "total_spend": _compute_total_spend_from_cache(cache_dir),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown_report(summary), encoding="utf-8")
    return summary


async def main_async(args: argparse.Namespace) -> int:
    _setup_logging(args.verbose)
    all_records = load_clean_v24_calibration_records(Path(args.dataset))
    logger.info("Loaded %d clean v2.4 calibration matches (100%% masked, zero heldout).", len(all_records))

    cv_by_id: dict[str, CVMatchEvidence] = {
        r["match_id"]: load_cv_evidence(r, Path(args.shards), Path(args.fx2))
        for r in all_records
    }
    pilot_records = select_stratified_pilot_36(all_records)
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Pre-load existing spend from cache so the $25 circuit breaker applies cumulatively across stages!
    existing_spend = _compute_total_spend_from_cache(cache_dir)
    guard = BudgetGuard(max_budget_usd=float(args.max_budget_usd))
    guard.spent_conservative_usd = float(existing_spend["total_cost_conservative_usd"])
    guard.spent_pricing_table_usd = float(existing_spend["total_cost_pricing_table_usd"])
    guard.total_input_tokens = int(existing_spend["total_input_tokens"])
    guard.total_output_tokens = int(existing_spend["total_output_tokens"])
    guard.total_thought_tokens = int(existing_spend["total_thought_tokens"])
    guard.call_count = int(existing_spend["total_cached_calls"])
    logger.info(
        "Initialized cumulative BudgetGuard: prior_cons=$%.4f (pricing_tbl=$%.4f) / cap=$%.2f",
        guard.spent_conservative_usd,
        guard.spent_pricing_table_usd,
        guard.max_budget_usd,
    )

    if args.stage == "smoke":
        # Pick 2 representative pilot matches: 1 high-score + 1 low/mid-score
        smoke_recs = [pilot_records[2], pilot_records[4]]
        for mode in ("mode_b", "mode_c"):
            res, errs = await run_batch_hybrid_async(
                smoke_recs,
                cv_by_id,
                mode=mode,
                cache_dir=cache_dir,
                model=args.model,
                thinking_level=args.thinking_level,
                service_tier=args.service_tier,
                concurrency=2,
                budget_guard=guard,
                strict_combo_v2=args.strict_combo_v2,
                force_refresh=args.force_refresh,
            )
            logger.info("Smoke %s done: ok=%d err=%d spend=%s", mode, len(res), len(errs), guard.snapshot())
    elif args.stage == "pilot":
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for mode in modes:
            use_v2 = (mode == "mode_b_v2") or args.strict_combo_v2
            actual_mode = "mode_b" if mode == "mode_b_v2" else mode
            # Store mode_b_v2 in its own cache subdir if requested
            if mode == "mode_b_v2":
                # Temporarily pass mode="mode_b" with custom cache sub-routing via strict_combo_v2
                pass
            res, errs = await run_batch_hybrid_async(
                pilot_records,
                cv_by_id,
                mode=actual_mode,
                cache_dir=cache_dir if mode != "mode_b_v2" else (cache_dir / "_v2_wrap"),
                model=args.model,
                thinking_level=args.thinking_level,
                service_tier=args.service_tier,
                concurrency=args.concurrency,
                budget_guard=guard,
                strict_combo_v2=use_v2,
                force_refresh=args.force_refresh,
            )
            if mode == "mode_b_v2":
                # Move cached files cleanly into cache/mode_b_v2/
                src_sub = cache_dir / "_v2_wrap" / "mode_b"
                dst_sub = cache_dir / "mode_b_v2"
                dst_sub.mkdir(parents=True, exist_ok=True)
                if src_sub.is_dir():
                    for p in src_sub.glob("*.json"):
                        p.replace(dst_sub / p.name)
            logger.info("Pilot %s done: ok=%d err=%d spend=%s", mode, len(res), len(errs), guard.snapshot())
    elif args.stage == "scale":
        wmode = args.winning_mode
        use_v2 = (wmode == "mode_b_v2") or args.strict_combo_v2
        actual_mode = "mode_b" if wmode == "mode_b_v2" else wmode
        target_cache = cache_dir if wmode != "mode_b_v2" else (cache_dir / "_v2_wrap")
        # Order matches by uncertainty descending so if budget cap ever hits, highest-value bouts are already scored
        ordered = sorted(
            all_records,
            key=lambda r: (-cv_by_id[r["match_id"]].uncertainty_score, r["match_id"]),
        )
        res, errs = await run_batch_hybrid_async(
            ordered,
            cv_by_id,
            mode=actual_mode,
            cache_dir=target_cache,
            model=args.model,
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            concurrency=args.concurrency,
            budget_guard=guard,
            strict_combo_v2=use_v2,
            force_refresh=args.force_refresh,
        )
        if wmode == "mode_b_v2":
            src_sub = cache_dir / "_v2_wrap" / "mode_b"
            dst_sub = cache_dir / "mode_b_v2"
            dst_sub.mkdir(parents=True, exist_ok=True)
            if src_sub.is_dir():
                for p in src_sub.glob("*.json"):
                    p.replace(dst_sub / p.name)
        logger.info("Scale %s done: ok=%d err=%d spend=%s", wmode, len(res), len(errs), guard.snapshot())
    elif args.stage == "report":
        pass
    else:
        raise ValueError(f"Unknown stage: {args.stage}")

    summary = write_reports(out_dir, all_records, pilot_records, cv_by_id)
    logger.info("Wrote %s and %s", out_dir / "summary.json", out_dir / "report.md")
    print(json.dumps(summary["total_spend"], indent=2))
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CV (v4) + Gemini 4 Neon Agentic Video Hybrid Evaluator")
    p.add_argument("--stage", choices=("smoke", "pilot", "scale", "report"), required=True)
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--shards", default=str(DEFAULT_SHARDS))
    p.add_argument("--fx2", default=str(DEFAULT_FX2))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--model", default="gemini-4-neon")
    p.add_argument("--thinking-level", default="medium", choices=("low", "medium", "high"))
    p.add_argument("--service-tier", default="standard", choices=("standard", "flex", "priority"))
    p.add_argument("--modes", default="mode_b,mode_c", help="Comma-separated modes for pilot stage.")
    p.add_argument("--winning-mode", default="mode_b", choices=("mode_b", "mode_b_v2", "mode_c"))
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--max-budget-usd", type=float, default=25.0)
    p.add_argument("--strict-combo-v2", action="store_true")
    p.add_argument("--force-refresh", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
