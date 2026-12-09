#!/usr/bin/env python3
"""Targeted gemini-decision-1 (System-1 Calibrated Decisions API) dispute-veto runner & OOF evaluator.

Zero-leakage, calibration-only experiment on v2.4 Clean 216 matches:
1. Collects disputed events (`neon_only`, `v5_rescue`, and 1-to-1 `agreed_val_disagree`)
   output by Layer 2A + Whole-Match IBJJF State Graph (`caccf88`).
2. Downloads each required masked GCS MP4 ONCE (`assert_masked_calibration_record`), slices
   no-audio (`-an`) 8-second `[-4s, +4s]` clips, calls `gemini-decision-1` (`v1beta`), caches
   each verdict atomically under `benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/decision1_disputes/`,
   and deletes the downloaded MP4 immediately in `finally:`.
3. Fits all `Decision1VetoConfig` thresholds strictly inside 12-Fold LOVO (`video_id`) AND
   4-Fold LOFO (`hud_template`) and writes `decision1_veto_eval.{json,md}`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.config import get_settings
from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    BudgetExceededError,
    BudgetGuard,
    CVMatchEvidence,
    Decision1VetoConfig,
    EventArbitrationConfig,
    PreCallCVFeatures,
    aggregate_metrics,
    apply_decision1_dispute_veto,
    apply_whole_match_ibjjf_state_constraints,
    arbitrate_v5_and_neon_events,
    assert_masked_calibration_record,
    call_decision1_dispute_clip,
    collect_disputed_events_for_decision1,
    compute_match_score_metrics,
    compute_precall_rule_priority,
    cut_masked_dispute_clip_mp4,
    download_masked_gcs_video,
    evaluate_oof_router_pareto,
    extract_precall_cv_features,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
)

logger = logging.getLogger(__name__)

DEFAULT_DATASET = (
    REPO_ROOT
    / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
)
DEFAULT_V5_SHARDS = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v5_overnight_pure_cv/shards"
)
DEFAULT_FX2 = REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_NEON_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/mode_b"
)
DEFAULT_D1_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/decision1_disputes"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/decision1_veto_eval"
)

FAMOUS_CASE_IDS: tuple[str, ...] = (
    "fac_cbjj_hud_XYDpt34co0U_14060",
    "fac_cbjj_hud_KferX2roQCo_19220",
    "fac_ibjjf_hud_1TXZKaNWtHE_03988",
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_09524",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_20586",
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_19452",
)

# Clean, compact, interpretable grid of Decision-1 veto thresholds (fit strictly inside each OOF fold)
D1_CANDIDATE_GRID: tuple[Decision1VetoConfig, ...] = (
    # No-op baseline (always in pool so OOF can fall back cleanly if D1 does not help)
    Decision1VetoConfig(neon_only_min_ref_p=0.0, neon_only_max_p0=1.01, neon_only_max_v5_tot=99, neon_only_max_neon_conf=1.0),
    # Global neon_only veto (no v5 activity cap)
    Decision1VetoConfig(neon_only_min_ref_p=0.35, neon_only_max_p0=1.01, neon_only_max_v5_tot=99, neon_only_max_neon_conf=1.0),
    Decision1VetoConfig(neon_only_min_ref_p=0.45, neon_only_max_p0=1.01, neon_only_max_v5_tot=99, neon_only_max_neon_conf=1.0),
    # Joint Neon uncertainty + Decision-1 veto
    Decision1VetoConfig(neon_only_min_ref_p=0.35, neon_only_max_p0=1.01, neon_only_max_v5_tot=99, neon_only_max_neon_conf=0.93),
    Decision1VetoConfig(neon_only_min_ref_p=0.45, neon_only_max_p0=1.01, neon_only_max_v5_tot=99, neon_only_max_neon_conf=0.93),
    # Low/mid-activity CV gated Decision-1 veto (protects high-score rapid combos on v5_tot > max_v5)
    Decision1VetoConfig(neon_only_min_ref_p=0.35, neon_only_max_p0=1.01, neon_only_max_v5_tot=6, neon_only_max_neon_conf=1.0),
    Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_p0=1.01, neon_only_max_v5_tot=6, neon_only_max_neon_conf=1.0),
    Decision1VetoConfig(neon_only_min_ref_p=0.45, neon_only_max_p0=1.01, neon_only_max_v5_tot=6, neon_only_max_neon_conf=1.0),
    Decision1VetoConfig(neon_only_min_ref_p=0.45, neon_only_max_p0=1.01, neon_only_max_v5_tot=6, neon_only_max_neon_conf=0.95),
    Decision1VetoConfig(neon_only_min_ref_p=0.45, neon_only_max_p0=1.01, neon_only_max_v5_tot=4, neon_only_max_neon_conf=1.0),
    Decision1VetoConfig(neon_only_min_ref_p=0.45, neon_only_max_p0=1.01, neon_only_max_v5_tot=8, neon_only_max_neon_conf=1.0),
    # Plus agreed value override check
    Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_p0=1.01, neon_only_max_v5_tot=6, neon_only_max_neon_conf=1.0, val_override_min_p=0.70),
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_d1_cache(cache_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not cache_dir.is_dir():
        return out
    for p in sorted(cache_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("dispute_key"):
                out[str(d["dispute_key"])] = d
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Skipping corrupt d1 cache %s: %s", p.name, exc)
    return out


def _make_row(
    rec: dict[str, Any],
    pred_a: int,
    pred_b: int,
    *,
    latency_sec: float,
    cost_cons: float,
    cost_tbl: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gt_a = int(rec["in_clip_verified_points_a"])
    gt_b = int(rec["in_clip_verified_points_b"])
    m = compute_match_score_metrics(gt_a, gt_b, pred_a, pred_b)
    row = {
        "match_id": str(rec["match_id"]),
        "video_id": str(rec["video_id"]),
        "hud_template": str(rec["hud_template"]),
        "gt_pts": [gt_a, gt_b],
        "pred_pts": [int(pred_a), int(pred_b)],
        "latency_sec": round(float(latency_sec), 2),
        "estimated_cost_usd": round(float(cost_cons), 6),
        "pricing_table_cost_usd": round(float(cost_tbl), 6),
        **m,
    }
    if extra:
        row.update(extra)
    return row


def collect_decision1_verdicts(
    records: list[dict[str, Any]],
    disputes_by_match: dict[str, list[dict[str, Any]]],
    cache_dir: Path,
    *,
    max_budget_usd: float = 0.50,
    concurrency: int = 4,
    limit_matches: int | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Downloads each required masked GCS MP4 once, runs gemini-decision-1 on its clips, and cleans up."""
    from google import genai

    cfg = get_settings()
    api_key = (cfg.gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY is missing.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _load_d1_cache(cache_dir)

    guard = BudgetGuard(max_budget_usd=float(max_budget_usd))
    for d in cached.values():
        c = float(d.get("cost_usd", 0.0))
        guard.spent_conservative_usd = round(guard.spent_conservative_usd + c, 6)
        guard.spent_pricing_table_usd = round(guard.spent_pricing_table_usd + c, 6)
        guard.total_input_tokens += int(d.get("input_tokens", 0))
        guard.call_count += 1

    rec_by_id = {str(r["match_id"]): r for r in records}
    pending_matches: list[tuple[str, list[dict[str, Any]]]] = []
    for mid, dlist in sorted(disputes_by_match.items()):
        missing = [d for d in dlist if d["dispute_key"] not in cached]
        if missing:
            pending_matches.append((mid, missing))
    if limit_matches is not None:
        pending_matches = pending_matches[: int(limit_matches)]

    logger.info(
        "Decision-1 collection: %d already cached, %d pending matches (%d clips), prior_spend=$%.4f/$%.2f",
        len(cached),
        len(pending_matches),
        sum(len(v) for _, v in pending_matches),
        guard.spent_conservative_usd,
        guard.max_budget_usd,
    )

    if not pending_matches:
        return cached, guard.snapshot()

    def _process_match(mid: str, missing_disputes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rec = rec_by_id[mid]
        safe_uri = assert_masked_calibration_record(rec)
        guard.check_can_spend(reserve_usd=0.002 * len(missing_disputes))
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        results_m: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix=f"rm_d1_{mid[:14]}_") as tmp_str:
            local_mp4 = Path(tmp_str) / "masked.mp4"
            try:
                download_masked_gcs_video(safe_uri, local_mp4)
                for disp in missing_disputes:
                    guard.check_can_spend(reserve_usd=0.002)
                    mp4_bytes, t0, clip_dur = cut_masked_dispute_clip_mp4(
                        local_mp4,
                        float(disp["timestamp_sec"]),
                        float(disp["duration_sec"]),
                        half_window_sec=4.0,
                        width=768,
                        fps=3,
                    )
                    verdict = call_decision1_dispute_clip(
                        client,
                        mp4_bytes,
                        disp,
                        t0=t0,
                        clip_dur=clip_dur,
                        budget_guard=guard,
                    )
                    _atomic_write_json(cache_dir / f"{disp['dispute_key']}.json", verdict)
                    results_m.append(verdict)
                    logger.info(
                        "[D1 %s] %s +%d (%s) p_ref=%.3f p0=%.3f choice=%s p_resig=%.3f tok=%d cost=$%.5f tot=$%.4f",
                        mid,
                        disp["dispute_kind"],
                        int(disp["proposed_points"]),
                        f"t={disp['timestamp_sec']:.1f}s",
                        verdict["p_ref_confirms_points"],
                        float((verdict.get("clip_points_probs") or {}).get("0", 0.0)),
                        verdict["clip_points_choice"],
                        verdict["p_is_resignal_duplicate"],
                        verdict["input_tokens"],
                        verdict["cost_usd"],
                        guard.spent_conservative_usd,
                    )
            finally:
                with contextlib.suppress(OSError):
                    if local_mp4.exists():
                        local_mp4.unlink()
        return results_m

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as ex:
        futs = {ex.submit(_process_match, mid, dlist): mid for mid, dlist in pending_matches}
        for fut in as_completed(futs):
            mid = futs[fut]
            try:
                for v in fut.result():
                    cached[str(v["dispute_key"])] = v
            except BudgetExceededError as exc:
                logger.error("Decision-1 budget cap hit at %s: %s", mid, exc)
                break
            except Exception:
                logger.exception("Decision-1 match failed for %s", mid)

    return cached, guard.snapshot()


def _run_oof_scheme(
    records: list[dict[str, Any]],
    cv_rows_by_id: dict[str, dict[str, Any]],
    base_l2_rows_by_id: dict[str, dict[str, Any]],
    rule_scores: np.ndarray,
    d1_grid_rows: dict[int, dict[str, dict[str, Any]]],
    group_key: str,
) -> dict[str, Any]:
    groups = sorted({str(r[group_key]) for r in records})
    d1_nested_rows_by_id: dict[str, dict[str, Any]] = {}
    fold_configs: dict[str, dict[str, Any]] = {}

    for g in groups:
        tr_ids = [str(r["match_id"]) for r in records if str(r[group_key]) != g]
        te_recs = [r for r in records if str(r[group_key]) == g]
        best_idx = min(
            range(len(D1_CANDIDATE_GRID)),
            key=lambda idx: sum(float(d1_grid_rows[idx][mid]["err_best"]) for mid in tr_ids),
        )
        cfg = D1_CANDIDATE_GRID[best_idx]
        fold_configs[g] = {
            "grid_index": best_idx,
            "neon_only_min_ref_p": cfg.neon_only_min_ref_p,
            "neon_only_max_v5_tot": cfg.neon_only_max_v5_tot,
            "neon_only_max_neon_conf": cfg.neon_only_max_neon_conf,
            "resignal_veto_p": cfg.resignal_veto_p,
            "val_override_min_p": cfg.val_override_min_p,
        }
        for r in te_recs:
            mid = str(r["match_id"])
            d1_nested_rows_by_id[mid] = d1_grid_rows[best_idx][mid]

    fracs = (0.0, 0.25, 0.30, 0.50, 0.65, 0.75, 0.85, 1.0)
    pareto_base = evaluate_oof_router_pareto(
        records, cv_rows_by_id, base_l2_rows_by_id, rule_scores, group_key, fracs
    )
    # Strictly nested joint selection per escalation tier on training folds only!
    pareto_d1: list[dict[str, Any]] = []
    dec75: dict[str, dict[str, Any]] = {}
    rows75: list[dict[str, Any]] = []
    for frac in fracs:
        blended: list[dict[str, Any]] = []
        esc_n = 0
        for g in groups:
            tr_idx = [i for i, r in enumerate(records) if str(r[group_key]) != g]
            te_idx = [i for i, r in enumerate(records) if str(r[group_key]) == g]
            if frac <= 0.0:
                thr = float("inf")
            elif frac >= 1.0:
                thr = float("-inf")
            else:
                thr = float(np.quantile(rule_scores[tr_idx], 1.0 - frac))
            tr_esc_ids = [str(records[i]["match_id"]) for i in tr_idx if float(rule_scores[i]) >= thr]
            if tr_esc_ids:
                best_tier_idx = min(
                    range(len(D1_CANDIDATE_GRID)),
                    key=lambda idx: sum(float(d1_grid_rows[idx][mid]["err_best"]) for mid in tr_esc_ids),
                )
            else:
                best_tier_idx = 0
            for i in te_idx:
                mid = str(records[i]["match_id"])
                esc = bool(float(rule_scores[i]) >= thr)
                if esc:
                    esc_n += 1
                    chosen = d1_grid_rows[best_tier_idx][mid]
                else:
                    chosen = cv_rows_by_id[mid]
                blended.append(chosen)
                if abs(frac - 0.75) < 1e-6:
                    rows75.append(chosen)
                    dec75[mid] = {
                        "escalated": esc,
                        "chosen_pts": chosen["pred_pts"],
                        "chosen_err": chosen["err_best"],
                        "d1_stats": chosen.get("d1_stats") or {},
                    }
        agg = aggregate_metrics(blended)
        pareto_d1.append(
            {
                "target_escalation_pct": round(100.0 * frac, 1),
                "actual_escalated": esc_n,
                "actual_escalation_pct": round(100.0 * esc_n / len(records), 1),
                **agg,
            }
        )

    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "fold_configs": fold_configs,
        "base_100pct": aggregate_metrics(list(base_l2_rows_by_id.values())),
        "d1_nested_100pct": aggregate_metrics(list(d1_nested_rows_by_id.values())),
        "pareto_caccf88_base": pareto_base,
        "pareto_with_decision1": pareto_d1,
        "recommended_75pct": aggregate_metrics(rows75),
        "dec75": dec75,
        "d1_nested_rows_by_id": d1_nested_rows_by_id,
    }


def _fmt_row(label: str, m: dict[str, Any], esc_str: str) -> str:
    return (
        f"| {label} | {esc_str} | ${m.get('mean_cost_usd_pricing_table', 0.0):.4f} "
        f"(${m.get('mean_cost_usd_conservative', 0.0):.4f}) | **{m.get('mean_mae_best', 0.0):.4f}** | "
        f"{m.get('mean_mae_exact_side', 0.0):.4f} | {m.get('median_err', 0.0):.2f} | "
        f"{m.get('p75_err', 0.0):.2f} | {m.get('p90_err', 0.0):.2f} | {m.get('p95_err', 0.0):.2f} | "
        f"{m.get('exact_match_pct', 0.0):.1f}% | {m.get('le_1pt_pct', 0.0):.1f}% | "
        f"{m.get('le_2pt_pct', 0.0):.1f}% | {m.get('side_consistency_pct', 0.0):.1f}% |"
    )


def render_markdown(summary: dict[str, Any]) -> str:
    lovo = summary["lovo_12fold"]
    lofo = summary["lofo_4fold"]
    sp = summary["decision1_spend"]
    lines: list[str] = [
        "# RollMetrics `gemini-decision-1` Targeted Dispute-Veto Evaluation (v2.4 Clean 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## API Spend & Zero-Leakage Audit",
        f"- **Total `gemini-decision-1` clips evaluated**: `{sp['total_clips']}` across `{sp['unique_matches']}` matches (`neon_only={sp['by_kind'].get('neon_only', 0)}`, `v5_rescue={sp['by_kind'].get('v5_rescue', 0)}`, `agreed_val_disagree={sp['by_kind'].get('agreed_val_disagree', 0)}`).",
        f"- **Total `gemini-decision-1` input tokens**: `{sp['total_input_tokens']:,}` | **Total actual spend**: **${sp['total_cost_usd']:.5f}** (`${sp['mean_cost_per_clip_usd']:.5f}`/clip, `${sp['mean_cost_per_216_match_usd']:.5f}`/match across 216 bouts; cap `$0.50`).",
        f"- **Mean latency per clip**: `{sp['mean_latency_ms']:.0f} ms` | **Safety-blocked clips**: `{sp['blocked_clips']}`.",
        "- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), temp MP4s unlinked in `finally:`, zero heldout access.",
        "",
        "## Headline Comparison vs `caccf88` Baseline (All 216 Clean v2.4 Matches)",
        "",
        "| System | Escalation | Total $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_row("Pure CV v5 ($0)", summary["pure_cv_v5"], "0.0% (0)"),
        _fmt_row("`caccf88` Base: L2A + State Graph (100%)", lovo["base_100pct"], "100.0% (216)"),
        _fmt_row("`caccf88` + Decision-1 Nested-OOF (100%, LOVO)", lovo["d1_nested_100pct"], "100.0% (216)"),
        _fmt_row("`caccf88` + Decision-1 Nested-OOF (100%, LOFO)", lofo["d1_nested_100pct"], "100.0% (216)"),
        _fmt_row("`caccf88` Base: Rule Gate ~50% (LOVO)", lovo["pareto_caccf88_base"][3], f"{lovo['pareto_caccf88_base'][3]['actual_escalation_pct']:.1f}% ({lovo['pareto_caccf88_base'][3]['actual_escalated']})"),
        _fmt_row("**Rule Gate + L2A + SG + Decision-1 ~50% (LOVO)**", lovo["pareto_with_decision1"][3], f"{lovo['pareto_with_decision1'][3]['actual_escalation_pct']:.1f}% ({lovo['pareto_with_decision1'][3]['actual_escalated']})"),
        _fmt_row("`caccf88` Base: Rule Gate ~75% (LOVO)", lovo["pareto_caccf88_base"][5], f"{lovo['pareto_caccf88_base'][5]['actual_escalation_pct']:.1f}% ({lovo['pareto_caccf88_base'][5]['actual_escalated']})"),
        _fmt_row("**Rule Gate + L2A + SG + Decision-1 ~75% (LOVO)**", lovo["pareto_with_decision1"][5], f"{lovo['pareto_with_decision1'][5]['actual_escalation_pct']:.1f}% ({lovo['pareto_with_decision1'][5]['actual_escalated']})"),
        _fmt_row("`caccf88` Base: Rule Gate ~75% (LOFO)", lofo["pareto_caccf88_base"][5], f"{lofo['pareto_caccf88_base'][5]['actual_escalation_pct']:.1f}% ({lofo['pareto_caccf88_base'][5]['actual_escalated']})"),
        _fmt_row("**Rule Gate + L2A + SG + Decision-1 ~75% (LOFO)**", lofo["pareto_with_decision1"][5], f"{lofo['pareto_with_decision1'][5]['actual_escalation_pct']:.1f}% ({lofo['pareto_with_decision1'][5]['actual_escalated']})"),
        "",
    ]

    for title, blk in (
        ("12-Fold Leave-One-Video-Out (LOVO by `video_id`)", lovo),
        ("4-Fold Leave-One-Family-Out (LOFO by `hud_template`)", lofo),
    ):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Target Tier | Escalation | Total $/Match (Cons.) | Base MAE (`caccf88`) | **With Decision-1 MAE** | Delta MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for pb, pd in zip(blk["pareto_caccf88_base"], blk["pareto_with_decision1"], strict=True):
            delta = pd["mean_mae_best"] - pb["mean_mae_best"]
            lines.append(
                f"| Target {pd['target_escalation_pct']:.0f}% | {pd['actual_escalation_pct']:.1f}% ({pd['actual_escalated']}) | "
                f"${pd['mean_cost_usd_pricing_table']:.4f} (${pd['mean_cost_usd_conservative']:.4f}) | "
                f"{pb['mean_mae_best']:.4f} | **{pd['mean_mae_best']:.4f}** | {delta:+.4f} | "
                f"{pd['median_err']:.2f} | {pd['p75_err']:.2f} | {pd['p90_err']:.2f} | {pd['p95_err']:.2f} | "
                f"{pd['exact_match_pct']:.1f}% | {pd['le_1pt_pct']:.1f}% | {pd['le_2pt_pct']:.1f}% | {pd['side_consistency_pct']:.1f}% |"
            )
        lines.append("")

        lines.append("### Per-Broadcast Breakdown at ~75% Escalation (`caccf88` Base vs + Decision-1)")
        lines.append("")
        lines.append("| Broadcast Family | N | v5 MAE | `caccf88` Base MAE | **+ Decision-1 MAE** | +D1 Exact % | +D1 <=1 pt | +D1 <=2 pts | +D1 p90 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        cv_f = summary["pure_cv_v5"]["by_family"]
        b_f = blk["pareto_caccf88_base"][5]["by_family"]
        d_f = blk["pareto_with_decision1"][5]["by_family"]
        for fam in BROADCAST_FAMILIES:
            if fam in d_f:
                lines.append(
                    f"| `{fam}` | {d_f[fam]['n']} | {cv_f[fam]['mean_mae_best']:.4f} | "
                    f"{b_f[fam]['mean_mae_best']:.4f} | **{d_f[fam]['mean_mae_best']:.4f}** | "
                    f"{d_f[fam]['exact_match_pct']:.1f}% | {d_f[fam]['le_1pt_pct']:.1f}% | "
                    f"{d_f[fam]['le_2pt_pct']:.1f}% | {d_f[fam]['p90_err']:.2f} |"
                )
        lines.append("")

    lines.append("## Key Famous Cases (12-Fold LOVO ~75%)")
    lines.append("")
    lines.append("| Match ID | Broadcast | GT | v5 | `caccf88` Base | **+ Decision-1** | Err Base -> +D1 | D1 Clips Summary |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for ex in summary["famous_cases"]:
        lines.append(
            f"| `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | {ex['v5_pts']} | "
            f"{ex['base_pts']} | **{ex['d1_pts']}** | {ex['err_base']:.1f} -> **{ex['err_d1']:.1f}** | {ex['d1_note']} |"
        )
    lines.append("")

    lines.append("## Newly Fixed & Regressed Matches (12-Fold LOVO ~75%)")
    lines.append("")
    lines.append(f"- **Improved bouts**: `{len(summary['improved_matches'])}` | **Regressed bouts**: `{len(summary['regressed_matches'])}`")
    lines.append("")
    if summary["improved_matches"] or summary["regressed_matches"]:
        lines.append("| Direction | Match ID | Broadcast | GT | `caccf88` Base | + Decision-1 | Err Base -> +D1 | D1 Action |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for ex in summary["improved_matches"][:12]:
            lines.append(
                f"| IMPROVED | `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | "
                f"{ex['base_pts']} | **{ex['d1_pts']}** | {ex['err_base']:.1f} -> **{ex['err_d1']:.1f}** | {ex['d1_note']} |"
            )
        for ex in summary["regressed_matches"][:12]:
            lines.append(
                f"| REGRESSED | `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | "
                f"{ex['base_pts']} | {ex['d1_pts']} | {ex['err_base']:.1f} -> {ex['err_d1']:.1f} | {ex['d1_note']} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and cross-validate gemini-decision-1 dispute veto")
    parser.add_argument("--stage", choices=("smoke", "collect", "eval", "all"), default="all")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--v5-shards", default=str(DEFAULT_V5_SHARDS))
    parser.add_argument("--fx2", default=str(DEFAULT_FX2))
    parser.add_argument("--neon-cache", default=str(DEFAULT_NEON_CACHE))
    parser.add_argument("--d1-cache", default=str(DEFAULT_D1_CACHE))
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    parser.add_argument("--max-budget-usd", type=float, default=0.50)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    records = load_clean_v24_calibration_records(Path(args.dataset))
    v5_dir = Path(args.v5_shards)
    fx_dir = Path(args.fx2)
    neon_dir = Path(args.neon_cache)
    d1_cache_dir = Path(args.d1_cache)

    cv_by_id: dict[str, CVMatchEvidence] = {}
    pre_by_id: dict[str, PreCallCVFeatures] = {}
    neon_by_id: dict[str, dict[str, Any]] = {}
    cv_rows_by_id: dict[str, dict[str, Any]] = {}
    kept_by_id: dict[str, list[dict[str, Any]]] = {}
    disputes_by_match: dict[str, list[dict[str, Any]]] = {}
    base_l2_rows_by_id: dict[str, dict[str, Any]] = {}

    base_arb_cfg = EventArbitrationConfig()
    for r in records:
        mid = str(r["match_id"])
        ev = load_cv_evidence(r, v5_dir, fx_dir)
        cv_by_id[mid] = ev
        pre_by_id[mid] = extract_precall_cv_features(r, ev, fx_dir)
        d = json.loads((neon_dir / f"{mid}.json").read_text(encoding="utf-8"))
        neon_by_id[mid] = d
        cv_rows_by_id[mid] = _make_row(r, ev.cv_pts_a, ev.cv_pts_b, latency_sec=0.45, cost_cons=0.0, cost_tbl=0.0)

        traj = load_soft_ibjjf_trajectory(r, fx_dir)
        _, kept0, _ = arbitrate_v5_and_neon_events(ev, d.get("raw_parsed") or {}, config=base_arb_cfg)
        (pa_b, pb_b), kept_sg, _ = apply_whole_match_ibjjf_state_constraints(kept0, ev, traj)
        kept_by_id[mid] = kept_sg
        base_l2_rows_by_id[mid] = _make_row(
            r,
            pa_b,
            pb_b,
            latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(d.get("estimated_cost_usd", 0.0)),
            cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)),
        )
        disps = collect_disputed_events_for_decision1(ev, kept_sg, include_agreed_val_disagree=True)
        if disps:
            disputes_by_match[mid] = disps

    total_disp = sum(len(v) for v in disputes_by_match.values())
    logger.info("Collected %d disputed clips across %d unique matches.", total_disp, len(disputes_by_match))

    if args.stage == "smoke":
        # Run 2 famous disputed matches first
        smoke_sub = {
            mid: disputes_by_match[mid]
            for mid in ("fac_cbjj_hud_XYDpt34co0U_14060", "fac_cbjj_hud_KferX2roQCo_19220")
            if mid in disputes_by_match
        }
        verdicts, snap = collect_decision1_verdicts(
            records, smoke_sub, d1_cache_dir, max_budget_usd=args.max_budget_usd, concurrency=2
        )
        print(json.dumps({"smoke_verdicts": len(verdicts), "budget": snap}, indent=2))
        return 0

    if args.stage in ("collect", "all"):
        d1_by_key, _snap = collect_decision1_verdicts(
            records,
            disputes_by_match,
            d1_cache_dir,
            max_budget_usd=args.max_budget_usd,
            concurrency=args.concurrency,
        )
    else:
        d1_by_key = _load_d1_cache(d1_cache_dir)

    # Precompute Decision-1 candidate grid rows across all 216 matches
    d1_grid_rows: dict[int, dict[str, dict[str, Any]]] = {}
    for g_idx, d1_cfg in enumerate(D1_CANDIDATE_GRID):
        d1_grid_rows[g_idx] = {}
        is_noop = (
            d1_cfg.neon_only_min_ref_p <= 0.0
            and d1_cfg.neon_only_max_p0 > 1.0
            and d1_cfg.v5_rescue_min_ref_p <= 0.0
            and d1_cfg.resignal_veto_p > 1.0
            and d1_cfg.val_override_min_p > 1.0
        )
        for r in records:
            mid = str(r["match_id"])
            disps = disputes_by_match.get(mid, [])
            v5_tot = cv_by_id[mid].cv_pts_a + cv_by_id[mid].cv_pts_b
            (pa, pb), _evs, d1_st = apply_decision1_dispute_veto(
                kept_by_id[mid],
                disps,
                d1_by_key,
                config=d1_cfg,
                v5_total_pts=v5_tot,
            )
            # Only charge Decision-1 clip cost for clips actually queried by this config
            d1_cost = 0.0
            d1_lat = 0.0
            if not is_noop:
                for dp in disps:
                    dk = str(dp["dispute_kind"])
                    used_kind = (
                        (
                            dk == "neon_only"
                            and v5_tot <= d1_cfg.neon_only_max_v5_tot
                            and (d1_cfg.neon_only_min_ref_p > 0.0 or d1_cfg.resignal_veto_p <= 1.0)
                        )
                        or (dk == "v5_rescue" and (d1_cfg.v5_rescue_min_ref_p > 0.0 or d1_cfg.resignal_veto_p <= 1.0))
                        or (dk == "agreed_val_disagree" and d1_cfg.val_override_min_p <= 1.0)
                    )
                    if used_kind and dp["dispute_key"] in d1_by_key:
                        d1_cost += float(d1_by_key[dp["dispute_key"]].get("cost_usd", 0.0))
                        d1_lat += float(d1_by_key[dp["dispute_key"]].get("latency_ms", 0.0)) / 1000.0
            d = neon_by_id[mid]
            d1_grid_rows[g_idx][mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0 + d1_lat,
                cost_cons=float(d.get("estimated_cost_usd", 0.0)) + d1_cost,
                cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)) + d1_cost,
                extra={"d1_stats": d1_st, "d1_cost_usd": round(d1_cost, 6)},
            )

    rule_scores = np.array(
        [compute_precall_rule_priority(pre_by_id[str(r["match_id"])]) for r in records],
        dtype=np.float64,
    )
    lovo = _run_oof_scheme(records, cv_rows_by_id, base_l2_rows_by_id, rule_scores, d1_grid_rows, "video_id")
    lofo = _run_oof_scheme(records, cv_rows_by_id, base_l2_rows_by_id, rule_scores, d1_grid_rows, "hud_template")

    # Spend audit across all cached D1 clips for active disputes
    active_keys = {dp["dispute_key"] for dlist in disputes_by_match.values() for dp in dlist}
    active_verdicts = [d1_by_key[k] for k in active_keys if k in d1_by_key]
    by_kind: dict[str, int] = defaultdict(int)
    for v in active_verdicts:
        by_kind[str(v.get("dispute_kind") or "unknown")] += 1
    tot_in = sum(int(v.get("input_tokens", 0)) for v in active_verdicts)
    tot_usd = sum(float(v.get("cost_usd", 0.0)) for v in active_verdicts)
    mean_lat = (
        sum(float(v.get("latency_ms", 0.0)) for v in active_verdicts) / len(active_verdicts)
        if active_verdicts
        else 0.0
    )
    spend_summary = {
        "total_clips": len(active_verdicts),
        "unique_matches": len({str(v["match_id"]) for v in active_verdicts}),
        "blocked_clips": sum(1 for v in active_verdicts if v.get("blocked")),
        "by_kind": dict(by_kind),
        "total_input_tokens": tot_in,
        "total_cost_usd": round(tot_usd, 6),
        "mean_cost_per_clip_usd": round(tot_usd / max(1, len(active_verdicts)), 6),
        "mean_cost_per_216_match_usd": round(tot_usd / max(1, len(records)), 6),
        "mean_latency_ms": round(mean_lat, 1),
    }

    # Build famous + improved + regressed match breakdowns (12-Fold LOVO ~75%)
    rec_by_id = {str(r["match_id"]): r for r in records}
    base_dec75_rows: dict[str, dict[str, Any]] = {}
    for g in sorted({str(r["video_id"]) for r in records}):
        tr_idx = [i for i, r in enumerate(records) if str(r["video_id"]) != g]
        te_idx = [i for i, r in enumerate(records) if str(r["video_id"]) == g]
        thr = float(np.quantile(rule_scores[tr_idx], 0.25))
        for i in te_idx:
            mid = str(records[i]["match_id"])
            base_dec75_rows[mid] = base_l2_rows_by_id[mid] if float(rule_scores[i]) >= thr else cv_rows_by_id[mid]

    def _case_row(mid: str) -> dict[str, Any]:
        r = rec_by_id[mid]
        cv_r = cv_rows_by_id[mid]
        b_r = base_dec75_rows[mid]
        d_dec = lovo["dec75"][mid]
        disps = disputes_by_match.get(mid, [])
        if not d_dec["escalated"]:
            note = "L1 skipped Neon ($0)"
        elif not disps:
            note = "No disputed clips"
        else:
            bits = []
            for dp in disps:
                v = d1_by_key.get(dp["dispute_key"])
                if v:
                    p0 = float((v.get("clip_points_probs") or {}).get("0", 0.0))
                    bits.append(
                        f"{dp['dispute_kind']}@{dp['timestamp_sec']:.0f}s(+{dp['proposed_points']}): "
                        f"p_ref={v['p_ref_confirms_points']:.2f},p0={p0:.2f},ch={v['clip_points_choice']}"
                        + (f",resig={v['p_is_resignal_duplicate']:.2f}" if dp["has_prior_25s"] else "")
                    )
            st = d_dec.get("d1_stats") or {}
            act_bits = [f"{k}={val}" for k, val in st.items() if val > 0 and k != "d1_confirmed"]
            prefix = f"[{', '.join(act_bits)}] " if act_bits else ""
            note = prefix + " ; ".join(bits[:3])
        return {
            "match_id": mid,
            "hud_template": str(r["hud_template"]),
            "gt_pts": cv_r["gt_pts"],
            "v5_pts": cv_r["pred_pts"],
            "base_pts": b_r["pred_pts"],
            "d1_pts": d_dec["chosen_pts"],
            "err_base": float(b_r["err_best"]),
            "err_d1": float(d_dec["chosen_err"]),
            "d1_note": note,
        }

    famous_cases = [_case_row(mid) for mid in FAMOUS_CASE_IDS if mid in rec_by_id]
    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for r in records:
        cr = _case_row(str(r["match_id"]))
        if cr["err_d1"] < cr["err_base"] - 1e-9:
            improved.append(cr)
        elif cr["err_d1"] > cr["err_base"] + 1e-9:
            regressed.append(cr)
    improved.sort(key=lambda x: (x["err_d1"] - x["err_base"], x["match_id"]))
    regressed.sort(key=lambda x: (x["err_base"] - x["err_d1"], x["match_id"]))

    # Also compute per-grid-point in-sample diagnostic (purely informational, clearly labeled)
    grid_diag = []
    for g_idx, d1_cfg in enumerate(D1_CANDIDATE_GRID):
        agg_g = aggregate_metrics(list(d1_grid_rows[g_idx].values()))
        grid_diag.append(
            {
                "grid_index": g_idx,
                "neon_only_min_ref_p": d1_cfg.neon_only_min_ref_p,
                "neon_only_max_v5_tot": d1_cfg.neon_only_max_v5_tot,
                "neon_only_max_neon_conf": d1_cfg.neon_only_max_neon_conf,
                "resignal_veto_p": d1_cfg.resignal_veto_p,
                "val_override_min_p": d1_cfg.val_override_min_p,
                "mae_100pct": agg_g["mean_mae_best"],
                "exact_100pct": agg_g["exact_match_pct"],
            }
        )

    for blk in (lovo, lofo):
        blk.pop("dec75", None)
        blk.pop("d1_nested_rows_by_id", None)

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET.relative_to(REPO_ROOT)),
        "clean_calibration_count": len(records),
        "pure_cv_v5": aggregate_metrics(list(cv_rows_by_id.values())),
        "decision1_spend": spend_summary,
        "lovo_12fold": lovo,
        "lofo_4fold": lofo,
        "famous_cases": famous_cases,
        "improved_matches": improved,
        "regressed_matches": regressed,
        "grid_diagnostic_100pct": grid_diag,
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")

    print(f"Wrote {json_path} and {md_path}")
    print(f"Decision-1 spend: ${spend_summary['total_cost_usd']:.5f} across {spend_summary['total_clips']} clips")
    print(
        f"LOVO ~75%: base={lovo['pareto_caccf88_base'][5]['mean_mae_best']:.4f} -> "
        f"+D1={lovo['pareto_with_decision1'][5]['mean_mae_best']:.4f} "
        f"(Exact={lovo['pareto_with_decision1'][5]['exact_match_pct']:.1f}%)"
    )
    print(
        f"LOFO ~75%: base={lofo['pareto_caccf88_base'][5]['mean_mae_best']:.4f} -> "
        f"+D1={lofo['pareto_with_decision1'][5]['mean_mae_best']:.4f} "
        f"(Exact={lofo['pareto_with_decision1'][5]['exact_match_pct']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
