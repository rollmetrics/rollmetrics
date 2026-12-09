#!/usr/bin/env python3
"""Tier-3 gemini-4-carbon Forensic VAR Escalation Runner & Strict LOVO/LOFO Evaluator.

Zero-leakage, calibration-only experiment on v2.4 Clean 216 matches:
1. Ranks all 216 matches strictly from pre-Tier-3 causal signals (v5, fx2, Neon Mode B, Decision-1).
2. Escalates the top-K hardest matches (~36-42 bouts, ~17-20%) to `gemini-4-carbon`
   (`processing="agentic"`, `thinking_level="medium"`) with masked, audio-stripped (`-an`) video
   and a competing-hypotheses forensic VAR prompt, enforcing `--max-budget-usd 10.0`.
3. Cross-validates direct Carbon replacement vs 3-way {v5, Neon, Carbon} consensus strictly
   inside BOTH 12-Fold LOVO (`video_id`) AND 4-Fold LOFO (`hud_template`) across 10%, 15%, 20%
   Tier-3 escalation tiers, saving `tier3_carbon_eval.{json,md}`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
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
    CARBON_MODEL_ID,
    BudgetExceededError,
    BudgetGuard,
    CVMatchEvidence,
    Decision1VetoConfig,
    EventArbitrationConfig,
    aggregate_metrics,
    apply_decision1_dispute_veto,
    apply_whole_match_ibjjf_state_constraints,
    arbitrate_v5_and_neon_events,
    collect_disputed_events_for_decision1,
    compute_match_score_metrics,
    compute_precall_rule_priority,
    compute_tier3_escalation_priority,
    extract_precall_cv_features,
    fuse_three_way_cv_neon_carbon,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
    run_single_match_tier3_carbon,
    sanitize_neon_events,
    sum_event_points,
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
DEFAULT_T3_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/tier3_carbon"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/tier3_carbon_eval"
)

SMOKE_MATCH_IDS: tuple[str, ...] = (
    "fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216",
    "fac_cbjj_hud_KferX2roQCo_19220",
)

OUTLIER_CASE_IDS: tuple[str, ...] = (
    "fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216",
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674",
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",
    "fac_cbjj_hud_KferX2roQCo_19220",
    "fac_cbjj_hud_XYDpt34co0U_14060",
)

T3_FUSION_MODES: tuple[str, ...] = (
    "noop_keep_d1",
    "carbon_override_stack",
    "carbon_layer2a_stack",
    "carbon_direct",
    "carbon_ref_only",
    "three_way_consensus",
    "carbon_blowout_else_consensus",
)


def _load_json_dir(cache_dir: Path, key_field: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not cache_dir.is_dir():
        return out
    for p in sorted(cache_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get(key_field):
                out[str(d[key_field])] = d
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Skipping corrupt cache file %s: %s", p.name, exc)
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


def _bucket_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bname, lo, hi in (
        ("low_0_2", 0, 2),
        ("mid_3_7", 3, 7),
        ("high_8_14", 8, 14),
        ("blowout_15p", 15, 999),
    ):
        sub = [r for r in rows if lo <= (int(r["gt_pts"][0]) + int(r["gt_pts"][1])) <= hi]
        if sub:
            out[bname] = aggregate_metrics(sub)
    return out


def _build_stack_context(
    records: list[dict[str, Any]],
    v5_dir: Path,
    fx_dir: Path,
    neon_dir: Path,
    d1_dir: Path,
) -> dict[str, Any]:
    d1_by_key = _load_json_dir(d1_dir, "dispute_key")
    cv_by_id: dict[str, CVMatchEvidence] = {}
    traj_by_id: dict[str, Any] = {}
    neon_by_id: dict[str, dict[str, Any]] = {}
    neon_san_by_id: dict[str, list[dict[str, Any]]] = {}
    d1_disps_by_id: dict[str, list[dict[str, Any]]] = {}
    d1_verdicts_by_id: dict[str, list[dict[str, Any]]] = {}
    cv_rows_by_id: dict[str, dict[str, Any]] = {}
    neon_raw_rows_by_id: dict[str, dict[str, Any]] = {}
    caccf88_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_rows_by_id: dict[str, dict[str, Any]] = {}
    rule_scores: list[float] = []
    t3_prio_by_id: dict[str, tuple[float, list[str]]] = {}

    arb_cfg = EventArbitrationConfig()
    d1_cfg = Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_v5_tot=6)

    for r in records:
        mid = str(r["match_id"])
        ev = load_cv_evidence(r, v5_dir, fx_dir)
        cv_by_id[mid] = ev
        traj = load_soft_ibjjf_trajectory(r, fx_dir)
        traj_by_id[mid] = traj
        rule_scores.append(compute_precall_rule_priority(extract_precall_cv_features(r, ev, fx_dir)))

        d = json.loads((neon_dir / f"{mid}.json").read_text(encoding="utf-8"))
        neon_by_id[mid] = d
        san = sanitize_neon_events(d.get("raw_parsed") or {}, ev.duration_sec)
        neon_san_by_id[mid] = san
        na, nb = sum_event_points(san)

        cv_rows_by_id[mid] = _make_row(r, ev.cv_pts_a, ev.cv_pts_b, latency_sec=0.45, cost_cons=0.0, cost_tbl=0.0)
        neon_raw_rows_by_id[mid] = _make_row(
            r,
            na,
            nb,
            latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(d.get("estimated_cost_usd", 0.0)),
            cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)),
        )

        _, k0, _ = arbitrate_v5_and_neon_events(ev, d.get("raw_parsed") or {}, config=arb_cfg)
        (pa_b, pb_b), ksg, _ = apply_whole_match_ibjjf_state_constraints(k0, ev, traj)
        caccf88_rows_by_id[mid] = _make_row(
            r,
            pa_b,
            pb_b,
            latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(d.get("estimated_cost_usd", 0.0)),
            cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)),
        )

        disps = collect_disputed_events_for_decision1(ev, ksg, include_agreed_val_disagree=True)
        d1_disps_by_id[mid] = disps
        d1_verdicts_by_id[mid] = [d1_by_key[dp["dispute_key"]] for dp in disps if dp["dispute_key"] in d1_by_key]

        v5_tot = ev.cv_pts_a + ev.cv_pts_b
        (d1a, d1b), _, _ = apply_decision1_dispute_veto(
            ksg, disps, d1_by_key, config=d1_cfg, v5_total_pts=v5_tot
        )
        d1_cost = sum(
            float(d1_by_key[dp["dispute_key"]].get("cost_usd", 0.0))
            for dp in disps
            if dp["dispute_kind"] == "neon_only" and v5_tot <= 6 and dp["dispute_key"] in d1_by_key
        )
        d1_rows_by_id[mid] = _make_row(
            r,
            d1a,
            d1b,
            latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(d.get("estimated_cost_usd", 0.0)) + d1_cost,
            cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)) + d1_cost,
        )
        t3_prio_by_id[mid] = compute_tier3_escalation_priority(ev, san, (d1a, d1b), disps)

    return {
        "cv_by_id": cv_by_id,
        "traj_by_id": traj_by_id,
        "neon_by_id": neon_by_id,
        "neon_san_by_id": neon_san_by_id,
        "d1_disps_by_id": d1_disps_by_id,
        "d1_verdicts_by_id": d1_verdicts_by_id,
        "cv_rows_by_id": cv_rows_by_id,
        "neon_raw_rows_by_id": neon_raw_rows_by_id,
        "caccf88_rows_by_id": caccf88_rows_by_id,
        "d1_rows_by_id": d1_rows_by_id,
        "rule_scores": np.array(rule_scores, dtype=np.float64),
        "t3_prio_by_id": t3_prio_by_id,
    }


def collect_tier3_carbon(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    cache_dir: Path,
    *,
    target_match_ids: list[str],
    thinking_level: str = "medium",
    service_tier: str = "standard",
    max_budget_usd: float = 10.0,
    concurrency: int = 3,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Runs gemini-4-carbon across `target_match_ids` with atomic cache and hard USD budget cap."""
    from google import genai
    from google.genai import types

    cfg = get_settings()
    api_key = (cfg.gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY is missing.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _load_json_dir(cache_dir, "match_id")
    guard = BudgetGuard(max_budget_usd=float(max_budget_usd))
    for d in cached.values():
        guard.spent_conservative_usd = round(
            guard.spent_conservative_usd + float(d.get("estimated_cost_usd", 0.0)), 6
        )
        guard.spent_pricing_table_usd = round(
            guard.spent_pricing_table_usd + float(d.get("pricing_table_cost_usd", 0.0)), 6
        )
        guard.total_input_tokens += int(d.get("input_tokens", 0))
        guard.total_output_tokens += int(d.get("output_tokens", 0))
        guard.total_thought_tokens += int(d.get("thought_tokens", 0))
        guard.call_count += 1

    rec_by_id = {str(r["match_id"]): r for r in records}
    pending = [mid for mid in target_match_ids if force_refresh or mid not in cached]
    logger.info(
        "Tier-3 Carbon: %d cached, %d pending of %d targets | prior_cons=$%.4f (tbl=$%.4f) / cap=$%.2f",
        len(cached),
        len(pending),
        len(target_match_ids),
        guard.spent_conservative_usd,
        guard.spent_pricing_table_usd,
        guard.max_budget_usd,
    )
    if not pending:
        return cached, guard.snapshot()

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))

    def _run_one(idx: int, mid: str) -> dict[str, Any]:
        rec = rec_by_id[mid]
        res = run_single_match_tier3_carbon(
            rec,
            ctx["cv_by_id"][mid],
            ctx["neon_san_by_id"][mid],
            ctx["d1_verdicts_by_id"][mid],
            cache_dir=cache_dir,
            client=client,
            model=CARBON_MODEL_ID,
            thinking_level=thinking_level,
            service_tier=service_tier,
            budget_guard=guard,
            force_refresh=force_refresh,
        )
        pa, pb = sum_event_points(res.get("sanitized_events") or [])
        gt_a, gt_b = int(rec["in_clip_verified_points_a"]), int(rec["in_clip_verified_points_b"])
        m = compute_match_score_metrics(gt_a, gt_b, pa, pb)
        d1_pts = ctx["d1_rows_by_id"][mid]["pred_pts"]
        logger.info(
            "[T3 %d/%d %s] %s (%s) gt=(%d,%d) d1=%s carbon=(%d,%d) err=%.1f "
            "in=%d out=%d th=%d cost_tbl=$%.4f cons=$%.4f lat=%.1fs tot=$%.2f/$%.2f",
            idx + 1,
            len(pending),
            res.get("service_tier", service_tier),
            mid,
            rec.get("hud_template"),
            gt_a,
            gt_b,
            d1_pts,
            pa,
            pb,
            m["err_best"],
            res.get("input_tokens", 0),
            res.get("output_tokens", 0),
            res.get("thought_tokens", 0),
            res.get("pricing_table_cost_usd", 0.0),
            res.get("estimated_cost_usd", 0.0),
            float(res.get("latency_ms", 0.0)) / 1000.0,
            guard.spent_conservative_usd,
            guard.max_budget_usd,
        )
        return res

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as ex:
        futs = {ex.submit(_run_one, i, mid): mid for i, mid in enumerate(pending)}
        for fut in as_completed(futs):
            mid = futs[fut]
            try:
                res = fut.result()
                cached[mid] = res
            except BudgetExceededError as exc:
                logger.error("Tier-3 Carbon budget cap reached at %s: %s", mid, exc)
                break
            except Exception:
                logger.exception("Tier-3 Carbon failed for %s", mid)

    return cached, guard.snapshot()


def _evaluate_oof_tier3(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    t3_cached: dict[str, dict[str, Any]],
    t3_mode_rows: dict[str, dict[str, dict[str, Any]]],
    group_key: str,
    tier_fracs: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20),
) -> dict[str, Any]:
    groups = sorted({str(r[group_key]) for r in records})
    prio_arr = np.array([ctx["t3_prio_by_id"][str(r["match_id"])][0] for r in records], dtype=np.float64)
    d1_rows = ctx["d1_rows_by_id"]

    # Nested-OOF mode selection across T3_FUSION_MODES strictly on training folds for each tier!
    tier_results: list[dict[str, Any]] = []
    best_tier_rows_by_id: dict[str, dict[str, Any]] = {}
    best_tier_fold_modes: dict[str, str] = {}
    best_tier_mae = 1e9

    for frac in tier_fracs:
        blended: list[dict[str, Any]] = []
        fold_modes: dict[str, str] = {}
        esc_n = 0
        tier_rows_map: dict[str, dict[str, Any]] = {}

        for g in groups:
            tr_idx = [i for i, r in enumerate(records) if str(r[group_key]) != g]
            te_idx = [i for i, r in enumerate(records) if str(r[group_key]) == g]
            thr = float("inf") if frac <= 0.0 else float(np.quantile(prio_arr[tr_idx], 1.0 - frac))
            tr_esc_ids = [
                str(records[i]["match_id"])
                for i in tr_idx
                if float(prio_arr[i]) >= thr and str(records[i]["match_id"]) in t3_cached
            ]
            if tr_esc_ids and frac > 0.0:
                best_mode = min(
                    T3_FUSION_MODES,
                    key=lambda m: sum(float(t3_mode_rows[m][mid]["err_best"]) for mid in tr_esc_ids),
                )
            else:
                best_mode = "noop_keep_d1"
            fold_modes[g] = best_mode

            for i in te_idx:
                mid = str(records[i]["match_id"])
                if frac > 0.0 and float(prio_arr[i]) >= thr and mid in t3_cached:
                    esc_n += 1
                    chosen = t3_mode_rows[best_mode][mid]
                else:
                    chosen = d1_rows[mid]
                blended.append(chosen)
                tier_rows_map[mid] = chosen

        agg = aggregate_metrics(blended)
        entry = {
            "target_t3_pct": round(100.0 * frac, 1),
            "actual_t3_n": esc_n,
            "actual_t3_pct": round(100.0 * esc_n / len(records), 1),
            "fold_modes": fold_modes,
            "buckets": _bucket_metrics(blended),
            **agg,
        }
        tier_results.append(entry)
        if frac > 0.0 and agg["mean_mae_best"] < best_tier_mae:
            best_tier_mae = agg["mean_mae_best"]
            best_tier_rows_by_id = tier_rows_map
            best_tier_fold_modes = fold_modes

    # Per-mode ablation on ALL cached Tier-3 matches (purely diagnostic)
    per_mode_on_216: dict[str, Any] = {}
    for m in T3_FUSION_MODES:
        rows_m = [t3_mode_rows[m][str(r["match_id"])] if str(r["match_id"]) in t3_cached else d1_rows[str(r["match_id"])] for r in records]
        per_mode_on_216[m] = {
            **aggregate_metrics(rows_m),
            "buckets": _bucket_metrics(rows_m),
        }

    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "tiers": tier_results,
        "per_mode_all_cached_on_216": per_mode_on_216,
        "best_tier_fold_modes": best_tier_fold_modes,
        "best_tier_rows_by_id": best_tier_rows_by_id,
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
    b = summary["baselines"]
    lovo = summary["lovo_12fold"]
    lofo = summary["lofo_4fold"]
    sp = summary["tier3_spend"]

    lines: list[str] = [
        "# RollMetrics Track A: Tier-3 `gemini-4-carbon` Forensic VAR Escalation (v2.4 Clean 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## Tier-3 Carbon API Spend & Zero-Leakage Audit",
        f"- **Tier-3 Carbon calls cached**: `{sp['cached_matches']}` matches (target top-`{summary['top_k_selected']}` zero-leakage causal priority queue).",
        f"- **Token usage**: `{sp['total_input_tokens']:,}` input, `{sp['total_output_tokens']:,}` output (`{sp['total_thought_tokens']:,}` thought), mean latency `{sp['mean_latency_sec']:.1f}s`.",
        f"- **Total Tier-3 spend**: **${sp['total_cost_pricing_table_usd']:.4f}** (`pricing.py` $1.50/$10.00) / **${sp['total_cost_conservative_usd']:.4f}** (conservative $3.00/$15.00; hard cap `$10.00`).",
        f"- **Mean Tier-3 cost per escalated match**: `${sp['mean_cost_per_call_pricing_table_usd']:.4f}` (`${sp['mean_cost_per_call_conservative_usd']:.4f}` cons.).",
        "- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), temp MP4s and Gemini Files deleted in `finally:`, zero heldout access.",
        "",
        "## Full Stack Progression Table (All 216 Clean v2.4 Calibration Matches)",
        "",
        "| System | Tier-3 Esc | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_row("Pure CV v5 ($0)", b["pure_cv_v5"], "0.0% (0)"),
        _fmt_row("Naive v5 0-0 Gate -> Neon Raw", b["naive_zero_gate"], "0.0% (0)"),
        _fmt_row("`caccf88` 2-Layer Rule Gate + State Graph (~75% LOVO)", b["caccf88_lovo75"], "0.0% (0)"),
        _fmt_row("`3ed3e3c` Full Stack + Decision-1 (100% Neon+D1)", b["d1_stack_100pct"], "0.0% (0)"),
    ]
    for t in lovo["tiers"]:
        if t["target_t3_pct"] > 0:
            lines.append(
                _fmt_row(
                    f"**Full Stack + Tier-3 Carbon (LOVO {t['target_t3_pct']:.0f}%)**",
                    t,
                    f"{t['actual_t3_pct']:.1f}% ({t['actual_t3_n']})",
                )
            )
    for t in lofo["tiers"]:
        if t["target_t3_pct"] > 0:
            lines.append(
                _fmt_row(
                    f"**Full Stack + Tier-3 Carbon (LOFO {t['target_t3_pct']:.0f}%)**",
                    t,
                    f"{t['actual_t3_pct']:.1f}% ({t['actual_t3_n']})",
                )
            )
    lines.append("")

    for title, blk in (
        ("12-Fold Leave-One-Video-Out (LOVO by `video_id`)", lovo),
        ("4-Fold Leave-One-Family-Out (LOFO by `hud_template`)", lofo),
    ):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("### Tier-3 Escalation Pareto Table & Blowout (`15+` pts) Bucket MAE")
        lines.append("")
        lines.append("| Tier-3 Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | p90 | p95 | `8-14` MAE | **`15+` Blowout MAE** |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for t in blk["tiers"]:
            b8 = t["buckets"].get("high_8_14", {}).get("mean_mae_best", 0.0)
            b15 = t["buckets"].get("blowout_15p", {}).get("mean_mae_best", 0.0)
            lines.append(
                f"| Target {t['target_t3_pct']:.0f}% | {t['actual_t3_n']} ({t['actual_t3_pct']:.1f}%) | "
                f"${t['mean_cost_usd_pricing_table']:.4f} (${t['mean_cost_usd_conservative']:.4f}) | "
                f"**{t['mean_mae_best']:.4f}** | {t['mean_mae_exact_side']:.4f} | "
                f"{t['exact_match_pct']:.1f}% | {t['le_1pt_pct']:.1f}% | {t['le_2pt_pct']:.1f}% | "
                f"{t['p90_err']:.2f} | {t['p95_err']:.2f} | {b8:.3f} | **{b15:.3f}** |"
            )
        lines.append("")

        # Best Tier-3 tier per-broadcast breakdown
        best_t = min((t for t in blk["tiers"] if t["target_t3_pct"] > 0), key=lambda x: x["mean_mae_best"])
        lines.append(f"### Per-Broadcast Breakdown (Best Tier-3 `{best_t['target_t3_pct']:.0f}%` vs `3ed3e3c` D1 Stack & Pure CV v5)")
        lines.append("")
        lines.append("| Broadcast Family | N | v5 MAE | `3ed3e3c` D1 MAE | **+ Tier-3 Carbon MAE** | +T3 Exact % | +T3 <=1 pt | +T3 <=2 pts | +T3 p90 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for fam in BROADCAST_FAMILIES:
            if fam in best_t["by_family"]:
                lines.append(
                    f"| `{fam}` | {best_t['by_family'][fam]['n']} | "
                    f"{b['pure_cv_v5']['by_family'][fam]['mean_mae_best']:.4f} | "
                    f"{b['d1_stack_100pct']['by_family'][fam]['mean_mae_best']:.4f} | "
                    f"**{best_t['by_family'][fam]['mean_mae_best']:.4f}** | "
                    f"{best_t['by_family'][fam]['exact_match_pct']:.1f}% | "
                    f"{best_t['by_family'][fam]['le_1pt_pct']:.1f}% | "
                    f"{best_t['by_family'][fam]['le_2pt_pct']:.1f}% | "
                    f"{best_t['by_family'][fam]['p90_err']:.2f} |"
                )
        lines.append("")

    lines.append("### Tier-3 Fusion Mode Ablation (Diagnostic Across All Cached Matches on 216 Set)")
    lines.append("")
    lines.append("| Fusion Mode | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | p90 | p95 | `15+` Blowout MAE |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mname in T3_FUSION_MODES:
        pm = lovo["per_mode_all_cached_on_216"][mname]
        b15 = pm["buckets"].get("blowout_15p", {}).get("mean_mae_best", 0.0)
        lines.append(
            f"| `{mname}` | **{pm['mean_mae_best']:.4f}** | {pm['mean_mae_exact_side']:.4f} | "
            f"{pm['exact_match_pct']:.1f}% | {pm['le_1pt_pct']:.1f}% | {pm['le_2pt_pct']:.1f}% | "
            f"{pm['p90_err']:.2f} | {pm['p95_err']:.2f} | **{b15:.3f}** |"
        )
    lines.append("")

    lines.append("## Concrete Before/After on Blowout Outliers & Key Cases (12-Fold LOVO)")
    lines.append("")
    lines.append("| Match ID | Broadcast | GT | Pure CV v5 | `3ed3e3c` D1 Stack | Carbon Raw | **+ Tier-3 Stack** | Err D1 -> +T3 | T3 Cost |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | ---: |")
    for ex in summary["outlier_cases"]:
        lines.append(
            f"| `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | {ex['v5_pts']} | "
            f"{ex['d1_pts']} | {ex['carbon_raw_pts']} | **{ex['t3_pts']}** | "
            f"{ex['err_d1']:.1f} -> **{ex['err_t3']:.1f}** | ${ex['t3_cost_tbl']:.4f} |"
        )
    lines.append("")

    lines.append("## Improved & Regressed Bouts Under Best Tier-3 Nested-OOF (12-Fold LOVO)")
    lines.append("")
    lines.append(f"- **Improved**: `{len(summary['improved_matches'])}` | **Regressed**: `{len(summary['regressed_matches'])}`")
    lines.append("")
    if summary["improved_matches"] or summary["regressed_matches"]:
        lines.append("| Direction | Match ID | Broadcast | GT | `3ed3e3c` D1 | **+ Tier-3** | Err D1 -> +T3 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for ex in summary["improved_matches"][:15]:
            lines.append(
                f"| IMPROVED | `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | "
                f"{ex['d1_pts']} | **{ex['t3_pts']}** | {ex['err_d1']:.1f} -> **{ex['err_t3']:.1f}** |"
            )
        for ex in summary["regressed_matches"][:10]:
            lines.append(
                f"| REGRESSED | `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | "
                f"{ex['d1_pts']} | {ex['t3_pts']} | {ex['err_d1']:.1f} -> {ex['err_t3']:.1f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and cross-validate Tier-3 gemini-4-carbon VAR escalation")
    parser.add_argument("--stage", choices=("smoke", "collect", "eval", "all"), default="eval")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--v5-shards", default=str(DEFAULT_V5_SHARDS))
    parser.add_argument("--fx2", default=str(DEFAULT_FX2))
    parser.add_argument("--neon-cache", default=str(DEFAULT_NEON_CACHE))
    parser.add_argument("--d1-cache", default=str(DEFAULT_D1_CACHE))
    parser.add_argument("--t3-cache", default=str(DEFAULT_T3_CACHE))
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    parser.add_argument("--top-k", type=int, default=42)
    parser.add_argument("--thinking-level", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--service-tier", default="standard", choices=("standard", "flex", "priority"))
    parser.add_argument("--max-budget-usd", type=float, default=10.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    records = load_clean_v24_calibration_records(Path(args.dataset))
    ctx = _build_stack_context(records, Path(args.v5_shards), Path(args.fx2), Path(args.neon_cache), Path(args.d1_cache))
    t3_cache_dir = Path(args.t3_cache)

    # Strictly causal zero-leakage priority ranking
    ranked_mids = [
        mid
        for mid, _ in sorted(
            ctx["t3_prio_by_id"].items(),
            key=lambda kv: (-kv[1][0], kv[0]),
        )
    ]
    top_k_mids = ranked_mids[: int(args.top_k)]

    if args.stage == "smoke":
        cached, snap = collect_tier3_carbon(
            records,
            ctx,
            t3_cache_dir,
            target_match_ids=list(SMOKE_MATCH_IDS),
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            max_budget_usd=args.max_budget_usd,
            concurrency=2,
            force_refresh=args.force_refresh,
        )
        print(json.dumps({"smoke_cached": len(cached), "budget": snap}, indent=2))
        return 0

    if args.stage in ("collect", "all"):
        t3_cached, _snap = collect_tier3_carbon(
            records,
            ctx,
            t3_cache_dir,
            target_match_ids=top_k_mids,
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            max_budget_usd=args.max_budget_usd,
            concurrency=args.concurrency,
            force_refresh=args.force_refresh,
        )
    else:
        t3_cached = _load_json_dir(t3_cache_dir, "match_id")

    # Precompute all Tier-3 fusion mode rows
    t3_mode_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in T3_FUSION_MODES}
    for r in records:
        mid = str(r["match_id"])
        d1_r = ctx["d1_rows_by_id"][mid]
        t3_mode_rows["noop_keep_d1"][mid] = d1_r
        if mid not in t3_cached:
            for m in T3_FUSION_MODES:
                t3_mode_rows[m][mid] = d1_r
            continue
        cd = t3_cached[mid]
        c_cost_cons = float(cd.get("estimated_cost_usd", 0.0))
        c_cost_tbl = float(cd.get("pricing_table_cost_usd", 0.0))
        c_lat = float(cd.get("latency_ms", 0.0)) / 1000.0
        for m in T3_FUSION_MODES:
            if m == "noop_keep_d1":
                continue
            (pa, pb), _evs, st = fuse_three_way_cv_neon_carbon(
                ctx["cv_by_id"][mid],
                ctx["neon_san_by_id"][mid],
                cd.get("raw_parsed") or {},
                ctx["traj_by_id"][mid],
                mode=m,
                d1_fallback_pts=(int(d1_r["pred_pts"][0]), int(d1_r["pred_pts"][1])),
            )
            t3_mode_rows[m][mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(d1_r["latency_sec"]) + c_lat,
                cost_cons=float(d1_r["estimated_cost_usd"]) + c_cost_cons,
                cost_tbl=float(d1_r["pricing_table_cost_usd"]) + c_cost_tbl,
                extra={"t3_stats": st, "t3_mode": m},
            )

    # Baselines
    naive_rows = [
        ctx["cv_rows_by_id"][str(r["match_id"])]
        if sum(ctx["cv_rows_by_id"][str(r["match_id"])]["pred_pts"]) == 0
        else ctx["neon_raw_rows_by_id"][str(r["match_id"])]
        for r in records
    ]
    # caccf88 LOVO ~75% baseline
    caccf88_lovo75_rows: list[dict[str, Any]] = []
    for g in sorted({str(r["video_id"]) for r in records}):
        tr_idx = [i for i, r in enumerate(records) if str(r["video_id"]) != g]
        te_idx = [i for i, r in enumerate(records) if str(r["video_id"]) == g]
        thr = float(np.quantile(ctx["rule_scores"][tr_idx], 0.25))
        for i in te_idx:
            mid = str(records[i]["match_id"])
            caccf88_lovo75_rows.append(
                ctx["caccf88_rows_by_id"][mid]
                if float(ctx["rule_scores"][i]) >= thr
                else ctx["cv_rows_by_id"][mid]
            )

    lovo = _evaluate_oof_tier3(records, ctx, t3_cached, t3_mode_rows, "video_id")
    lofo = _evaluate_oof_tier3(records, ctx, t3_cached, t3_mode_rows, "hud_template")

    # Spend audit across all cached Tier-3 Carbon calls
    c_vals = list(t3_cached.values())
    tot_in = sum(int(d.get("input_tokens", 0)) for d in c_vals)
    tot_out = sum(int(d.get("output_tokens", 0)) for d in c_vals)
    tot_th = sum(int(d.get("thought_tokens", 0)) for d in c_vals)
    tot_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in c_vals)
    tot_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in c_vals)
    mean_lat = sum(float(d.get("latency_ms", 0.0)) for d in c_vals) / max(1, len(c_vals)) / 1000.0
    t3_spend = {
        "cached_matches": len(c_vals),
        "total_input_tokens": tot_in,
        "total_output_tokens": tot_out,
        "total_thought_tokens": tot_th,
        "total_cost_pricing_table_usd": round(tot_tbl, 4),
        "total_cost_conservative_usd": round(tot_cons, 4),
        "mean_cost_per_call_pricing_table_usd": round(tot_tbl / max(1, len(c_vals)), 4),
        "mean_cost_per_call_conservative_usd": round(tot_cons / max(1, len(c_vals)), 4),
        "mean_latency_sec": round(mean_lat, 1),
    }

    # Concrete outlier + improved/regressed tables from best LOVO tier
    best_lovo_map = lovo["best_tier_rows_by_id"]
    rec_by_id = {str(r["match_id"]): r for r in records}

    def _case_entry(mid: str) -> dict[str, Any]:
        r = rec_by_id[mid]
        cv_r = ctx["cv_rows_by_id"][mid]
        d1_r = ctx["d1_rows_by_id"][mid]
        t3_r = best_lovo_map.get(mid, d1_r)
        cd = t3_cached.get(mid)
        if cd:
            cra, crb = sum_event_points(cd.get("sanitized_events") or [])
            c_raw_pts: Any = [cra, crb]
            c_tbl = float(cd.get("pricing_table_cost_usd", 0.0))
        else:
            c_raw_pts = "not_escalated"
            c_tbl = 0.0
        return {
            "match_id": mid,
            "hud_template": str(r["hud_template"]),
            "gt_pts": cv_r["gt_pts"],
            "v5_pts": cv_r["pred_pts"],
            "d1_pts": d1_r["pred_pts"],
            "carbon_raw_pts": c_raw_pts,
            "t3_pts": t3_r["pred_pts"],
            "err_d1": float(d1_r["err_best"]),
            "err_t3": float(t3_r["err_best"]),
            "t3_cost_tbl": round(c_tbl, 4),
        }

    outlier_cases = [_case_entry(mid) for mid in OUTLIER_CASE_IDS if mid in rec_by_id]
    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for r in records:
        ce = _case_entry(str(r["match_id"]))
        if ce["err_t3"] < ce["err_d1"] - 1e-9:
            improved.append(ce)
        elif ce["err_t3"] > ce["err_d1"] + 1e-9:
            regressed.append(ce)
    improved.sort(key=lambda x: (x["err_t3"] - x["err_d1"], x["match_id"]))
    regressed.sort(key=lambda x: (x["err_d1"] - x["err_t3"], x["match_id"]))

    for blk in (lovo, lofo):
        blk.pop("best_tier_rows_by_id", None)

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET.relative_to(REPO_ROOT)),
        "clean_calibration_count": len(records),
        "top_k_selected": int(args.top_k),
        "top_k_match_ids": top_k_mids,
        "tier3_spend": t3_spend,
        "baselines": {
            "pure_cv_v5": aggregate_metrics(list(ctx["cv_rows_by_id"].values())),
            "naive_zero_gate": aggregate_metrics(naive_rows),
            "caccf88_lovo75": aggregate_metrics(caccf88_lovo75_rows),
            "d1_stack_100pct": {
                **aggregate_metrics(list(ctx["d1_rows_by_id"].values())),
                "buckets": _bucket_metrics(list(ctx["d1_rows_by_id"].values())),
            },
        },
        "lovo_12fold": lovo,
        "lofo_4fold": lofo,
        "outlier_cases": outlier_cases,
        "improved_matches": improved,
        "regressed_matches": regressed,
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")

    print(f"Wrote {json_path} and {md_path}")
    print(f"Tier-3 Carbon spend: ${t3_spend['total_cost_pricing_table_usd']:.4f} (cons ${t3_spend['total_cost_conservative_usd']:.4f}) across {t3_spend['cached_matches']} matches")
    for t in lovo["tiers"]:
        print(f"  LOVO T3 {t['target_t3_pct']:4.0f}% ({t['actual_t3_n']:2d}): MAE={t['mean_mae_best']:.4f} Exact={t['exact_match_pct']:.1f}% 15+MAE={t['buckets'].get('blowout_15p',{}).get('mean_mae_best',0):.3f}")
    for t in lofo["tiers"]:
        print(f"  LOFO T3 {t['target_t3_pct']:4.0f}% ({t['actual_t3_n']:2d}): MAE={t['mean_mae_best']:.4f} Exact={t['exact_match_pct']:.1f}% 15+MAE={t['buckets'].get('blowout_15p',{}).get('mean_mae_best',0):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
