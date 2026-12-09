#!/usr/bin/env python3
"""Zero-API-spend cross-validated evaluation of the 2-Layer v5 + Gemini 4 Neon Router & Arbitrator.

Evaluates Layer 1 (pre-call escalation gates: interpretable rule gate vs OOF L2 Ridge,
OOF L2 Logistic, and OOF Depth-2 Tree) and Layer 2 (post-call timestamp-aligned event
arbitrator, post-call match-level OOF arbitrator, and IBJJF Bernoulli L1-median marginal
fuser) strictly inside BOTH 12-Fold Leave-One-Video-Out (`video_id`) AND 4-Fold
Leave-One-Family-Out (`hud_template`) on all 216 clean v2.4 calibration matches.

Zero Gemini API calls are made; all inputs come strictly from cached calibration artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    PRECALL_FEATURE_NAMES,
    CVMatchEvidence,
    EventArbitrationConfig,
    PreCallCVFeatures,
    aggregate_metrics,
    apply_whole_match_ibjjf_state_constraints,
    arbitrate_v5_and_neon_events,
    compute_match_score_metrics,
    compute_precall_rule_priority,
    evaluate_oof_router_pareto,
    extract_precall_cv_features,
    fit_predict_oof_depth2_tree,
    fit_predict_oof_logistic,
    fit_predict_oof_ridge,
    fuse_v5_and_neon_l1_marginal,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
    sanitize_neon_events,
    sum_event_points,
)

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
DEFAULT_OUT_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/router_v5_eval"
)

FAMOUS_CASE_IDS: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_03988",
    "fac_cbjj_hud_XYDpt34co0U_14060",
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_09524",
    "fac_cbjj_hud_KferX2roQCo_19220",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_20586",
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_19452",
)

L2_CANDIDATE_GRID: tuple[EventArbitrationConfig, ...] = (
    EventArbitrationConfig(fx_veto_p_pts=0.0, v5_rescue_min_conf=2.0, student_val_override_p=2.0),
    EventArbitrationConfig(fx_veto_p_pts=0.04, v5_rescue_min_conf=0.98, student_val_override_p=0.78),
    EventArbitrationConfig(fx_veto_p_pts=0.04, v5_rescue_min_conf=0.96, student_val_override_p=0.78),
    EventArbitrationConfig(fx_veto_p_pts=0.05, v5_rescue_min_conf=0.98, student_val_override_p=0.78),
    EventArbitrationConfig(fx_veto_p_pts=0.05, v5_rescue_min_conf=0.96, student_val_override_p=0.78),
    EventArbitrationConfig(fx_veto_p_pts=0.06, v5_rescue_min_conf=0.98, student_val_override_p=0.78),
)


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
        "estimated_cost_usd": float(cost_cons),
        "pricing_table_cost_usd": float(cost_tbl),
        **m,
    }
    if extra:
        row.update(extra)
    return row


def _run_cv_scheme(
    records: list[dict[str, Any]],
    cv_by_id: dict[str, CVMatchEvidence],
    pre_by_id: dict[str, PreCallCVFeatures],
    neon_by_id: dict[str, dict[str, Any]],
    cv_rows_by_id: dict[str, dict[str, Any]],
    l2_grid_cache: dict[int, dict[str, tuple[tuple[int, int], dict[str, Any], dict[str, int]]]],
    group_key: str,
) -> dict[str, Any]:
    groups = [str(r[group_key]) for r in records]
    uniq_groups = sorted(set(groups))

    # 1. Nested-OOF Layer 2A Event Arbitrator (select best config strictly on training folds)
    l2a_rows_by_id: dict[str, dict[str, Any]] = {}
    l2a_fold_configs: dict[str, dict[str, float]] = {}
    for g in uniq_groups:
        tr_ids = [str(r["match_id"]) for r in records if str(r[group_key]) != g]
        te_recs = [r for r in records if str(r[group_key]) == g]
        best_idx = min(
            range(len(L2_CANDIDATE_GRID)),
            key=lambda idx: sum(float(l2_grid_cache[idx][mid][1]["err_best"]) for mid in tr_ids),
        )
        cfg = L2_CANDIDATE_GRID[best_idx]
        l2a_fold_configs[g] = {
            "fx_veto_p_pts": cfg.fx_veto_p_pts,
            "v5_rescue_min_conf": cfg.v5_rescue_min_conf,
            "student_val_override_p": cfg.student_val_override_p,
        }
        for r in te_recs:
            mid = str(r["match_id"])
            (pa, pb), _m, st = l2_grid_cache[best_idx][mid]
            d = neon_by_id[mid]
            l2a_rows_by_id[mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(d.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)),
                extra={"arb_stats": st},
            )

    # 2. Layer 2B: Post-Call Match-Level Regularized OOF Arbitrator (predicts E[err(v5) - err(L2A)])
    post_x_list: list[list[float]] = []
    y_v5 = np.array([float(cv_rows_by_id[str(r["match_id"])]["err_best"]) for r in records])
    y_l2a = np.array([float(l2a_rows_by_id[str(r["match_id"])]["err_best"]) for r in records])
    y_gain = y_v5 - y_l2a
    for r in records:
        mid = str(r["match_id"])
        pf = pre_by_id[mid]
        l2_row = l2a_rows_by_id[mid]
        st = l2_row["arb_stats"]
        l2_tot = float(sum(l2_row["pred_pts"]))
        n_kept = max(1, int(st["agreed"]) + int(st["neon_only"]) + int(st["rescued_v5"]))
        post_x_list.append(
            [
                pf.is_zero_zero,
                float(pf.min_event_conf >= 0.98 and pf.n_events == 1.0 and pf.post_gap < 0.35),
                l2_tot - pf.v5_tot,
                float(st["neon_only"]) / float(n_kept),
                pf.ref_vis_frac,
            ]
        )
    post_x = np.array(post_x_list, dtype=np.float64)
    post_pred_gain = fit_predict_oof_ridge(post_x, y_gain, groups, alpha=50.0)
    l2b_rows: list[dict[str, Any]] = []
    l2b_kept_l2a = 0
    for i, r in enumerate(records):
        mid = str(r["match_id"])
        if float(post_pred_gain[i]) >= 0.0:
            l2b_kept_l2a += 1
            l2b_rows.append(l2a_rows_by_id[mid])
        else:
            # Neon was called (cost already incurred), fallback to v5 prediction
            cv_r = cv_rows_by_id[mid]
            l2_r = l2a_rows_by_id[mid]
            l2b_rows.append(
                _make_row(
                    r,
                    int(cv_r["pred_pts"][0]),
                    int(cv_r["pred_pts"][1]),
                    latency_sec=float(l2_r["latency_sec"]),
                    cost_cons=float(l2_r["estimated_cost_usd"]),
                    cost_tbl=float(l2_r["pricing_table_cost_usd"]),
                )
            )

    # 3. Layer 2C: Calibrated Bernoulli IBJJF L1-Median Marginal Fuser
    l2c_rows: list[dict[str, Any]] = []
    for r in records:
        mid = str(r["match_id"])
        d = neon_by_id[mid]
        (pa, pb), _meta = fuse_v5_and_neon_l1_marginal(cv_by_id[mid], d.get("raw_parsed") or {})
        l2c_rows.append(
            _make_row(
                r,
                pa,
                pb,
                latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(d.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)),
            )
        )

    # 4. Layer 1 Pre-Call Routers feeding into Nested-OOF Layer 2A Event Arbitrator
    x_pre = np.vstack([pre_by_id[str(r["match_id"])].to_vector(PRECALL_FEATURE_NAMES) for r in records])
    rule_scores = np.array(
        [compute_precall_rule_priority(pre_by_id[str(r["match_id"])]) for r in records],
        dtype=np.float64,
    )
    ridge_scores = fit_predict_oof_ridge(x_pre, y_gain, groups, alpha=100.0)
    logit_scores = fit_predict_oof_logistic(x_pre, y_gain, groups, l2_reg=30.0)
    tree_scores = fit_predict_oof_depth2_tree(x_pre, y_gain, groups, min_leaf=18)

    fracs = (0.0, 0.25, 0.30, 0.50, 0.65, 0.75, 0.85, 1.0)
    layer1_pareto = {
        "rule_gate": evaluate_oof_router_pareto(
            records, cv_rows_by_id, l2a_rows_by_id, rule_scores, group_key, fracs
        ),
        "oof_ridge_a100": evaluate_oof_router_pareto(
            records, cv_rows_by_id, l2a_rows_by_id, ridge_scores, group_key, fracs
        ),
        "oof_logistic_l30": evaluate_oof_router_pareto(
            records, cv_rows_by_id, l2a_rows_by_id, logit_scores, group_key, fracs
        ),
        "oof_depth2_tree": evaluate_oof_router_pareto(
            records, cv_rows_by_id, l2a_rows_by_id, tree_scores, group_key, fracs
        ),
    }

    # Exact operating point for Rule Gate at Target 75% (captures exact per-bout decisions)
    rule_75_decisions: dict[str, dict[str, Any]] = {}
    rule_75_rows: list[dict[str, Any]] = []
    for g in uniq_groups:
        tr_idx = [i for i, r in enumerate(records) if str(r[group_key]) != g]
        te_idx = [i for i, r in enumerate(records) if str(r[group_key]) == g]
        thr = float(np.quantile(rule_scores[tr_idx], 0.25))
        for i in te_idx:
            mid = str(records[i]["match_id"])
            escalated = bool(float(rule_scores[i]) >= thr)
            chosen_row = l2a_rows_by_id[mid] if escalated else cv_rows_by_id[mid]
            rule_75_rows.append(chosen_row)
            rule_75_decisions[mid] = {
                "escalated": escalated,
                "priority_score": round(float(rule_scores[i]), 4),
                "fold_threshold": round(thr, 4),
                "chosen_pts": chosen_row["pred_pts"],
                "chosen_err": chosen_row["err_best"],
            }

    return {
        "group_key": group_key,
        "n_folds": len(uniq_groups),
        "l2a_fold_configs": l2a_fold_configs,
        "l2a_nested_oof_100pct": aggregate_metrics(list(l2a_rows_by_id.values())),
        "l2b_postcall_ridge_fallback": {
            "kept_l2a_count": l2b_kept_l2a,
            **aggregate_metrics(l2b_rows),
        },
        "l2c_bernoulli_l1_marginal": aggregate_metrics(l2c_rows),
        "layer1_pareto": layer1_pareto,
        "recommended_rule75": aggregate_metrics(rule_75_rows),
        "rule75_decisions": rule_75_decisions,
        "l2a_rows_by_id": l2a_rows_by_id,
    }


def _fmt_pareto_row(label: str, m: dict[str, Any], esc_str: str) -> str:
    return (
        f"| {label} | {esc_str} | ${m.get('mean_cost_usd_pricing_table', 0.0):.4f} "
        f"(${m.get('mean_cost_usd_conservative', 0.0):.4f}) | **{m.get('mean_mae_best', 0.0):.4f}** | "
        f"{m.get('mean_mae_exact_side', 0.0):.4f} | {m.get('median_err', 0.0):.2f} | "
        f"{m.get('p75_err', 0.0):.2f} | {m.get('p90_err', 0.0):.2f} | {m.get('p95_err', 0.0):.2f} | "
        f"{m.get('exact_match_pct', 0.0):.1f}% | {m.get('le_1pt_pct', 0.0):.1f}% | "
        f"{m.get('le_2pt_pct', 0.0):.1f}% | {m.get('side_consistency_pct', 0.0):.1f}% |"
    )


def render_router_markdown(summary: dict[str, Any]) -> str:
    b = summary["baselines"]
    lovo = summary["lovo_12fold"]
    lofo = summary["lofo_4fold"]
    lines: list[str] = [
        "# RollMetrics 2-Layer v5 + Gemini 4 Neon Router & Event-Level Arbitrator (v2.4 Clean 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}` | API Spend for this evaluation: **$0.00** (100% cached outputs).",
        "",
        "## Executive Summary & Baselines (All 216 Clean v2.4 Calibration Matches)",
        "",
        "| System | Escalation | $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_pareto_row("Pure CV v5 ($0)", b["pure_cv_v5"], "0.0% (0)"),
        _fmt_pareto_row("Neon Mode B Raw (100%)", b["neon_raw_100pct"], "100.0% (216)"),
        _fmt_pareto_row("Naive v5 0-0 Gate -> Neon Raw", b["naive_zero_gate_neon_raw"], f"{b['naive_zero_gate_esc_pct']:.1f}% ({b['naive_zero_gate_esc_n']})"),
        _fmt_pareto_row("Layer 2A Nested-OOF Event Arbitrator + IBJJF State Graph (100%)", lovo["l2a_nested_oof_100pct"], "100.0% (216)"),
        _fmt_pareto_row("Layer 2A Nested-OOF Event Arbitrator (No State Graph, 100%)", summary["baselines"]["l2a_no_state_graph_100pct"], "100.0% (216)"),
        _fmt_pareto_row("Layer 2C Bernoulli IBJJF L1-Median Marginal (100%)", lovo["l2c_bernoulli_l1_marginal"], "100.0% (216)"),
        _fmt_pareto_row("Layer 2B Post-Call OOF Ridge Fallback (LOVO)", lovo["l2b_postcall_ridge_fallback"], "100.0% (216)"),
        _fmt_pareto_row("**2-Layer Rule Gate + L2A + State Graph (LOVO ~75%)**", lovo["recommended_rule75"], f"{lovo['layer1_pareto']['rule_gate'][5]['actual_escalation_pct']:.1f}% ({lovo['layer1_pareto']['rule_gate'][5]['actual_escalated']})"),
        _fmt_pareto_row("**2-Layer Rule Gate + L2A + State Graph (LOFO ~75%)**", lofo["recommended_rule75"], f"{lofo['layer1_pareto']['rule_gate'][5]['actual_escalation_pct']:.1f}% ({lofo['layer1_pareto']['rule_gate'][5]['actual_escalated']})"),
        _fmt_pareto_row("Oracle Best-of-(v5, Neon Raw) [Upper Bound]", b["oracle_best_v5_neon"], "Oracle"),
        "",
        "## Whole-Match IBJJF State-Machine Constraints & Follow-Up `gemini-decision-1` Veto Slot",
        "",
        (
            f"- **Whole-Match State Graph (`SoftIBJJFStateGraph`)**: Enforcing single-cluster referee re-signal collapse "
            f"(`< 3.0s` inside one `fx2` raise cluster with one `v5` transition) and unagreed back-to-back pin/pass re-score "
            f"suppression (`<= 25s` without opponent reversal, `PAROU`, or sustained standing/guard/scramble reset) suppressed "
            f"`{summary['state_graph_summary']['total_suppressed']}` false events across 216 bouts "
            f"(`{summary['state_graph_summary']['single_cluster_split']}` single-cluster splits including `KferX2roQCo_19220`, "
            f"`{summary['state_graph_summary']['unagreed_rescore_no_reset']}` unagreed duplicate guard passes without reset), "
            f"improving 100%-escalation MAE from `{summary['baselines']['l2a_no_state_graph_100pct']['mean_mae_best']:.4f}` "
            f"to **`{lovo['l2a_nested_oof_100pct']['mean_mae_best']:.4f}`**."
        ),
        (
            f"- **Targeted `gemini-decision-1` (`$0.0002`/clip) Veto Slot (Follow-Up)**: After Layer 2A + State Graph arbitration, "
            f"`{summary['decision1_followup_slot']['total_disputed_events']}` disputed events remain across the 216 bouts "
            f"(`{summary['decision1_followup_slot']['neon_only_events']}` `neon_only` + "
            f"`{summary['decision1_followup_slot']['v5_rescue_events']}` `v5_rescue`, averaging "
            f"`{summary['decision1_followup_slot']['mean_disputed_per_bout']:.2f}` clips/bout). Routing ONLY those short "
            f"`[-4s, +4s]` masked dispute clips through calibrated `gemini-decision-1` (`yes/no` referee-signal verification) "
            f"would add only **`${summary['decision1_followup_slot']['est_cost_per_match_usd']:.5f}`/match** "
            f"(`~${summary['decision1_followup_slot']['est_total_216_usd']:.3f}` across all 216 matches) while targeting "
            f"the remaining unagreed false positives without ever re-running full-match Neon."
        ),
        "",
    ]

    for title, blk in (
        ("12-Fold Leave-One-Video-Out (LOVO by `video_id`)", lovo),
        ("4-Fold Leave-One-Family-Out (LOFO by `hud_template`)", lofo),
    ):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("### Layer 1 Router Comparison (All Feeding Nested-OOF Layer 2A Event Arbitrator)")
        lines.append("")
        lines.append("| Layer 1 Router | ~30% Esc MAE | ~50% Esc MAE | ~65% Esc MAE | ~75% Esc MAE | ~75% Exact % | ~75% <=2 pts |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for rname, rlabel in (
            ("rule_gate", "**Interpretable Rule Gate (v5-conf + post_gap + dur + 0-0 gate)**"),
            ("oof_ridge_a100", "OOF L2 Ridge (17 features, alpha=100)"),
            ("oof_logistic_l30", "OOF L2 Weighted Logistic (17 features, l2=30)"),
            ("oof_depth2_tree", "OOF Depth-2 Regression Tree (min_leaf=18)"),
        ):
            curve = blk["layer1_pareto"][rname]
            # Indices for (0.0, 0.25, 0.30, 0.50, 0.65, 0.75, 0.85, 1.0) -> 2, 3, 4, 5
            lines.append(
                f"| {rlabel} | {curve[2]['mean_mae_best']:.4f} | {curve[3]['mean_mae_best']:.4f} | "
                f"{curve[4]['mean_mae_best']:.4f} | **{curve[5]['mean_mae_best']:.4f}** | "
                f"{curve[5]['exact_match_pct']:.1f}% | {curve[5]['le_2pt_pct']:.1f}% |"
            )
        lines.append("")

        lines.append("### Full Pareto Table: Winning 2-Layer Rule Gate + Nested-OOF L2A Event Arbitrator")
        lines.append("")
        lines.append("| Target Tier | Escalation | $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | Side Cons. |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for pt in blk["layer1_pareto"]["rule_gate"]:
            lines.append(
                _fmt_pareto_row(
                    f"Target {pt['target_escalation_pct']:.0f}%",
                    pt,
                    f"{pt['actual_escalation_pct']:.1f}% ({pt['actual_escalated']})",
                )
            )
        lines.append("")

        lines.append("### Per-Broadcast Breakdown at ~75% Escalation vs Pure CV v5")
        lines.append("")
        lines.append("| Broadcast Family | N | v5 MAE | 2-Layer MAE | v5 Exact % | 2-Layer Exact % | 2-Layer <=1 pt | 2-Layer <=2 pts | 2-Layer p90 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        cv_fams = b["pure_cv_v5"]["by_family"]
        r_fams = blk["recommended_rule75"]["by_family"]
        for fam in BROADCAST_FAMILIES:
            cf = cv_fams.get(fam, {})
            rf = r_fams.get(fam, {})
            if rf:
                lines.append(
                    f"| `{fam}` | {rf['n']} | {cf.get('mean_mae_best', 0.0):.4f} | **{rf['mean_mae_best']:.4f}** | "
                    f"{cf.get('exact_match_pct', 0.0):.1f}% | **{rf['exact_match_pct']:.1f}%** | "
                    f"{rf['le_1pt_pct']:.1f}% | {rf['le_2pt_pct']:.1f}% | {rf['p90_err']:.2f} |"
                )
        lines.append("")

    lines.append("## Concrete Before/After Examples on Key Benchmark Cases (12-Fold LOVO)")
    lines.append("")
    lines.append("| Match ID | Broadcast | GT | Pure CV v5 | Neon Raw | 2-Layer Router (LOVO ~75%) | Err v5 -> Neon -> 2-Layer | Action |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for ex in summary["famous_cases"]:
        lines.append(
            f"| `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | {ex['v5_pts']} | "
            f"{ex['neon_raw_pts']} | **{ex['router_pts']}** | {ex['err_v5']:.1f} -> {ex['err_neon_raw']:.1f} -> **{ex['err_router']:.1f}** | {ex['action']} |"
        )
    lines.append("")

    if summary.get("top_protected_or_rescued"):
        lines.append("## Additional Top Protected & Rescued Bouts (12-Fold LOVO)")
        lines.append("")
        lines.append("| Match ID | Broadcast | GT | Pure CV v5 | Neon Raw | 2-Layer Router | Err v5 -> Neon -> 2-Layer | Mechanism |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for ex in summary["top_protected_or_rescued"]:
            lines.append(
                f"| `{ex['match_id']}` | `{ex['hud_template']}` | {ex['gt_pts']} | {ex['v5_pts']} | "
                f"{ex['neon_raw_pts']} | **{ex['router_pts']}** | {ex['err_v5']:.1f} -> {ex['err_neon_raw']:.1f} -> **{ex['err_router']:.1f}** | {ex['action']} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-spend OOF evaluation of 2-Layer v5 + Neon Router")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--v5-shards", default=str(DEFAULT_V5_SHARDS))
    parser.add_argument("--fx2", default=str(DEFAULT_FX2))
    parser.add_argument("--neon-cache", default=str(DEFAULT_NEON_CACHE))
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    args = parser.parse_args()

    records = load_clean_v24_calibration_records(Path(args.dataset))
    v5_dir = Path(args.v5_shards)
    fx_dir = Path(args.fx2)
    neon_dir = Path(args.neon_cache)

    cv_by_id: dict[str, CVMatchEvidence] = {}
    pre_by_id: dict[str, PreCallCVFeatures] = {}
    neon_by_id: dict[str, dict[str, Any]] = {}
    cv_rows_by_id: dict[str, dict[str, Any]] = {}
    neon_raw_rows_by_id: dict[str, dict[str, Any]] = {}

    for r in records:
        mid = str(r["match_id"])
        ev = load_cv_evidence(r, v5_dir, fx_dir)
        cv_by_id[mid] = ev
        pre_by_id[mid] = extract_precall_cv_features(r, ev, fx_dir)
        d = json.loads((neon_dir / f"{mid}.json").read_text(encoding="utf-8"))
        neon_by_id[mid] = d

        cv_rows_by_id[mid] = _make_row(
            r,
            ev.cv_pts_a,
            ev.cv_pts_b,
            latency_sec=0.45,
            cost_cons=0.0,
            cost_tbl=0.0,
        )
        san = sanitize_neon_events(d.get("raw_parsed") or {}, ev.duration_sec)
        na, nb = sum_event_points(san)
        neon_raw_rows_by_id[mid] = _make_row(
            r,
            na,
            nb,
            latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(d.get("estimated_cost_usd", 0.0)),
            cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)),
        )

    # Precompute SoftIBJJFStateGraph trajectories + L2 candidate grid once per match
    traj_by_id: dict[str, Any] = {
        str(r["match_id"]): load_soft_ibjjf_trajectory(r, fx_dir) for r in records
    }
    l2_grid_cache: dict[int, dict[str, tuple[tuple[int, int], dict[str, Any], dict[str, int]]]] = {}
    l2_no_sg_rows: list[dict[str, Any]] = []
    default_cfg_idx = 1  # EventArbitrationConfig(fx_veto_p_pts=0.04, v5_rescue_min_conf=0.98, student_val_override_p=0.78)
    sg_totals = {
        "single_cluster_split": 0,
        "unagreed_rescore_no_reset": 0,
        "td_sweep_conflict": 0,
        "post_match_lifecycle": 0,
    }
    disputed_neon_only = 0
    disputed_v5_rescue = 0

    for g_idx, cfg in enumerate(L2_CANDIDATE_GRID):
        l2_grid_cache[g_idx] = {}
        for r in records:
            mid = str(r["match_id"])
            (pa0, pb0), kept0, st0 = arbitrate_v5_and_neon_events(
                cv_by_id[mid],
                neon_by_id[mid].get("raw_parsed") or {},
                config=cfg,
            )
            if g_idx == default_cfg_idx:
                d = neon_by_id[mid]
                l2_no_sg_rows.append(
                    _make_row(
                        r,
                        pa0,
                        pb0,
                        latency_sec=float(d.get("latency_ms", 0.0)) / 1000.0,
                        cost_cons=float(d.get("estimated_cost_usd", 0.0)),
                        cost_tbl=float(d.get("pricing_table_cost_usd", 0.0)),
                    )
                )
            (pa, pb), kept_sg, sup = apply_whole_match_ibjjf_state_constraints(
                kept0,
                cv_by_id[mid],
                traj_by_id[mid],
            )
            merged_st = {**st0, **{f"sg_{k}": v for k, v in sup.items()}}
            if g_idx == default_cfg_idx:
                for k, v in sup.items():
                    sg_totals[k] += v
                disputed_neon_only += sum(1 for e in kept_sg if e.get("arb_source") == "neon_only")
                disputed_v5_rescue += sum(1 for e in kept_sg if e.get("arb_source") == "v5_rescue")
            m = compute_match_score_metrics(
                int(r["in_clip_verified_points_a"]),
                int(r["in_clip_verified_points_b"]),
                pa,
                pb,
            )
            l2_grid_cache[g_idx][mid] = ((pa, pb), m, merged_st)

    # Baselines: Pure CV v5, Neon Raw 100%, Naive 0-0 Gate, Oracle Best-of-(v5, Neon Raw)
    naive_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    naive_esc = 0
    for r in records:
        mid = str(r["match_id"])
        cv_r = cv_rows_by_id[mid]
        nb_r = neon_raw_rows_by_id[mid]
        if sum(cv_r["pred_pts"]) == 0:
            naive_rows.append(cv_r)
        else:
            naive_esc += 1
            naive_rows.append(nb_r)
        oracle_rows.append(cv_r if float(cv_r["err_best"]) <= float(nb_r["err_best"]) else nb_r)

    lovo = _run_cv_scheme(
        records, cv_by_id, pre_by_id, neon_by_id, cv_rows_by_id, l2_grid_cache, "video_id"
    )
    lofo = _run_cv_scheme(
        records, cv_by_id, pre_by_id, neon_by_id, cv_rows_by_id, l2_grid_cache, "hud_template"
    )

    # Build concrete before/after case studies
    rec_by_id = {str(r["match_id"]): r for r in records}

    def _describe_case(mid: str) -> dict[str, Any]:
        r = rec_by_id[mid]
        cv_r = cv_rows_by_id[mid]
        nb_r = neon_raw_rows_by_id[mid]
        dec = lovo["rule75_decisions"][mid]
        l2_r = lovo["l2a_rows_by_id"][mid]
        st = l2_r["arb_stats"]
        if not dec["escalated"]:
            action = "L1 skipped Neon ($0, kept clean v5)"
        else:
            tags = []
            if st["vetoed_fx2_low_p"] > 0:
                tags.append(f"L2 vetoed {st['vetoed_fx2_low_p']} low-fx2 Neon FP")
            if st["rescued_v5"] > 0:
                tags.append(f"L2 rescued {st['rescued_v5']} high-conf v5")
            if st["student_val_override"] > 0:
                tags.append(f"L2 student val override ({st['student_val_override']})")
            if st.get("sg_single_cluster_split", 0) > 0:
                tags.append(f"IBJJF SG collapsed {st['sg_single_cluster_split']} single-cluster split")
            if st.get("sg_unagreed_rescore_no_reset", 0) > 0:
                tags.append(f"IBJJF SG vetoed {st['sg_unagreed_rescore_no_reset']} unagreed rescore")
            if not tags:
                tags.append(f"L2 kept Neon ({st['agreed']} agreed, {st['neon_only']} Neon-only)")
            action = "; ".join(tags)
        return {
            "match_id": mid,
            "hud_template": str(r["hud_template"]),
            "gt_pts": cv_r["gt_pts"],
            "v5_pts": cv_r["pred_pts"],
            "neon_raw_pts": nb_r["pred_pts"],
            "router_pts": dec["chosen_pts"],
            "err_v5": cv_r["err_best"],
            "err_neon_raw": nb_r["err_best"],
            "err_router": dec["chosen_err"],
            "escalated": dec["escalated"],
            "action": action,
        }

    famous_cases = [_describe_case(mid) for mid in FAMOUS_CASE_IDS if mid in rec_by_id]

    # Top additional bouts where 2-Layer Router beat BOTH or fixed a large Neon/v5 mistake
    extras: list[tuple[float, dict[str, Any]]] = []
    famous_set = set(FAMOUS_CASE_IDS)
    for r in records:
        mid = str(r["match_id"])
        if mid in famous_set:
            continue
        case = _describe_case(mid)
        gain_vs_worst = max(case["err_v5"], case["err_neon_raw"]) - case["err_router"]
        if gain_vs_worst >= 1.5 and case["err_router"] <= min(case["err_v5"], case["err_neon_raw"]):
            extras.append((gain_vs_worst, case))
    extras.sort(key=lambda x: (-x[0], x[1]["match_id"]))
    top_extras = [c for _, c in extras[:10]]

    # Strip heavy per-bout dicts before writing summary JSON
    for blk in (lovo, lofo):
        blk.pop("l2a_rows_by_id", None)
        blk.pop("rule75_decisions", None)

    total_disputed = disputed_neon_only + disputed_v5_rescue
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET.relative_to(REPO_ROOT)),
        "clean_calibration_count": len(records),
        "api_spend_usd": 0.0,
        "baselines": {
            "pure_cv_v5": aggregate_metrics(list(cv_rows_by_id.values())),
            "neon_raw_100pct": aggregate_metrics(list(neon_raw_rows_by_id.values())),
            "naive_zero_gate_neon_raw": aggregate_metrics(naive_rows),
            "naive_zero_gate_esc_n": naive_esc,
            "naive_zero_gate_esc_pct": round(100.0 * naive_esc / len(records), 1),
            "l2a_no_state_graph_100pct": aggregate_metrics(l2_no_sg_rows),
            "oracle_best_v5_neon": aggregate_metrics(oracle_rows),
        },
        "state_graph_summary": {
            "total_suppressed": sum(sg_totals.values()),
            **sg_totals,
        },
        "decision1_followup_slot": {
            "cost_per_clip_usd": 0.0002,
            "neon_only_events": disputed_neon_only,
            "v5_rescue_events": disputed_v5_rescue,
            "total_disputed_events": total_disputed,
            "mean_disputed_per_bout": round(total_disputed / max(1, len(records)), 3),
            "est_cost_per_match_usd": round((total_disputed / max(1, len(records))) * 0.0002, 5),
            "est_total_216_usd": round(total_disputed * 0.0002, 4),
        },
        "lovo_12fold": lovo,
        "lofo_4fold": lofo,
        "famous_cases": famous_cases,
        "top_protected_or_rescued": top_extras,
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_router_markdown(summary), encoding="utf-8")

    print(f"Wrote {json_path} and {md_path}")
    print(
        f"LOVO ~75%: MAE={lovo['recommended_rule75']['mean_mae_best']:.4f}, "
        f"Exact={lovo['recommended_rule75']['exact_match_pct']:.1f}%, "
        f"<=2={lovo['recommended_rule75']['le_2pt_pct']:.1f}%"
    )
    print(
        f"LOFO ~75%: MAE={lofo['recommended_rule75']['mean_mae_best']:.4f}, "
        f"Exact={lofo['recommended_rule75']['exact_match_pct']:.1f}%, "
        f"<=2={lofo['recommended_rule75']['le_2pt_pct']:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
