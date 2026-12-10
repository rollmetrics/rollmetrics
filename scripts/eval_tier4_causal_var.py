#!/usr/bin/env python3
"""Overnight Track C: Causal Tier-4 2fps Chunked VAR Expansion & Strict OOF Evaluator.

Expands our identity-locked 2fps overlapping Chunked VAR cache (`cache/chunked_var/`)
using a unified zero-leakage Causal Tier-4 Risk Score targeting BOTH 15+ point blowouts
AND occluded-referee / high-activity under-counts, with a hard `$6.00` conservative budget
cap for new API spend.

Strict safety & zero-leakage invariants:
- Strictly `split == "calibration"` clean v2.4 matches ONLY (never touches heldout).
- Strictly `assert_masked_calibration_record` (`masked` GCS MP4 only, audio stripped `-an`).
- Downloads each masked MP4 once into `tempfile.TemporaryDirectory`, deletes all temp MP4s
  and Gemini Files in `finally:`, and caches compact JSONs atomically.
- Nested 12-Fold LOVO (`video_id`) & 4-Fold LOFO (`hud_template`) cross-validation.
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
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.config import get_settings
from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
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
    compute_tier3_escalation_priority,
    compute_tier4_causal_risk_score,
    extract_identity_header_from_cache,
    extract_precall_cv_features,
    fuse_chunked_var_with_stack,
    fuse_three_way_cv_neon_carbon,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
    run_single_match_chunked_var,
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
DEFAULT_CHUNKED_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/chunked_var"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/tier4_overnight_eval"
)

BIG_MISS_IDS: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",
    "fac_ibjjf_hud_xrGlt61mQpU_00252",
    "fac_cbjj_hud_chfbGb6-kEg_06468",
    "fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_19340",
    "fac_cbjj_hud_chfbGb6-kEg_02854",
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",
    "fac_cbjj_hud_KferX2roQCo_02416",
    "fac_ibjjf_hud_1TXZKaNWtHE_01472",
    "fac_cbjj_hud_KferX2roQCo_19220",
    "fac_cbjj_hud_XYDpt34co0U_14060",
)

TIER4_FUSION_MODES: tuple[str, ...] = (
    "noop_keep_t3",
    "chunked_leader_or_cv_corroborated_union",
    "chunked_blowout_leader_union",
    "chunked_leader_or_occluded_union",
    "chunked_hi_conf_union_95",
    "chunked_union_with_t3",
    "chunked_direct",
    "chunked_ref_only",
    "chunked_layer2a_sg",
    "chunked_blowout_upgrade",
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


def _count_big_misses(rows: list[dict[str, Any]]) -> int:
    return sum(1 for r in rows if float(r["err_best"]) > 2.0)


def _build_tier4_context(
    records: list[dict[str, Any]],
    v5_dir: Path,
    fx_dir: Path,
    neon_dir: Path,
    d1_dir: Path,
    t3_dir: Path,
) -> dict[str, Any]:
    """Builds exact pre-Tier-4 stack (`d6a7da4`) and unified Causal Tier-4 Risk Score."""
    d1_by_key = _load_json_dir(d1_dir, "dispute_key")
    t3_by_id = _load_json_dir(t3_dir, "match_id")
    arb_cfg = EventArbitrationConfig()
    d1_cfg = Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_v5_tot=6)

    cv_by_id: dict[str, CVMatchEvidence] = {}
    pf_by_id: dict[str, Any] = {}
    traj_by_id: dict[str, Any] = {}
    neon_san_by_id: dict[str, list[dict[str, Any]]] = {}
    id_header_by_id: dict[str, dict[str, str]] = {}
    cv_rows_by_id: dict[str, dict[str, Any]] = {}
    neon_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t3_prio_by_id: dict[str, float] = {}
    t3_rows_by_id: dict[str, dict[str, Any]] = {}
    t3_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t4_risk_by_id: dict[str, tuple[float, list[str]]] = {}

    for r in records:
        mid = str(r["match_id"])
        ev = load_cv_evidence(r, v5_dir, fx_dir)
        cv_by_id[mid] = ev
        pf = extract_precall_cv_features(r, ev, fx_dir)
        pf_by_id[mid] = pf
        traj = load_soft_ibjjf_trajectory(r, fx_dir)
        traj_by_id[mid] = traj

        nd = json.loads((neon_dir / f"{mid}.json").read_text(encoding="utf-8"))
        san = sanitize_neon_events(nd.get("raw_parsed") or {}, ev.duration_sec)
        neon_san_by_id[mid] = san
        id_header_by_id[mid] = extract_identity_header_from_cache(nd)
        na, nb = sum_event_points(san)

        cv_rows_by_id[mid] = _make_row(r, ev.cv_pts_a, ev.cv_pts_b, latency_sec=0.45, cost_cons=0.0, cost_tbl=0.0)
        neon_rows_by_id[mid] = _make_row(
            r,
            na,
            nb,
            latency_sec=float(nd.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(nd.get("estimated_cost_usd", 0.0)),
            cost_tbl=float(nd.get("pricing_table_cost_usd", 0.0)),
        )

        _, k0, _ = arbitrate_v5_and_neon_events(ev, nd.get("raw_parsed") or {}, config=arb_cfg)
        _, ksg, _ = apply_whole_match_ibjjf_state_constraints(k0, ev, traj)
        disps = collect_disputed_events_for_decision1(ev, ksg, include_agreed_val_disagree=True)
        v5_tot = ev.cv_pts_a + ev.cv_pts_b
        (d1a, d1b), d1_evs, _ = apply_decision1_dispute_veto(
            ksg, disps, d1_by_key, config=d1_cfg, v5_total_pts=v5_tot
        )
        d1_events_by_id[mid] = d1_evs
        d1_cost = sum(
            float(d1_by_key[dp["dispute_key"]].get("cost_usd", 0.0))
            for dp in disps
            if dp["dispute_kind"] == "neon_only" and v5_tot <= 6 and dp["dispute_key"] in d1_by_key
        )
        d1_rows_by_id[mid] = _make_row(
            r,
            d1a,
            d1b,
            latency_sec=float(nd.get("latency_ms", 0.0)) / 1000.0,
            cost_cons=float(nd.get("estimated_cost_usd", 0.0)) + d1_cost,
            cost_tbl=float(nd.get("pricing_table_cost_usd", 0.0)) + d1_cost,
        )
        t3_p, _ = compute_tier3_escalation_priority(ev, san, (d1a, d1b), disps)
        t3_prio_by_id[mid] = t3_p

    # Reconstruct d6a7da4 15% Tier-3 Carbon baseline
    t3_thr = float(np.quantile(list(t3_prio_by_id.values()), 0.85))
    for r in records:
        mid = str(r["match_id"])
        d1_r = d1_rows_by_id[mid]
        d1_pts = (int(d1_r["pred_pts"][0]), int(d1_r["pred_pts"][1]))
        if t3_prio_by_id[mid] >= t3_thr and mid in t3_by_id:
            cd = t3_by_id[mid]
            (pa, pb), t3_evs, _ = fuse_three_way_cv_neon_carbon(
                cv_by_id[mid],
                neon_san_by_id[mid],
                cd.get("raw_parsed") or {},
                traj_by_id[mid],
                mode="carbon_override_stack",
                d1_fallback_pts=d1_pts,
            )
            t3_events_by_id[mid] = t3_evs if t3_evs else d1_events_by_id[mid]
            t3_rows_by_id[mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(d1_r["latency_sec"]) + float(cd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(d1_r["estimated_cost_usd"]) + float(cd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(d1_r["pricing_table_cost_usd"]) + float(cd.get("pricing_table_cost_usd", 0.0)),
                extra={"tier3_escalated": True},
            )
        else:
            t3_events_by_id[mid] = d1_events_by_id[mid]
            t3_rows_by_id[mid] = {**d1_r, "tier3_escalated": False}

        t3_pts = (int(t3_rows_by_id[mid]["pred_pts"][0]), int(t3_rows_by_id[mid]["pred_pts"][1]))
        t4_risk_by_id[mid] = compute_tier4_causal_risk_score(
            cv_by_id[mid], pf_by_id[mid], neon_san_by_id[mid], t3_pts, traj_by_id[mid]
        )

    return {
        "cv_by_id": cv_by_id,
        "pf_by_id": pf_by_id,
        "traj_by_id": traj_by_id,
        "neon_san_by_id": neon_san_by_id,
        "id_header_by_id": id_header_by_id,
        "cv_rows_by_id": cv_rows_by_id,
        "neon_rows_by_id": neon_rows_by_id,
        "d1_rows_by_id": d1_rows_by_id,
        "t3_rows_by_id": t3_rows_by_id,
        "t3_events_by_id": t3_events_by_id,
        "t4_risk_by_id": t4_risk_by_id,
    }


def collect_new_tier4_chunked(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    cache_dir: Path,
    *,
    target_match_ids: list[str],
    thinking_level: str = "medium",
    service_tier: str = "flex",
    fps: int = 2,
    chunk_sec: float = 60.0,
    stride_sec: float = 50.0,
    max_new_budget_usd: float = 6.0,
    match_concurrency: int = 3,
    chunk_concurrency: int = 3,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Collects ONLY uncached target matches under a hard NEW conservative USD budget cap."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rec_by_id = {str(r["match_id"]): r for r in records}
    existing = _load_json_dir(cache_dir, "match_id")
    pending = [mid for mid in target_match_ids if mid in rec_by_id and mid not in existing]

    guard = BudgetGuard(max_budget_usd=float(max_new_budget_usd))
    logger.info(
        "Tier-4 Expansion: %d already cached, %d new pending of %d targets | new_cap=$%.2f cons",
        len(existing),
        len(pending),
        len(target_match_ids),
        max_new_budget_usd,
    )
    if not pending:
        return existing, guard.snapshot()

    api_key = (get_settings().gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("Missing ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY")
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
    results = dict(existing)

    def _worker(idx_mid: tuple[int, str]) -> tuple[str, dict[str, Any] | None]:
        idx, mid = idx_mid
        rec = rec_by_id[mid]
        ev = ctx["cv_by_id"][mid]
        try:
            res = run_single_match_chunked_var(
                rec,
                ev,
                ctx["id_header_by_id"][mid],
                cache_dir=cache_dir,
                client=client,
                thinking_level=thinking_level,
                service_tier=service_tier,
                chunk_sec=chunk_sec,
                stride_sec=stride_sec,
                fps=fps,
                chunk_concurrency=chunk_concurrency,
                budget_guard=guard,
                force_refresh=False,
            )
            pa, pb = sum_event_points(res.get("stitched_events") or [])
            gt_a = int(rec["in_clip_verified_points_a"])
            gt_b = int(rec["in_clip_verified_points_b"])
            err = compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"]
            t3_pts = ctx["t3_rows_by_id"][mid]["pred_pts"]
            logger.info(
                "[T4 %d/%d %dch] %s (%s) gt=(%d,%d) t3=%s cvar=(%d,%d) err=%.1f "
                "dedup=%d cost_tbl=$%.4f cons=$%.4f lat=%.1fs new_tot=$%.2f/$%.2f",
                idx + 1,
                len(pending),
                int(res.get("n_chunks", 0)),
                mid,
                rec["hud_template"],
                gt_a,
                gt_b,
                t3_pts,
                pa,
                pb,
                err,
                int((res.get("stitch_stats") or {}).get("seam_deduped", 0)),
                float(res.get("pricing_table_cost_usd", 0.0)),
                float(res.get("estimated_cost_usd", 0.0)),
                float(res.get("latency_ms", 0.0)) / 1000.0,
                guard.spent_conservative_usd,
                max_new_budget_usd,
            )
            return mid, res
        except BudgetExceededError as exc:
            logger.warning("New budget cap reached before %s: %s", mid, exc)
            return mid, None
        except Exception:
            logger.exception("Tier-4 Chunked VAR failed on %s", mid)
            return mid, None

    with ThreadPoolExecutor(max_workers=max(1, int(match_concurrency))) as pool:
        futs = [pool.submit(_worker, (i, mid)) for i, mid in enumerate(pending)]
        for fut in as_completed(futs):
            mid, res = fut.result()
            if res is not None:
                results[mid] = res

    return results, guard.snapshot()


def _evaluate_oof_tier4(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    chunk_cached: dict[str, dict[str, Any]],
    mode_rows: dict[str, dict[str, dict[str, Any]]],
    group_key: str,
    target_fracs: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25),
) -> dict[str, Any]:
    """Strictly nested OOF evaluation fitting Tier-4 causal risk threshold and fusion mode inside each fold."""
    groups = sorted({str(r[group_key]) for r in records})
    risk_arr = np.array([ctx["t4_risk_by_id"][str(r["match_id"])][0] for r in records], dtype=np.float64)
    tiers_out: list[dict[str, Any]] = []
    best_tier_rows: dict[str, dict[str, Any]] = {}
    best_mae = 1e9

    for frac in target_fracs:
        out_rows: list[dict[str, Any]] = []
        esc_n = 0
        fold_modes: dict[str, str] = {}

        for g in groups:
            tr_idx = [i for i, r in enumerate(records) if str(r[group_key]) != g]
            te_idx = [i for i, r in enumerate(records) if str(r[group_key]) == g]

            thr = float("inf") if frac <= 0.0 else float(np.quantile(risk_arr[tr_idx], 1.0 - frac))
            if frac <= 0.0:
                best_mode = "noop_keep_t3"
            else:
                best_mode = "noop_keep_t3"
                best_tr_err = float("inf")
                for m in TIER4_FUSION_MODES:
                    tr_err = 0.0
                    for i in tr_idx:
                        mid = str(records[i]["match_id"])
                        if float(risk_arr[i]) >= thr and mid in chunk_cached:
                            tr_err += float(mode_rows[m][mid]["err_best"])
                        else:
                            tr_err += float(ctx["t3_rows_by_id"][mid]["err_best"])
                    if tr_err < best_tr_err - 1e-9:
                        best_tr_err = tr_err
                        best_mode = m
            fold_modes[g] = best_mode

            for i in te_idx:
                mid = str(records[i]["match_id"])
                if frac > 0.0 and float(risk_arr[i]) >= thr and mid in chunk_cached:
                    esc_n += 1
                    out_rows.append(mode_rows[best_mode][mid])
                else:
                    out_rows.append(ctx["t3_rows_by_id"][mid])

        agg = aggregate_metrics(out_rows)
        per_fam = {
            fam: aggregate_metrics([r for r in out_rows if r["hud_template"] == fam])
            for fam in BROADCAST_FAMILIES
        }
        buckets = _bucket_metrics(out_rows)
        entry = {
            "target_t4_pct": round(100.0 * frac, 1),
            "actual_t4_n": esc_n,
            "actual_t4_pct": round(100.0 * esc_n / len(records), 1),
            "big_misses_gt2": _count_big_misses(out_rows),
            "fold_modes": fold_modes,
            **agg,
            "buckets": buckets,
            "per_broadcast": per_fam,
        }
        tiers_out.append(entry)
        if frac > 0.0 and float(agg["mean_mae_best"]) < best_mae - 1e-9:
            best_mae = float(agg["mean_mae_best"])
            best_tier_rows = {r["match_id"]: r for r in out_rows}

    diag_modes: dict[str, Any] = {}
    for m in TIER4_FUSION_MODES:
        rows_m = [mode_rows[m][str(r["match_id"])] for r in records]
        diag_modes[m] = {
            **aggregate_metrics(rows_m),
            "big_misses_gt2": _count_big_misses(rows_m),
            "buckets": _bucket_metrics(rows_m),
        }

    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "tiers": tiers_out,
        "diagnostic_all_cached_modes": diag_modes,
        "best_tier_rows_by_id": best_tier_rows,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Renders crisp markdown report with zero em-dashes."""
    sp = summary["chunked_spend"]
    ns = summary["new_batch_spend"]
    b = summary["baselines"]
    lovo = summary["lovo_12fold"]
    lofo = summary["lofo_4fold"]
    oracle = summary["oracle_ceiling"]

    lines: list[str] = [
        "# RollMetrics Overnight Track C: Causal Tier-4 2fps Chunked VAR Report (v2.4 Clean 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## Spend, Cache Coverage & Zero-Leakage Audit",
        f"- **New overnight batch spend**: **${ns['spent_pricing_table_usd']:.4f}** (`pricing.py`) / **${ns['spent_conservative_usd']:.4f}** conservative (hard cap `$6.00`, `{ns['call_count']}` new chunk calls).",
        f"- **Total `cache/chunked_var/` coverage**: `{sp['cached_matches']}` matches cached (`{sp['total_chunks']}` 60s 2fps overlapping chunks, `{sp['total_seam_deduped']}` seam duplicates removed).",
        f"- **Cumulative `chunked_var` spend across all `{sp['cached_matches']}` cached matches**: **${sp['total_cost_pricing_table_usd']:.4f}** (`pricing.py`) / **${sp['total_cost_conservative_usd']:.4f}** conservative (mean `${sp['mean_cost_pricing_table_usd']:.4f}`/match).",
        f"- **Oracle ceiling across {{v5, Neon, D1, Tier-3 Carbon, Tier-4 Chunked VAR}}**: **`{oracle['mean_mae_best']:.4f}` MAE** (`{oracle['exact_match_pct']:.1f}%` exact, `{oracle['big_misses_gt2']}` >2pt misses).",
        "- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), locked Athlete A/B attire identity header across all chunks, temp MP4s and Gemini Files deleted in `finally:`, zero heldout access.",
        "",
        "## Full Stack Progression Table (All 216 Clean v2.4 Calibration Matches)",
        "",
        "| System | Tier-4 Esc | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _row_md(label: str, esc_s: str, m: dict[str, Any], big_n: int, b15: float) -> str:
        return (
            f"| {label} | {esc_s} | ${m['mean_cost_usd_pricing_table']:.4f} (${m['mean_cost_usd_conservative']:.4f}) | "
            f"**{m['mean_mae_best']:.4f}** | {m['mean_mae_exact_side']:.4f} | {m['median_err']:.2f} | "
            f"{m['p75_err']:.2f} | {m['p90_err']:.2f} | {m['p95_err']:.2f} | "
            f"{m['exact_match_pct']:.1f}% | {m['le_1pt_pct']:.1f}% | {m['le_2pt_pct']:.1f}% | "
            f"{big_n} | {m['side_consistency_pct']:.1f}% | **{b15:.3f}** |"
        )

    lines.append(_row_md("Pure CV v5 ($0)", "0.0% (0)", b["pure_cv_v5"], int(b["pure_cv_v5_big_misses"]), float(b["pure_cv_v5_b15"])))
    lines.append(_row_md("`3ed3e3c` Full Stack + Decision-1", "0.0% (0)", b["d1_stack"], int(b["d1_stack_big_misses"]), float(b["d1_stack_b15"])))
    lines.append(_row_md("`d6a7da4` + Tier-3 Carbon (15% esc)", "0.0% (0)", b["t3_stack"], int(b["t3_stack_big_misses"]), float(b["t3_stack_b15"])))
    for tag, blk in (("LOVO", lovo), ("LOFO", lofo)):
        for t in blk["tiers"]:
            if t["target_t4_pct"] == 0.0:
                continue
            b15 = float((t.get("buckets") or {}).get("blowout_15p", {}).get("mean_mae_best", 0.0))
            lines.append(
                _row_md(
                    f"**+ Tier-4 Causal VAR ({tag} {t['target_t4_pct']:.0f}%)**",
                    f"{t['actual_t4_pct']:.1f}% ({t['actual_t4_n']})",
                    t,
                    int(t["big_misses_gt2"]),
                    b15,
                )
            )

    for title, blk in (
        ("12-Fold Leave-One-Video-Out (LOVO by `video_id`)", lovo),
        ("4-Fold Leave-One-Family-Out (LOFO by `hud_template`)", lofo),
    ):
        best_t = min([t for t in blk["tiers"] if t["target_t4_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Tier-4 Target | Escalated N (%) | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `8-14` MAE | **`15+` Blowout MAE** |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for t in blk["tiers"]:
            b8 = float((t.get("buckets") or {}).get("high_8_14", {}).get("mean_mae_best", 0.0))
            b15 = float((t.get("buckets") or {}).get("blowout_15p", {}).get("mean_mae_best", 0.0))
            lines.append(
                f"| Target {t['target_t4_pct']:.0f}% | {t['actual_t4_n']} ({t['actual_t4_pct']:.1f}%) | "
                f"${t['mean_cost_usd_pricing_table']:.4f} (${t['mean_cost_usd_conservative']:.4f}) | **{t['mean_mae_best']:.4f}** | "
                f"{t['mean_mae_exact_side']:.4f} | {t['exact_match_pct']:.1f}% | {t['le_1pt_pct']:.1f}% | "
                f"{t['le_2pt_pct']:.1f}% | {t['big_misses_gt2']} | {t['p95_err']:.2f} | {b8:.3f} | **{b15:.3f}** |"
            )

        lines.extend(
            [
                "",
                f"### Per-Broadcast Breakdown (Best Tier-4 `{best_t['target_t4_pct']:.0f}%` vs `d6a7da4` Tier-3)",
                "",
                "| Broadcast Family | N | v5 MAE | `d6a7da4` T3 MAE | **+ Tier-4 VAR MAE** | Exact % | <=1 pt | <=2 pts | p90 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        t3_pf = blk["tiers"][0]["per_broadcast"]
        for fam in BROADCAST_FAMILIES:
            m_cv = b["pure_cv_v5_per_broadcast"][fam]
            m_t3 = t3_pf[fam]
            m_ch = best_t["per_broadcast"][fam]
            lines.append(
                f"| `{fam}` | {m_ch['n']} | {m_cv['mean_mae_best']:.4f} | {m_t3['mean_mae_best']:.4f} | "
                f"**{m_ch['mean_mae_best']:.4f}** | {m_ch['exact_match_pct']:.1f}% | {m_ch['le_1pt_pct']:.1f}% | "
                f"{m_ch['le_2pt_pct']:.1f}% | {m_ch['p90_err']:.2f} |"
            )

    lines.extend(
        [
            "",
            "### Diagnostic Tier-4 Fusion Mode Ablation (All Cached Chunked Matches on 216 Set)",
            "",
            "| Fusion Mode | Mean MAE (Best) | Exact-Side MAE | Exact % | <=1 pt | <=2 pts | >2 pt Misses | p95 | `15+` Blowout MAE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m_name, dm in lovo["diagnostic_all_cached_modes"].items():
        b15 = float((dm.get("buckets") or {}).get("blowout_15p", {}).get("mean_mae_best", 0.0))
        lines.append(
            f"| `{m_name}` | **{dm['mean_mae_best']:.4f}** | {dm['mean_mae_exact_side']:.4f} | "
            f"{dm['exact_match_pct']:.1f}% | {dm['le_1pt_pct']:.1f}% | {dm['le_2pt_pct']:.1f}% | "
            f"{dm['big_misses_gt2']} | {dm['p95_err']:.2f} | **{b15:.3f}** |"
        )

    lines.extend(
        [
            "",
            "## Before/After on All 11 Big Misses from `d6a7da4` (12-Fold LOVO Best Tier)",
            "",
            "| Match ID | Broadcast | GT | `d6a7da4` T3 | Chunked Raw | **+ Tier-4 Stack** | Err T3 -> +T4 | Cost |",
            "| --- | --- | --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for c in summary["big_miss_cases"]:
        cost_s = f"${c['chunked_cost_tbl_usd']:.4f}" if c["chunked_cached"] else "not escalated"
        raw_s = str(c["chunked_raw_pts"]) if c["chunked_cached"] else "n/a"
        lines.append(
            f"| `{c['match_id']}` | `{c['hud_template']}` | {c['gt_pts']} | {c['t3_pts']} | "
            f"{raw_s} | **{c['new_pts']}** | {c['err_t3']:.1f} -> **{c['err_new']:.1f}** | {cost_s} |"
        )

    lines.extend(
        [
            "",
            "## Improved & Regressed Bouts Under Best Tier-4 Nested-OOF (12-Fold LOVO)",
            "",
            f"- **Improved**: `{len(summary['improved_matches'])}` | **Regressed**: `{len(summary['regressed_matches'])}`",
        ]
    )
    if summary["improved_matches"] or summary["regressed_matches"]:
        lines.extend(
            [
                "",
                "| Direction | Match ID | Broadcast | GT | `d6a7da4` T3 | **+ Tier-4** | Err T3 -> +T4 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in summary["improved_matches"][:20]:
            lines.append(
                f"| IMPROVED | `{c['match_id']}` | `{c['hud_template']}` | {c['gt_pts']} | "
                f"{c['t3_pts']} | **{c['new_pts']}** | {c['err_t3']:.1f} -> **{c['err_new']:.1f}** |"
            )
        for c in summary["regressed_matches"][:20]:
            lines.append(
                f"| REGRESSED | `{c['match_id']}` | `{c['hud_template']}` | {c['gt_pts']} | "
                f"{c['t3_pts']} | {c['new_pts']} | {c['err_t3']:.1f} -> {c['err_new']:.1f} |"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Overnight Track C: Causal Tier-4 2fps Chunked VAR")
    parser.add_argument("--stage", choices=("collect", "eval", "all"), default="all")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--v5-shards", default=str(DEFAULT_V5_SHARDS))
    parser.add_argument("--fx2", default=str(DEFAULT_FX2))
    parser.add_argument("--neon-cache", default=str(DEFAULT_NEON_CACHE))
    parser.add_argument("--d1-cache", default=str(DEFAULT_D1_CACHE))
    parser.add_argument("--t3-cache", default=str(DEFAULT_T3_CACHE))
    parser.add_argument("--chunked-cache", default=str(DEFAULT_CHUNKED_CACHE))
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--thinking-level", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--service-tier", default="flex", choices=("standard", "flex", "priority"))
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--chunk-sec", type=float, default=60.0)
    parser.add_argument("--stride-sec", type=float, default=50.0)
    parser.add_argument("--max-new-budget-usd", type=float, default=6.0)
    parser.add_argument("--match-concurrency", type=int, default=3)
    parser.add_argument("--chunk-concurrency", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    records = load_clean_v24_calibration_records(Path(args.dataset))
    ctx = _build_tier4_context(
        records,
        Path(args.v5_shards),
        Path(args.fx2),
        Path(args.neon_cache),
        Path(args.d1_cache),
        Path(args.t3_cache),
    )
    chunk_cache_dir = Path(args.chunked_cache)

    ranked_mids = [
        mid
        for mid, _ in sorted(
            ctx["t4_risk_by_id"].items(),
            key=lambda kv: (-kv[1][0], kv[0]),
        )
    ]
    top_k_mids = ranked_mids[: int(args.top_k)]

    new_snap = BudgetGuard(max_budget_usd=float(args.max_new_budget_usd)).snapshot()
    if args.stage in ("collect", "all"):
        chunk_cached, new_snap = collect_new_tier4_chunked(
            records,
            ctx,
            chunk_cache_dir,
            target_match_ids=top_k_mids,
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            fps=args.fps,
            chunk_sec=args.chunk_sec,
            stride_sec=args.stride_sec,
            max_new_budget_usd=args.max_new_budget_usd,
            match_concurrency=args.match_concurrency,
            chunk_concurrency=args.chunk_concurrency,
        )
    else:
        chunk_cached = _load_json_dir(chunk_cache_dir, "match_id")
        prior_eval = Path(args.out_prefix).with_suffix(".json")
        if prior_eval.is_file():
            try:
                prev = json.loads(prior_eval.read_text(encoding="utf-8"))
                if isinstance(prev.get("new_batch_spend"), dict) and prev["new_batch_spend"].get("call_count", 0) > 0:
                    new_snap = prev["new_batch_spend"]
            except (OSError, ValueError, json.JSONDecodeError):
                pass

    mode_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in TIER4_FUSION_MODES}
    oracle_rows: list[dict[str, Any]] = []
    for r in records:
        mid = str(r["match_id"])
        t3_r = ctx["t3_rows_by_id"][mid]
        t3_pts = (int(t3_r["pred_pts"][0]), int(t3_r["pred_pts"][1]))
        mode_rows["noop_keep_t3"][mid] = t3_r
        cand_rows = [
            ctx["cv_rows_by_id"][mid],
            ctx["neon_rows_by_id"][mid],
            ctx["d1_rows_by_id"][mid],
            t3_r,
        ]
        if mid not in chunk_cached:
            for m in TIER4_FUSION_MODES:
                mode_rows[m][mid] = t3_r
        else:
            cd = chunk_cached[mid]
            c_cost_cons = float(cd.get("estimated_cost_usd", 0.0))
            c_cost_tbl = float(cd.get("pricing_table_cost_usd", 0.0))
            c_lat = float(cd.get("latency_ms", 0.0)) / 1000.0
            stitched = cd.get("stitched_events") or []
            for m in TIER4_FUSION_MODES:
                if m == "noop_keep_t3":
                    continue
                (pa, pb), _evs, st = fuse_chunked_var_with_stack(
                    ctx["cv_by_id"][mid],
                    t3_pts,
                    ctx["t3_events_by_id"][mid],
                    stitched,
                    ctx["traj_by_id"][mid],
                    mode=m,
                )
                row_m = _make_row(
                    r,
                    pa,
                    pb,
                    latency_sec=float(t3_r["latency_sec"]) + c_lat,
                    cost_cons=float(t3_r["estimated_cost_usd"]) + c_cost_cons,
                    cost_tbl=float(t3_r["pricing_table_cost_usd"]) + c_cost_tbl,
                    extra={"chunked_stats": st, "chunked_mode": m},
                )
                mode_rows[m][mid] = row_m
                if m in ("chunked_direct", "chunked_blowout_leader_union"):
                    cand_rows.append(row_m)
        oracle_rows.append(min(cand_rows, key=lambda x: float(x["err_best"])))

    lovo = _evaluate_oof_tier4(records, ctx, chunk_cached, mode_rows, "video_id")
    lofo = _evaluate_oof_tier4(records, ctx, chunk_cached, mode_rows, "hud_template")

    n_ch = len(chunk_cached)
    tot_in = sum(int(d.get("input_tokens", 0)) for d in chunk_cached.values())
    tot_out = sum(int(d.get("output_tokens", 0)) for d in chunk_cached.values())
    tot_th = sum(int(d.get("thought_tokens", 0)) for d in chunk_cached.values())
    tot_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in chunk_cached.values())
    tot_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in chunk_cached.values())
    tot_chunks = sum(int(d.get("n_chunks", 0)) for d in chunk_cached.values())
    tot_seam = sum(int((d.get("stitch_stats") or {}).get("seam_deduped", 0)) for d in chunk_cached.values())
    mean_lat = sum(float(d.get("latency_ms", 0.0)) / 1000.0 for d in chunk_cached.values()) / max(1, n_ch)
    chunked_spend = {
        "cached_matches": n_ch,
        "total_chunks": tot_chunks,
        "total_seam_deduped": tot_seam,
        "total_input_tokens": tot_in,
        "total_output_tokens": tot_out,
        "total_thought_tokens": tot_th,
        "total_cost_conservative_usd": round(tot_cons, 6),
        "total_cost_pricing_table_usd": round(tot_tbl, 6),
        "mean_cost_conservative_usd": round(tot_cons / max(1, n_ch), 6),
        "mean_cost_pricing_table_usd": round(tot_tbl / max(1, n_ch), 6),
        "mean_latency_sec": round(mean_lat, 2),
    }

    best_lovo_rows = lovo["best_tier_rows_by_id"]

    def _case_entry(mid: str) -> dict[str, Any]:
        t3_r = ctx["t3_rows_by_id"][mid]
        new_r = best_lovo_rows.get(mid, t3_r)
        cd = chunk_cached.get(mid)
        raw_pts = list(sum_event_points(cd.get("stitched_events") or [])) if cd else None
        return {
            "match_id": mid,
            "hud_template": t3_r["hud_template"],
            "gt_pts": t3_r["gt_pts"],
            "t3_pts": t3_r["pred_pts"],
            "chunked_cached": cd is not None,
            "chunked_raw_pts": raw_pts,
            "chunked_cost_tbl_usd": float(cd.get("pricing_table_cost_usd", 0.0)) if cd else 0.0,
            "new_pts": new_r["pred_pts"],
            "err_t3": float(t3_r["err_best"]),
            "err_new": float(new_r["err_best"]),
        }

    big_miss_cases = [_case_entry(mid) for mid in BIG_MISS_IDS if mid in ctx["t3_rows_by_id"]]
    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for r in records:
        ce = _case_entry(str(r["match_id"]))
        if ce["err_new"] < ce["err_t3"] - 1e-9:
            improved.append(ce)
        elif ce["err_new"] > ce["err_t3"] + 1e-9:
            regressed.append(ce)
    improved.sort(key=lambda x: (x["err_new"] - x["err_t3"], x["match_id"]))
    regressed.sort(key=lambda x: (x["err_t3"] - x["err_new"], x["match_id"]))

    for blk in (lovo, lofo):
        blk.pop("best_tier_rows_by_id", None)

    cv_all = list(ctx["cv_rows_by_id"].values())
    d1_all = list(ctx["d1_rows_by_id"].values())
    t3_all = list(ctx["t3_rows_by_id"].values())
    oracle_summary = {
        **aggregate_metrics(oracle_rows),
        "big_misses_gt2": _count_big_misses(oracle_rows),
    }

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET.relative_to(REPO_ROOT)),
        "clean_calibration_count": len(records),
        "top_k_selected": int(args.top_k),
        "top_k_match_ids": top_k_mids,
        "new_batch_spend": new_snap,
        "chunked_spend": chunked_spend,
        "oracle_ceiling": oracle_summary,
        "baselines": {
            "pure_cv_v5": aggregate_metrics(cv_all),
            "pure_cv_v5_big_misses": _count_big_misses(cv_all),
            "pure_cv_v5_b15": float(_bucket_metrics(cv_all).get("blowout_15p", {}).get("mean_mae_best", 0.0)),
            "pure_cv_v5_per_broadcast": {
                fam: aggregate_metrics([r for r in cv_all if r["hud_template"] == fam])
                for fam in BROADCAST_FAMILIES
            },
            "d1_stack": aggregate_metrics(d1_all),
            "d1_stack_big_misses": _count_big_misses(d1_all),
            "d1_stack_b15": float(_bucket_metrics(d1_all).get("blowout_15p", {}).get("mean_mae_best", 0.0)),
            "t3_stack": aggregate_metrics(t3_all),
            "t3_stack_big_misses": _count_big_misses(t3_all),
            "t3_stack_b15": float(_bucket_metrics(t3_all).get("blowout_15p", {}).get("mean_mae_best", 0.0)),
        },
        "lovo_12fold": lovo,
        "lofo_4fold": lofo,
        "big_miss_cases": big_miss_cases,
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
    print(
        f"New batch spend: ${new_snap['spent_pricing_table_usd']:.4f} "
        f"(cons ${new_snap['spent_conservative_usd']:.4f} / ${args.max_new_budget_usd:.2f}) | "
        f"Total cached: {chunked_spend['cached_matches']} matches ({chunked_spend['total_chunks']} chunks)"
    )
    print(f"Oracle ceiling: MAE={oracle_summary['mean_mae_best']:.4f} Exact={oracle_summary['exact_match_pct']:.1f}% >2pt={oracle_summary['big_misses_gt2']}")
    for t in lovo["tiers"]:
        print(
            f"  LOVO T4 {t['target_t4_pct']:4.0f}% ({t['actual_t4_n']:2d}): "
            f"MAE={t['mean_mae_best']:.4f} Exact={t['exact_match_pct']:.1f}% "
            f">2pt={t['big_misses_gt2']:2d} 15+MAE={t['buckets'].get('blowout_15p',{}).get('mean_mae_best',0):.3f}"
        )
    for t in lofo["tiers"]:
        print(
            f"  LOFO T4 {t['target_t4_pct']:4.0f}% ({t['actual_t4_n']:2d}): "
            f"MAE={t['mean_mae_best']:.4f} Exact={t['exact_match_pct']:.1f}% "
            f">2pt={t['big_misses_gt2']:2d} 15+MAE={t['buckets'].get('blowout_15p',{}).get('mean_mae_best',0):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
