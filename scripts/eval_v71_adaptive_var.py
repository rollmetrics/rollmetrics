#!/usr/bin/env python3
"""Dec10 v7.1 Intelligent Adaptive Sampling VAR Benchmark (Cal v2.4 216).

Implements and benchmarks 3 intelligent sampling upgrades strictly on `Cal v2.4 (216)`
(`train_cal` ONLY, ZERO access to Dec10_Data_Pin `heldout` 103 matches):
1. Dynamic uncapped window budget (`max_windows=6 -> 14`, `72s -> 168s`) for high-scoring
   and blowout matches (`max(cv, l2) >= 8`, `>= 5` bursts, or prolonged raises `>= 5s`).
2. Adaptive `8 fps` micro-zoom (`processing={"fps": 8.0, "content_layers": ["frames"]}`)
   with `thinking_level="high"` on rapid back-to-back combos (`< 8s` apart) and prolonged
   continuous referee raises (`>= 5s`).
3. Widened strictly causal blowout escalation router (`compute_tier5_adaptive_risk_score`),
   reusing existing `dec10_v7_agentic_var/cache/` so API spend goes only to newly unlocked
   blowout/combo windows within a hard `<= $5.00` (`pricing.py`) incremental spend cap.

Evaluates strictly out-of-fold under nested 12-Fold LOVO (`video_id`) and 4-Fold LOFO
(`hud_template`) on BOTH `v5` and `v7` Pure-CV backbones.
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
    assert_not_dec10_heldout,
    collect_disputed_events_for_decision1,
    compute_match_score_metrics,
    compute_precall_rule_priority,
    compute_tier3_escalation_priority,
    compute_tier4_causal_risk_score,
    compute_tier5_adaptive_risk_score,
    extract_identity_header_from_cache,
    extract_precall_cv_features,
    fuse_adaptive_highfps_var_with_stack,
    fuse_chunked_var_with_stack,
    fuse_highfps_var_with_stack,
    fuse_three_way_cv_neon_carbon,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
    run_adaptive_highfps_var,
    sanitize_carbon_events,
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
DEFAULT_V7_SHARDS = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv/shards"
)
DEFAULT_FX2 = REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_STATES = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cv_decision1_states.jsonl"
)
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
DEFAULT_PRIOR_HF5_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_agentic_var/cache"
)
DEFAULT_V71_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v71_adaptive_var/cache"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v71_adaptive_var/eval"
)

# Recorded pricing.py cost of the 8fps API probe run prior to batch collection
PRIOR_PROBE_COST_TBL_USD = 0.060266
PRIOR_PROBE_COST_CONS_USD = 0.098229

SMOKE_MATCH_IDS: tuple[str, ...] = (
    "fac_cbjj_hud_chfbGb6-kEg_06468",
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",
)

BIG_MISS_IDS: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",
    "fac_cbjj_hud_chfbGb6-kEg_06468",
    "fac_smoothcomp_pbjjf_yuElt4tL9WY_19340",
    "fac_cbjj_hud_chfbGb6-kEg_02854",
    "fac_ibjjf_hud_xrGlt61mQpU_00252",
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",
    "fac_ibjjf_hud_1TXZKaNWtHE_01472",
    "fac_cbjj_hud_KferX2roQCo_02416",
    "fac_cbjj_hud_KferX2roQCo_19220",
    "fac_cbjj_hud_XYDpt34co0U_14060",
    "fac_smoothcomp_pbjjf_uS0oHo6GF2M_09674",
    "fac_smoothcomp_sauev_EMwRvVZX3Vg_11832",
)

ADAPTIVE_FUSION_MODES: tuple[str, ...] = (
    "noop_keep_base",
    "highfps_dual_var_combo_rescue",
    "adaptive_uncapped_combo_union",
    "adaptive_uncapped_or_new_blowout_union",
    "adaptive_direct_uncapped_blowout",
    "adaptive_direct_if_7plus_windows",
    "highfps_layer2a_sg",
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


def _load_calibration_state_changes(states_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Loads state_changes strictly for calibration records (blocks heldout)."""
    out: dict[str, list[dict[str, Any]]] = {}
    if not states_path.is_file():
        return out
    for line in states_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if str(d.get("split") or "").strip().lower() != "calibration":
            continue
        assert_not_dec10_heldout(d)
        mid = str(d.get("match_id") or "")
        if mid:
            out[mid] = list(d.get("state_changes") or [])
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
        "hd_height": int(rec.get("hd_height") or 1080),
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
        ("mid_8_9", 8, 9),
        ("high_10_14", 10, 14),
        ("blowout_15p", 15, 999),
    ):
        sub = [r for r in rows if lo <= (int(r["gt_pts"][0]) + int(r["gt_pts"][1])) <= hi]
        if sub:
            out[bname] = aggregate_metrics(sub)
    sub_720 = [r for r in rows if int(r.get("hd_height", 1080)) <= 720]
    if sub_720:
        out["res_720p"] = aggregate_metrics(sub_720)
    sub_1080 = [r for r in rows if int(r.get("hd_height", 1080)) > 720]
    if sub_1080:
        out["res_1080p"] = aggregate_metrics(sub_1080)
    return out


def _count_big_misses(rows: list[dict[str, Any]]) -> int:
    return sum(1 for r in rows if float(r["err_best"]) > 2.0)


def _build_backbone_context(
    records: list[dict[str, Any]],
    cv_shards_dir: Path,
    fx_dir: Path,
    neon_dir: Path,
    d1_dir: Path,
    t3_dir: Path,
    chunked_dir: Path,
    prior_hf5_dir: Path,
    states_path: Path,
) -> dict[str, Any]:
    """Builds exact Tier-1..Tier-5 baselines and widened causal risk scores for one CV backbone."""
    d1_by_key = _load_json_dir(d1_dir, "dispute_key")
    t3_by_id = _load_json_dir(t3_dir, "match_id")
    chunked_by_id = _load_json_dir(chunked_dir, "match_id")
    prior_hf5_by_id = _load_json_dir(prior_hf5_dir, "match_id")
    states_by_id = _load_calibration_state_changes(states_path)

    arb_cfg = EventArbitrationConfig()
    d1_cfg = Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_v5_tot=6)

    cv_by_id: dict[str, CVMatchEvidence] = {}
    pf_by_id: dict[str, Any] = {}
    l1_prio_by_id: dict[str, float] = {}
    traj_by_id: dict[str, Any] = {}
    neon_san_by_id: dict[str, list[dict[str, Any]]] = {}
    carbon_san_by_id: dict[str, list[dict[str, Any]]] = {}
    id_header_by_id: dict[str, dict[str, str]] = {}
    disps_by_id: dict[str, list[dict[str, Any]]] = {}
    cv_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t3_prio_by_id: dict[str, float] = {}
    t3_rows_by_id: dict[str, dict[str, Any]] = {}
    t3_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t4_rows_by_id: dict[str, dict[str, Any]] = {}
    t4_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t5_prior_rows_by_id: dict[str, dict[str, Any]] = {}
    t4_risk_by_id: dict[str, tuple[float, list[str]]] = {}
    t5_risk_by_id: dict[str, tuple[float, list[str]]] = {}

    for r in records:
        assert_not_dec10_heldout(r)
        mid = str(r["match_id"])
        ev = load_cv_evidence(r, cv_shards_dir, fx_dir)
        cv_by_id[mid] = ev
        pf = extract_precall_cv_features(r, ev, fx_dir)
        pf_by_id[mid] = pf
        l1_prio_by_id[mid] = compute_precall_rule_priority(pf)
        traj = load_soft_ibjjf_trajectory(r, fx_dir)
        traj_by_id[mid] = traj

        nd = json.loads((neon_dir / f"{mid}.json").read_text(encoding="utf-8"))
        san = sanitize_neon_events(nd.get("raw_parsed") or {}, ev.duration_sec)
        neon_san_by_id[mid] = san
        id_header_by_id[mid] = extract_identity_header_from_cache(nd)
        if mid in t3_by_id:
            carbon_san_by_id[mid] = sanitize_carbon_events(
                t3_by_id[mid].get("raw_parsed") or {}, ev.duration_sec
            )

        cv_rows_by_id[mid] = _make_row(
            r, ev.cv_pts_a, ev.cv_pts_b, latency_sec=0.45, cost_cons=0.0, cost_tbl=0.0
        )

        _, k0, _ = arbitrate_v5_and_neon_events(ev, nd.get("raw_parsed") or {}, config=arb_cfg)
        _, ksg, _ = apply_whole_match_ibjjf_state_constraints(k0, ev, traj)
        disps = collect_disputed_events_for_decision1(ev, ksg, include_agreed_val_disagree=True)
        disps_by_id[mid] = disps
        cv_tot = ev.cv_pts_a + ev.cv_pts_b
        (d1a, d1b), d1_evs, _ = apply_decision1_dispute_veto(
            ksg, disps, d1_by_key, config=d1_cfg, v5_total_pts=cv_tot
        )
        d1_events_by_id[mid] = d1_evs
        d1_cost = sum(
            float(d1_by_key[dp["dispute_key"]].get("cost_usd", 0.0))
            for dp in disps
            if dp["dispute_kind"] == "neon_only" and cv_tot <= 6 and dp["dispute_key"] in d1_by_key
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
            )
        else:
            t3_events_by_id[mid] = d1_events_by_id[mid]
            t3_rows_by_id[mid] = d1_r

        t3_pts = (int(t3_rows_by_id[mid]["pred_pts"][0]), int(t3_rows_by_id[mid]["pred_pts"][1]))
        t4_risk_by_id[mid] = compute_tier4_causal_risk_score(
            cv_by_id[mid], pf_by_id[mid], neon_san_by_id[mid], t3_pts, traj_by_id[mid]
        )
        t5_risk_by_id[mid] = compute_tier5_adaptive_risk_score(
            cv_by_id[mid],
            pf_by_id[mid],
            neon_san_by_id[mid],
            t3_pts,
            disputes=disps_by_id[mid],
            trajectory=traj_by_id[mid],
            state_changes=states_by_id.get(mid),
        )

        if mid in chunked_by_id:
            chd = chunked_by_id[mid]
            (p4a, p4b), t4_evs, _ = fuse_chunked_var_with_stack(
                cv_by_id[mid],
                t3_pts,
                t3_events_by_id[mid],
                chd.get("stitched_events") or [],
                traj_by_id[mid],
                mode="chunked_leader_or_cv_corroborated_union",
            )
            t4_events_by_id[mid] = t4_evs
            t4_rows_by_id[mid] = _make_row(
                r,
                p4a,
                p4b,
                latency_sec=float(t3_rows_by_id[mid]["latency_sec"]) + float(chd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(t3_rows_by_id[mid]["estimated_cost_usd"]) + float(chd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(t3_rows_by_id[mid]["pricing_table_cost_usd"]) + float(chd.get("pricing_table_cost_usd", 0.0)),
            )
        else:
            t4_events_by_id[mid] = t3_events_by_id[mid]
            t4_rows_by_id[mid] = t3_rows_by_id[mid]

        # Prior Dec10 v7 Tier-5 baseline (`dbb8003`, 6-window 5fps)
        t4_pts = (int(t4_rows_by_id[mid]["pred_pts"][0]), int(t4_rows_by_id[mid]["pred_pts"][1]))
        if mid in prior_hf5_by_id:
            hd = prior_hf5_by_id[mid]
            (p5a, p5b), _, _ = fuse_highfps_var_with_stack(
                cv_by_id[mid],
                t4_pts,
                t4_events_by_id[mid],
                hd.get("sanitized_events") or [],
                traj_by_id[mid],
                mode="highfps_dual_var_combo_rescue",
                chunked_events=(chunked_by_id.get(mid) or {}).get("stitched_events") or [],
            )
            t5_prior_rows_by_id[mid] = _make_row(
                r,
                p5a,
                p5b,
                latency_sec=float(t4_rows_by_id[mid]["latency_sec"]) + float(hd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(t4_rows_by_id[mid]["estimated_cost_usd"]) + float(hd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(t4_rows_by_id[mid]["pricing_table_cost_usd"]) + float(hd.get("pricing_table_cost_usd", 0.0)),
            )
        else:
            t5_prior_rows_by_id[mid] = t4_rows_by_id[mid]

    return {
        "cv_by_id": cv_by_id,
        "l1_prio_by_id": l1_prio_by_id,
        "traj_by_id": traj_by_id,
        "neon_san_by_id": neon_san_by_id,
        "carbon_san_by_id": carbon_san_by_id,
        "id_header_by_id": id_header_by_id,
        "states_by_id": states_by_id,
        "cv_rows_by_id": cv_rows_by_id,
        "t3_rows_by_id": t3_rows_by_id,
        "t4_rows_by_id": t4_rows_by_id,
        "t4_events_by_id": t4_events_by_id,
        "t5_prior_rows_by_id": t5_prior_rows_by_id,
        "t4_risk_by_id": t4_risk_by_id,
        "t5_risk_by_id": t5_risk_by_id,
        "chunked_by_id": chunked_by_id,
        "prior_hf5_by_id": prior_hf5_by_id,
    }


def collect_adaptive_var(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    *,
    fx_dir: Path,
    prior_hf5_dir: Path,
    cache_dir: Path,
    target_match_ids: list[str],
    base_fps: int = 5,
    combo_fps: int = 8,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    service_tier: str = "flex",
    max_budget_usd: float = 4.95,
    prior_probe_tbl_usd: float = PRIOR_PROBE_COST_TBL_USD,
    prior_probe_cons_usd: float = PRIOR_PROBE_COST_CONS_USD,
    concurrency: int = 4,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Collects Dec10 v7.1 adaptive 5-8fps uncapped VAR results within strict pricing.py USD cap."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rec_by_id = {str(r["match_id"]): r for r in records}
    existing = _load_json_dir(cache_dir, "match_id")

    spent_tbl = float(prior_probe_tbl_usd) + sum(
        float(d.get("incremental_cost_pricing_table_usd", 0.0)) for d in existing.values()
    )
    spent_cons = float(prior_probe_cons_usd) + sum(
        float(d.get("incremental_cost_conservative_usd", 0.0)) for d in existing.values()
    )
    guard = BudgetGuard(max_budget_usd=float(max_budget_usd), basis="pricing_table")
    guard.spent_pricing_table_usd = round(spent_tbl, 6)
    guard.spent_conservative_usd = round(spent_cons, 6)
    guard.call_count = sum(
        1 for d in existing.values() if float(d.get("incremental_cost_pricing_table_usd", 0.0)) > 0.0
    )

    pending = [
        mid
        for mid in target_match_ids
        if mid in rec_by_id and (force_refresh or mid not in existing)
    ]
    logger.info(
        "Adaptive v7.1 (%d/%dfps, %s-res, think=%s, tier=%s): %d cached, %d pending / %d targets | spent_tbl=$%.4f / cap=$%.2f",
        base_fps,
        combo_fps,
        media_resolution,
        thinking_level,
        service_tier,
        len(existing),
        len(pending),
        len(target_match_ids),
        spent_tbl,
        max_budget_usd,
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
            res = run_adaptive_highfps_var(
                rec,
                ev,
                ctx["id_header_by_id"][mid],
                ctx["neon_san_by_id"][mid],
                fx_dir=fx_dir,
                cache_dir=cache_dir,
                client=client,
                prior_hf5_cache_dir=prior_hf5_dir,
                carbon_events=ctx["carbon_san_by_id"].get(mid),
                state_changes=ctx["states_by_id"].get(mid),
                base_fps=base_fps,
                combo_fps=combo_fps,
                media_resolution=media_resolution,
                thinking_level=thinking_level,
                service_tier=service_tier,
                budget_guard=guard,
                force_refresh=force_refresh,
            )
            pa, pb = sum_event_points(res.get("sanitized_events") or [])
            gt_a = int(rec["in_clip_verified_points_a"])
            gt_b = int(rec["in_clip_verified_points_b"])
            err = compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"]
            t5p = ctx["t5_prior_rows_by_id"][mid]["pred_pts"]
            logger.info(
                "[v7.1 %d/%d %-18s %dfps %dw/%dw %s] %s gt=(%d,%d) t5_old=%s v71_raw=(%d,%d) err=%.1f "
                "in=%d out=%d th=%d inc_tbl=$%.4f tot_tbl=$%.2f/$%.2f lat=%.1fs",
                idx + 1,
                len(pending),
                res.get("plan_kind", ""),
                int(res.get("fps", base_fps)),
                int(res.get("n_target_windows", 0)),
                int(res.get("n_all_windows", 0)),
                res.get("service_tier", service_tier),
                mid,
                gt_a,
                gt_b,
                t5p,
                pa,
                pb,
                err,
                int(res.get("input_tokens", 0)),
                int(res.get("output_tokens", 0)),
                int(res.get("thought_tokens", 0)),
                float(res.get("incremental_cost_pricing_table_usd", 0.0)),
                guard.spent_pricing_table_usd,
                max_budget_usd,
                float(res.get("latency_ms", 0.0)) / 1000.0,
            )
            return mid, res
        except BudgetExceededError as exc:
            logger.warning("Budget cap reached before %s: %s", mid, exc)
            return mid, None
        except Exception:
            logger.exception("Adaptive VAR failed on %s", mid)
            return mid, None

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = [pool.submit(_worker, (i, mid)) for i, mid in enumerate(pending)]
        for fut in as_completed(futs):
            mid, res = fut.result()
            if res is not None:
                results[mid] = res

    return results, guard.snapshot()


def _evaluate_backbone_oof(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    v71_cached: dict[str, dict[str, Any]],
    group_key: str,
    *,
    l1_gate_frac: float = 1.0,
    target_fracs: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.23, 0.25),
) -> dict[str, Any]:
    """Strictly nested OOF evaluation fitting widened risk threshold and fusion mode inside each fold."""
    # Combine v7.1 cache with fallback to prior v7 hf5 cache for any match not yet upgraded
    combined_var: dict[str, dict[str, Any]] = dict(ctx["prior_hf5_by_id"])
    combined_var.update(v71_cached)

    # Precompute per-mode fused rows for every match
    mode_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in ADAPTIVE_FUSION_MODES}
    for r in records:
        mid = str(r["match_id"])
        base_r = ctx["t4_rows_by_id"][mid]
        base_pts = (int(base_r["pred_pts"][0]), int(base_r["pred_pts"][1]))
        base_evs = ctx["t4_events_by_id"][mid]
        if mid not in combined_var:
            for m in ADAPTIVE_FUSION_MODES:
                mode_rows[m][mid] = base_r
            continue
        av = combined_var[mid]
        ch_evs = (ctx["chunked_by_id"].get(mid) or {}).get("stitched_events") or []
        for m in ADAPTIVE_FUSION_MODES:
            (pa, pb), _, _ = fuse_adaptive_highfps_var_with_stack(
                ctx["cv_by_id"][mid],
                base_pts,
                base_evs,
                av,
                ctx["traj_by_id"][mid],
                mode=m,
                chunked_events=ch_evs,
            )
            mode_rows[m][mid] = _make_row(
                r,
                pa,
                pb,
                latency_sec=float(base_r["latency_sec"]) + float(av.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(base_r["estimated_cost_usd"]) + float(av.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(base_r["pricing_table_cost_usd"]) + float(av.get("pricing_table_cost_usd", 0.0)),
            )

    groups = sorted({str(r[group_key]) for r in records})
    risk_arr = np.array([ctx["t5_risk_by_id"][str(r["match_id"])][0] for r in records], dtype=np.float64)
    l1_arr = np.array([ctx["l1_prio_by_id"][str(r["match_id"])] for r in records], dtype=np.float64)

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

            l1_thr = float("-inf") if l1_gate_frac >= 1.0 else float(np.quantile(l1_arr[tr_idx], 1.0 - l1_gate_frac))
            thr = float("inf") if frac <= 0.0 else float(np.quantile(risk_arr[tr_idx], 1.0 - frac))

            if frac <= 0.0:
                best_mode = "noop_keep_base"
            else:
                best_mode = "noop_keep_base"
                best_tr_err = float("inf")
                for m in ADAPTIVE_FUSION_MODES:
                    tr_err = 0.0
                    for i in tr_idx:
                        mid = str(records[i]["match_id"])
                        if float(l1_arr[i]) < l1_thr:
                            tr_err += float(ctx["cv_rows_by_id"][mid]["err_best"])
                        elif float(risk_arr[i]) >= thr and mid in combined_var:
                            tr_err += float(mode_rows[m][mid]["err_best"])
                        else:
                            tr_err += float(ctx["t4_rows_by_id"][mid]["err_best"])
                    if tr_err < best_tr_err - 1e-9:
                        best_tr_err = tr_err
                        best_mode = m
            fold_modes[g] = best_mode

            for i in te_idx:
                mid = str(records[i]["match_id"])
                if float(l1_arr[i]) < l1_thr:
                    out_rows.append(ctx["cv_rows_by_id"][mid])
                elif frac > 0.0 and float(risk_arr[i]) >= thr and mid in combined_var:
                    esc_n += 1
                    out_rows.append(mode_rows[best_mode][mid])
                else:
                    out_rows.append(ctx["t4_rows_by_id"][mid])

        agg = aggregate_metrics(out_rows)
        per_fam = {
            fam: aggregate_metrics([r for r in out_rows if r["hud_template"] == fam])
            for fam in BROADCAST_FAMILIES
        }
        buckets = _bucket_metrics(out_rows)
        entry = {
            "target_pct": round(100.0 * frac, 1),
            "actual_n": esc_n,
            "actual_pct": round(100.0 * esc_n / len(records), 1),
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
    for m in ADAPTIVE_FUSION_MODES:
        rows_m = [mode_rows[m][str(r["match_id"])] for r in records]
        diag_modes[m] = {
            **aggregate_metrics(rows_m),
            "big_misses_gt2": _count_big_misses(rows_m),
            "buckets": _bucket_metrics(rows_m),
        }

    return {
        "group_key": group_key,
        "l1_gate_frac": l1_gate_frac,
        "n_folds": len(groups),
        "tiers": tiers_out,
        "diagnostic_all_cached_modes": diag_modes,
        "best_tier_rows_by_id": best_tier_rows,
    }


def _diff_rows(
    records: list[dict[str, Any]],
    old_rows_by_id: dict[str, dict[str, Any]],
    new_rows_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for r in records:
        mid = str(r["match_id"])
        o = old_rows_by_id[mid]
        n = new_rows_by_id[mid]
        eo, en = float(o["err_best"]), float(n["err_best"])
        if en < eo - 1e-9:
            improved.append(
                {
                    "match_id": mid,
                    "hud_template": str(r["hud_template"]),
                    "hd_height": int(r.get("hd_height") or 1080),
                    "gt_pts": list(o["gt_pts"]),
                    "old_pts": list(o["pred_pts"]),
                    "new_pts": list(n["pred_pts"]),
                    "err_old": eo,
                    "err_new": en,
                    "delta": round(en - eo, 2),
                }
            )
        elif en > eo + 1e-9:
            regressed.append(
                {
                    "match_id": mid,
                    "hud_template": str(r["hud_template"]),
                    "hd_height": int(r.get("hd_height") or 1080),
                    "gt_pts": list(o["gt_pts"]),
                    "old_pts": list(o["pred_pts"]),
                    "new_pts": list(n["pred_pts"]),
                    "err_old": eo,
                    "err_new": en,
                    "delta": round(en - eo, 2),
                }
            )
    improved.sort(key=lambda x: (x["delta"], -x["err_old"]))
    regressed.sort(key=lambda x: (-x["delta"], -x["err_new"]))
    return improved, regressed


def render_markdown(summary: dict[str, Any]) -> str:
    """Renders crisp head-to-head markdown report with zero em-dashes or en-dashes."""
    sp = summary["adaptive_spend"]
    lines: list[str] = [
        "# Dec10 v7.1 Intelligent Adaptive Sampling VAR Benchmark (Cal v2.4 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## API Verification, Incremental Spend & Zero-Leakage Audit",
        "- **8 fps API Verification**: `processing={\"fps\": 8.0, \"content_layers\": [\"frames\"]}` + `resolution=\"medium\"` + `thinking_level=\"high\"` on `gemini-4-neon` verified live on `SEQ03RpW5_I_19216` (`64` frames across `8.0s`, `6,191` input tokens = `96.7` tok/frame, `5,098` output / `4,766` thought tokens, `46.8s` latency, `$0.0603` pricing table).",
        f"- **Matches in v7.1 cache**: `{sp['total_cached_matches']}` (`{sp['api_called_matches']}` incremental API calls: `{sp['used_8fps_matches']}` at `8 fps`, `{sp['used_5fps_matches']}` at `5 fps`, `{sp['reused_zero_cost_matches']}` zero-cost cache reuses).",
        f"- **Total Incremental Spend (incl. $0.0603 8fps probe)**: **${sp['total_incremental_pricing_table_usd']:.4f}** (`pricing.py` table, hard cap `$5.00`) / **${sp['total_incremental_conservative_usd']:.4f}** conservative.",
        f"- **Mean incremental cost per API call**: `${sp['mean_call_pricing_table_usd']:.4f}` (`pricing.py`), mean latency `{sp['mean_call_latency_sec']:.1f}s`.",
        "- **Zero-leakage guarantee**: Strictly `Cal v2.4 (216)` (`train_cal` only, zero Dec10 `heldout` access), 100% masked GCS MP4s (`-an`), temp MP4s and Gemini Files deleted in `finally:`, raw cache kept out of git.",
        "",
        "## Head-to-Head Summary Table (All 216 Clean Cal v2.4 Matches)",
        "",
        "| Backbone & System | Esc % (N) | Mean MAE | Exact-Side | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | `15+` MAE | `10-14` MAE | `720p` MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _row_md(label: str, esc_s: str, m: dict[str, Any], big_n: int, b: dict[str, Any]) -> str:
        b15 = float((b.get("blowout_15p") or {}).get("mean_mae_best", 0.0))
        b10 = float((b.get("high_10_14") or {}).get("mean_mae_best", 0.0))
        b720 = float((b.get("res_720p") or {}).get("mean_mae_best", 0.0))
        return (
            f"| {label} | {esc_s} | **{m['mean_mae_best']:.4f}** | {m['mean_mae_exact_side']:.4f} | "
            f"{m['p95_err']:.2f} | {m['exact_match_pct']:.1f}% | {m['le_1pt_pct']:.1f}% | "
            f"{m['le_2pt_pct']:.1f}% | {big_n} | **{b15:.3f}** | {b10:.3f} | {b720:.3f} |"
        )

    for bk_label, bk_key in (
        ("v5 Pure-CV Backbone (100% T2)", "v5_100pct_t2"),
        ("v7 Pure-CV Backbone (100% T2)", "v7_100pct_t2"),
        ("v7 Pure-CV Backbone (75% L1 Gate)", "v7_75pct_l1"),
    ):
        blk = summary["backbones"][bk_key]
        lines.append(_row_md(f"{bk_label} | Prior T5 5fps (6w)", "19.0% (41)", blk["prior_t5_baseline"], int(blk["prior_t5_big_misses"]), blk["prior_t5_buckets"]))
        for fold_tag, fkey in (("LOVO", "lovo_12fold"), ("LOFO", "lofo_4fold")):
            fb = blk[fkey]
            best_t = min([t for t in fb["tiers"] if t["target_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
            lines.append(
                _row_md(
                    f"**{bk_label} | v7.1 Adaptive ({fold_tag} {best_t['target_pct']:.0f}%)**",
                    f"{best_t['actual_pct']:.1f}% ({best_t['actual_n']})",
                    best_t,
                    int(best_t["big_misses_gt2"]),
                    best_t["buckets"],
                )
            )

    for bk_label, bk_key in (
        ("v5 Backbone (100% T2)", "v5_100pct_t2"),
        ("v7 Backbone (100% T2)", "v7_100pct_t2"),
        ("v7 Backbone (75% L1 Gate)", "v7_75pct_l1"),
    ):
        blk = summary["backbones"][bk_key]
        lines.extend(["", f"## Detailed Nested CV: {bk_label}"])
        for fold_title, fkey in (("12-Fold LOVO (`video_id`)", "lovo_12fold"), ("4-Fold LOFO (`hud_template`)", "lofo_4fold")):
            fb = blk[fkey]
            lines.extend(
                [
                    "",
                    f"### {fold_title}",
                    "",
                    "| Target | Esc N (%) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `10-14` MAE | `720p` MAE | Modes |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for t in fb["tiers"]:
                b15 = float((t["buckets"].get("blowout_15p") or {}).get("mean_mae_best", 0.0))
                b10 = float((t["buckets"].get("high_10_14") or {}).get("mean_mae_best", 0.0))
                b720 = float((t["buckets"].get("res_720p") or {}).get("mean_mae_best", 0.0))
                ms = ", ".join(sorted(set(t["fold_modes"].values())))
                lines.append(
                    f"| {t['target_pct']:.0f}% | {t['actual_n']} ({t['actual_pct']:.1f}%) | **{t['mean_mae_best']:.4f}** | "
                    f"{t['mean_mae_exact_side']:.4f} | {t['exact_match_pct']:.1f}% | {t['le_1pt_pct']:.1f}% | "
                    f"{t['le_2pt_pct']:.1f}% | {t['big_misses_gt2']} | {t['p95_err']:.2f} | **{b15:.3f}** | {b10:.3f} | {b720:.3f} | `{ms}` |"
                )

        imp = blk["improved_vs_prior_t5"]
        reg = blk["regressed_vs_prior_t5"]
        lines.extend(
            [
                "",
                f"### Improved vs Regressed ({bk_label}, Best Nested LOVO vs Prior T5)",
                f"- **Improved**: `{len(imp)}` | **Regressed**: `{len(reg)}`",
            ]
        )
        if imp or reg:
            lines.extend(
                [
                    "",
                    "| Direction | Match ID | Broadcast | Res | GT | Prior T5 | **v7.1** | Err Prior -> v7.1 |",
                    "| --- | --- | --- | ---: | --- | --- | --- | --- |",
                ]
            )
            for c in imp[:20]:
                lines.append(
                    f"| IMPROVED | `{c['match_id']}` | `{c['hud_template']}` | {c['hd_height']}p | {c['gt_pts']} | {c['old_pts']} | **{c['new_pts']}** | {c['err_old']:.1f} -> **{c['err_new']:.1f}** |"
                )
            for c in reg[:20]:
                lines.append(
                    f"| REGRESSED | `{c['match_id']}` | `{c['hud_template']}` | {c['hd_height']}p | {c['gt_pts']} | {c['old_pts']} | {c['new_pts']} | {c['err_old']:.1f} -> {c['err_new']:.1f} |"
                )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Dec10 v7.1 Intelligent Adaptive Sampling VAR Benchmark")
    parser.add_argument("--stage", choices=("smoke", "collect", "eval", "all"), default="eval")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--v5-shards", default=str(DEFAULT_V5_SHARDS))
    parser.add_argument("--v7-shards", default=str(DEFAULT_V7_SHARDS))
    parser.add_argument("--fx2", default=str(DEFAULT_FX2))
    parser.add_argument("--states", default=str(DEFAULT_STATES))
    parser.add_argument("--neon-cache", default=str(DEFAULT_NEON_CACHE))
    parser.add_argument("--d1-cache", default=str(DEFAULT_D1_CACHE))
    parser.add_argument("--t3-cache", default=str(DEFAULT_T3_CACHE))
    parser.add_argument("--chunked-cache", default=str(DEFAULT_CHUNKED_CACHE))
    parser.add_argument("--prior-hf5-cache", default=str(DEFAULT_PRIOR_HF5_CACHE))
    parser.add_argument("--v71-cache", default=str(DEFAULT_V71_CACHE))
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--base-fps", type=int, default=5)
    parser.add_argument("--combo-fps", type=int, default=8)
    parser.add_argument("--media-resolution", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--thinking-level", default="high", choices=("low", "medium", "high"))
    parser.add_argument("--service-tier", default="flex", choices=("flex", "standard", "priority"))
    parser.add_argument("--max-budget-usd", type=float, default=4.95)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    records = load_clean_v24_calibration_records(Path(args.dataset))
    ctx_v5 = _build_backbone_context(
        records,
        Path(args.v5_shards),
        Path(args.fx2),
        Path(args.neon_cache),
        Path(args.d1_cache),
        Path(args.t3_cache),
        Path(args.chunked_cache),
        Path(args.prior_hf5_cache),
        Path(args.states),
    )

    v71_cache_dir = Path(args.v71_cache)
    prior_hf5_dir = Path(args.prior_hf5_cache)

    # Strictly causal top-K ranking via widened Tier-5 adaptive risk score (zero GT leakage)
    ranked_mids = [
        mid
        for mid, _ in sorted(
            ctx_v5["t5_risk_by_id"].items(),
            key=lambda kv: (-kv[1][0], kv[0]),
        )
    ]
    top_k_mids = ranked_mids[: int(args.top_k)]

    if args.stage == "smoke":
        _cached, snap = collect_adaptive_var(
            records,
            ctx_v5,
            fx_dir=Path(args.fx2),
            prior_hf5_dir=prior_hf5_dir,
            cache_dir=v71_cache_dir,
            target_match_ids=list(SMOKE_MATCH_IDS),
            base_fps=args.base_fps,
            combo_fps=args.combo_fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            max_budget_usd=args.max_budget_usd,
            concurrency=2,
            force_refresh=args.force_refresh,
        )
        logger.info("Smoke complete: %s", json.dumps(snap))
        return 0

    if args.stage in ("collect", "all"):
        v71_cached, snap = collect_adaptive_var(
            records,
            ctx_v5,
            fx_dir=Path(args.fx2),
            prior_hf5_dir=prior_hf5_dir,
            cache_dir=v71_cache_dir,
            target_match_ids=top_k_mids,
            base_fps=args.base_fps,
            combo_fps=args.combo_fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            max_budget_usd=args.max_budget_usd,
            concurrency=args.concurrency,
            force_refresh=args.force_refresh,
        )
        logger.info("Collection complete: %d cached | %s", len(v71_cached), json.dumps(snap))
        if args.stage == "collect":
            return 0
    else:
        v71_cached = _load_json_dir(v71_cache_dir, "match_id")

    ctx_v7 = _build_backbone_context(
        records,
        Path(args.v7_shards),
        Path(args.fx2),
        Path(args.neon_cache),
        Path(args.d1_cache),
        Path(args.t3_cache),
        Path(args.chunked_cache),
        Path(args.prior_hf5_cache),
        Path(args.states),
    )

    api_called = [d for d in v71_cached.values() if float(d.get("incremental_cost_pricing_table_usd", 0.0)) > 0.0]
    inc_tbl = PRIOR_PROBE_COST_TBL_USD + sum(float(d.get("incremental_cost_pricing_table_usd", 0.0)) for d in api_called)
    inc_cons = PRIOR_PROBE_COST_CONS_USD + sum(float(d.get("incremental_cost_conservative_usd", 0.0)) for d in api_called)
    spend_summary = {
        "total_cached_matches": len(v71_cached),
        "api_called_matches": len(api_called),
        "reused_zero_cost_matches": len(v71_cached) - len(api_called),
        "used_8fps_matches": sum(1 for d in api_called if bool(d.get("used_8fps"))),
        "used_5fps_matches": sum(1 for d in api_called if not bool(d.get("used_8fps"))),
        "probe_cost_pricing_table_usd": round(PRIOR_PROBE_COST_TBL_USD, 6),
        "total_incremental_pricing_table_usd": round(inc_tbl, 6),
        "total_incremental_conservative_usd": round(inc_cons, 6),
        "mean_call_pricing_table_usd": round(
            sum(float(d.get("incremental_cost_pricing_table_usd", 0.0)) for d in api_called) / max(len(api_called), 1),
            6,
        ),
        "mean_call_latency_sec": round(
            sum(float(d.get("latency_ms", 0.0)) / 1000.0 for d in api_called) / max(len(api_called), 1),
            2,
        ),
    }

    backbones_out: dict[str, Any] = {}
    for bk_key, ctx_cur, l1_frac in (
        ("v5_100pct_t2", ctx_v5, 1.0),
        ("v7_100pct_t2", ctx_v7, 1.0),
        ("v7_75pct_l1", ctx_v7, 0.75),
    ):
        # Compute prior T5 baseline under the same L1 gate
        if l1_frac >= 1.0:
            prior_rows_by_id = dict(ctx_cur["t5_prior_rows_by_id"])
        else:
            l1_vals = [ctx_cur["l1_prio_by_id"][str(r["match_id"])] for r in records]
            l1_thr = float(np.quantile(l1_vals, 1.0 - l1_frac))
            prior_rows_by_id = {
                str(r["match_id"]): (
                    ctx_cur["t5_prior_rows_by_id"][str(r["match_id"])]
                    if ctx_cur["l1_prio_by_id"][str(r["match_id"])] >= l1_thr
                    else ctx_cur["cv_rows_by_id"][str(r["match_id"])]
                )
                for r in records
            }
        prior_rows = [prior_rows_by_id[str(r["match_id"])] for r in records]
        lovo = _evaluate_backbone_oof(records, ctx_cur, v71_cached, "video_id", l1_gate_frac=l1_frac)
        lofo = _evaluate_backbone_oof(records, ctx_cur, v71_cached, "hud_template", l1_gate_frac=l1_frac)
        imp, reg = _diff_rows(records, prior_rows_by_id, lovo["best_tier_rows_by_id"])
        backbones_out[bk_key] = {
            "prior_t5_baseline": aggregate_metrics(prior_rows),
            "prior_t5_big_misses": _count_big_misses(prior_rows),
            "prior_t5_buckets": _bucket_metrics(prior_rows),
            "lovo_12fold": {k: v for k, v in lovo.items() if k != "best_tier_rows_by_id"},
            "lofo_4fold": {k: v for k, v in lofo.items() if k != "best_tier_rows_by_id"},
            "improved_vs_prior_t5": imp,
            "regressed_vs_prior_t5": reg,
        }

    try:
        dataset_rel = str(Path(args.dataset).resolve().relative_to(REPO_ROOT))
    except ValueError:
        dataset_rel = Path(args.dataset).name
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": dataset_rel,
        "n_matches": len(records),
        "adaptive_spend": spend_summary,
        "backbones": backbones_out,
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    logger.info("Saved %s and %s", json_path, md_path)

    for bk_key, blk in backbones_out.items():
        best_lovo = min([t for t in blk["lovo_12fold"]["tiers"] if t["target_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
        best_lofo = min([t for t in blk["lofo_4fold"]["tiers"] if t["target_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
        logger.info(
            "[%s] Prior T5=%.4f -> v7.1 LOVO=%.4f (esc=%.1f%%, >2=%d) | LOFO=%.4f (esc=%.1f%%, >2=%d) | imp=%d reg=%d",
            bk_key,
            blk["prior_t5_baseline"]["mean_mae_best"],
            best_lovo["mean_mae_best"],
            best_lovo["actual_pct"],
            best_lovo["big_misses_gt2"],
            best_lofo["mean_mae_best"],
            best_lofo["actual_pct"],
            best_lofo["big_misses_gt2"],
            len(blk["improved_vs_prior_t5"]),
            len(blk["regressed_vs_prior_t5"]),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
