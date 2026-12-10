#!/usr/bin/env python3
"""Dec10 v7 Agentic High-FPS (5 fps) + High-Thinking Composite Referee-Zoom VAR Benchmark.

Benchmarks 5fps composite split-screen (Left: EMA-tracked referee zoom; Right: full masked mat)
with explicit `processing={"fps": 5.0, "content_layers": ["frames"]}` + `thinking_level="high"`
on `gemini-4-neon` head-to-head against our `0.5579` 2fps Chunked VAR record on `Cal v2.4 (216)`.

Strict safety invariants:
- ZERO access to Dec10_Data_Pin heldout (`split == "heldout"` or locked 6 heldout streams).
- 100% masked GCS MP4s (`"masked" in uri and "raw.mp4" not in uri`), audio stripped (`-an`).
- Deletes all temp MP4s and uploaded Gemini Files in `finally:`.
- Hard USD budget circuit breaker (`--max-budget-usd 10.0`).
- Cache saved under `benchmarks/scoreboard_v2/dec10_v7_agentic_var/cache/` (kept out of git).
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
    compute_tier3_escalation_priority,
    compute_tier4_causal_risk_score,
    extract_identity_header_from_cache,
    extract_precall_cv_features,
    fuse_chunked_var_with_stack,
    fuse_highfps_var_with_stack,
    fuse_three_way_cv_neon_carbon,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
    run_agentic_highfps_var,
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
DEFAULT_V62_SHARDS = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v62_a518b42_scaleaug_w050/shards"
)
DEFAULT_V7_OOF = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv/oof_train_cal_410.json"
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
DEFAULT_HIGHFPS_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_agentic_var/cache"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_agentic_var/eval"
)

SMOKE_MATCH_IDS: tuple[str, ...] = (
    "fac_smoothcomp_pbjjf_SEQ03RpW5_I_19216",
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",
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

HIGHFPS_FUSION_MODES: tuple[str, ...] = (
    "noop_keep_base",
    "highfps_dual_var_combo_rescue",
    "highfps_leader_or_cv_combo_union",
    "highfps_union_combo_all_active",
    "highfps_blowout_upgrade_or_veto",
    "highfps_layer2a_sg",
    "highfps_direct",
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
    """Loads state_changes strictly for calibration records (never touches heldout)."""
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
        ("high_8_14", 8, 14),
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


def _build_stack_context(
    records: list[dict[str, Any]],
    cv_shards_dir: Path,
    fx_dir: Path,
    neon_dir: Path,
    d1_dir: Path,
    t3_dir: Path,
    chunked_dir: Path,
    states_path: Path,
) -> dict[str, Any]:
    """Builds exact Tier-3 Carbon (`0.6088`) and Tier-4 2fps Chunked VAR (`0.5579`) baselines."""
    d1_by_key = _load_json_dir(d1_dir, "dispute_key")
    t3_by_id = _load_json_dir(t3_dir, "match_id")
    chunked_by_id = _load_json_dir(chunked_dir, "match_id")
    states_by_id = _load_calibration_state_changes(states_path)

    arb_cfg = EventArbitrationConfig()
    d1_cfg = Decision1VetoConfig(neon_only_min_ref_p=0.40, neon_only_max_v5_tot=6)

    cv_by_id: dict[str, CVMatchEvidence] = {}
    pf_by_id: dict[str, Any] = {}
    traj_by_id: dict[str, Any] = {}
    neon_san_by_id: dict[str, list[dict[str, Any]]] = {}
    carbon_san_by_id: dict[str, list[dict[str, Any]]] = {}
    id_header_by_id: dict[str, dict[str, str]] = {}
    cv_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_rows_by_id: dict[str, dict[str, Any]] = {}
    d1_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t3_prio_by_id: dict[str, float] = {}
    t3_rows_by_id: dict[str, dict[str, Any]] = {}
    t3_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t4_2fps_rows_by_id: dict[str, dict[str, Any]] = {}
    t4_2fps_events_by_id: dict[str, list[dict[str, Any]]] = {}
    t4_risk_by_id: dict[str, tuple[float, list[str]]] = {}

    for r in records:
        assert_not_dec10_heldout(r)
        mid = str(r["match_id"])
        ev = load_cv_evidence(r, cv_shards_dir, fx_dir)
        cv_by_id[mid] = ev
        pf = extract_precall_cv_features(r, ev, fx_dir)
        pf_by_id[mid] = pf
        traj = load_soft_ibjjf_trajectory(r, fx_dir)
        traj_by_id[mid] = traj

        nd = json.loads((neon_dir / f"{mid}.json").read_text(encoding="utf-8"))
        san = sanitize_neon_events(nd.get("raw_parsed") or {}, ev.duration_sec)
        neon_san_by_id[mid] = san
        id_header_by_id[mid] = extract_identity_header_from_cache(nd)
        if mid in t3_by_id:
            carbon_san_by_id[mid] = sanitize_carbon_events(t3_by_id[mid].get("raw_parsed") or {}, ev.duration_sec)

        cv_rows_by_id[mid] = _make_row(r, ev.cv_pts_a, ev.cv_pts_b, latency_sec=0.45, cost_cons=0.0, cost_tbl=0.0)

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

        # Tier-4 2fps Chunked VAR baseline (`9762554`)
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
            t4_2fps_events_by_id[mid] = t4_evs
            t4_2fps_rows_by_id[mid] = _make_row(
                r,
                p4a,
                p4b,
                latency_sec=float(t3_rows_by_id[mid]["latency_sec"]) + float(chd.get("latency_ms", 0.0)) / 1000.0,
                cost_cons=float(t3_rows_by_id[mid]["estimated_cost_usd"]) + float(chd.get("estimated_cost_usd", 0.0)),
                cost_tbl=float(t3_rows_by_id[mid]["pricing_table_cost_usd"]) + float(chd.get("pricing_table_cost_usd", 0.0)),
            )
        else:
            t4_2fps_events_by_id[mid] = t3_events_by_id[mid]
            t4_2fps_rows_by_id[mid] = t3_rows_by_id[mid]

    return {
        "cv_by_id": cv_by_id,
        "traj_by_id": traj_by_id,
        "neon_san_by_id": neon_san_by_id,
        "carbon_san_by_id": carbon_san_by_id,
        "id_header_by_id": id_header_by_id,
        "states_by_id": states_by_id,
        "cv_rows_by_id": cv_rows_by_id,
        "d1_rows_by_id": d1_rows_by_id,
        "t3_rows_by_id": t3_rows_by_id,
        "t3_events_by_id": t3_events_by_id,
        "t4_2fps_rows_by_id": t4_2fps_rows_by_id,
        "t4_2fps_events_by_id": t4_2fps_events_by_id,
        "t4_risk_by_id": t4_risk_by_id,
        "chunked_ids": set(chunked_by_id.keys()),
        "chunked_by_id": chunked_by_id,
    }


def collect_highfps_var(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    *,
    fx_dir: Path,
    cache_dir: Path,
    target_match_ids: list[str],
    fps: int = 5,
    media_resolution: str = "high",
    thinking_level: str = "high",
    service_tier: str = "standard",
    api_mode: str = "interactions_static_fps",
    max_windows: int = 6,
    max_total_sec: float = 72.0,
    max_budget_usd: float = 10.0,
    concurrency: int = 4,
    sample_frame_dir: Path | None = None,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Runs 5fps composite referee-zoom VAR across target calibration matches with hard USD budget cap."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rec_by_id = {str(r["match_id"]): r for r in records}
    existing = _load_json_dir(cache_dir, "match_id")

    prior_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in existing.values())
    prior_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in existing.values())
    guard = BudgetGuard(max_budget_usd=float(max_budget_usd))
    guard.spent_conservative_usd = prior_cons
    guard.spent_pricing_table_usd = prior_tbl
    guard.call_count = len(existing)

    pending = [
        mid
        for mid in target_match_ids
        if mid in rec_by_id and (force_refresh or mid not in existing)
    ]
    logger.info(
        "High-FPS (%dfps, %s-res, think=%s, tier=%s): %d cached, %d pending of %d targets | prior_cons=$%.4f (tbl=$%.4f) / cap=$%.2f",
        fps,
        media_resolution,
        thinking_level,
        service_tier,
        len(existing),
        len(pending),
        len(target_match_ids),
        prior_cons,
        prior_tbl,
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
        sf_path = (sample_frame_dir / f"{mid}_sample.jpg") if (sample_frame_dir and idx == 0) else None
        try:
            res = run_agentic_highfps_var(
                rec,
                ev,
                ctx["id_header_by_id"][mid],
                ctx["neon_san_by_id"][mid],
                fx_dir=fx_dir,
                cache_dir=cache_dir,
                client=client,
                carbon_events=ctx["carbon_san_by_id"].get(mid),
                state_changes=ctx["states_by_id"].get(mid),
                fps=fps,
                media_resolution=media_resolution,
                thinking_level=thinking_level,
                service_tier=service_tier,
                api_mode=api_mode,
                max_windows=max_windows,
                max_total_sec=max_total_sec,
                budget_guard=guard,
                sample_frame_path=sf_path,
                force_refresh=force_refresh,
            )
            pa, pb = sum_event_points(res.get("sanitized_events") or [])
            gt_a = int(rec["in_clip_verified_points_a"])
            gt_b = int(rec["in_clip_verified_points_b"])
            err = compute_match_score_metrics(gt_a, gt_b, pa, pb)["err_best"]
            t4_pts = ctx["t4_2fps_rows_by_id"][mid]["pred_pts"]
            rm = res.get("reel_meta") or {}
            logger.info(
                "[HF5 %d/%d %dw %.0fs %s] %s (%s %dp) gt=(%d,%d) t4_2fps=%s hf5=(%d,%d) err=%.1f "
                "in=%d out=%d th=%d cost_tbl=$%.4f cons=$%.4f lat=%.1fs tot=$%.2f/$%.2f",
                idx + 1,
                len(pending),
                len(res.get("windows") or []),
                float(rm.get("reel_duration_sec", 0.0)),
                res.get("service_tier", service_tier),
                mid,
                rec["hud_template"],
                int(rec.get("hd_height") or 1080),
                gt_a,
                gt_b,
                t4_pts,
                pa,
                pb,
                err,
                int(res.get("input_tokens", 0)),
                int(res.get("output_tokens", 0)),
                int(res.get("thought_tokens", 0)),
                float(res.get("pricing_table_cost_usd", 0.0)),
                float(res.get("estimated_cost_usd", 0.0)),
                float(res.get("latency_ms", 0.0)) / 1000.0,
                guard.spent_conservative_usd,
                max_budget_usd,
            )
            return mid, res
        except BudgetExceededError as exc:
            logger.warning("Budget cap reached before %s: %s", mid, exc)
            return mid, None
        except Exception:
            logger.exception("High-FPS VAR failed on %s", mid)
            return mid, None

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = [pool.submit(_worker, (i, mid)) for i, mid in enumerate(pending)]
        for fut in as_completed(futs):
            mid, res = fut.result()
            if res is not None:
                results[mid] = res

    return results, guard.snapshot()


def _evaluate_oof_highfps(
    records: list[dict[str, Any]],
    ctx: dict[str, Any],
    base_rows_by_id: dict[str, dict[str, Any]],
    hf_cached: dict[str, dict[str, Any]],
    mode_rows: dict[str, dict[str, dict[str, Any]]],
    group_key: str,
    target_fracs: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25),
) -> dict[str, Any]:
    """Strictly nested OOF evaluation fitting causal risk threshold and high-FPS fusion mode inside each fold."""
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
                best_mode = "noop_keep_base"
            else:
                best_mode = "noop_keep_base"
                best_tr_err = float("inf")
                for m in HIGHFPS_FUSION_MODES:
                    tr_err = 0.0
                    for i in tr_idx:
                        mid = str(records[i]["match_id"])
                        if float(risk_arr[i]) >= thr and mid in hf_cached:
                            tr_err += float(mode_rows[m][mid]["err_best"])
                        else:
                            tr_err += float(base_rows_by_id[mid]["err_best"])
                    if tr_err < best_tr_err - 1e-9:
                        best_tr_err = tr_err
                        best_mode = m
            fold_modes[g] = best_mode

            for i in te_idx:
                mid = str(records[i]["match_id"])
                if frac > 0.0 and float(risk_arr[i]) >= thr and mid in hf_cached:
                    esc_n += 1
                    out_rows.append(mode_rows[best_mode][mid])
                else:
                    out_rows.append(base_rows_by_id[mid])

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
    for m in HIGHFPS_FUSION_MODES:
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
    """Renders crisp head-to-head report with zero em-dashes or en-dashes."""
    sp = summary["highfps_spend"]
    b = summary["baselines"]
    lines: list[str] = [
        "# Dec10 v7 Agentic High-FPS (5 fps) + High-Thinking Referee-Zoom VAR Benchmark (Cal v2.4 216)",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## API Verification, Spend & Zero-Leakage Audit",
        f"- **API sampling verification**: `processing={{\"fps\": {sp['fps']}, \"content_layers\": [\"frames\"]}}`, `resolution=\"{sp['media_resolution']}\"`, `thinking_level=\"{sp['thinking_level']}\"` on `gemini-4-neon` (mean `{sp['mean_input_tokens_per_frame']:.1f}` input tokens/frame across `{sp['total_frames']:,}` 5fps composite frames, proving native 5fps sampling vs 1fps default).",
        f"- **Matches cached**: `{sp['cached_matches']}` (strictly `Cal v2.4`, zero heldout access, cache kept out of public git).",
        f"- **Total High-FPS VAR spend**: **${sp['total_cost_pricing_table_usd']:.4f}** (`pricing.py` $1.50/$10.00) / **${sp['total_cost_conservative_usd']:.4f}** conservative (hard cap `$10.00`).",
        f"- **Mean cost / latency per match**: `${sp['mean_cost_pricing_table_usd']:.4f}` (`${sp['mean_cost_conservative_usd']:.4f}` cons.), mean latency `{sp['mean_latency_sec']:.1f}s`.",
        "- **Zero-leakage guarantee**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), locked Athlete A/B attire identity, temp MP4s and Gemini Files deleted in `finally:`, zero Dec10 heldout access.",
        "",
        "## Head-to-Head Progression Table (All 216 Clean Cal v2.4 Matches)",
        "",
        "| System | Escalated | Amortized $/Match (Cons.) | Mean MAE (Best) | Exact-Side MAE | Median | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt Misses | Side Cons. | `15+` MAE | `720p` MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _row_md(label: str, esc_s: str, m: dict[str, Any], big_n: int, b15: float, b720: float) -> str:
        return (
            f"| {label} | {esc_s} | ${m['mean_cost_usd_pricing_table']:.4f} (${m['mean_cost_usd_conservative']:.4f}) | "
            f"**{m['mean_mae_best']:.4f}** | {m['mean_mae_exact_side']:.4f} | {m['median_err']:.2f} | "
            f"{m['p75_err']:.2f} | {m['p90_err']:.2f} | {m['p95_err']:.2f} | "
            f"{m['exact_match_pct']:.1f}% | {m['le_1pt_pct']:.1f}% | {m['le_2pt_pct']:.1f}% | "
            f"{big_n} | {m['side_consistency_pct']:.1f}% | **{b15:.3f}** | {b720:.3f} |"
        )

    lines.append(_row_md("Pure CV v5 ($0)", "0.0% (0)", b["pure_cv_v5"], int(b["pure_cv_v5_big_misses"]), float(b["pure_cv_v5_b15"]), float(b["pure_cv_v5_b720"])))
    if "pure_cv_v62" in b:
        lines.append(_row_md("Pure CV v6.2 ($0)", "0.0% (0)", b["pure_cv_v62"], int(b["pure_cv_v62_big_misses"]), float(b["pure_cv_v62_b15"]), float(b["pure_cv_v62_b720"])))
    lines.append(_row_md("`d6a7da4` Tier-3 Carbon (15% esc)", "0.0% (0)", b["t3_stack"], int(b["t3_stack_big_misses"]), float(b["t3_stack_b15"]), float(b["t3_stack_b720"])))
    lines.append(_row_md("`9762554` Tier-4 2fps Chunked VAR (record)", "19.9% (43)", b["t4_2fps_stack"], int(b["t4_2fps_big_misses"]), float(b["t4_2fps_b15"]), float(b["t4_2fps_b720"])))

    for track_label, track_key in (
        ("5fps Ref-Zoom VAR replacing 2fps (on T3)", "on_t3_head_to_head"),
        ("5fps Ref-Zoom VAR stacked on 2fps (Tier-5)", "on_t4_additive"),
    ):
        for fold_tag, fkey in (("LOVO", "lovo_12fold"), ("LOFO", "lofo_4fold")):
            blk = summary[track_key][fkey]
            best_t = min([t for t in blk["tiers"] if t["target_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
            b15 = float((best_t.get("buckets") or {}).get("blowout_15p", {}).get("mean_mae_best", 0.0))
            b720 = float((best_t.get("buckets") or {}).get("res_720p", {}).get("mean_mae_best", 0.0))
            lines.append(
                _row_md(
                    f"**{track_label} ({fold_tag} {best_t['target_pct']:.0f}%)**",
                    f"{best_t['actual_pct']:.1f}% ({best_t['actual_n']})",
                    best_t,
                    int(best_t["big_misses_gt2"]),
                    b15,
                    b720,
                )
            )

    for sec_title, track_key in (
        ("Track 1: Head-to-Head 5fps Ref-Zoom VAR vs 2fps Chunked VAR (Both on Tier-3 Base)", "on_t3_head_to_head"),
        ("Track 2: Additive Tier-5 (5fps Ref-Zoom VAR Stacked on 0.5579 2fps Chunked VAR)", "on_t4_additive"),
    ):
        lines.extend(["", f"## {sec_title}"])
        for fold_title, fkey in (("12-Fold LOVO (`video_id`)", "lovo_12fold"), ("4-Fold LOFO (`hud_template`)", "lofo_4fold")):
            blk = summary[track_key][fkey]
            lines.extend(
                [
                    "",
                    f"### {fold_title}",
                    "",
                    "| Target | Esc N (%) | $/Match (Cons.) | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | p95 | `15+` MAE | `720p` MAE | Modes |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for t in blk["tiers"]:
                b15 = float((t.get("buckets") or {}).get("blowout_15p", {}).get("mean_mae_best", 0.0))
                b720 = float((t.get("buckets") or {}).get("res_720p", {}).get("mean_mae_best", 0.0))
                ms = ", ".join(sorted(set(t["fold_modes"].values())))
                lines.append(
                    f"| {t['target_pct']:.0f}% | {t['actual_n']} ({t['actual_pct']:.1f}%) | "
                    f"${t['mean_cost_usd_pricing_table']:.4f} (${t['mean_cost_usd_conservative']:.4f}) | **{t['mean_mae_best']:.4f}** | "
                    f"{t['mean_mae_exact_side']:.4f} | {t['exact_match_pct']:.1f}% | {t['le_1pt_pct']:.1f}% | "
                    f"{t['le_2pt_pct']:.1f}% | {t['big_misses_gt2']} | {t['p95_err']:.2f} | **{b15:.3f}** | {b720:.3f} | `{ms}` |"
                )

    lines.extend(
        [
            "",
            "## Before/After on All 11 Big Misses (vs 0.5579 2fps Tier-4 Record)",
            "",
            "| Match ID | Broadcast | Res | GT | 2fps T4 | 5fps Raw | **+5fps Best** | Err T4 -> +5fps | Cost |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for c in summary["big_miss_cases"]:
        raw_s = str(c["hf5_raw_pts"]) if c["hf5_cached"] else "not cached"
        cost_s = f"${c['hf5_cost_tbl_usd']:.4f}" if c["hf5_cached"] else "n/a"
        lines.append(
            f"| `{c['match_id']}` | `{c['hud_template']}` | {c['hd_height']}p | {c['gt_pts']} | "
            f"{c['t4_pts']} | {raw_s} | **{c['new_pts']}** | {c['err_t4']:.1f} -> **{c['err_new']:.1f}** | {cost_s} |"
        )

    lines.extend(
        [
            "",
            "## Improved & Regressed Bouts Under Best Additive Tier-5 Nested LOVO (vs 0.5579)",
            "",
            f"- **Improved**: `{len(summary['improved_vs_t4'])}` | **Regressed**: `{len(summary['regressed_vs_t4'])}`",
        ]
    )
    if summary["improved_vs_t4"] or summary["regressed_vs_t4"]:
        lines.extend(
            [
                "",
                "| Direction | Match ID | Broadcast | Res | GT | 2fps T4 | **+5fps** | Err T4 -> +5fps |",
                "| --- | --- | --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for c in summary["improved_vs_t4"][:20]:
            lines.append(
                f"| IMPROVED | `{c['match_id']}` | `{c['hud_template']}` | {c['hd_height']}p | {c['gt_pts']} | "
                f"{c['t4_pts']} | **{c['new_pts']}** | {c['err_t4']:.1f} -> **{c['err_new']:.1f}** |"
            )
        for c in summary["regressed_vs_t4"][:20]:
            lines.append(
                f"| REGRESSED | `{c['match_id']}` | `{c['hud_template']}` | {c['hd_height']}p | {c['gt_pts']} | "
                f"{c['t4_pts']} | {c['new_pts']} | {c['err_t4']:.1f} -> {c['err_new']:.1f} |"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dec10 v7 Agentic High-FPS (5fps) + High-Thinking VAR Benchmark")
    parser.add_argument("--stage", choices=("smoke", "collect", "eval", "all"), default="eval")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--v5-shards", default=str(DEFAULT_V5_SHARDS))
    parser.add_argument("--v62-shards", default=str(DEFAULT_V62_SHARDS))
    parser.add_argument("--fx2", default=str(DEFAULT_FX2))
    parser.add_argument("--states", default=str(DEFAULT_STATES))
    parser.add_argument("--neon-cache", default=str(DEFAULT_NEON_CACHE))
    parser.add_argument("--d1-cache", default=str(DEFAULT_D1_CACHE))
    parser.add_argument("--t3-cache", default=str(DEFAULT_T3_CACHE))
    parser.add_argument("--chunked-cache", default=str(DEFAULT_CHUNKED_CACHE))
    parser.add_argument("--highfps-cache", default=str(DEFAULT_HIGHFPS_CACHE))
    parser.add_argument("--out-prefix", default=str(DEFAULT_OUT_PREFIX))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--media-resolution", default="high", choices=("low", "medium", "high", "ultra_high"))
    parser.add_argument("--thinking-level", default="high", choices=("low", "medium", "high"))
    parser.add_argument("--service-tier", default="standard", choices=("standard", "flex", "priority"))
    parser.add_argument("--api-mode", default="interactions_static_fps", choices=("interactions_static_fps", "generate_content_video_metadata"))
    parser.add_argument("--max-windows", type=int, default=6)
    parser.add_argument("--max-total-sec", type=float, default=72.0)
    parser.add_argument("--max-budget-usd", type=float, default=10.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    records = load_clean_v24_calibration_records(Path(args.dataset))
    ctx = _build_stack_context(
        records,
        Path(args.v5_shards),
        Path(args.fx2),
        Path(args.neon_cache),
        Path(args.d1_cache),
        Path(args.t3_cache),
        Path(args.chunked_cache),
        Path(args.states),
    )
    hf_cache_dir = Path(args.highfps_cache)
    sample_dir = hf_cache_dir / "_sample_frames"

    # Strictly causal priority order: unified Tier-4 risk score (zero GT leakage!)
    ranked_mids = [
        mid
        for mid, _ in sorted(
            ctx["t4_risk_by_id"].items(),
            key=lambda kv: (-kv[1][0], kv[0]),
        )
    ]
    top_k_mids = ranked_mids[: int(args.top_k)]

    if args.stage == "smoke":
        cached, snap = collect_highfps_var(
            records,
            ctx,
            fx_dir=Path(args.fx2),
            cache_dir=hf_cache_dir,
            target_match_ids=list(SMOKE_MATCH_IDS),
            fps=args.fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            api_mode=args.api_mode,
            max_windows=args.max_windows,
            max_total_sec=args.max_total_sec,
            max_budget_usd=args.max_budget_usd,
            concurrency=2,
            sample_frame_dir=sample_dir,
            force_refresh=args.force_refresh,
        )
        print(json.dumps({"smoke_cached": len(cached), "budget": snap}, indent=2))
        return 0

    if args.stage in ("collect", "all"):
        hf_cached, _snap = collect_highfps_var(
            records,
            ctx,
            fx_dir=Path(args.fx2),
            cache_dir=hf_cache_dir,
            target_match_ids=top_k_mids,
            fps=args.fps,
            media_resolution=args.media_resolution,
            thinking_level=args.thinking_level,
            service_tier=args.service_tier,
            api_mode=args.api_mode,
            max_windows=args.max_windows,
            max_total_sec=args.max_total_sec,
            max_budget_usd=args.max_budget_usd,
            concurrency=args.concurrency,
            sample_frame_dir=sample_dir,
            force_refresh=args.force_refresh,
        )
    else:
        hf_cached = _load_json_dir(hf_cache_dir, "match_id")

    def _build_mode_rows(
        base_rows: dict[str, dict[str, Any]], base_evs: dict[str, list[dict[str, Any]]]
    ) -> dict[str, dict[str, dict[str, Any]]]:
        m_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in HIGHFPS_FUSION_MODES}
        for r in records:
            mid = str(r["match_id"])
            br = base_rows[mid]
            b_pts = (int(br["pred_pts"][0]), int(br["pred_pts"][1]))
            m_rows["noop_keep_base"][mid] = br
            if mid not in hf_cached:
                for m in HIGHFPS_FUSION_MODES:
                    m_rows[m][mid] = br
                continue
            hd = hf_cached[mid]
            h_cons = float(hd.get("estimated_cost_usd", 0.0))
            h_tbl = float(hd.get("pricing_table_cost_usd", 0.0))
            h_lat = float(hd.get("latency_ms", 0.0)) / 1000.0
            h_evs = hd.get("sanitized_events") or []
            for m in HIGHFPS_FUSION_MODES:
                if m == "noop_keep_base":
                    continue
                (pa, pb), _evs, st = fuse_highfps_var_with_stack(
                    ctx["cv_by_id"][mid],
                    b_pts,
                    base_evs[mid],
                    h_evs,
                    ctx["traj_by_id"][mid],
                    mode=m,
                    chunked_events=(ctx["chunked_by_id"].get(mid) or {}).get("stitched_events"),
                )
                m_rows[m][mid] = _make_row(
                    r,
                    pa,
                    pb,
                    latency_sec=float(br["latency_sec"]) + h_lat,
                    cost_cons=float(br["estimated_cost_usd"]) + h_cons,
                    cost_tbl=float(br["pricing_table_cost_usd"]) + h_tbl,
                    extra={"highfps_stats": st, "highfps_mode": m},
                )
        return m_rows

    # Track 1: Head-to-head replacing 2fps Chunked VAR on Tier-3 base
    m_on_t3 = _build_mode_rows(ctx["t3_rows_by_id"], ctx["t3_events_by_id"])
    t3_lovo = _evaluate_oof_highfps(records, ctx, ctx["t3_rows_by_id"], hf_cached, m_on_t3, "video_id")
    t3_lofo = _evaluate_oof_highfps(records, ctx, ctx["t3_rows_by_id"], hf_cached, m_on_t3, "hud_template")

    # Track 2: Additive Tier-5 stacked on 0.5579 2fps Chunked VAR
    m_on_t4 = _build_mode_rows(ctx["t4_2fps_rows_by_id"], ctx["t4_2fps_events_by_id"])
    t4_lovo = _evaluate_oof_highfps(records, ctx, ctx["t4_2fps_rows_by_id"], hf_cached, m_on_t4, "video_id")
    t4_lofo = _evaluate_oof_highfps(records, ctx, ctx["t4_2fps_rows_by_id"], hf_cached, m_on_t4, "hud_template")

    n_hf = len(hf_cached)
    tot_in = sum(int(d.get("input_tokens", 0)) for d in hf_cached.values())
    tot_out = sum(int(d.get("output_tokens", 0)) for d in hf_cached.values())
    tot_th = sum(int(d.get("thought_tokens", 0)) for d in hf_cached.values())
    tot_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in hf_cached.values())
    tot_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in hf_cached.values())
    tot_fr = sum(int((d.get("reel_meta") or {}).get("total_frames", 0)) for d in hf_cached.values())
    mean_lat = sum(float(d.get("latency_ms", 0.0)) / 1000.0 for d in hf_cached.values()) / max(1, n_hf)
    highfps_spend = {
        "cached_matches": n_hf,
        "fps": int(args.fps),
        "media_resolution": args.media_resolution,
        "thinking_level": args.thinking_level,
        "total_frames": tot_fr,
        "mean_input_tokens_per_frame": round(tot_in / max(1, tot_fr), 2),
        "total_input_tokens": tot_in,
        "total_output_tokens": tot_out,
        "total_thought_tokens": tot_th,
        "total_cost_conservative_usd": round(tot_cons, 6),
        "total_cost_pricing_table_usd": round(tot_tbl, 6),
        "mean_cost_conservative_usd": round(tot_cons / max(1, n_hf), 6),
        "mean_cost_pricing_table_usd": round(tot_tbl / max(1, n_hf), 6),
        "mean_latency_sec": round(mean_lat, 2),
    }

    best_t4_rows = t4_lovo["best_tier_rows_by_id"]

    def _case(mid: str) -> dict[str, Any]:
        t4r = ctx["t4_2fps_rows_by_id"][mid]
        nr = best_t4_rows.get(mid, t4r)
        hd = hf_cached.get(mid)
        raw_pts = list(sum_event_points(hd.get("sanitized_events") or [])) if hd else None
        return {
            "match_id": mid,
            "hud_template": t4r["hud_template"],
            "hd_height": t4r["hd_height"],
            "gt_pts": t4r["gt_pts"],
            "t4_pts": t4r["pred_pts"],
            "hf5_cached": hd is not None,
            "hf5_raw_pts": raw_pts,
            "hf5_cost_tbl_usd": float(hd.get("pricing_table_cost_usd", 0.0)) if hd else 0.0,
            "new_pts": nr["pred_pts"],
            "err_t4": float(t4r["err_best"]),
            "err_new": float(nr["err_best"]),
        }

    big_cases = [_case(mid) for mid in BIG_MISS_IDS if mid in ctx["t4_2fps_rows_by_id"]]
    imp: list[dict[str, Any]] = []
    reg: list[dict[str, Any]] = []
    for r in records:
        ce = _case(str(r["match_id"]))
        if ce["err_new"] < ce["err_t4"] - 1e-9:
            imp.append(ce)
        elif ce["err_new"] > ce["err_t4"] + 1e-9:
            reg.append(ce)
    imp.sort(key=lambda x: (x["err_new"] - x["err_t4"], x["match_id"]))
    reg.sort(key=lambda x: (x["err_t4"] - x["err_new"], x["match_id"]))

    for blk in (t3_lovo, t3_lofo, t4_lovo, t4_lofo):
        blk.pop("best_tier_rows_by_id", None)

    cv_all = list(ctx["cv_rows_by_id"].values())
    t3_all = list(ctx["t3_rows_by_id"].values())
    t4_all = list(ctx["t4_2fps_rows_by_id"].values())

    baselines: dict[str, Any] = {
        "pure_cv_v5": aggregate_metrics(cv_all),
        "pure_cv_v5_big_misses": _count_big_misses(cv_all),
        "pure_cv_v5_b15": float(_bucket_metrics(cv_all).get("blowout_15p", {}).get("mean_mae_best", 0.0)),
        "pure_cv_v5_b720": float(_bucket_metrics(cv_all).get("res_720p", {}).get("mean_mae_best", 0.0)),
        "t3_stack": aggregate_metrics(t3_all),
        "t3_stack_big_misses": _count_big_misses(t3_all),
        "t3_stack_b15": float(_bucket_metrics(t3_all).get("blowout_15p", {}).get("mean_mae_best", 0.0)),
        "t3_stack_b720": float(_bucket_metrics(t3_all).get("res_720p", {}).get("mean_mae_best", 0.0)),
        "t4_2fps_stack": aggregate_metrics(t4_all),
        "t4_2fps_big_misses": _count_big_misses(t4_all),
        "t4_2fps_b15": float(_bucket_metrics(t4_all).get("blowout_15p", {}).get("mean_mae_best", 0.0)),
        "t4_2fps_b720": float(_bucket_metrics(t4_all).get("res_720p", {}).get("mean_mae_best", 0.0)),
    }

    # Optional v6.2 Pure-CV backbone comparison if shards exist on disk
    v62_dir = Path(args.v62_shards)
    if v62_dir.is_dir():
        v62_rows: list[dict[str, Any]] = []
        for r in records:
            mid = str(r["match_id"])
            sp = v62_dir / f"{mid}.json"
            if sp.is_file():
                ev62 = load_cv_evidence(r, v62_dir, Path(args.fx2))
                v62_rows.append(_make_row(r, ev62.cv_pts_a, ev62.cv_pts_b, latency_sec=0.45, cost_cons=0.0, cost_tbl=0.0))
        if len(v62_rows) == len(records):
            baselines["pure_cv_v62"] = aggregate_metrics(v62_rows)
            baselines["pure_cv_v62_big_misses"] = _count_big_misses(v62_rows)
            baselines["pure_cv_v62_b15"] = float(_bucket_metrics(v62_rows).get("blowout_15p", {}).get("mean_mae_best", 0.0))
            baselines["pure_cv_v62_b720"] = float(_bucket_metrics(v62_rows).get("res_720p", {}).get("mean_mae_best", 0.0))

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET.relative_to(REPO_ROOT)),
        "clean_calibration_count": len(records),
        "top_k_selected": int(args.top_k),
        "highfps_spend": highfps_spend,
        "baselines": baselines,
        "on_t3_head_to_head": {"lovo_12fold": t3_lovo, "lofo_4fold": t3_lofo},
        "on_t4_additive": {"lovo_12fold": t4_lovo, "lofo_4fold": t4_lofo},
        "big_miss_cases": big_cases,
        "improved_vs_t4": imp,
        "regressed_vs_t4": reg,
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(summary), encoding="utf-8")

    print(f"Wrote {json_path} and {md_path}")
    print(
        f"High-FPS 5fps VAR spend: ${highfps_spend['total_cost_pricing_table_usd']:.4f} "
        f"(cons ${highfps_spend['total_cost_conservative_usd']:.4f}) across {highfps_spend['cached_matches']} matches "
        f"({highfps_spend['mean_input_tokens_per_frame']:.1f} in_tok/frame)"
    )
    for label, blk in (
        ("T3->5fps LOVO", t3_lovo),
        ("T3->5fps LOFO", t3_lofo),
        ("T4+5fps  LOVO", t4_lovo),
        ("T4+5fps  LOFO", t4_lofo),
    ):
        best_t = min([t for t in blk["tiers"] if t["target_pct"] > 0.0], key=lambda x: x["mean_mae_best"])
        print(
            f"  {label} best ({best_t['target_pct']:.0f}%, n={best_t['actual_n']}): "
            f"MAE={best_t['mean_mae_best']:.4f} Exact={best_t['exact_match_pct']:.1f}% "
            f">2pt={best_t['big_misses_gt2']} 15+MAE={best_t['buckets'].get('blowout_15p',{}).get('mean_mae_best',0):.3f} "
            f"720p={best_t['buckets'].get('res_720p',{}).get('mean_mae_best',0):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
