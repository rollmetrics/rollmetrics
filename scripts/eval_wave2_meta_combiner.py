#!/usr/bin/env python3
"""Wave 2b: Strictly Nested Calibrated Event-Level Multi-Voter Meta-Combiner ($0.00 API).

Evaluates all cached perception voters on clean Cal v2.4 (216 matches strictly inside
train_cal, zero Dec10_Data_Pin heldout access):
  1. Pure-CV v5 (fx2-student-v2, 216/216)
  2. Pure-CV v7 (a518b42 + scaleaug on 410, 216/216, stream & LOFO OOF)
  3. Pure-CV v8 (15fps adaptive bursts on 410, 216/216, stream & LOFO OOF; auto-ingested)
  4. Layer-2 Whole-Match Neon (mode_b, 216/216)
  5. Layer-3 Expanded Carbon (tier3_carbon + tier3_carbon_expanded, 93/216)
  6. gemini-decision-1 V2 Sharp IBJJF Visual Rubric (269 clips / 160 matches) + V1 (110 clips)
  7. Targeted 8 fps Dispute Zoom (40 matches) + Adaptive 5-8 fps Ref-Zoom VAR (50+6 matches)
     + 2 fps Chunked VAR (43 matches)
  8. Track 1 Full-Match 3-4 fps Ref-Zoom (27 matches) + Track 4 Dual-Evidence Off-Camera (20 matches)
  9. Wave 2a Whole-Match 2-3 fps Ref-Zoom (auto-ingested cleanly from cache/wholematch_refzoom_2fps/)

Outputs:
  - benchmarks/scoreboard_v2/overnight_sub030_goal/wave2b_meta_combiner_eval.json
  - benchmarks/scoreboard_v2/overnight_sub030_goal/wave2b_meta_combiner_eval.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_dual_evidence_offscreen_ref import fuse_dual_evidence_with_base
from eval_v71_adaptive_var import _build_backbone_context, _load_json_dir
from rollmetrics.video.cv_neon_hybrid import (
    aggregate_metrics,
    apply_whole_match_ibjjf_state_constraints,
    assert_not_dec10_heldout,
    compute_match_score_metrics,
    load_clean_v24_calibration_records,
    sanitize_carbon_events,
    sanitize_neon_events,
    sum_event_points,
)
from rollmetrics.video.event_meta_combiner import (
    VALID_POINT_VALUES,
    MatchVoterBundle,
    NestedEventMetaArbitrator,
    NestedHybridShrinkageCombiner,
    VoterEvent,
    attach_cluster_context,
    classify_error_root_cause,
    compute_bucket_breakdown,
    compute_multi_voter_oracles,
)
from run_dispute_arbitration_v8 import _extract_cv_point_events, _match_event_near
from run_fullmatch_refzoom_var import (
    _build_v71_base_stack,
    deduplicate_clean_seam_events,
    fuse_fullmatch_refzoom_with_stack,
)

LOCKED_HELDOUT_STREAMS: frozenset[str] = frozenset(
    {
        "9HbgUSGukyQ",
        "LJaD3OXjecM",
        "htAqXZc6p_E",
        "rUXoseEaeuk",
        "sbbnwGeUhfI",
        "yKYIlLbQMvk",
    }
)

DEFAULT_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
)
DEFAULT_V5_SHARDS = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v5_overnight_pure_cv/shards"
DEFAULT_V7_OOF = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv/oof_train_cal_410.json"
DEFAULT_V8_OOF = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/dec10_v8_pure_cv/oof_train_cal_410.json"
DEFAULT_FX_V5 = REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_STATES = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cv_decision1_states.jsonl"
DEFAULT_NEON_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/mode_b"
DEFAULT_D1_V1_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/decision1_disputes"
DEFAULT_T3_ORIG_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/tier3_carbon"
DEFAULT_T3_EXP_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/tier3_carbon_expanded"
DEFAULT_CHUNKED_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/chunked_var"
DEFAULT_HF5_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_agentic_var/cache"
DEFAULT_V71_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v71_adaptive_var/cache"
DEFAULT_D1_V2_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/d1_v2_disputes"
DEFAULT_ZOOM8_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/zoom8_disputes"
DEFAULT_FMRZ3_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/fullmatch_refzoom_3fps"
DEFAULT_DUAL_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/dual_evidence_offscreen"
DEFAULT_WMRZ2_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/cache/wholematch_refzoom_2fps"
DEFAULT_OUT_PREFIX = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal/wave2b_meta_combiner_eval"


def _load_oof_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    matches = raw.get("matches") if isinstance(raw, dict) else raw
    if isinstance(matches, list):
        return {str(m["match_id"]): m for m in matches if isinstance(m, dict) and m.get("match_id")}
    if isinstance(matches, dict):
        return {str(k): v for k, v in matches.items() if isinstance(v, dict)}
    return {}


def _extract_wmrz2_events(doc: dict[str, Any], duration_sec: float) -> list[dict[str, Any]]:
    """Extracts sanitized scoring events from a Wave 2a Whole-Match Ref-Zoom cache JSON."""
    for key in ("sanitized_events", "stitched_events", "events"):
        evs = doc.get(key)
        if isinstance(evs, list) and evs:
            return [dict(e) for e in evs if isinstance(e, dict)]
    if isinstance(doc.get("chunks"), list) and doc["chunks"]:
        clean, _ = deduplicate_clean_seam_events(doc["chunks"], duration_sec)
        return clean
    if isinstance(doc.get("raw_parsed"), dict):
        return sanitize_neon_events(doc["raw_parsed"], duration_sec)
    return []


def _to_voter_events_cv(voter: str, ev_list: list[dict[str, Any]]) -> list[VoterEvent]:
    out: list[VoterEvent] = []
    for t in ev_list:
        pts = t.get("pts")
        arm = str(t.get("arm") or "")
        if pts not in VALID_POINT_VALUES or arm not in ("right", "left"):
            continue
        out.append(
            VoterEvent(
                voter=voter,
                timestamp_sec=float(t.get("t_sec", 0.0)),
                athlete="A" if arm == "right" else "B",
                points=int(pts),
                confidence=float(t.get("confidence", 0.75)),
                referee_confirmed=True,
            )
        )
    return out


def _to_voter_events_vlm(voter: str, ev_list: list[dict[str, Any]] | None) -> list[VoterEvent]:
    out: list[VoterEvent] = []
    for e in ev_list or []:
        pts = int(e.get("points", 0) or 0)
        ath = str(e.get("athlete") or "")
        if pts not in VALID_POINT_VALUES or ath not in ("A", "B"):
            continue
        out.append(
            VoterEvent(
                voter=voter,
                timestamp_sec=float(e.get("timestamp_sec", 0.0)),
                athlete=ath,
                points=pts,
                confidence=float(e.get("confidence", 0.85)),
                referee_confirmed=bool(e.get("referee_confirmed", True)),
                extra=dict(e),
            )
        )
    return out


def _align_events_to_pts(
    evs: list[dict[str, Any]], target_pts: tuple[int, int]
) -> list[dict[str, Any]]:
    out = [dict(e) for e in evs]
    if int(target_pts[0]) == 0:
        out = [e for e in out if str(e.get("athlete")) != "A"]
    if int(target_pts[1]) == 0:
        out = [e for e in out if str(e.get("athlete")) != "B"]
    return out


def _load_ref_vis_series(fx_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not fx_dir.is_dir():
        return series
    for npz_path in fx_dir.rglob("features.npz"):
        try:
            z = np.load(npz_path, allow_pickle=True)
            series[npz_path.parent.name] = (
                z["t"].astype(np.float64),
                z["ref_has_kp"].astype(np.float32),
            )
        except OSError:
            continue
    return series


def _run_track2_events_for_match(
    rec: dict[str, Any],
    ev5: Any,
    traj: Any,
    neon_san: list[dict[str, Any]],
    base_pts: tuple[int, int],
    base_evs: list[dict[str, Any]],
    v7_events: list[dict[str, Any]],
    carbon_doc: dict[str, Any] | None,
    d1_v2_list: list[dict[str, Any]],
    zoom8_doc: dict[str, Any] | None,
    has_high_var: bool,
) -> tuple[tuple[int, int], list[dict[str, Any]]]:
    """Reproduces the exact Track 2 (2a + 2b + 2c, d1_60) event list strictly without GT."""
    dur = float(ev5.duration_sec)
    cv_bk_evs = _extract_cv_point_events(ev5)
    cv_v7_evs = [
        {
            "timestamp_sec": float(t["t_sec"]),
            "athlete": "A" if t["arm"] == "right" else "B",
            "points": int(t["pts"]),
        }
        for t in v7_events
        if t.get("pts") in VALID_POINT_VALUES and t.get("arm") in ("right", "left")
    ]
    cv_a, cv_b = int(ev5.cv_pts_a), int(ev5.cv_pts_b)
    cv_tot = cv_a + cv_b
    na, nb = sum_event_points(neon_san)
    carbon_san = (
        sanitize_carbon_events(carbon_doc.get("raw_parsed") or {}, dur)
        if carbon_doc is not None
        else None
    )
    ca, cb = sum_event_points(carbon_san) if carbon_san is not None else (None, None)
    z8_verdicts = list((zoom8_doc.get("verdicts_by_key") or {}).values()) if zoom8_doc else []

    def _d1_near(ath: str, ts: float) -> dict[str, Any] | None:
        return min(
            (
                d
                for d in d1_v2_list
                if str(d.get("athlete")) == ath
                and abs(float(d.get("timestamp_sec", 0.0)) - ts) <= 5.5
            ),
            key=lambda d: abs(float(d.get("timestamp_sec", 0.0)) - ts),
            default=None,
        )

    def _z8_near(ath: str, ts: float) -> dict[str, Any] | None:
        cands = []
        for zv in z8_verdicts:
            za = str(zv.get("athlete") or "")
            if za not in (ath, "none"):
                parts = str(zv.get("dispute_key") or "").split("__")
                if len(parts) < 2 or parts[1] != ath:
                    continue
            dt = abs(float(zv.get("timestamp_sec", 0.0)) - ts)
            if dt <= 6.5:
                cands.append((dt, zv))
        return min(cands, key=lambda x: x[0])[1] if cands else None

    evs = [dict(e) for e in base_evs]
    if not has_high_var:
        # Stage 2a: D1 V2 additive veto on uncorroborated Neon-only events when cv_tot <= 6
        kept: list[dict[str, Any]] = []
        for e in evs:
            ath = str(e["athlete"])
            ts = float(e["timestamp_sec"])
            in_cv = _match_event_near(cv_bk_evs, ath, ts, window_sec=8.0) is not None
            dv = _d1_near(ath, ts)
            p_nz = float(dv.get("p_non_zero", 0.5)) if dv else 0.5
            zv = _z8_near(ath, ts)
            z8_yes = (
                zv is not None
                and bool(zv.get("is_valid_new_score"))
                and int(zv.get("points", 0) or 0) in VALID_POINT_VALUES
                and float(zv.get("confidence", 0.0)) >= 0.94
            )
            if (not in_cv) and cv_tot <= 6 and dv is not None and p_nz < 0.66 and (not z8_yes):
                continue
            kept.append(e)
        evs = kept

        # Stage 2c: Expanded 93-match Carbon multi-model majority rules
        if carbon_san is not None and ca is not None and cb is not None:
            c_pts = (int(ca), int(cb))
            n_pts = (int(na), int(nb))
            cv_pts = (int(cv_a), int(cv_b))
            any_z8_veto = any(
                (not zv.get("is_valid_new_score") or int(zv.get("points", 0) or 0) == 0)
                and float(zv.get("confidence", 0.0)) >= 0.90
                for zv in z8_verdicts
            )
            c_drops_z8 = any(
                bool(zv.get("is_valid_new_score"))
                and int(zv.get("points", 0) or 0) in VALID_POINT_VALUES
                and float(zv.get("confidence", 0.0)) >= 0.94
                and str(zv.get("athlete")) in ("A", "B")
                and _match_event_near(
                    carbon_san, str(zv["athlete"]), float(zv["timestamp_sec"]), window_sec=7.5
                )
                is None
                for zv in z8_verdicts
            )
            if c_pts == n_pts == cv_pts and c_pts != base_pts and (not any_z8_veto) or (
                c_pts != n_pts
                and abs(sum(c_pts) - sum(n_pts)) >= 2
                and c_pts == cv_pts
                and (not c_drops_z8)
            ):
                evs = [dict(e) for e in carbon_san]
            elif (
                cv_tot >= 2
                and c_pts == n_pts
                and c_pts != base_pts
                and sum(c_pts) > sum(base_pts)
                and (not any_z8_veto)
            ):
                c_d1_min = min(
                    (
                        float(v.get("p_non_zero", 0.5))
                        for v in d1_v2_list
                        if v.get("dispute_kind") != "low_guard_agreed"
                    ),
                    default=0.70,
                )
                all_z8_yes = bool(z8_verdicts) and all(
                    bool(zv.get("is_valid_new_score"))
                    and int(zv.get("points", 0) or 0) in VALID_POINT_VALUES
                    and float(zv.get("confidence", 0.0)) >= 0.94
                    for zv in z8_verdicts
                )
                if c_d1_min >= 0.60 or (all_z8_yes and c_d1_min >= 0.50):
                    evs = [dict(e) for e in carbon_san]

        # Stage 2b: Targeted 8fps dispute zoom veto + corroborated rescue
        if zoom8_doc is not None:
            kept_z8: list[dict[str, Any]] = []
            for e in evs:
                zv = _z8_near(str(e["athlete"]), float(e["timestamp_sec"]))
                if (
                    zv is not None
                    and (not zv.get("is_valid_new_score") or int(zv.get("points", 0) or 0) == 0)
                    and float(zv.get("confidence", 0.0)) >= 0.90
                ):
                    continue
                kept_z8.append(e)
            evs = kept_z8

            for zv in z8_verdicts:
                if (
                    not zv.get("is_valid_new_score")
                    or int(zv.get("points", 0) or 0) not in VALID_POINT_VALUES
                    or float(zv.get("confidence", 0.0)) < 0.92
                ):
                    continue
                ath = str(zv.get("athlete") or "")
                if ath not in ("A", "B"):
                    continue
                ts = float(zv.get("timestamp_sec", 0.0))
                if _match_event_near(evs, ath, ts, window_sec=6.5) is not None:
                    continue
                in_v5 = _match_event_near(cv_bk_evs, ath, ts, window_sec=8.0) is not None
                in_v7 = _match_event_near(cv_v7_evs, ath, ts, window_sec=8.0) is not None
                in_c = (
                    carbon_san is not None
                    and _match_event_near(carbon_san, ath, ts, window_sec=8.0) is not None
                )
                in_n = _match_event_near(neon_san, ath, ts, window_sec=8.0) is not None
                dv = _d1_near(ath, ts)
                d1_p = float(dv.get("p_non_zero", 0.5)) if dv is not None else 0.5
                zc = float(zv.get("confidence", 0.0))
                if (
                    (in_v5 and in_v7)
                    or (in_c and in_n and zc >= 0.94 and d1_p >= 0.54)
                    or (in_n and zc >= 0.94 and d1_p >= 0.70)
                ):
                    evs.append(
                        {
                            "timestamp_sec": ts,
                            "athlete": ath,
                            "ref_arm": "right" if ath == "A" else "left",
                            "event_type": str(zv.get("event_type") or "takedown"),
                            "points": int(zv["points"]),
                            "referee_confirmed": True,
                            "confidence": zc,
                            "arb_source": "zoom8_corroborated_rescue",
                        }
                    )

    dedup: list[dict[str, Any]] = []
    for e in sorted(evs, key=lambda x: float(x.get("timestamp_sec", 0.0))):
        pts = int(e.get("points", 0) or 0)
        ath = str(e.get("athlete") or "")
        if pts not in VALID_POINT_VALUES or ath not in ("A", "B"):
            continue
        ts = float(e.get("timestamp_sec", 0.0))
        if any(
            d["athlete"] == ath
            and abs(float(d["timestamp_sec"]) - ts) <= 4.0
            and int(d["points"]) == pts
            for d in dedup
        ):
            continue
        dedup.append(dict(e))
    (pa, pb), clean, _ = apply_whole_match_ibjjf_state_constraints(dedup, ev5, traj)
    return (int(pa), int(pb)), _align_events_to_pts(clean, (int(pa), int(pb)))


def _evaluate_predictions(
    bundles: list[MatchVoterBundle],
    gt_by_id: dict[str, tuple[int, int]],
    preds: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for b in bundles:
        gt_a, gt_b = gt_by_id[b.match_id]
        pa, pb = preds[b.match_id]
        m = compute_match_score_metrics(gt_a, gt_b, pa, pb)
        rows.append(
            {
                "match_id": b.match_id,
                "video_id": b.video_id,
                "hud_template": b.hud_template,
                "hd_height": b.hd_height,
                "gt_pts": [gt_a, gt_b],
                "pred_pts": [int(pa), int(pb)],
                **m,
            }
        )
    agg = aggregate_metrics(rows)
    return {
        "n": len(rows),
        "mean_mae_best": round(float(agg["mean_mae_best"]), 4),
        "mean_mae_exact_side": round(float(agg["mean_mae_exact_side"]), 4),
        "exact_match_pct": round(float(agg["exact_match_pct"]), 1),
        "le_1pt_pct": round(float(agg["le_1pt_pct"]), 1),
        "le_2pt_pct": round(float(agg["le_2pt_pct"]), 1),
        "gt_2pt_count": sum(1 for r in rows if float(r["err_best"]) > 2.0),
        "error_sum": round(sum(float(r["err_best"]) for r in rows), 1),
        "buckets": compute_bucket_breakdown(rows),
        "rows": rows,
    }


def _evaluate_m1_nested(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    base_rows: dict[str, dict[str, Any]],
    base_evs: dict[str, list[dict[str, Any]]],
    track2_pts_by_id: dict[str, tuple[int, int]],
    track2_evs_by_id: dict[str, list[dict[str, Any]]],
    fmrz3_all: dict[str, dict[str, Any]],
    dual_all: dict[str, dict[str, Any]],
    *,
    group_key: str,
) -> dict[str, Any]:
    """Evaluates strictly nested M1 multi-track selection inside outer LOVO/LOFO folds."""
    t1_modes = ("fm_blowout_corrob_or_occluded_veto", "fm_combo_cv_corrob_capped_veto", "noop")
    t4_modes = ("dual_cv_offscreen_gated_union_085", "dual_offscreen_pos_cv_gated_085", "noop")

    cand_pts: dict[tuple[str, str], dict[str, tuple[int, int]]] = {}
    for t1m in t1_modes:
        for t4m in t4_modes:
            key = (t1m, t4m)
            cand_pts[key] = {}
            for r in records:
                mid = str(r["match_id"])
                ev5 = ctx_v5["cv_by_id"][mid]
                traj = ctx_v5["traj_by_id"][mid]
                neon_san = ctx_v5["neon_san_by_id"][mid]
                cur_pts = track2_pts_by_id[mid]
                cur_evs = list(track2_evs_by_id[mid])
                if t1m != "noop" and mid in fmrz3_all:
                    cur_pts, cur_evs, _ = fuse_fullmatch_refzoom_with_stack(
                        ev5, cur_pts, cur_evs, fmrz3_all[mid], neon_san, traj, mode=t1m
                    )
                    cur_evs = _align_events_to_pts(cur_evs, cur_pts)
                if t4m != "noop" and mid in dual_all:
                    cur_pts, cur_evs = fuse_dual_evidence_with_base(
                        ev5,
                        cur_pts,
                        cur_evs,
                        dual_all[mid],
                        traj,
                        mode=t4m,
                        ref_visible_pct=float(
                            dual_all[mid].get("ref_visible_pct", ev5.ref_visible_pct)
                        ),
                    )
                cand_pts[key][mid] = (int(cur_pts[0]), int(cur_pts[1]))

    groups = sorted({str(r[group_key]) for r in records})
    oof: dict[str, tuple[int, int]] = {}
    picks: list[dict[str, Any]] = []
    # Tie-break order prefers active corroborated tracks when train MAE is identical
    ordered_keys = [(t1m, t4m) for t1m in t1_modes for t4m in t4_modes]
    for g in groups:
        tr = [r for r in records if str(r[group_key]) != g]
        te = [r for r in records if str(r[group_key]) == g]
        best_k = ordered_keys[0]
        best_err = float("inf")
        for k in ordered_keys:
            pmap = cand_pts[k]
            err = sum(
                float(
                    compute_match_score_metrics(
                        int(r["in_clip_verified_points_a"]),
                        int(r["in_clip_verified_points_b"]),
                        pmap[str(r["match_id"])][0],
                        pmap[str(r["match_id"])][1],
                    )["err_best"]
                )
                for r in tr
            )
            if err < best_err - 1e-9:
                best_err = err
                best_k = k
        picks.append({"fold": g, "track1_mode": best_k[0], "track4_mode": best_k[1]})
        for r in te:
            mid = str(r["match_id"])
            oof[mid] = cand_pts[best_k][mid]
    return {"oof_preds": oof, "fold_picks": picks}


def _build_bundles(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    base_rows: dict[str, dict[str, Any]],
    base_evs: dict[str, list[dict[str, Any]]],
    v7_oof: dict[str, dict[str, Any]],
    v8_oof: dict[str, dict[str, Any]],
    carbon_all: dict[str, dict[str, Any]],
    cvar2_all: dict[str, dict[str, Any]],
    hf5_all: dict[str, dict[str, Any]],
    v71_cached: dict[str, dict[str, Any]],
    fmrz3_all: dict[str, dict[str, Any]],
    dual_all: dict[str, dict[str, Any]],
    zoom8_all: dict[str, dict[str, Any]],
    wmrz2_all: dict[str, dict[str, Any]],
    d1_v2_by_mid: dict[str, list[dict[str, Any]]],
    d1_v1_by_mid: dict[str, list[dict[str, Any]]],
    ref_ts_by_mid: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    use_lofo_cv: bool,
) -> tuple[
    list[MatchVoterBundle],
    dict[str, tuple[int, int]],
    dict[str, list[dict[str, Any]]],
]:
    bundles: list[MatchVoterBundle] = []
    t2_pts_map: dict[str, tuple[int, int]] = {}
    t2_evs_map: dict[str, list[dict[str, Any]]] = {}

    def _ref_vis_at_t(mid: str, ts: float, win: float = 4.0) -> float:
        if mid not in ref_ts_by_mid:
            return 0.85
        t_arr, r_arr = ref_ts_by_mid[mid]
        mask = (t_arr >= ts - win) & (t_arr <= ts + win)
        if np.any(mask):
            return float(np.mean(r_arr[mask]))
        return float(np.mean(r_arr)) if len(r_arr) else 0.85

    ev_key = "lofo_events" if use_lofo_cv else "events"
    pa_key = "lofo_pts_a" if use_lofo_cv else "pts_a"
    pb_key = "lofo_pts_b" if use_lofo_cv else "pts_b"

    for r in records:
        mid = str(r["match_id"])
        ev5 = ctx_v5["cv_by_id"][mid]
        traj = ctx_v5["traj_by_id"][mid]
        dur = float(ev5.duration_sec)
        neon_san = ctx_v5["neon_san_by_id"][mid]
        bpts = (int(base_rows[mid]["pred_pts"][0]), int(base_rows[mid]["pred_pts"][1]))
        bevs = list(base_evs[mid])

        v7_doc = v7_oof.get(mid) or {}
        v8_doc = v8_oof.get(mid) or {}
        v7_raw_evs = list(v7_doc.get(ev_key) or v7_doc.get("events") or [])
        v8_raw_evs = list(v8_doc.get(ev_key) or v8_doc.get("events") or [])

        has_high_var = (mid in v71_cached) or (mid in cvar2_all)
        t2_pts, t2_evs = _run_track2_events_for_match(
            r,
            ev5,
            traj,
            neon_san,
            bpts,
            bevs,
            v7_raw_evs,
            carbon_all.get(mid),
            d1_v2_by_mid.get(mid, []),
            zoom8_all.get(mid),
            has_high_var,
        )
        t2_pts_map[mid] = t2_pts
        t2_evs_map[mid] = t2_evs

        # Model M1-Direct: Track 2 + Track 1 (fm_blowout_corrob_or_occluded_veto) + Track 4 (dual_cv_offscreen_gated_union_085)
        m1_pts, m1_evs = t2_pts, list(t2_evs)
        if mid in fmrz3_all:
            m1_pts, m1_evs, _ = fuse_fullmatch_refzoom_with_stack(
                ev5,
                m1_pts,
                m1_evs,
                fmrz3_all[mid],
                neon_san,
                traj,
                mode="fm_blowout_corrob_or_occluded_veto",
            )
            m1_evs = _align_events_to_pts(m1_evs, m1_pts)
        if mid in dual_all:
            m1_pts, m1_evs = fuse_dual_evidence_with_base(
                ev5,
                m1_pts,
                m1_evs,
                dual_all[mid],
                traj,
                mode="dual_cv_offscreen_gated_union_085",
                ref_visible_pct=float(dual_all[mid].get("ref_visible_pct", ev5.ref_visible_pct)),
            )
            m1_evs = _align_events_to_pts(m1_evs, m1_pts)

        ebv: dict[str, list[VoterEvent]] = {
            "v5": _to_voter_events_cv("v5", list(ev5.v4_transitions)),
            "mode_b": _to_voter_events_vlm("mode_b", neon_san),
            "base_v71": _to_voter_events_vlm("base_v71", bevs),
            "m1": _to_voter_events_vlm("m1", m1_evs),
        }
        mpv: dict[str, tuple[int, int]] = {
            "v5": (int(ev5.cv_pts_a), int(ev5.cv_pts_b)),
            "mode_b": sum_event_points(neon_san),
            "base_v71": bpts,
            "m1": (int(m1_pts[0]), int(m1_pts[1])),
        }
        avail: set[str] = {"v5", "mode_b", "base_v71", "m1"}

        if v7_doc:
            ebv["v7"] = _to_voter_events_cv("v7", v7_raw_evs)
            mpv["v7"] = (
                int(v7_doc.get(pa_key, v7_doc.get("pts_a", 0))),
                int(v7_doc.get(pb_key, v7_doc.get("pts_b", 0))),
            )
            avail.add("v7")
        if v8_doc:
            ebv["v8"] = _to_voter_events_cv("v8", v8_raw_evs)
            mpv["v8"] = (
                int(v8_doc.get(pa_key, v8_doc.get("pts_a", 0))),
                int(v8_doc.get(pb_key, v8_doc.get("pts_b", 0))),
            )
            avail.add("v8")
        if mid in carbon_all:
            c_san = sanitize_carbon_events(carbon_all[mid].get("raw_parsed") or {}, dur)
            ebv["carbon"] = _to_voter_events_vlm("carbon", c_san)
            mpv["carbon"] = sum_event_points(c_san)
            avail.add("carbon")
        if mid in cvar2_all:
            cv2_evs = list(cvar2_all[mid].get("stitched_events") or [])
            ebv["cvar2"] = _to_voter_events_vlm("cvar2", cv2_evs)
            mpv["cvar2"] = sum_event_points(cv2_evs)
            avail.add("cvar2")
        if mid in hf5_all:
            hf_evs = list(hf5_all[mid].get("sanitized_events") or [])
            mpv["hf5"] = sum_event_points(hf_evs)
            avail.add("hf5")
        var_doc = v71_cached.get(mid) or hf5_all.get(mid)
        v71_windows: list[dict[str, Any]] = []
        if var_doc is not None:
            v71_evs = list(var_doc.get("sanitized_events") or [])
            ebv["v71"] = _to_voter_events_vlm("v71", v71_evs)
            mpv["v71"] = sum_event_points(v71_evs)
            v71_windows = list(var_doc.get("target_windows") or var_doc.get("windows") or [])
            avail.add("v71")
        if mid in fmrz3_all:
            fm_clean, _ = deduplicate_clean_seam_events(
                list(fmrz3_all[mid].get("chunks") or []), dur
            )
            ebv["fmrz3"] = _to_voter_events_vlm("fmrz3", fm_clean)
            mpv["fmrz3"] = sum_event_points(fm_clean)
            avail.add("fmrz3")
        if mid in dual_all:
            d_evs = list(dual_all[mid].get("adjudicated_events") or [])
            ebv["dual"] = _to_voter_events_vlm("dual", d_evs)
            mpv["dual"] = sum_event_points(d_evs)
            avail.add("dual")
        if mid in wmrz2_all:
            w_evs = _extract_wmrz2_events(wmrz2_all[mid], dur)
            ebv["wmrz2"] = _to_voter_events_vlm("wmrz2", w_evs)
            mpv["wmrz2"] = sum_event_points(w_evs)
            avail.add("wmrz2")

        z8_verdicts: list[dict[str, Any]] = []
        if mid in zoom8_all:
            z8_verdicts = list((zoom8_all[mid].get("verdicts_by_key") or {}).values())
            z8_pos = [
                VoterEvent(
                    voter="zoom8",
                    timestamp_sec=float(v.get("timestamp_sec", 0.0)),
                    athlete=str(v["athlete"]),
                    points=int(v["points"]),
                    confidence=float(v.get("confidence", 0.85)),
                    referee_confirmed=True,
                )
                for v in z8_verdicts
                if bool(v.get("is_valid_new_score"))
                and int(v.get("points", 0) or 0) in VALID_POINT_VALUES
                and str(v.get("athlete")) in ("A", "B")
            ]
            ebv["zoom8"] = z8_pos
            avail.add("zoom8")

        bundle = MatchVoterBundle(
            match_id=mid,
            video_id=str(r["video_id"]),
            hud_template=str(r["hud_template"]),
            hd_height=int(r.get("hd_height") or 1080),
            duration_sec=dur,
            start_sec=float(r.get("start_sec", 0.0)),
            ref_visible_pct=float(ev5.ref_visible_pct),
            events_by_voter=ebv,
            match_points_by_voter=mpv,
            d1_v2_verdicts=d1_v2_by_mid.get(mid, []),
            d1_v1_verdicts=d1_v1_by_mid.get(mid, []),
            zoom8_verdicts=z8_verdicts,
            v71_windows=v71_windows,
            available_voters=avail,
            m1_points=(int(m1_pts[0]), int(m1_pts[1])),
            base_v71_points=bpts,
            track2_points=t2_pts,
        )
        attach_cluster_context(bundle, ref_vis_fn=_ref_vis_at_t, anchor_voter="m1", dt_tol_sec=6.0)
        bundles.append(bundle)

    return bundles, t2_pts_map, t2_evs_map


def _build_error_accounting(
    bundles: list[MatchVoterBundle],
    gt_by_id: dict[str, tuple[int, int]],
    winner_preds: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    by_cause_err: dict[str, float] = defaultdict(float)
    by_cause_cnt: Counter[str] = Counter()

    for b in bundles:
        gt = gt_by_id[b.match_id]
        wp = winner_preds[b.match_id]
        err = float(compute_match_score_metrics(gt[0], gt[1], wp[0], wp[1])["err_best"])
        if err <= 0.0:
            continue
        cause = classify_error_root_cause(b, gt, wp)
        by_cause_err[cause] += err
        by_cause_cnt[cause] += 1
        mpv = b.match_points_by_voter
        entries.append(
            {
                "match_id": b.match_id,
                "video_id": b.video_id,
                "hud_template": b.hud_template,
                "hd_height": b.hd_height,
                "ref_visible_pct": round(b.ref_visible_pct, 1),
                "root_cause": cause,
                "err": round(err, 2),
                "gt": list(gt),
                "v5": list(mpv["v5"]) if "v5" in mpv else None,
                "v7": list(mpv["v7"]) if "v7" in mpv else None,
                "v8": list(mpv["v8"]) if "v8" in mpv else None,
                "mode_b": list(mpv["mode_b"]) if "mode_b" in mpv else None,
                "carbon": list(mpv["carbon"]) if "carbon" in mpv else None,
                "cvar2": list(mpv["cvar2"]) if "cvar2" in mpv else None,
                "v71_8fps": list(mpv["v71"]) if "v71" in mpv else None,
                "fmrz3": list(mpv["fmrz3"]) if "fmrz3" in mpv else None,
                "dual": list(mpv["dual"]) if "dual" in mpv else None,
                "wmrz2": list(mpv["wmrz2"]) if "wmrz2" in mpv else None,
                "winner_pred": list(wp),
            }
        )

    entries.sort(key=lambda x: (-float(x["err"]), x["match_id"]))
    n_matches = max(1, len(bundles))
    cause_summary = [
        {
            "root_cause": cause,
            "n_matches": int(by_cause_cnt[cause]),
            "error_sum": round(float(by_cause_err[cause]), 2),
            "mae_contribution": round(float(by_cause_err[cause]) / n_matches, 4),
        }
        for cause in sorted(by_cause_err, key=lambda c: -by_cause_err[c])
    ]
    return {
        "n_error_matches": len(entries),
        "total_error_sum": round(sum(float(e["err"]) for e in entries), 2),
        "by_root_cause": cause_summary,
        "top20": entries[:20],
        "all_errors": entries,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    def _fmt_pts(p: list[int] | None) -> str:
        return f"[{p[0]},{p[1]}]" if p is not None else "-"

    lines: list[str] = [
        "# Wave 2b: Strictly Nested Multi-Voter Event Meta-Combiner Report (Cal v2.4 216, $0.00 API)",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        "",
        "## 1. Cached Voter Inventory & Zero-Leakage Audit",
        f"- **Dataset**: Clean `Cal v2.4` (`{report['n_matches']}` matches strictly inside `train_cal`, `0` overlap with locked Dec10 heldout streams).",
        "- **API Spend**: **`$0.00`** (strictly offline meta-combination across cached voter artifacts).",
        f"- **Auto-Ingested Voters**: `Pure-CV v8` (`{report['voter_coverage'].get('v8', 0)}/216`), `Wave 2a Whole-Match Ref-Zoom` (`{report['voter_coverage'].get('wmrz2', 0)}/216`).",
        "",
        "| Voter | Cached N | Standalone MAE (Covered) | Exact % | >2 pt |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for vn, st in report["standalone_voters"].items():
        lines.append(
            f"| `{vn}` | {st['n']} | **{st['mean_mae_best']:.4f}** | {st['exact_match_pct']:.1f}% | {st['gt_2pt_count']} |"
        )

    oracles = report["oracles"]
    ml_raw = oracles["match_level_oracle_raw"]
    ml_base = oracles["match_level_oracle_raw_plus_base"]
    ml_core = oracles["match_level_oracle_core5"]
    ev_any = oracles["event_level_oracle_proposed_val"]
    ev_maj = oracles["event_level_oracle_majority_val"]

    lines.extend(
        [
            "",
            "## 2. Exact Multi-Voter Oracle Ceiling on Cal v2.4 (216)",
            f"- Total clustered candidate events across all cached voters (`|dt| <= 6.0s`): **`{oracles['total_raw_clusters']}`** (`{oracles['mean_clusters_per_match']:.2f}` clusters/match).",
            "",
            "| Oracle Definition | Mean MAE | Exact % | <=1 pt | <=2 pts | >2 pt | Error Sum |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Match-Level Oracle (Core 5: v5/v7/v8/mode_b/carbon) | **{ml_core['mean_mae_best']:.4f}** | {ml_core['exact_match_pct']:.1f}% | {ml_core['le_1pt_pct']:.1f}% | {ml_core['le_2pt_pct']:.1f}% | {ml_core['gt_2pt_count']} | {ml_core['error_sum']:.1f} |",
            f"| Match-Level Oracle (All Raw Cached Voters) | **{ml_raw['mean_mae_best']:.4f}** | {ml_raw['exact_match_pct']:.1f}% | {ml_raw['le_1pt_pct']:.1f}% | {ml_raw['le_2pt_pct']:.1f}% | {ml_raw['gt_2pt_count']} | {ml_raw['error_sum']:.1f} |",
            f"| Match-Level Oracle (All Raw + Base v7.1) | **{ml_base['mean_mae_best']:.4f}** | {ml_base['exact_match_pct']:.1f}% | {ml_base['le_1pt_pct']:.1f}% | {ml_base['le_2pt_pct']:.1f}% | {ml_base['gt_2pt_count']} | {ml_base['error_sum']:.1f} |",
            f"| Event-Level Oracle (Keep/Drop + Majority Value) | **{ev_maj['mean_mae_best']:.4f}** | {ev_maj['exact_match_pct']:.1f}% | {ev_maj['le_1pt_pct']:.1f}% | {ev_maj['le_2pt_pct']:.1f}% | {ev_maj['gt_2pt_count']} | {ev_maj['error_sum']:.1f} |",
            f"| **Event-Level Oracle (Keep/Drop + Any Proposed Value)** | **{ev_any['mean_mae_best']:.4f}** | {ev_any['exact_match_pct']:.1f}% | {ev_any['le_1pt_pct']:.1f}% | {ev_any['le_2pt_pct']:.1f}% | {ev_any['gt_2pt_count']} | {ev_any['error_sum']:.1f} |",
            "",
            f"### Matches Unsolved Even by Event-Level Oracle ({ev_any['n_unsolved']} matches, Error Sum `{ev_any['error_sum']:.1f}`)",
            "",
            "| Err | Match ID | HUD | Res | RefVis | GT | Best Reachable | Max Proposed | Missing Pts | Carbon | HighFPS |",
            "| ---: | --- | --- | ---: | ---: | --- | --- | --- | ---: | :---: | :---: |",
        ]
    )
    for u in ev_any["unsolved_matches"][:15]:
        lines.append(
            f"| {u['err_best']:.1f} | `{u['match_id']}` | `{u['hud_template']}` | {u['hd_height']}p | {u['ref_visible_pct']:.1f}% | "
            f"{_fmt_pts(u['gt_pts'])} | {_fmt_pts(u['best_reachable_pts'])} | {_fmt_pts(u['max_proposed_pts'])} | "
            f"{u['missing_pts_total']} | {'Y' if u['has_carbon'] else 'N'} | {'Y' if u['has_highfps'] else 'N'} |"
        )

    lines.extend(
        [
            "",
            "## 3. Head-to-Head Model Comparison (Nested 12-Fold LOVO & Strict 4-Fold LOFO)",
            "",
            f"- **Selected Winner**: **`{report['winner_name']}`** (LOVO `{report['winner_lovo_mae']:.4f}`, LOFO `{report['winner_lofo_mae']:.4f}`, gap `{abs(report['winner_lovo_mae'] - report['winner_lofo_mae']):.4f}`).",
            "",
            "| Model & Protocol | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `blowout_15p` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for model_key, label in (
        ("base_v71", "Baseline v7.1"),
        ("track2", "Track 2 Arbitration (v5)"),
        ("m1_direct", "M1-Direct (T2 + T1 + T4 Stack, 0-Param)"),
        ("m1_nested", "M1-Nested (Strict Inner-Fold Mode Select)"),
        ("m2_standalone", "M2-Standalone (Nested Event-L2 Raw Voters)"),
        ("m2_residual", "M2-Residual (Nested Event-L2 on M1)"),
        ("m3_hybrid", "M3-Hybrid (Nested Event+Match Shrinkage)"),
    ):
        for proto, ptag in (("lovo", "12-Fold LOVO"), ("lofo", "4-Fold LOFO")):
            m = report["models"][model_key][proto]
            b = m["buckets"]
            lines.append(
                f"| {label} ({ptag}) | **{m['mean_mae_best']:.4f}** | {m['mean_mae_exact_side']:.4f} | "
                f"{m['exact_match_pct']:.1f}% | {m['le_1pt_pct']:.1f}% | {m['le_2pt_pct']:.1f}% | {m['gt_2pt_count']} | "
                f"{b['low_0_2']['mean_mae_best']:.3f} | {b['mid_3_7']['mean_mae_best']:.3f} | {b['mid_8_9']['mean_mae_best']:.3f} | "
                f"{b['high_10_14']['mean_mae_best']:.3f} | {b['blowout_15p']['mean_mae_best']:.3f} |"
            )

    ea = report["error_accounting"]
    lines.extend(
        [
            "",
            f"## 4. Error-Point Accounting Table (`{report['winner_name']}`, {ea['n_error_matches']} Error Matches, Total Error Sum `{ea['total_error_sum']:.1f}`)",
            "",
            "### Grouped by Root Cause",
            "",
            "| Root Cause | Matches | Error Sum | MAE Contribution |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in ea["by_root_cause"]:
        lines.append(
            f"| `{row['root_cause']}` | {row['n_matches']} | {row['error_sum']:.1f} | **{row['mae_contribution']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "### Top 20 Remaining Error Matches (All Voters)",
            "",
            "| Err | Root Cause | Match ID | GT | v5 | v7 | v8 | mode_b | carbon | cvar2 | v71_8f | fmrz3 | dual | Winner |",
            "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in ea["top20"]:
        lines.append(
            f"| {row['err']:.1f} | `{row['root_cause']}` | `{row['match_id']}` | {_fmt_pts(row['gt'])} | "
            f"{_fmt_pts(row['v5'])} | {_fmt_pts(row['v7'])} | {_fmt_pts(row['v8'])} | {_fmt_pts(row['mode_b'])} | "
            f"{_fmt_pts(row['carbon'])} | {_fmt_pts(row['cvar2'])} | {_fmt_pts(row['v71_8fps'])} | "
            f"{_fmt_pts(row['fmrz3'])} | {_fmt_pts(row['dual'])} | **{_fmt_pts(row['winner_pred'])}** |"
        )

    top5_unsolved = ev_any["unsolved_matches"][:5]
    top5_err = sum(float(u["err_best"]) for u in top5_unsolved)
    top5_ids = ", ".join(f"`{u['match_id']}`" for u in top5_unsolved)
    lines.extend(
        [
            "",
            "## 5. Mathematical Path to Sub-0.30 MAE (Wave 3 Compute Plan)",
            f"- Current winning nested LOVO/LOFO MAE is **`{report['winner_lovo_mae']:.4f}` / `{report['winner_lofo_mae']:.4f}`** (`{ea['total_error_sum']:.1f}` error pts across 216 matches; `< 0.30` requires `<= 64.8` error pts, a reduction of **`{max(0.0, ea['total_error_sum'] - 64.8):.1f}` error pts**).",
            f"- **Combiner headroom already cached**: Event-Level Oracle is **`{ev_any['mean_mae_best']:.4f}`** (`{ev_any['error_sum']:.1f}` error pts) vs Match-Level Oracle **`{ml_raw['mean_mae_best']:.4f}`** (`{ml_raw['error_sum']:.1f}` error pts).",
            f"- **Perception blindspots (Zero-Voter-Coverage ceiling)**: The top 5 unsolved matches alone account for **`{top5_err:.1f}` error pts (`{top5_err / max(1, report['n_matches']):.4f}` MAE)** where no cached voter proposed the missing points ({top5_ids}).",
            "- **Wave 2a + Wave 3 leverage**:",
            "  1. Re-run `scripts/eval_wave2_meta_combiner.py` immediately when Wave 2a (`wholematch_refzoom_2fps`) finishes to auto-ingest whole-match 2-3 fps referee-zoom evidence across mid/high scoring bouts missing high-FPS coverage.",
            "  2. Target Wave 3 high-FPS + Dual-Evidence / Carbon coverage specifically on the `missing_highfps` and `blowout_under_count` buckets where `base_tot >= 6` currently has zero Carbon and zero high-FPS VAR.",
            "  3. Resolve false-positive over-counts (for example `XYDpt34co0U_14060`, `KferX2roQCo_19220`, `k7OEkJf1aVM_09214`, `XYDpt34co0U_18800`) via dedicated zero-score / non-scoring gesture verification.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Wave 2b Strictly Nested Multi-Voter Event Meta-Combiner ($0.00 API)"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    args = parser.parse_args()

    records = load_clean_v24_calibration_records(args.dataset)
    for r in records:
        assert_not_dec10_heldout(r)
        if str(r.get("video_id")) in LOCKED_HELDOUT_STREAMS:
            raise RuntimeError(f"Zero-leakage violation: heldout stream {r.get('video_id')} detected")

    gt_by_id = {
        str(r["match_id"]): (
            int(r["in_clip_verified_points_a"]),
            int(r["in_clip_verified_points_b"]),
        )
        for r in records
    }
    timelines_by_id = {
        str(r["match_id"]): list((r.get("ground_truth") or {}).get("timeline_events") or [])
        for r in records
    }

    ctx_v5 = _build_backbone_context(
        records,
        DEFAULT_V5_SHARDS,
        DEFAULT_FX_V5,
        DEFAULT_NEON_DIR,
        DEFAULT_D1_V1_DIR,
        DEFAULT_T3_ORIG_DIR,
        DEFAULT_CHUNKED_DIR,
        DEFAULT_HF5_DIR,
        DEFAULT_STATES,
    )
    v71_cached = _load_json_dir(DEFAULT_V71_DIR, "match_id")
    base_rows, base_evs = _build_v71_base_stack(records, ctx_v5, v71_cached)

    v7_oof = _load_oof_map(DEFAULT_V7_OOF)
    v8_oof = _load_oof_map(DEFAULT_V8_OOF)
    carbon_all = _load_json_dir(DEFAULT_T3_ORIG_DIR, "match_id")
    carbon_all.update(_load_json_dir(DEFAULT_T3_EXP_DIR, "match_id"))
    cvar2_all = _load_json_dir(DEFAULT_CHUNKED_DIR, "match_id")
    hf5_all = _load_json_dir(DEFAULT_HF5_DIR, "match_id")
    fmrz3_all = _load_json_dir(DEFAULT_FMRZ3_DIR, "match_id")
    dual_all = _load_json_dir(DEFAULT_DUAL_DIR, "match_id")
    zoom8_all = _load_json_dir(DEFAULT_ZOOM8_DIR, "match_id")
    wmrz2_all = _load_json_dir(DEFAULT_WMRZ2_DIR, "match_id")
    d1_v2_all = _load_json_dir(DEFAULT_D1_V2_DIR, "dispute_key")
    d1_v1_all = _load_json_dir(DEFAULT_D1_V1_DIR, "dispute_key")

    d1_v2_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in d1_v2_all.values():
        d1_v2_by_mid[str(v["match_id"])].append(v)
    d1_v1_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in d1_v1_all.values():
        d1_v1_by_mid[str(v["match_id"])].append(v)

    ref_ts_by_mid = _load_ref_vis_series(DEFAULT_FX_V5)

    bundles_lovo, t2_pts_lovo, t2_evs_lovo = _build_bundles(
        records,
        ctx_v5,
        base_rows,
        base_evs,
        v7_oof,
        v8_oof,
        carbon_all,
        cvar2_all,
        hf5_all,
        v71_cached,
        fmrz3_all,
        dual_all,
        zoom8_all,
        wmrz2_all,
        d1_v2_by_mid,
        d1_v1_by_mid,
        ref_ts_by_mid,
        use_lofo_cv=False,
    )
    bundles_lofo, t2_pts_lofo, t2_evs_lofo = _build_bundles(
        records,
        ctx_v5,
        base_rows,
        base_evs,
        v7_oof,
        v8_oof,
        carbon_all,
        cvar2_all,
        hf5_all,
        v71_cached,
        fmrz3_all,
        dual_all,
        zoom8_all,
        wmrz2_all,
        d1_v2_by_mid,
        d1_v1_by_mid,
        ref_ts_by_mid,
        use_lofo_cv=True,
    )

    # Standalone voter summary & coverage
    voter_order = (
        "v5",
        "v7",
        "v8",
        "mode_b",
        "carbon",
        "cvar2",
        "hf5",
        "v71",
        "fmrz3",
        "dual",
        "wmrz2",
        "base_v71",
    )
    voter_coverage: dict[str, int] = {}
    standalone_voters: dict[str, Any] = {}
    for vn in voter_order:
        sub_b = [b for b in bundles_lovo if vn in b.match_points_by_voter]
        voter_coverage[vn] = len(sub_b)
        if not sub_b:
            continue
        sub_preds = {b.match_id: b.match_points_by_voter[vn] for b in sub_b}
        ev = _evaluate_predictions(sub_b, gt_by_id, sub_preds)
        standalone_voters[vn] = {
            "n": ev["n"],
            "mean_mae_best": ev["mean_mae_best"],
            "exact_match_pct": ev["exact_match_pct"],
            "gt_2pt_count": ev["gt_2pt_count"],
        }

    # 1. Exact Multi-Voter Oracles
    oracles = compute_multi_voter_oracles(bundles_lovo, gt_by_id)

    # 2. Evaluate Baseline, Track 2, M1-Direct, M1-Nested, M2-Standalone, M2-Residual, M3-Hybrid
    models_out: dict[str, dict[str, Any]] = defaultdict(dict)
    preds_store: dict[str, dict[str, dict[str, tuple[int, int]]]] = defaultdict(dict)

    for proto, gkey, bundles, t2_pts_m, t2_evs_m in (
        ("lovo", "video_id", bundles_lovo, t2_pts_lovo, t2_evs_lovo),
        ("lofo", "hud_template", bundles_lofo, t2_pts_lofo, t2_evs_lofo),
    ):
        base_preds = {b.match_id: b.base_v71_points for b in bundles}
        t2_preds = {b.match_id: b.track2_points for b in bundles}
        m1_direct_preds = {b.match_id: b.m1_points for b in bundles}
        m1_nested_res = _evaluate_m1_nested(
            records,
            ctx_v5,
            base_rows,
            base_evs,
            t2_pts_m,
            t2_evs_m,
            fmrz3_all,
            dual_all,
            group_key=gkey,
        )

        m2_standalone_arb = NestedEventMetaArbitrator(mode="standalone", anchor_voter="base_v71")
        m2_standalone_res = m2_standalone_arb.evaluate_nested(
            bundles, gt_by_id, timelines_by_id, group_key=gkey
        )

        m2_residual_arb = NestedEventMetaArbitrator(mode="residual", anchor_voter="m1")
        m2_residual_res = m2_residual_arb.evaluate_nested(
            bundles, gt_by_id, timelines_by_id, group_key=gkey
        )

        m3_comb = NestedHybridShrinkageCombiner()
        m3_res = m3_comb.evaluate_nested(
            bundles,
            gt_by_id,
            m2_residual_res["oof_preds"],
            m2_residual_res["oof_expected"],
            group_key=gkey,
        )

        for mk, pmap, extra in (
            ("base_v71", base_preds, {}),
            ("track2", t2_preds, {}),
            ("m1_direct", m1_direct_preds, {}),
            ("m1_nested", m1_nested_res["oof_preds"], {"fold_picks": m1_nested_res["fold_picks"]}),
            (
                "m2_standalone",
                m2_standalone_res["oof_preds"],
                {
                    "fold_configs": m2_standalone_res["fold_configs"],
                    "mean_feature_weights": m2_standalone_res["mean_feature_weights"],
                },
            ),
            (
                "m2_residual",
                m2_residual_res["oof_preds"],
                {
                    "fold_configs": m2_residual_res["fold_configs"],
                    "mean_feature_weights": m2_residual_res["mean_feature_weights"],
                },
            ),
            ("m3_hybrid", m3_res["oof_preds"], {"fold_configs": m3_res["fold_configs"]}),
        ):
            ev = _evaluate_predictions(bundles, gt_by_id, pmap)
            ev.pop("rows", None)
            ev.update(extra)
            models_out[mk][proto] = ev
            preds_store[mk][proto] = pmap

    # Pick winner strictly among M1/M2/M3 by lowest worst-case (max(LOVO, LOFO)) + gap penalty
    candidate_keys = ("m1_direct", "m1_nested", "m2_standalone", "m2_residual", "m3_hybrid")
    winner_key = min(
        candidate_keys,
        key=lambda k: (
            max(models_out[k]["lovo"]["mean_mae_best"], models_out[k]["lofo"]["mean_mae_best"]),
            abs(models_out[k]["lovo"]["mean_mae_best"] - models_out[k]["lofo"]["mean_mae_best"]),
            models_out[k]["lovo"]["mean_mae_best"],
        ),
    )

    error_accounting = _build_error_accounting(
        bundles_lovo, gt_by_id, preds_store[winner_key]["lovo"]
    )

    report: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "n_matches": len(records),
        "locked_heldout_overlap": 0,
        "api_spend_usd": 0.0,
        "voter_coverage": voter_coverage,
        "standalone_voters": standalone_voters,
        "oracles": oracles,
        "models": dict(models_out),
        "winner_name": winner_key,
        "winner_lovo_mae": models_out[winner_key]["lovo"]["mean_mae_best"],
        "winner_lofo_mae": models_out[winner_key]["lofo"]["mean_mae_best"],
        "winner_oof_preds_lovo": {
            mid: [int(p[0]), int(p[1])] for mid, p in preds_store[winner_key]["lovo"].items()
        },
        "winner_oof_preds_lofo": {
            mid: [int(p[0]), int(p[1])] for mid, p in preds_store[winner_key]["lofo"].items()
        },
        "error_accounting": error_accounting,
    }

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.out_prefix.with_suffix(".json")
    md_path = args.out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report) + "\n", encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(
        f"Winner: {winner_key} | LOVO={report['winner_lovo_mae']:.4f} | "
        f"LOFO={report['winner_lofo_mae']:.4f} | "
        f"MatchOracle={oracles['match_level_oracle_raw']['mean_mae_best']:.4f} | "
        f"EventOracle={oracles['event_level_oracle_proposed_val']['mean_mae_best']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
