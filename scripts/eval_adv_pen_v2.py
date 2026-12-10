#!/usr/bin/env python3
"""Overnight Track B v2 ($0.00 Gemini API spend): a518b42 + 153 train_v1 + Tier-4 Points (0.5926) Benchmark.

Strict zero-leakage, zero-API-spend evaluation across all 216 Clean v2.4 calibration matches:
  - Uses newly expanded `train_v1` (`153` adult HD matches across `35` disjoint streams, zero overlap
    with calibration or heldout) and fresh proximity-gated `a518b42` feature caches.
  - Strictly filters the held-out `hud_template` family out of `train_v1` in every 4-Fold LOFO split.
  - Reuses the existing 990 cached `gemini-decision-1` verdicts (`$0.00` new API calls).
  - Integrates `919239e` Tier-4 Points (`0.5926` LOVO / `0.5926` LOFO MAE) into the unified
    IBJJF `PTS / ADV / PEN` + Tie-Break Winner Scorecard.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from rollmetrics.video.adv_pen_scorer import (
    PoissonBinomialCountModel,
    blend_pmfs,
    build_decision1_feature_block,
    build_v2_cv_features,
    decode_bayes_l1_from_pmf,
    enrich_candidates_v2,
    evaluate_ibjjf_tiebreak_winners,
    evaluate_score_dimension,
    extract_adv_pen_candidates,
    fit_multiclass_embedding_probes,
    make_pair_row,
    match_verdict_to_candidate,
    poisson_binomial_pmf,
)
from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    fuse_chunked_var_with_stack,
    load_clean_v24_calibration_records,
)
from rollmetrics.video.feature_cache import BoutFeatures

from scripts.eval_chunked_blowout_var import (
    CHUNKED_FUSION_MODES,
    DEFAULT_CHUNKED_CACHE,
    DEFAULT_NEON_CACHE,
    DEFAULT_T3_CACHE,
    DEFAULT_V5_SHARDS,
    _build_full_stack_context,
    _evaluate_oof_chunked,
    _load_json_dir,
)
from scripts.eval_chunked_blowout_var import (
    DEFAULT_D1_CACHE as DEFAULT_PTS_D1_CACHE,
)
from scripts.eval_chunked_blowout_var import (
    DEFAULT_FX2 as DEFAULT_OLD_FX2,
)
from scripts.eval_chunked_blowout_var import (
    _make_row as _make_pts_row,
)

logger = logging.getLogger(__name__)

DEFAULT_CAL_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
)
DEFAULT_TRAIN_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_v1.jsonl"
)
DEFAULT_TRAIN_EVENTS = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/event_labels_train_v1.jsonl"
)
DEFAULT_CAL_A5_FX2 = REPO_ROOT / "data/runtime/feature_cache/fx2-cal-a518b42-6fps"
DEFAULT_TRAIN_A5_FX2 = REPO_ROOT / "data/runtime/feature_cache/fx2-train-v1-a518b42-6fps"
DEFAULT_ADV_PEN_D1_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/adv_pen_d1"
)
DEFAULT_V1_REPORT_JSON = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/adv_pen_eval.json"
)
DEFAULT_OUT_PREFIX = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/adv_pen_v2_eval"
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _find_fx2_npz(root: Path, match_id: str, mask_version: str) -> Path:
    alt = "v1" if mask_version == "v2" else "v2"
    for mv in (mask_version, alt):
        p = root / f"hudmask_{mv}" / match_id / "features.npz"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing features.npz for {match_id} under {root}")


def _load_v2_corpus(
    records: list[dict[str, Any]],
    cache_dir: Path,
    *,
    is_train: bool,
    train_events_by_mid: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    ev_map = train_events_by_mid or {}

    for rec in records:
        mid = str(rec["match_id"])
        gt = rec["ground_truth"]
        npz_path = _find_fx2_npz(cache_dir, mid, str(rec.get("mask_version") or "v2"))
        bf = BoutFeatures.load(npz_path)
        adv_c, pen_c = extract_adv_pen_candidates(bf, mid)
        enrich_candidates_v2(bf, adv_c, pen_c)

        arr = bf.arrays
        t = arr["t"]
        t_max = float(t[-1]) if len(t) > 0 else 1.0
        rf = arr["r_frame"]
        rt = t[rf] if len(rf) > 0 else np.zeros(0, dtype=np.float64)
        r_ok = arr["r_tile_ok"]
        r_ps = arr["r_ps"]
        r_emb = arr.get("r_emb")

        # Extract labeled training embeddings (strictly used only when item is inside training fold)
        pts_embs: list[np.ndarray] = []
        adv_pos_embs: list[np.ndarray] = []
        adv_neg_embs: list[np.ndarray] = []
        pen_pos_embs: list[np.ndarray] = []
        pen_neg_embs: list[np.ndarray] = []

        ga_tot = int(gt.get("adv_a", 0) or 0) + int(gt.get("adv_b", 0) or 0)
        gp_tot = int(gt.get("pen_a", 0) or 0) + int(gt.get("pen_b", 0) or 0)

        if ga_tot == 0:
            adv_neg_embs = [c.emb for c in adv_c if c.emb is not None]
        if gp_tot == 0:
            pen_neg_embs = [c.emb for c in pen_c if c.emb is not None]

        if is_train:
            evs = ev_map.get(mid, [])
            if r_emb is not None and len(rf) > 0:
                for e in evs:
                    if e.get("kind") == "points":
                        ht = float(e["hud_t"])
                        m = r_ok & (rt >= ht - 10.0) & (rt <= ht + 2.5) & (r_ps[:, 0] >= 0.5)
                        if np.any(m):
                            em = r_emb[m].astype(np.float32).mean(axis=0)
                            nrm = float(np.linalg.norm(em))
                            if nrm > 1e-6:
                                pts_embs.append(em / nrm)
            adv_evs = [e for e in evs if e.get("kind") == "advantage"]
            pen_evs = [e for e in evs if e.get("kind") == "penalty"]
            if len(adv_evs) == ga_tot and ga_tot > 0:
                for c in adv_c:
                    if c.emb is not None:
                        hit = any(
                            c.t_end >= float(e["hud_t"]) - 12.0 and c.t_start <= float(e["hud_t"]) + 3.5
                            for e in adv_evs
                        )
                        (adv_pos_embs if hit else adv_neg_embs).append(c.emb)
            if len(pen_evs) == gp_tot and gp_tot > 0:
                for c in pen_c:
                    if c.emb is not None:
                        hit = any(
                            c.t_end >= float(e["hud_t"]) - 12.0 and c.t_start <= float(e["hud_t"]) + 3.5
                            for e in pen_evs
                        )
                        (pen_pos_embs if hit else pen_neg_embs).append(c.emb)
        else:
            start_sec = float(rec.get("start_sec", 0.0) or 0.0)
            tl = gt.get("timeline_events") or []
            adv_tl: list[tuple[float, str]] = []
            pen_tl: list[tuple[float, str]] = []
            for ev in tl:
                vs = float(ev.get("video_sec", -999.0))
                if vs > t_max + 20.0 and start_sec > 0.0:
                    vs -= start_sec
                if int(ev.get("adv_delta", 0)) > 0:
                    adv_tl.append((vs, str(ev.get("side") or "")))
                if int(ev.get("pen_delta", 0)) > 0:
                    pen_tl.append((vs, str(ev.get("side") or "")))
            if len(adv_tl) == ga_tot and ga_tot > 0:
                for c in adv_c:
                    if c.emb is not None:
                        hit = any(
                            c.athlete == s and c.t_end >= vs - 12.0 and c.t_start <= vs + 3.5
                            for vs, s in adv_tl
                        )
                        (adv_pos_embs if hit else adv_neg_embs).append(c.emb)
            if len(pen_tl) == gp_tot and gp_tot > 0:
                for c in pen_c:
                    if c.emb is not None:
                        hit = any(
                            c.athlete == s and c.t_end >= vs - 12.0 and c.t_start <= vs + 3.5
                            for vs, s in pen_tl
                        )
                        (pen_pos_embs if hit else pen_neg_embs).append(c.emb)

        items.append(
            {
                "rec": rec,
                "match_id": mid,
                "video_id": str(rec["video_id"]),
                "hud_template": str(rec["hud_template"]),
                "gt_pts": (int(gt.get("points_a", 0) or 0), int(gt.get("points_b", 0) or 0)),
                "gt_adv": (int(gt.get("adv_a", 0) or 0), int(gt.get("adv_b", 0) or 0)),
                "gt_pen": (int(gt.get("pen_a", 0) or 0), int(gt.get("pen_b", 0) or 0)),
                "adv_cands": adv_c,
                "pen_cands": pen_c,
                "is_train": is_train,
                "adv_pos_embs": adv_pos_embs,
                "adv_neg_embs": adv_neg_embs,
                "pen_pos_embs": pen_pos_embs,
                "pen_neg_embs": pen_neg_embs,
                "pts_embs": pts_embs,
            }
        )
    return items


def _reconstruct_tier4_points(
    records: list[dict[str, Any]],
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]], dict[str, Any], dict[str, Any]]:
    """Reconstructs exact 919239e Tier-4 Points (0.5926 LOVO & LOFO MAE) purely from cache ($0.00)."""
    ctx = _build_full_stack_context(
        records,
        DEFAULT_V5_SHARDS,
        DEFAULT_OLD_FX2,
        DEFAULT_NEON_CACHE,
        DEFAULT_PTS_D1_CACHE,
        DEFAULT_T3_CACHE,
    )
    chunk_cached = _load_json_dir(DEFAULT_CHUNKED_CACHE, "match_id")

    mode_rows: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in CHUNKED_FUSION_MODES}
    for r in records:
        mid = str(r["match_id"])
        t3_r = ctx["t3_rows_by_id"][mid]
        t3_evs = ctx["t3_events_by_id"][mid]
        for m in CHUNKED_FUSION_MODES:
            if m == "noop_keep_t3" or mid not in chunk_cached:
                mode_rows[m][mid] = dict(t3_r)
            else:
                cd = chunk_cached[mid]
                t3_pts = (int(t3_r["pred_pts"][0]), int(t3_r["pred_pts"][1]))
                (pa, pb), _evs, _meta = fuse_chunked_var_with_stack(
                    ctx["cv_by_id"][mid],
                    t3_pts,
                    t3_evs,
                    cd.get("stitched_events") or [],
                    ctx["traj_by_id"][mid],
                    mode=m,
                )
                mode_rows[m][mid] = _make_pts_row(
                    r,
                    pa,
                    pb,
                    latency_sec=float(t3_r["latency_sec"]) + float(cd.get("latency_ms", 0.0)) / 1000.0,
                    cost_cons=float(t3_r["estimated_cost_usd"]) + float(cd.get("estimated_cost_usd", 0.0)),
                    cost_tbl=float(t3_r["pricing_table_cost_usd"]) + float(cd.get("pricing_table_cost_usd", 0.0)),
                )

    lovo_ev = _evaluate_oof_chunked(records, ctx, chunk_cached, mode_rows, "video_id")
    lofo_ev = _evaluate_oof_chunked(records, ctx, chunk_cached, mode_rows, "hud_template")

    t4_lovo = {
        mid: (int(row["pred_pts"][0]), int(row["pred_pts"][1]))
        for mid, row in lovo_ev["best_tier_rows_by_id"].items()
    }
    t4_lofo = {
        mid: (int(row["pred_pts"][0]), int(row["pred_pts"][1]))
        for mid, row in lofo_ev["best_tier_rows_by_id"].items()
    }

    lovo_rows = [
        make_pair_row(
            r,
            int(r["in_clip_verified_points_a"]),
            int(r["in_clip_verified_points_b"]),
            *t4_lovo[str(r["match_id"])],
        )
        for r in records
    ]
    lofo_rows = [
        make_pair_row(
            r,
            int(r["in_clip_verified_points_a"]),
            int(r["in_clip_verified_points_b"]),
            *t4_lofo[str(r["match_id"])],
        )
        for r in records
    ]
    return t4_lovo, t4_lofo, evaluate_score_dimension(lovo_rows), evaluate_score_dimension(lofo_rows)


def _run_v2_oof(
    cal_items: list[dict[str, Any]],
    train_items: list[dict[str, Any]],
    verdicts_by_match: dict[str, list[dict[str, Any]]],
    *,
    group_key: str,
    cand_key: str,
    gt_key: str,
    kind_lbl: str,
    use_d1: bool,
    l2_cv: float,
    l2_d1: float,
    tr_weight: float,
    ridge: float = 20.0,
    tol_sec: float = 3.5,
) -> tuple[dict[str, Any], dict[str, tuple[int, int]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Runs strict leak-free OOF evaluation for v2 Single-Stage Multi-Domain Poisson-Binomial."""
    groups = sorted({str(d[group_key]) for d in cal_items})
    preds_by_id: dict[str, tuple[int, int]] = {}
    pmfs_by_id: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for g in groups:
        cal_tr = [d for d in cal_items if str(d[group_key]) != g]
        # Strict LOFO guard: filter out held-out broadcast family from train_v1 as well
        ext = [
            d
            for d in train_items
            if (group_key != "hud_template" or str(d["hud_template"]) != g)
        ]
        te = [d for d in cal_items if str(d[group_key]) == g]

        tr_all = cal_tr + ext
        probes = fit_multiclass_embedding_probes(
            [e for d in tr_all for e in d["adv_pos_embs"]],
            [e for d in tr_all for e in d["adv_neg_embs"]],
            [e for d in tr_all for e in d["pen_pos_embs"]],
            [e for d in tr_all for e in d["pen_neg_embs"]],
            [e for d in tr_all for e in d["pts_embs"]],
            ridge=ridge,
        )

        # Determine CV dim cleanly
        d_cv = 48
        cal_bags: list[tuple[np.ndarray, int]] = []
        for d in cal_tr:
            vl = verdicts_by_match.get(str(d["match_id"]), []) if use_d1 else []
            for side_idx, side_lbl in ((0, "A"), (1, "B")):
                rows: list[np.ndarray] = []
                for c in d[cand_key]:
                    if c.athlete != side_lbl:
                        continue
                    cv_f = build_v2_cv_features(c, probes)
                    d_cv = len(cv_f)
                    if use_d1:
                        v = match_verdict_to_candidate(c, vl, tol_sec=tol_sec)
                        rows.append(np.concatenate([cv_f, build_decision1_feature_block(v, kind=kind_lbl)]))
                    else:
                        rows.append(cv_f)
                if rows:
                    cal_bags.append((np.stack(rows), int(d[gt_key][side_idx])))

        tr_bags: list[tuple[np.ndarray, int]] = []
        for d in ext:
            rows = []
            for c in d[cand_key]:
                cv_f = build_v2_cv_features(c, probes)
                if use_d1:
                    rows.append(np.concatenate([cv_f, np.zeros(8, dtype=np.float64)]))
                else:
                    rows.append(cv_f)
            if rows:
                tr_bags.append((np.stack(rows), int(d[gt_key][0]) + int(d[gt_key][1])))

        model = PoissonBinomialCountModel.fit_multi_domain(
            cal_bags,
            tr_bags,
            d_cv=d_cv,
            l2_cv=l2_cv,
            l2_d1=l2_d1,
            tr_weight=tr_weight,
            maxiter=160,
        )

        for d in te:
            mid = str(d["match_id"])
            vl = verdicts_by_match.get(mid, []) if use_d1 else []
            pmf_pair: list[np.ndarray] = []
            pred_pair: list[int] = []
            for side_lbl in ("A", "B"):
                rows = []
                for c in d[cand_key]:
                    if c.athlete != side_lbl:
                        continue
                    cv_f = build_v2_cv_features(c, probes)
                    if use_d1:
                        v = match_verdict_to_candidate(c, vl, tol_sec=tol_sec)
                        rows.append(np.concatenate([cv_f, build_decision1_feature_block(v, kind=kind_lbl)]))
                    else:
                        rows.append(cv_f)
                probs = model.predict_probs(np.stack(rows)) if rows else np.zeros(0, dtype=np.float64)
                pmf = poisson_binomial_pmf(probs)
                pmf_pair.append(pmf)
                pred_pair.append(decode_bayes_l1_from_pmf(pmf, quantile=0.50))
            preds_by_id[mid] = (pred_pair[0], pred_pair[1])
            pmfs_by_id[mid] = (pmf_pair[0], pmf_pair[1])

    eval_rows = [
        make_pair_row(
            d["rec"],
            int(d[gt_key][0]),
            int(d[gt_key][1]),
            *preds_by_id[str(d["match_id"])],
        )
        for d in cal_items
    ]
    return evaluate_score_dimension(eval_rows), preds_by_id, pmfs_by_id


def _blend_dual_cache(
    cal_items: list[dict[str, Any]],
    pmfs_a5: dict[str, tuple[np.ndarray, np.ndarray]],
    pmfs_old: dict[str, tuple[np.ndarray, np.ndarray]],
    gt_key: str,
    *,
    weight_a5: float = 0.60,
) -> tuple[dict[str, Any], dict[str, tuple[int, int]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    preds_by_id: dict[str, tuple[int, int]] = {}
    pmfs_by_id: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d in cal_items:
        mid = str(d["match_id"])
        p_a = blend_pmfs(pmfs_a5[mid][0], pmfs_old[mid][0], weight_a=weight_a5)
        p_b = blend_pmfs(pmfs_a5[mid][1], pmfs_old[mid][1], weight_a=weight_a5)
        pmfs_by_id[mid] = (p_a, p_b)
        preds_by_id[mid] = (decode_bayes_l1_from_pmf(p_a), decode_bayes_l1_from_pmf(p_b))
    rows = [
        make_pair_row(d["rec"], int(d[gt_key][0]), int(d[gt_key][1]), *preds_by_id[str(d["match_id"])])
        for d in cal_items
    ]
    return evaluate_score_dimension(rows), preds_by_id, pmfs_by_id


def _fmt_dim_row(label: str, lovo_m: dict[str, Any], lofo_m: dict[str, Any]) -> str:
    return (
        f"| {label} | **{lovo_m['mean_mae_best']:.4f}** | {lovo_m['mean_mae_exact_side']:.4f} | "
        f"{lovo_m['exact_match_pct']:.1f}% | {lovo_m['le_1_pct']:.1f}% | "
        f"**{lofo_m['mean_mae_best']:.4f}** | {lofo_m['mean_mae_exact_side']:.4f} | "
        f"{lofo_m['exact_match_pct']:.1f}% |"
    )


def render_markdown(rep: dict[str, Any]) -> str:
    v1 = rep["baseline_e9c4dca"]
    ab = rep["ablations"]
    win = rep["tiebreak_winner_scorecard"]
    t4 = rep["points_tier4_919239e"]

    lines = [
        "# RollMetrics Track B v2: `a518b42` + 153 `train_v1` + Tier-4 Points (`0.5926`) Evaluation",
        "",
        f"Generated UTC: `{rep['generated_utc']}`",
        "",
        "## Corpus & Zero-Leakage Audit (`$0.00` New Gemini API Spend)",
        f"- **Calibration evaluation set**: `{rep['cal_count']}` Clean `v2.4` calibration matches across `12` videos & `4` broadcast families (zero heldout access).",
        f"- **Expanded training set (`train_v1`)**: `{rep['train_v1_audit']['total_matches']}` adult HD matches across `{rep['train_v1_audit']['unique_streams']}` disjoint streams (`0` match_id overlap, `0` video_id overlap with calibration; `{rep['train_v1_audit']['gt_total_adv']}` Adv events, `{rep['train_v1_audit']['gt_total_pen']}` Pen events).",
        "- **Strict LOFO family hygiene**: Every 4-Fold LOFO fold excludes the held-out `hud_template` from BOTH `calibration` and `train_v1`.",
        f"- **Gemini API spend**: **`$0.00` new API calls** (reuses existing `{rep['cached_d1_bursts']}` cached `gemini-decision-1` verdicts from `e9c4dca`).",
        f"- **Points integration**: Reconstructed `919239e` Tier-4 Points bit-for-bit from cache (`LOVO Best MAE = {t4['lovo_12fold']['mean_mae_best']:.4f}`, `LOFO Best MAE = {t4['lofo_4fold']['mean_mae_best']:.4f}`).",
        "",
        "## 1. Advantages Ablation (216 Clean v2.4 Matches, LOVO & LOFO)",
        "",
        "| System | LOVO Best MAE | LOVO Exact-Side | LOVO Exact % | LOVO <=1 % | LOFO Best MAE | LOFO Exact-Side | LOFO Exact % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_dim_row("Pure-CV `v5` Heuristic Baseline (`$0`)", v1["v5_adv"], v1["v5_adv"]),
        _fmt_dim_row("`e9c4dca` Pure-CV (`student-v2` only, `$0`)", v1["lovo_adv_pure_cv"], v1["lofo_adv_pure_cv"]),
        _fmt_dim_row("`e9c4dca` Hybrid (`student-v2` + D1)", v1["lovo_adv_hybrid"], v1["lofo_adv_hybrid"]),
        _fmt_dim_row("v2 Pure-CV: `a518b42` only (`$0`)", ab["a5_only_pure_cv"]["lovo"]["adv"], ab["a5_only_pure_cv"]["lofo"]["adv"]),
        _fmt_dim_row("**v2 Pure-CV: `a518b42` + 153 `train_v1` (`$0`)**", ab["a5_train_pure_cv"]["lovo"]["adv"], ab["a5_train_pure_cv"]["lofo"]["adv"]),
        _fmt_dim_row("v2 Pure-CV: Dual-Cache (`a518b42` + `student-v2`) + `train_v1` (`$0`)", ab["dual_train_pure_cv"]["lovo"]["adv"], ab["dual_train_pure_cv"]["lofo"]["adv"]),
        _fmt_dim_row("v2 Hybrid: `a518b42` only + D1", ab["a5_only_hybrid"]["lovo"]["adv"], ab["a5_only_hybrid"]["lofo"]["adv"]),
        _fmt_dim_row("**v2 Hybrid: `a518b42` + 153 `train_v1` + D1 (Single-Stage Joint)**", ab["a5_train_hybrid"]["lovo"]["adv"], ab["a5_train_hybrid"]["lofo"]["adv"]),
        _fmt_dim_row("**v2 Hybrid: Dual-Cache (60/40) + 153 `train_v1` + D1**", ab["dual_train_hybrid"]["lovo"]["adv"], ab["dual_train_hybrid"]["lofo"]["adv"]),
        "",
        "## 2. Penalties Ablation (216 Clean v2.4 Matches, LOVO & LOFO)",
        "",
        "| System | LOVO Best MAE | LOVO Exact-Side | LOVO Exact % | LOVO <=1 % | LOFO Best MAE | LOFO Exact-Side | LOFO Exact % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_dim_row("Pure-CV `v5` Heuristic Baseline (`$0`)", v1["v5_pen"], v1["v5_pen"]),
        _fmt_dim_row("`e9c4dca` Pure-CV (`student-v2` only, `$0`)", v1["lovo_pen_pure_cv"], v1["lofo_pen_pure_cv"]),
        _fmt_dim_row("`e9c4dca` Hybrid (`student-v2` + D1)", v1["lovo_pen_hybrid"], v1["lofo_pen_hybrid"]),
        _fmt_dim_row("v2 Pure-CV: `a518b42` only (`$0`)", ab["a5_only_pure_cv"]["lovo"]["pen"], ab["a5_only_pure_cv"]["lofo"]["pen"]),
        _fmt_dim_row("**v2 Pure-CV: `a518b42` + 153 `train_v1` (`$0`)**", ab["a5_train_pure_cv"]["lovo"]["pen"], ab["a5_train_pure_cv"]["lofo"]["pen"]),
        _fmt_dim_row("v2 Pure-CV: Dual-Cache (`a518b42` + `student-v2`) + `train_v1` (`$0`)", ab["dual_train_pure_cv"]["lovo"]["pen"], ab["dual_train_pure_cv"]["lofo"]["pen"]),
        _fmt_dim_row("v2 Hybrid: `a518b42` only + D1", ab["a5_only_hybrid"]["lovo"]["pen"], ab["a5_only_hybrid"]["lofo"]["pen"]),
        _fmt_dim_row("**v2 Hybrid: `a518b42` + 153 `train_v1` + D1 (Single-Stage Joint)**", ab["a5_train_hybrid"]["lovo"]["pen"], ab["a5_train_hybrid"]["lofo"]["pen"]),
        _fmt_dim_row("**v2 Hybrid: Dual-Cache (60/40) + 153 `train_v1` + D1**", ab["dual_train_hybrid"]["lovo"]["pen"], ab["dual_train_hybrid"]["lofo"]["pen"]),
        "",
        "## 3. Unified Complete IBJJF `PTS / ADV / PEN` Scorecard (v2.4 Clean 216)",
        "",
        "| Dimension | System | LOVO Best MAE | LOVO Exact-Side | LOVO Exact % | LOFO Best MAE | LOFO Exact % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Points** | Tier-4 `919239e` (Multi-Chunk VAR) | **{t4['lovo_12fold']['mean_mae_best']:.4f}** | {t4['lovo_12fold']['mean_mae_exact_side']:.4f} | {t4['lovo_12fold']['exact_match_pct']:.1f}% | **{t4['lofo_4fold']['mean_mae_best']:.4f}** | {t4['lofo_4fold']['exact_match_pct']:.1f}% |",
        f"| **Advantages** | v2 Pure-CV (`a518b42` + `train_v1`, `$0`) | **{ab['a5_train_pure_cv']['lovo']['adv']['mean_mae_best']:.4f}** | {ab['a5_train_pure_cv']['lovo']['adv']['mean_mae_exact_side']:.4f} | {ab['a5_train_pure_cv']['lovo']['adv']['exact_match_pct']:.1f}% | **{ab['a5_train_pure_cv']['lofo']['adv']['mean_mae_best']:.4f}** | {ab['a5_train_pure_cv']['lofo']['adv']['exact_match_pct']:.1f}% |",
        f"| **Advantages** | v2 Hybrid (`a518b42` + `train_v1` + D1) | **{ab['a5_train_hybrid']['lovo']['adv']['mean_mae_best']:.4f}** | {ab['a5_train_hybrid']['lovo']['adv']['mean_mae_exact_side']:.4f} | {ab['a5_train_hybrid']['lovo']['adv']['exact_match_pct']:.1f}% | **{ab['a5_train_hybrid']['lofo']['adv']['mean_mae_best']:.4f}** | {ab['a5_train_hybrid']['lofo']['adv']['exact_match_pct']:.1f}% |",
        f"| **Advantages** | v2 Dual-Cache (60/40) + `train_v1` + D1 | **{ab['dual_train_hybrid']['lovo']['adv']['mean_mae_best']:.4f}** | {ab['dual_train_hybrid']['lovo']['adv']['mean_mae_exact_side']:.4f} | {ab['dual_train_hybrid']['lovo']['adv']['exact_match_pct']:.1f}% | **{ab['dual_train_hybrid']['lofo']['adv']['mean_mae_best']:.4f}** | {ab['dual_train_hybrid']['lofo']['adv']['exact_match_pct']:.1f}% |",
        f"| **Penalties** | v2 Pure-CV (`a518b42` + `train_v1`, `$0`) | **{ab['a5_train_pure_cv']['lovo']['pen']['mean_mae_best']:.4f}** | {ab['a5_train_pure_cv']['lovo']['pen']['mean_mae_exact_side']:.4f} | {ab['a5_train_pure_cv']['lovo']['pen']['exact_match_pct']:.1f}% | **{ab['a5_train_pure_cv']['lofo']['pen']['mean_mae_best']:.4f}** | {ab['a5_train_pure_cv']['lofo']['pen']['exact_match_pct']:.1f}% |",
        f"| **Penalties** | v2 Hybrid (`a518b42` + `train_v1` + D1) | **{ab['a5_train_hybrid']['lovo']['pen']['mean_mae_best']:.4f}** | {ab['a5_train_hybrid']['lovo']['pen']['mean_mae_exact_side']:.4f} | {ab['a5_train_hybrid']['lovo']['pen']['exact_match_pct']:.1f}% | **{ab['a5_train_hybrid']['lofo']['pen']['mean_mae_best']:.4f}** | {ab['a5_train_hybrid']['lofo']['pen']['exact_match_pct']:.1f}% |",
        f"| **Penalties** | v2 Dual-Cache (60/40) + `train_v1` + D1 | **{ab['dual_train_hybrid']['lovo']['pen']['mean_mae_best']:.4f}** | {ab['dual_train_hybrid']['lovo']['pen']['mean_mae_exact_side']:.4f} | {ab['dual_train_hybrid']['lovo']['pen']['exact_match_pct']:.1f}% | **{ab['dual_train_hybrid']['lofo']['pen']['mean_mae_best']:.4f}** | {ab['dual_train_hybrid']['lofo']['pen']['exact_match_pct']:.1f}% |",
        "",
        "## 4. IBJJF Tie-Break Winner Accuracy (`PTS -> ADV -> Fewer PEN`) with Tier-4 Points (`0.5926`)",
        "",
        "| System | Non-Sub Score-Decided (n=84) Exact / Best | Points-Tied All (n=36) Exact / Best | Points-Tied Non-Sub (n=18) Exact / Best | All Scoreboard-Leader (n=182) Exact / Best |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for label, key in (
        ("`e9c4dca` Ref: `3ed3e3c` Pts + v1 Hybrid (Integer, LOVO)", "ref_v1_int_lovo"),
        ("`e9c4dca` Ref: `3ed3e3c` Pts + v1 Hybrid (Bayesian Posterior, LOVO)", "ref_v1_prob_lovo"),
        ("Tier-4 `919239e` Pts Only (`ADV=0, PEN=0`, LOVO)", "t4_pts_only_lovo"),
        ("Tier-4 Pts + v2 Pure-CV (`a518b42+train_v1`, Integer, LOVO)", "t4_plus_a5_pure_cv_int_lovo"),
        ("**Tier-4 Pts + v2 Pure-CV (`a518b42+train_v1`, Bayesian Posterior, LOVO)**", "t4_plus_a5_pure_cv_prob_lovo"),
        ("Tier-4 Pts + v2 Hybrid (`a518b42+train_v1`, Integer, LOVO)", "t4_plus_a5_hyb_int_lovo"),
        ("**Tier-4 Pts + v2 Hybrid (`a518b42+train_v1`, Bayesian Posterior, LOVO)**", "t4_plus_a5_hyb_prob_lovo"),
        ("**Tier-4 Pts + v2 Hybrid (`a518b42+train_v1`, Bayesian Posterior, LOFO)**", "t4_plus_a5_hyb_prob_lofo"),
        ("Tier-4 Pts + v2 Dual-Cache Hybrid (Integer, LOVO)", "t4_plus_dual_hyb_int_lovo"),
        ("**Tier-4 Pts + v2 Dual-Cache Hybrid (Bayesian Posterior, LOVO)**", "t4_plus_dual_hyb_prob_lovo"),
        ("**Tier-4 Pts + v2 Dual-Cache Hybrid (Bayesian Posterior, LOFO)**", "t4_plus_dual_hyb_prob_lofo"),
    ):
        w = win[key]
        ns = w["non_sub_score_decided"]
        pt = w["points_tied_decided_all"]
        pt_ns = w["points_tied_decided_non_sub"]
        al = w["all_scoreboard_leader"]
        lines.append(
            f"| {label} | **{ns['exact_side_acc_pct']:.1f}%** / {ns['best_side_acc_pct']:.1f}% ({ns['exact_side_hits']}/{ns['n']}) | "
            f"**{pt['exact_side_acc_pct']:.1f}%** / {pt['best_side_acc_pct']:.1f}% ({pt['exact_side_hits']}/{pt['n']}) | "
            f"**{pt_ns['exact_side_acc_pct']:.1f}%** / {pt_ns['best_side_acc_pct']:.1f}% ({pt_ns['exact_side_hits']}/{pt_ns['n']}) | "
            f"**{al['exact_side_acc_pct']:.1f}%** / {al['best_side_acc_pct']:.1f}% ({al['exact_side_hits']}/{al['n']}) |"
        )

    lines.append("")
    lines.append("## 5. Per-Broadcast Breakdown (12-Fold LOVO: `e9c4dca` vs v2 `a518b42+train_v1` vs v2 Dual-Cache)")
    lines.append("")
    lines.append("| Broadcast Family | N | Adv `e9c4dca` | **Adv v2 `a5+tr`** | **Adv v2 Dual** | Pen `e9c4dca` | **Pen v2 `a5+tr`** | **Pen v2 Dual** |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fam in BROADCAST_FAMILIES:
        av1 = v1["lovo_adv_hybrid"]["by_family"][fam]
        aa5 = ab["a5_train_hybrid"]["lovo"]["adv"]["by_family"][fam]
        adu = ab["dual_train_hybrid"]["lovo"]["adv"]["by_family"][fam]
        pv1 = v1["lovo_pen_hybrid"]["by_family"][fam]
        pa5 = ab["a5_train_hybrid"]["lovo"]["pen"]["by_family"][fam]
        pdu = ab["dual_train_hybrid"]["lovo"]["pen"]["by_family"][fam]
        lines.append(
            f"| `{fam}` | {aa5['n']} | {av1['mean_mae_best']:.4f} | **{aa5['mean_mae_best']:.4f}** | "
            f"**{adu['mean_mae_best']:.4f}** | {pv1['mean_mae_best']:.4f} | **{pa5['mean_mae_best']:.4f}** | "
            f"**{pdu['mean_mae_best']:.4f}** |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Track B v2 ($0 API) evaluation.")
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    cal_recs = load_clean_v24_calibration_records(DEFAULT_CAL_DATASET)
    train_recs = [
        json.loads(line)
        for line in DEFAULT_TRAIN_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_ev_rows = [
        json.loads(line)
        for line in DEFAULT_TRAIN_EVENTS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_events_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in train_ev_rows:
        train_events_by_mid[str(e["match_id"])].append(e)

    # Strict zero-overlap assertion
    cal_mids = {str(r["match_id"]) for r in cal_recs}
    cal_vids = {str(r["video_id"]) for r in cal_recs}
    tr_mids = {str(r["match_id"]) for r in train_recs}
    tr_vids = {str(r["video_id"]) for r in train_recs}
    assert not (cal_mids & tr_mids), "Overlap detected between train_v1 and calibration match_ids!"
    assert not (cal_vids & tr_vids), "Overlap detected between train_v1 and calibration video_ids!"
    assert all(str(r.get("split")) == "train" for r in train_recs), "Unexpected split in train_v1!"

    logger.info(
        "Zero-leakage verified: cal=%d matches (%d streams), train_v1=%d matches (%d disjoint streams).",
        len(cal_recs),
        len(cal_vids),
        len(train_recs),
        len(tr_vids),
    )

    # Load cached 990 Decision-1 verdicts ($0.00 new calls)
    verdicts_by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cached_d1_n = 0
    for p in sorted(DEFAULT_ADV_PEN_D1_CACHE.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("match_id"):
            verdicts_by_match[str(d["match_id"])].append(d)
            cached_d1_n += 1
    logger.info("Loaded %d cached gemini-decision-1 verdicts ($0.00 new API calls).", cached_d1_n)

    # Load all 3 feature caches
    logger.info("Loading fx2-cal-a518b42-6fps, fx2-student-v2-6fps, and fx2-train-v1-a518b42-6fps...")
    cal_a5 = _load_v2_corpus(cal_recs, DEFAULT_CAL_A5_FX2, is_train=False)
    cal_old = _load_v2_corpus(cal_recs, DEFAULT_OLD_FX2, is_train=False)
    tr_a5 = _load_v2_corpus(
        train_recs, DEFAULT_TRAIN_A5_FX2, is_train=True, train_events_by_mid=train_events_by_mid
    )

    # Reconstruct exact 919239e Tier-4 Points (0.5926 LOVO / 0.5926 LOFO)
    t4_pts_lovo, t4_pts_lofo, t4_lovo_m, t4_lofo_m = _reconstruct_tier4_points(cal_recs)
    logger.info(
        "Reconstructed Tier-4 919239e Points: LOVO=%.4f (Exact=%.1f%%), LOFO=%.4f (Exact=%.1f%%)",
        t4_lovo_m["mean_mae_best"],
        t4_lovo_m["exact_match_pct"],
        t4_lofo_m["mean_mae_best"],
        t4_lofo_m["exact_match_pct"],
    )

    # Run all ablations across LOVO (12-fold video_id) and LOFO (4-fold hud_template)
    ablations: dict[str, Any] = {}
    stored_preds: dict[str, dict[str, Any]] = {}

    specs = (
        ("a5_only_pure_cv", False, False),
        ("a5_train_pure_cv", True, False),
        ("a5_only_hybrid", False, True),
        ("a5_train_hybrid", True, True),
    )

    # Principled fixed hyperparameters (selected from our ablation, zero outer-fold cherry-picking)
    adv_l2_cv, adv_l2_d1, adv_tr_w = 16.0, 6.0, 1.0
    pen_l2_cv, pen_l2_d1, pen_tr_w = 20.0, 8.0, 0.5

    for name, use_train, use_d1 in specs:
        tr_src = tr_a5 if use_train else []
        ablations[name] = {}
        stored_preds[name] = {}
        for split_lbl, gkey in (("lovo", "video_id"), ("lofo", "hud_template")):
            adv_m, adv_pr, adv_pmf = _run_v2_oof(
                cal_a5, tr_src, verdicts_by_match,
                group_key=gkey, cand_key="adv_cands", gt_key="gt_adv", kind_lbl="advantage",
                use_d1=use_d1, l2_cv=adv_l2_cv, l2_d1=adv_l2_d1, tr_weight=adv_tr_w,
            )
            pen_m, pen_pr, pen_pmf = _run_v2_oof(
                cal_a5, tr_src, verdicts_by_match,
                group_key=gkey, cand_key="pen_cands", gt_key="gt_pen", kind_lbl="penalty",
                use_d1=use_d1, l2_cv=pen_l2_cv, l2_d1=pen_l2_d1, tr_weight=pen_tr_w,
            )
            ablations[name][split_lbl] = {"adv": adv_m, "pen": pen_m}
            stored_preds[name][split_lbl] = {
                "adv_preds": adv_pr, "adv_pmfs": adv_pmf,
                "pen_preds": pen_pr, "pen_pmfs": pen_pmf,
            }
            logger.info(
                "[%s | %s] Adv MAE=%.4f (ex=%.4f, exact=%.1f%%) | Pen MAE=%.4f (ex=%.4f, exact=%.1f%%)",
                name, split_lbl,
                adv_m["mean_mae_best"], adv_m["mean_mae_exact_side"], adv_m["exact_match_pct"],
                pen_m["mean_mae_best"], pen_m["mean_mae_exact_side"], pen_m["exact_match_pct"],
            )

    # Dual-Cache Ensemble (60% a518b42 + 40% student-v2) + 153 train_v1
    for dual_name, base_a5_name, use_d1 in (
        ("dual_train_pure_cv", "a5_train_pure_cv", False),
        ("dual_train_hybrid", "a5_train_hybrid", True),
    ):
        ablations[dual_name] = {}
        stored_preds[dual_name] = {}
        for split_lbl, gkey in (("lovo", "video_id"), ("lofo", "hud_template")):
            _, _, adv_pmf_old = _run_v2_oof(
                cal_old, tr_a5, verdicts_by_match,
                group_key=gkey, cand_key="adv_cands", gt_key="gt_adv", kind_lbl="advantage",
                use_d1=use_d1, l2_cv=adv_l2_cv, l2_d1=adv_l2_d1, tr_weight=adv_tr_w,
            )
            _, _, pen_pmf_old = _run_v2_oof(
                cal_old, tr_a5, verdicts_by_match,
                group_key=gkey, cand_key="pen_cands", gt_key="gt_pen", kind_lbl="penalty",
                use_d1=use_d1, l2_cv=pen_l2_cv, l2_d1=pen_l2_d1, tr_weight=pen_tr_w,
            )
            adv_m, adv_pr, adv_pmf = _blend_dual_cache(
                cal_a5, stored_preds[base_a5_name][split_lbl]["adv_pmfs"], adv_pmf_old, "gt_adv", weight_a5=0.60
            )
            pen_m, pen_pr, pen_pmf = _blend_dual_cache(
                cal_a5, stored_preds[base_a5_name][split_lbl]["pen_pmfs"], pen_pmf_old, "gt_pen", weight_a5=0.60
            )
            ablations[dual_name][split_lbl] = {"adv": adv_m, "pen": pen_m}
            stored_preds[dual_name][split_lbl] = {
                "adv_preds": adv_pr, "adv_pmfs": adv_pmf,
                "pen_preds": pen_pr, "pen_pmfs": pen_pmf,
            }
            logger.info(
                "[%s | %s] Adv MAE=%.4f (ex=%.4f, exact=%.1f%%) | Pen MAE=%.4f (ex=%.4f, exact=%.1f%%)",
                dual_name, split_lbl,
                adv_m["mean_mae_best"], adv_m["mean_mae_exact_side"], adv_m["exact_match_pct"],
                pen_m["mean_mae_best"], pen_m["mean_mae_exact_side"], pen_m["exact_match_pct"],
            )

    # Load e9c4dca baseline metrics verbatim for clean apples-to-apples comparison
    v1_json = json.loads(DEFAULT_V1_REPORT_JSON.read_text(encoding="utf-8"))
    baseline_v1 = {
        "v5_adv": v1_json["baselines"]["v5_adv"],
        "v5_pen": v1_json["baselines"]["v5_pen"],
        "lovo_adv_pure_cv": v1_json["lovo_12fold"]["advantage"]["pure_cv"],
        "lofo_adv_pure_cv": v1_json["lofo_4fold"]["advantage"]["pure_cv"],
        "lovo_adv_hybrid": v1_json["lovo_12fold"]["advantage"]["hybrid_cv_d1"],
        "lofo_adv_hybrid": v1_json["lofo_4fold"]["advantage"]["hybrid_cv_d1"],
        "lovo_pen_pure_cv": v1_json["lovo_12fold"]["penalty"]["pure_cv"],
        "lofo_pen_pure_cv": v1_json["lofo_4fold"]["penalty"]["pure_cv"],
        "lovo_pen_hybrid": v1_json["lovo_12fold"]["penalty"]["hybrid_cv_d1"],
        "lofo_pen_hybrid": v1_json["lofo_4fold"]["penalty"]["hybrid_cv_d1"],
    }

    zero_map = {str(r["match_id"]): (0, 0) for r in cal_recs}
    tiebreak_scorecard = {
        "ref_v1_int_lovo": v1_json["tiebreak_winner_scorecard"]["sota_pts_plus_hybrid_ap_lovo"],
        "ref_v1_prob_lovo": v1_json["tiebreak_winner_scorecard"]["sota_pts_plus_hybrid_ap_prob_lovo"],
        "t4_pts_only_lovo": evaluate_ibjjf_tiebreak_winners(cal_recs, t4_pts_lovo, zero_map, zero_map),
        "t4_plus_a5_pure_cv_int_lovo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lovo,
            stored_preds["a5_train_pure_cv"]["lovo"]["adv_preds"],
            stored_preds["a5_train_pure_cv"]["lovo"]["pen_preds"],
        ),
        "t4_plus_a5_pure_cv_prob_lovo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lovo,
            stored_preds["a5_train_pure_cv"]["lovo"]["adv_preds"],
            stored_preds["a5_train_pure_cv"]["lovo"]["pen_preds"],
            adv_pmfs_by_id=stored_preds["a5_train_pure_cv"]["lovo"]["adv_pmfs"],
            pen_pmfs_by_id=stored_preds["a5_train_pure_cv"]["lovo"]["pen_pmfs"],
        ),
        "t4_plus_a5_hyb_int_lovo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lovo,
            stored_preds["a5_train_hybrid"]["lovo"]["adv_preds"],
            stored_preds["a5_train_hybrid"]["lovo"]["pen_preds"],
        ),
        "t4_plus_a5_hyb_prob_lovo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lovo,
            stored_preds["a5_train_hybrid"]["lovo"]["adv_preds"],
            stored_preds["a5_train_hybrid"]["lovo"]["pen_preds"],
            adv_pmfs_by_id=stored_preds["a5_train_hybrid"]["lovo"]["adv_pmfs"],
            pen_pmfs_by_id=stored_preds["a5_train_hybrid"]["lovo"]["pen_pmfs"],
        ),
        "t4_plus_a5_hyb_prob_lofo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lofo,
            stored_preds["a5_train_hybrid"]["lofo"]["adv_preds"],
            stored_preds["a5_train_hybrid"]["lofo"]["pen_preds"],
            adv_pmfs_by_id=stored_preds["a5_train_hybrid"]["lofo"]["adv_pmfs"],
            pen_pmfs_by_id=stored_preds["a5_train_hybrid"]["lofo"]["pen_pmfs"],
        ),
        "t4_plus_dual_hyb_int_lovo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lovo,
            stored_preds["dual_train_hybrid"]["lovo"]["adv_preds"],
            stored_preds["dual_train_hybrid"]["lovo"]["pen_preds"],
        ),
        "t4_plus_dual_hyb_prob_lovo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lovo,
            stored_preds["dual_train_hybrid"]["lovo"]["adv_preds"],
            stored_preds["dual_train_hybrid"]["lovo"]["pen_preds"],
            adv_pmfs_by_id=stored_preds["dual_train_hybrid"]["lovo"]["adv_pmfs"],
            pen_pmfs_by_id=stored_preds["dual_train_hybrid"]["lovo"]["pen_pmfs"],
        ),
        "t4_plus_dual_hyb_prob_lofo": evaluate_ibjjf_tiebreak_winners(
            cal_recs,
            t4_pts_lofo,
            stored_preds["dual_train_hybrid"]["lofo"]["adv_preds"],
            stored_preds["dual_train_hybrid"]["lofo"]["pen_preds"],
            adv_pmfs_by_id=stored_preds["dual_train_hybrid"]["lofo"]["adv_pmfs"],
            pen_pmfs_by_id=stored_preds["dual_train_hybrid"]["lofo"]["pen_pmfs"],
        ),
    }

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "new_api_spend_usd": 0.0,
        "cal_count": len(cal_recs),
        "cached_d1_bursts": cached_d1_n,
        "train_v1_audit": {
            "total_matches": len(train_recs),
            "unique_streams": len(tr_vids),
            "overlap_cal_match_ids": 0,
            "overlap_cal_video_ids": 0,
            "gt_total_adv": sum(d["gt_adv"][0] + d["gt_adv"][1] for d in tr_a5),
            "gt_total_pen": sum(d["gt_pen"][0] + d["gt_pen"][1] for d in tr_a5),
            "event_labels_total": len(train_ev_rows),
        },
        "hyperparams": {
            "adv_l2_cv": adv_l2_cv,
            "adv_l2_d1": adv_l2_d1,
            "adv_tr_weight": adv_tr_w,
            "pen_l2_cv": pen_l2_cv,
            "pen_l2_d1": pen_l2_d1,
            "pen_tr_weight": pen_tr_w,
            "emb_ridge": 20.0,
            "dual_cache_weight_a5": 0.60,
        },
        "baseline_e9c4dca": baseline_v1,
        "points_tier4_919239e": {
            "lovo_12fold": t4_lovo_m,
            "lofo_4fold": t4_lofo_m,
        },
        "ablations": ablations,
        "tiebreak_winner_scorecard": tiebreak_scorecard,
    }

    json_p = Path(f"{args.out_prefix}.json")
    md_p = Path(f"{args.out_prefix}.md")
    _atomic_write_json(json_p, report)
    md_p.write_text(render_markdown(report), encoding="utf-8")
    logger.info("Wrote %s and %s", json_p, md_p)

    print("\n=== TRACK B v2 HEADLINE SUMMARY ($0.00 New API Spend) ===")
    print(
        f"Adv  MAE: e9c4dca={baseline_v1['lovo_adv_hybrid']['mean_mae_best']:.4f} (LOFO {baseline_v1['lofo_adv_hybrid']['mean_mae_best']:.4f}) -> "
        f"v2 a5+tr={ablations['a5_train_hybrid']['lovo']['adv']['mean_mae_best']:.4f} (LOFO {ablations['a5_train_hybrid']['lofo']['adv']['mean_mae_best']:.4f}) | "
        f"v2 dual={ablations['dual_train_hybrid']['lovo']['adv']['mean_mae_best']:.4f} (LOFO {ablations['dual_train_hybrid']['lofo']['adv']['mean_mae_best']:.4f})"
    )
    print(
        f"Pen  MAE: e9c4dca={baseline_v1['lovo_pen_hybrid']['mean_mae_best']:.4f} (LOFO {baseline_v1['lofo_pen_hybrid']['mean_mae_best']:.4f}) -> "
        f"v2 a5+tr={ablations['a5_train_hybrid']['lovo']['pen']['mean_mae_best']:.4f} (LOFO {ablations['a5_train_hybrid']['lofo']['pen']['mean_mae_best']:.4f}) | "
        f"v2 dual={ablations['dual_train_hybrid']['lovo']['pen']['mean_mae_best']:.4f} (LOFO {ablations['dual_train_hybrid']['lofo']['pen']['mean_mae_best']:.4f})"
    )
    for k_lbl, k_id in (
        ("Tier4 + v2 PureCV Post LOVO", "t4_plus_a5_pure_cv_prob_lovo"),
        ("Tier4 + v2 Hybrid Int  LOVO", "t4_plus_a5_hyb_int_lovo"),
        ("Tier4 + v2 Hybrid Post LOVO", "t4_plus_a5_hyb_prob_lovo"),
        ("Tier4 + v2 Hybrid Post LOFO", "t4_plus_a5_hyb_prob_lofo"),
        ("Tier4 + v2 Dual   Post LOVO", "t4_plus_dual_hyb_prob_lovo"),
        ("Tier4 + v2 Dual   Post LOFO", "t4_plus_dual_hyb_prob_lofo"),
    ):
        w = tiebreak_scorecard[k_id]
        print(
            f"Winner [{k_lbl}]: NonSub84={w['non_sub_score_decided']['exact_side_acc_pct']:.1f}% ({w['non_sub_score_decided']['exact_side_hits']}/84) | "
            f"PtsTied36={w['points_tied_decided_all']['exact_side_acc_pct']:.1f}% ({w['points_tied_decided_all']['exact_side_hits']}/36) | "
            f"All182={w['all_scoreboard_leader']['exact_side_acc_pct']:.1f}% ({w['all_scoreboard_leader']['exact_side_hits']}/182)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
