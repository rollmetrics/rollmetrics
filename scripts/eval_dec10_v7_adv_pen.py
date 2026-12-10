#!/usr/bin/env python3
"""DEC10 v7 Adv/Pen & IBJJF Tie-Break Scorer Benchmark on Dec10_Data_Pin train_cal (410 Gold HD).

Strict zero-leakage, $0.00 Gemini API spend evaluation across all 410 Gold HD `train_cal`
matches (50 unique streams, 4 broadcast families) in `Dec10_Data_Pin/matches_gold.jsonl`:
  - STRICTLY ZERO access to `split == "heldout"` (103 matches across 6 locked streams).
  - Loads `a518b42 + scaleaug` feature caches across all 410 `train_cal` matches.
  - Incorporates strictly blind positional state transitions & match context from
    `cv_decision1_states.jsonl` (excluding GT-sampled `pre_score`/`at_score` keyframes).
  - Runs 5-Fold Stream-Grouped CV (50 streams), 4-Fold LOFO (4 broadcast families),
    strictly nested L2/bag-mode tuning, slice breakdowns (Adult vs Kids, 1080p vs 720p,
    camera angle, broadcast family), and apples-to-apples Cal v2.4 (216) comparison.
  - Evaluates IBJJF Tie-Break Winner accuracy (PTS -> ADV -> Fewer PEN) with v6.2 Pure-CV
    Points, Tier-4 919239e Points, and 410-match tie-break cohorts.
  - Saves frozen v7 Pure-CV artifact trained on all 410 `train_cal` matches (zero heldout),
    full 410-match OOF predictions, and JSON/Markdown evaluation reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from rollmetrics.video.adv_pen_scorer import (
    BlindStateContext,
    PoissonBinomialCountModel,
    V7AdvPenModelArtifact,
    assert_no_dec10_heldout_leakage,
    build_decision1_feature_block,
    build_v2_cv_features,
    build_v7_cv_features,
    decode_bayes_l1_from_pmf,
    enrich_candidates_v2,
    evaluate_ibjjf_tiebreak_winners,
    evaluate_score_dimension,
    extract_adv_pen_candidates,
    extract_blind_state_context,
    fit_multiclass_embedding_probes,
    load_v7_model_artifact,
    make_pair_row,
    match_verdict_to_candidate,
    poisson_binomial_pmf,
    predict_match_v7,
    save_v7_model_artifact,
)
from rollmetrics.video.cv_neon_hybrid import BROADCAST_FAMILIES, load_clean_v24_calibration_records
from rollmetrics.video.feature_cache import BoutFeatures

from scripts.eval_adv_pen_v2 import (
    DEFAULT_ADV_PEN_D1_CACHE,
    DEFAULT_CAL_DATASET,
    _reconstruct_tier4_points,
)

logger = logging.getLogger(__name__)

DEFAULT_GOLD_PIN = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
DEFAULT_STATES_JSONL = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/cv_decision1_states.jsonl"
DEFAULT_SCALEAUG_CACHES: dict[str, Path] = {
    "calibration_v24": REPO_ROOT / "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps",
    "train_v1": REPO_ROOT / "data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps",
    "heldout_v22": REPO_ROOT / "data/runtime/feature_cache/fx2-heldout-a518b42-scaleaug-6fps",
}
DEFAULT_V62_SHARDS_LOVO = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v62_a518b42_scaleaug_w050/shards"
)
DEFAULT_V62_SHARDS_LOFO = (
    REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v62_a518b42_scaleaug_w050/shards_lofo"
)
DEFAULT_V2_REPORT_JSON = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/adv_pen_v2_eval.json"
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_adv_pen"

INNER_L2_GRID: tuple[float, ...] = (2.5, 4.0, 6.0, 10.0, 18.0, 30.0)
INNER_BAG_MODES: tuple[str, ...] = ("unified", "multi_domain_w075")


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


def load_train_cal_records(gold_pin_path: Path) -> list[dict[str, Any]]:
    """Loads strictly `split == 'train_cal'` records from Dec10_Data_Pin and asserts zero heldout."""
    all_rows = [
        json.loads(line)
        for line in gold_pin_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_cal = [r for r in all_rows if str(r.get("split") or "") == "train_cal"]
    assert_no_dec10_heldout_leakage(train_cal)
    return train_cal


def load_blind_states_for_ids(
    states_path: Path,
    allowed_match_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Loads `cv_decision1_states.jsonl` strictly filtered to `allowed_match_ids`."""
    out: dict[str, dict[str, Any]] = {}
    if not states_path.is_file():
        return out
    for line in states_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mid = str(row.get("match_id") or "")
        if mid in allowed_match_ids:
            out[mid] = row
    return out


def build_stratified_stream_folds(
    items: list[dict[str, Any]],
    *,
    n_folds: int = 5,
) -> dict[str, int]:
    """Deterministically assigns unique `video_id` streams to `n_folds` balanced by family & size."""
    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in items:
        by_stream[str(d["video_id"])].append(d)

    streams_by_fam: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for vid, rows in by_stream.items():
        fam = str(rows[0]["hud_template"])
        streams_by_fam[fam].append((len(rows), vid))

    fold_tot = [0] * n_folds
    fold_fam: dict[str, list[int]] = {fam: [0] * n_folds for fam in streams_by_fam}
    stream_to_fold: dict[str, int] = {}

    for fam in sorted(streams_by_fam):
        for cnt, vid in sorted(streams_by_fam[fam], key=lambda x: (-x[0], x[1])):
            best_f = min(
                range(n_folds),
                key=lambda f: (fold_fam[fam][f], fold_tot[f], f),
            )
            stream_to_fold[vid] = best_f
            fold_fam[fam][best_f] += cnt
            fold_tot[best_f] += cnt

    return stream_to_fold


def load_dec10_train_cal_corpus(
    records: list[dict[str, Any]],
    states_by_id: dict[str, dict[str, Any]],
    caches_by_legacy_split: dict[str, Path],
) -> list[dict[str, Any]]:
    """Extracts Adv/Pen candidates, v2 enrichments, blind v7 state context, and fold-ready r_emb labels."""
    assert_no_dec10_heldout_leakage(records)
    allowed_ids = {str(r["match_id"]) for r in records}
    items: list[dict[str, Any]] = []

    for rec in records:
        mid = str(rec["match_id"])
        assert mid in allowed_ids
        legacy = str(rec.get("legacy_split") or "")
        cache_dir = caches_by_legacy_split[legacy]
        npz_path = _find_fx2_npz(cache_dir, mid, str(rec.get("mask_version") or "v2"))
        bf = BoutFeatures.load(npz_path)

        adv_c, pen_c = extract_adv_pen_candidates(bf, mid)
        enrich_candidates_v2(bf, adv_c, pen_c)
        state_ctx = extract_blind_state_context(states_by_id.get(mid), rec)

        arr = bf.arrays
        t = arr["t"]
        rf = arr["r_frame"]
        rt = t[rf] if len(rf) > 0 else np.zeros(0, dtype=np.float64)
        r_ok = arr["r_tile_ok"]
        r_ps = arr["r_ps"]
        r_emb = arr.get("r_emb")

        ga_a, ga_b = int(rec.get("final_adv_a") or 0), int(rec.get("final_adv_b") or 0)
        gp_a, gp_b = int(rec.get("final_pen_a") or 0), int(rec.get("final_pen_b") or 0)
        gt_pa, gt_pb = int(rec.get("final_points_a") or 0), int(rec.get("final_points_b") or 0)
        ga_tot = ga_a + ga_b
        gp_tot = gp_a + gp_b

        pts_embs: list[np.ndarray] = []
        adv_pos_embs: list[np.ndarray] = []
        adv_neg_embs: list[np.ndarray] = []
        pen_pos_embs: list[np.ndarray] = []
        pen_neg_embs: list[np.ndarray] = []

        if ga_tot == 0:
            adv_neg_embs = [c.emb for c in adv_c if c.emb is not None]
        if gp_tot == 0:
            pen_neg_embs = [c.emb for c in pen_c if c.emb is not None]

        moments = rec.get("scoring_moments") or []
        if r_emb is not None and len(rf) > 0 and moments:
            for m in moments:
                if str(m.get("kind") or "") == "points":
                    ts = float(m.get("t_sec", -999.0))
                    mask = r_ok & (rt >= ts - 10.0) & (rt <= ts + 2.5) & (r_ps[:, 0] >= 0.5)
                    if np.any(mask):
                        em = r_emb[mask].astype(np.float32).mean(axis=0)
                        nrm = float(np.linalg.norm(em))
                        if nrm > 1e-6:
                            pts_embs.append(em / nrm)

        adv_moms = [m for m in moments if str(m.get("kind") or "") == "advantage"]
        pen_moms = [m for m in moments if str(m.get("kind") or "") == "penalty"]
        side_aligned = legacy == "calibration_v24"

        if len(adv_moms) == ga_tot and ga_tot > 0:
            for c in adv_c:
                if c.emb is None:
                    continue
                hit = any(
                    ((not side_aligned) or c.athlete == str(m.get("side") or ""))
                    and c.t_end >= float(m.get("t_sec", -999.0)) - 12.0
                    and c.t_start <= float(m.get("t_sec", -999.0)) + 3.5
                    for m in adv_moms
                )
                (adv_pos_embs if hit else adv_neg_embs).append(c.emb)

        if len(pen_moms) == gp_tot and gp_tot > 0:
            for c in pen_c:
                if c.emb is None:
                    continue
                hit = any(
                    ((not side_aligned) or c.athlete == str(m.get("side") or ""))
                    and c.t_end >= float(m.get("t_sec", -999.0)) - 12.0
                    and c.t_start <= float(m.get("t_sec", -999.0)) + 3.5
                    for m in pen_moms
                )
                (pen_pos_embs if hit else pen_neg_embs).append(c.emb)

        items.append(
            {
                "rec": rec,
                "match_id": mid,
                "video_id": str(rec["video_id"]),
                "hud_template": str(rec["hud_template"]),
                "legacy_split": legacy,
                "age_group": str(rec.get("age_group") or "adult_master"),
                "resolution_tier": str(rec.get("resolution_tier") or "1080p"),
                "camera_angle_bucket": str(rec.get("camera_angle_bucket") or "matside_low"),
                "gt_pts": (gt_pa, gt_pb),
                "gt_adv": (ga_a, ga_b),
                "gt_pen": (gp_a, gp_b),
                "adv_cands": adv_c,
                "pen_cands": pen_c,
                "state_ctx": state_ctx,
                "adv_pos_embs": adv_pos_embs,
                "adv_neg_embs": adv_neg_embs,
                "pen_pos_embs": pen_pos_embs,
                "pen_neg_embs": pen_neg_embs,
                "pts_embs": pts_embs,
            }
        )
    return items


def _build_cand_feature(
    cand: Any,
    probes: dict[str, np.ndarray | None],
    state_ctx: BlindStateContext | None,
    *,
    use_state_context: bool,
    verdicts: list[dict[str, Any]] | None = None,
    kind_lbl: str = "advantage",
    tol_sec: float = 3.5,
) -> np.ndarray:
    cv_f = (
        build_v7_cv_features(cand, probes=probes, state_context=state_ctx)
        if use_state_context
        else build_v2_cv_features(cand, probes=probes)
    )
    if verdicts is None:
        return cv_f
    v = match_verdict_to_candidate(cand, verdicts, tol_sec=tol_sec)
    return np.concatenate([cv_f, build_decision1_feature_block(v, kind=kind_lbl)])


def _fit_probes_for_split(tr_items: list[dict[str, Any]], *, ridge: float = 20.0) -> dict[str, np.ndarray | None]:
    return fit_multiclass_embedding_probes(
        [e for d in tr_items for e in d["adv_pos_embs"]],
        [e for d in tr_items for e in d["adv_neg_embs"]],
        [e for d in tr_items for e in d["pen_pos_embs"]],
        [e for d in tr_items for e in d["pen_neg_embs"]],
        [e for d in tr_items for e in d["pts_embs"]],
        ridge=ridge,
    )


def _fit_pb_on_items(
    tr_items: list[dict[str, Any]],
    probes: dict[str, np.ndarray | None],
    *,
    cand_key: str,
    gt_key: str,
    kind_lbl: str,
    use_state_context: bool,
    l2_cv: float,
    bag_mode: str,
    l2_state: float | None = None,
    verdicts_by_match: dict[str, list[dict[str, Any]]] | None = None,
    l2_d1: float = 4.0,
    tol_sec: float = 3.5,
) -> PoissonBinomialCountModel:
    """Fits Poisson-Binomial count model with polarity-safe bags across Dec10_Data_Pin pools."""
    d_cv = 60 if use_state_context else 48
    use_d1 = verdicts_by_match is not None

    cal_bags: list[tuple[np.ndarray, int]] = []
    tr_bags: list[tuple[np.ndarray, int]] = []

    for d in tr_items:
        legacy = str(d["legacy_split"])
        sc = d["state_ctx"]
        vl = verdicts_by_match.get(str(d["match_id"]), []) if (use_d1 and legacy == "calibration_v24") else None
        if legacy == "calibration_v24":
            for side_idx, side_lbl in ((0, "A"), (1, "B")):
                rows = [
                    _build_cand_feature(
                        c,
                        probes,
                        sc,
                        use_state_context=use_state_context,
                        verdicts=(vl if use_d1 else None),
                        kind_lbl=kind_lbl,
                        tol_sec=tol_sec,
                    )
                    for c in d[cand_key]
                    if c.athlete == side_lbl
                ]
                if rows:
                    cal_bags.append((np.stack(rows), int(d[gt_key][side_idx])))
        else:
            # Bout-total bag: 100% invariant to arm-to-side polarity swaps in train_v1 / heldout_v22
            rows = []
            for c in d[cand_key]:
                cv_f = _build_cand_feature(c, probes, sc, use_state_context=use_state_context)
                if use_d1:
                    rows.append(np.concatenate([cv_f, np.zeros(8, dtype=np.float64)]))
                else:
                    rows.append(cv_f)
            if not rows:
                continue
            bag = (np.stack(rows), int(d[gt_key][0]) + int(d[gt_key][1]))
            if bag_mode == "unified" or (bag_mode == "multi_domain_w075" and legacy == "heldout_v22" and not use_d1):
                cal_bags.append(bag)
            else:
                tr_bags.append(bag)

    tr_w = 0.75 if bag_mode == "multi_domain_w075" else 0.50
    if use_d1:
        # In Hybrid mode, calibration_v24 carries D1 features; non-cal pools use tr_bags with separate intercept
        return PoissonBinomialCountModel.fit_multi_domain(
            cal_bags,
            tr_bags,
            d_cv=d_cv,
            l2_cv=l2_cv,
            l2_d1=l2_d1,
            tr_weight=0.50 if kind_lbl == "advantage" else 0.35,
            maxiter=160,
        )
    if use_state_context and l2_state is not None:
        # Block-wise shrinkage: l2_cv on 48 core CV dims, heavier l2_state on 12 blind state/context dims
        return PoissonBinomialCountModel.fit_multi_domain(
            cal_bags,
            tr_bags,
            d_cv=48,
            l2_cv=l2_cv,
            l2_d1=float(l2_state),
            tr_weight=tr_w,
            maxiter=160,
        )
    if tr_bags:
        return PoissonBinomialCountModel.fit_multi_domain(
            cal_bags,
            tr_bags,
            d_cv=d_cv,
            l2_cv=l2_cv,
            l2_d1=l2_cv,
            tr_weight=tr_w,
            maxiter=160,
        )
    return PoissonBinomialCountModel.fit(cal_bags, l2=l2_cv, maxiter=160)


def _predict_items(
    te_items: list[dict[str, Any]],
    model: PoissonBinomialCountModel,
    probes: dict[str, np.ndarray | None],
    *,
    cand_key: str,
    kind_lbl: str,
    use_state_context: bool,
    verdicts_by_match: dict[str, list[dict[str, Any]]] | None = None,
    tol_sec: float = 3.5,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    preds: dict[str, tuple[int, int]] = {}
    pmfs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    use_d1 = verdicts_by_match is not None
    for d in te_items:
        mid = str(d["match_id"])
        sc = d["state_ctx"]
        vl = verdicts_by_match.get(mid, []) if use_d1 else None
        p_pair: list[int] = []
        m_pair: list[np.ndarray] = []
        for side_lbl in ("A", "B"):
            rows = [
                _build_cand_feature(
                    c,
                    probes,
                    sc,
                    use_state_context=use_state_context,
                    verdicts=(vl if use_d1 else None),
                    kind_lbl=kind_lbl,
                    tol_sec=tol_sec,
                )
                for c in d[cand_key]
                if c.athlete == side_lbl
            ]
            probs = model.predict_probs(np.stack(rows)) if rows else np.zeros(0, dtype=np.float64)
            pmf = poisson_binomial_pmf(probs)
            m_pair.append(pmf)
            p_pair.append(decode_bayes_l1_from_pmf(pmf, quantile=0.50))
        preds[mid] = (p_pair[0], p_pair[1])
        pmfs[mid] = (m_pair[0], m_pair[1])
    return preds, pmfs


def _select_nested_hparams(
    tr_items: list[dict[str, Any]],
    *,
    cand_key: str,
    gt_key: str,
    kind_lbl: str,
    use_state_context: bool,
    l2_state: float | None = None,
    ridge: float = 20.0,
) -> tuple[float, str, float]:
    """Selects `(l2_cv, bag_mode)` via strict 3-fold stream-grouped inner CV inside training fold."""
    inner_map = build_stratified_stream_folds(tr_items, n_folds=3)
    # Pre-fit inner fold probes once so inner grid search has zero probe leakage and runs fast
    inner_splits: list[tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray | None]]] = []
    for k in range(3):
        in_tr = [d for d in tr_items if inner_map[str(d["video_id"])] != k]
        in_va = [d for d in tr_items if inner_map[str(d["video_id"])] == k]
        if not in_tr or not in_va:
            continue
        inner_splits.append((in_tr, in_va, _fit_probes_for_split(in_tr, ridge=ridge)))

    best_score = 1e9
    best_cfg = (6.0, "unified")
    for bag_mode in INNER_BAG_MODES:
        for l2_val in INNER_L2_GRID:
            errs: list[float] = []
            for in_tr, in_va, in_probes in inner_splits:
                mdl = _fit_pb_on_items(
                    in_tr,
                    in_probes,
                    cand_key=cand_key,
                    gt_key=gt_key,
                    kind_lbl=kind_lbl,
                    use_state_context=use_state_context,
                    l2_cv=l2_val,
                    bag_mode=bag_mode,
                    l2_state=l2_state,
                )
                pr, _ = _predict_items(
                    in_va,
                    mdl,
                    in_probes,
                    cand_key=cand_key,
                    kind_lbl=kind_lbl,
                    use_state_context=use_state_context,
                )
                for d in in_va:
                    row = make_pair_row(
                        d["rec"],
                        int(d[gt_key][0]),
                        int(d[gt_key][1]),
                        *pr[str(d["match_id"])],
                    )
                    errs.append(float(row["err_best"]))
            mae = float(np.mean(errs)) if errs else 1e9
            if mae < best_score - 1e-9:
                best_score = mae
                best_cfg = (l2_val, bag_mode)
    return best_cfg[0], best_cfg[1], round(best_score, 4)


def run_cv_experiment(
    items: list[dict[str, Any]],
    fold_ids_by_match: dict[str, str],
    *,
    cand_key: str,
    gt_key: str,
    kind_lbl: str,
    use_state_context: bool,
    l2_cv: float | None = 12.0,
    l2_state: float | None = None,
    bag_mode: str = "unified",
    nested_tune: bool = False,
    ridge: float = 20.0,
    eval_subset_ids: set[str] | None = None,
    verdicts_by_match: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Runs leak-free OOF CV across `fold_ids_by_match` for one target dimension."""
    folds = sorted(set(fold_ids_by_match.values()))
    preds_by_id: dict[str, tuple[int, int]] = {}
    pmfs_by_id: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    chosen_per_fold: dict[str, dict[str, Any]] = {}

    for fid in folds:
        tr = [d for d in items if fold_ids_by_match[str(d["match_id"])] != fid]
        te = [d for d in items if fold_ids_by_match[str(d["match_id"])] == fid]
        if eval_subset_ids is not None:
            te_eval = [d for d in te if str(d["match_id"]) in eval_subset_ids]
            if not te_eval:
                continue
        else:
            te_eval = te

        # Assert strict fold isolation
        tr_vids = {str(d["video_id"]) for d in tr}
        te_vids = {str(d["video_id"]) for d in te_eval}
        assert not (tr_vids & te_vids), f"Stream leakage in fold {fid}!"

        probes = _fit_probes_for_split(tr, ridge=ridge)
        if nested_tune:
            sel_l2, sel_bm, in_mae = _select_nested_hparams(
                tr,
                cand_key=cand_key,
                gt_key=gt_key,
                kind_lbl=kind_lbl,
                use_state_context=use_state_context,
                l2_state=l2_state,
                ridge=ridge,
            )
            chosen_per_fold[fid] = {"l2_cv": sel_l2, "bag_mode": sel_bm, "inner_mae": in_mae}
        else:
            sel_l2 = float(l2_cv if l2_cv is not None else 12.0)
            sel_bm = bag_mode
            chosen_per_fold[fid] = {"l2_cv": sel_l2, "bag_mode": sel_bm}

        mdl = _fit_pb_on_items(
            tr,
            probes,
            cand_key=cand_key,
            gt_key=gt_key,
            kind_lbl=kind_lbl,
            use_state_context=use_state_context,
            l2_cv=sel_l2,
            bag_mode=sel_bm,
            l2_state=l2_state,
            verdicts_by_match=verdicts_by_match,
        )
        p_fold, m_fold = _predict_items(
            te_eval,
            mdl,
            probes,
            cand_key=cand_key,
            kind_lbl=kind_lbl,
            use_state_context=use_state_context,
            verdicts_by_match=verdicts_by_match,
        )
        preds_by_id.update(p_fold)
        pmfs_by_id.update(m_fold)

    scored_items = [d for d in items if str(d["match_id"]) in preds_by_id]
    rows = [
        make_pair_row(
            d["rec"],
            int(d[gt_key][0]),
            int(d[gt_key][1]),
            *preds_by_id[str(d["match_id"])],
        )
        for d in scored_items
    ]
    return {
        "metrics": evaluate_score_dimension(rows),
        "preds_by_id": preds_by_id,
        "pmfs_by_id": pmfs_by_id,
        "chosen_per_fold": chosen_per_fold,
    }


def compute_slice_breakdowns(
    items: list[dict[str, Any]],
    preds_by_id: dict[str, tuple[int, int]],
    gt_key: str,
) -> dict[str, dict[str, Any]]:
    """Computes MAE / Exact % / <=1 % across key Dec10_Data_Pin slices."""
    slices: dict[str, list[dict[str, Any]]] = {
        "all_410": items,
        "adult_master": [d for d in items if d["age_group"] == "adult_master"],
        "kids": [d for d in items if d["age_group"] == "kids"],
        "1080p": [d for d in items if d["resolution_tier"] == "1080p"],
        "720p": [d for d in items if d["resolution_tier"] == "720p"],
        "matside_low": [d for d in items if d["camera_angle_bucket"] == "matside_low"],
        "elevated_wide": [d for d in items if d["camera_angle_bucket"] == "elevated_wide"],
        "cal_v24_216": [d for d in items if d["legacy_split"] == "calibration_v24"],
        "train_v1_127": [d for d in items if d["legacy_split"] == "train_v1"],
        "heldout_v22_tc_67": [d for d in items if d["legacy_split"] == "heldout_v22"],
    }
    for fam in BROADCAST_FAMILIES:
        slices[f"fam_{fam}"] = [d for d in items if d["hud_template"] == fam]

    out: dict[str, dict[str, Any]] = {}
    for name, sub in slices.items():
        rows = [
            make_pair_row(
                d["rec"],
                int(d[gt_key][0]),
                int(d[gt_key][1]),
                *preds_by_id[str(d["match_id"])],
            )
            for d in sub
            if str(d["match_id"]) in preds_by_id
        ]
        m = evaluate_score_dimension(rows)
        # Strip nested by_family from slice summaries to keep JSON compact
        m.pop("by_family", None)
        out[name] = m
    return out


def _load_v62_points_shards(shards_dir: Path, match_ids: set[str]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    if not shards_dir.is_dir():
        return out
    for p in sorted(shards_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        mid = str(d.get("match_id") or "")
        if mid in match_ids:
            cp = d.get("cv_pts") or [0, 0]
            out[mid] = (int(cp[0]), int(cp[1]))
    return out


def _load_cached_d1_verdicts(cache_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], int]:
    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total = 0
    if not cache_dir.is_dir():
        return by_match, 0
    for p in sorted(cache_dir.glob("*.json")):
        v = json.loads(p.read_text(encoding="utf-8"))
        by_match[str(v["match_id"])].append(v)
        total += 1
    return by_match, total


def _fmt_row(label: str, s5: dict[str, Any], lofo: dict[str, Any]) -> str:
    return (
        f"| {label} | **{s5['mean_mae_best']:.4f}** | {s5['mean_mae_exact_side']:.4f} | "
        f"{s5['exact_match_pct']:.1f}% | {s5['le_1_pct']:.1f}% | "
        f"**{lofo['mean_mae_best']:.4f}** | {lofo['mean_mae_exact_side']:.4f} | "
        f"{lofo['exact_match_pct']:.1f}% | {lofo['le_1_pct']:.1f}% |"
    )


def render_markdown(rep: dict[str, Any]) -> str:
    ab = rep["ablations_410"]
    win_name = rep["selected_v7_config"]
    sl_adv_s5 = rep["v7_slices"]["stream5_adv"]
    sl_adv_lf = rep["v7_slices"]["lofo_adv"]
    sl_pen_s5 = rep["v7_slices"]["stream5_pen"]
    sl_pen_lf = rep["v7_slices"]["lofo_pen"]
    c216 = rep["cal_v24_216_comparison"]
    tb = rep["tiebreak_winner_eval"]

    lines = [
        "# RollMetrics DEC10 `v7` Adv/Pen & IBJJF Tie-Break Evaluation (`Dec10_Data_Pin` `train_cal`, `n=410`)",
        "",
        f"Generated UTC: `{rep['generated_utc']}`",
        "",
        "## Corpus & Zero-Leakage Audit (`$0.00` Gemini API Spend)",
        f"- **Dataset**: `Dec10_Data_Pin/matches_gold.jsonl`, strictly `split == 'train_cal'` (`{rep['corpus']['total_matches']}` Gold HD matches across `{rep['corpus']['unique_streams']}` unique streams and `4` broadcast families).",
        "- **Zero heldout access**: Asserted `0` matches with `split == 'heldout'` and `0` matches from the 6 locked heldout streams (`9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk, sbbnwGeUhfI, yKYIlLbQMvk`).",
        f"- **Feature caches**: `a518b42 + scaleaug` (`calibration_v24={rep['corpus']['legacy_counts']['calibration_v24']}`, `train_v1={rep['corpus']['legacy_counts']['train_v1']}`, `heldout_v22(train_cal)={rep['corpus']['legacy_counts']['heldout_v22']}`).",
        f"- **Blind state context (`cv_decision1_states.jsonl`)**: `{rep['corpus']['states_matched']}/{rep['corpus']['total_matches']}` matched; strictly filtered to blind CV keyframe reasons (`match_start`, `fx2_change_point`, `quiet_interval_fill`, `periodic`, `uniform`), excluding GT-sampled `pre_score`/`at_score` keyframes.",
        f"- **Selected frozen `v7` model**: `{win_name}` trained on all `410` `train_cal` matches (`{rep['artifact']['npz_path']}`).",
        "",
        "## 1. Advantages Ablations Across All `410` `train_cal` Matches (`$0.00` Pure-CV)",
        "",
        "| Ablation | 5-Fold Stream Best MAE | 5-Fold Exact-Side | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact-Side | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, lbl in (
        ("v2_48d_unified_fixed", "A1: `v2` Baseline (48-d, unified, L2=12)"),
        ("v2_48d_multidomain_fixed", "A2: `v2` Baseline (48-d, multi-domain, L2=12)"),
        ("v7_60d_uniform_l2_fixed", "A3: `v7` + Blind State/Context (60-d, uniform L2=12)"),
        ("v7_60d_block_l2_fixed", "A4: `v7` + Blind State/Context (60-d, block L2=6 / state L2=200)"),
        ("v7_60d_block_l2_nested", "A5: `v7` + Blind State/Context (60-d, block L2 nested / state L2=200)"),
        ("v2_48d_nested_tuned", "**A6: `v7` 48-d Core CV + Nested-CV Tuned L2/Bag**"),
    ):
        lines.append(_fmt_row(lbl, ab[k]["stream5"]["adv"], ab[k]["lofo"]["adv"]))

    lines += [
        "",
        "## 2. Penalties Ablations Across All `410` `train_cal` Matches (`$0.00` Pure-CV)",
        "",
        "| Ablation | 5-Fold Stream Best MAE | 5-Fold Exact-Side | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact-Side | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, lbl in (
        ("v2_48d_unified_fixed", "A1: `v2` Baseline (48-d, unified, L2=16)"),
        ("v2_48d_multidomain_fixed", "A2: `v2` Baseline (48-d, multi-domain, L2=16)"),
        ("v7_60d_uniform_l2_fixed", "A3: `v7` + Blind State/Context (60-d, uniform L2=16)"),
        ("v7_60d_block_l2_fixed", "A4: `v7` + Blind State/Context (60-d, block L2=6 / state L2=200)"),
        ("v7_60d_block_l2_nested", "A5: `v7` + Blind State/Context (60-d, block L2 nested / state L2=200)"),
        ("v2_48d_nested_tuned", "**A6: `v7` 48-d Core CV + Nested-CV Tuned L2/Bag**"),
    ):
        lines.append(_fmt_row(lbl, ab[k]["stream5"]["pen"], ab[k]["lofo"]["pen"]))

    lines += [
        "",
        f"## 3. Slice Breakdowns for Selected `v7` (`{win_name}`, `n=410`)",
        "",
        "### Advantages by Slice",
        "",
        "| Slice | n | 5-Fold Stream Best MAE | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    slice_order = (
        ("all_410", "**All `train_cal`**"),
        ("adult_master", "Adult / Master"),
        ("kids", "Kids"),
        ("1080p", "1080p HD"),
        ("720p", "720p HD"),
        ("matside_low", "Camera: `matside_low`"),
        ("elevated_wide", "Camera: `elevated_wide`"),
        ("fam_ibjjf_hud", "Family: `ibjjf_hud`"),
        ("fam_cbjj_hud", "Family: `cbjj_hud`"),
        ("fam_smoothcomp_sauevents", "Family: `smoothcomp_sauevents`"),
        ("fam_smoothcomp_pbjjf", "Family: `smoothcomp_pbjjf`"),
        ("cal_v24_216", "Pool: `calibration_v24` (216)"),
        ("train_v1_127", "Pool: `train_v1` (127)"),
        ("heldout_v22_tc_67", "Pool: `heldout_v22` train_cal (67)"),
    )
    for sk, slbl in slice_order:
        a5, al = sl_adv_s5[sk], sl_adv_lf[sk]
        lines.append(
            f"| {slbl} | {a5['n']} | **{a5['mean_mae_best']:.4f}** | {a5['exact_match_pct']:.1f}% | "
            f"{a5['le_1_pct']:.1f}% | **{al['mean_mae_best']:.4f}** | {al['exact_match_pct']:.1f}% | {al['le_1_pct']:.1f}% |"
        )

    lines += [
        "",
        "### Penalties by Slice",
        "",
        "| Slice | n | 5-Fold Stream Best MAE | 5-Fold Exact % | 5-Fold <=1 % | 4-Fold LOFO Best MAE | 4-Fold LOFO Exact % | 4-Fold LOFO <=1 % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sk, slbl in slice_order:
        p5, pl = sl_pen_s5[sk], sl_pen_lf[sk]
        lines.append(
            f"| {slbl} | {p5['n']} | **{p5['mean_mae_best']:.4f}** | {p5['exact_match_pct']:.1f}% | "
            f"{p5['le_1_pct']:.1f}% | **{pl['mean_mae_best']:.4f}** | {pl['exact_match_pct']:.1f}% | {pl['le_1_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 4. Apples-to-Apples `Cal v2.4 (216)` Comparison vs Prior Records",
        "",
        "| System (Cal v2.4, n=216) | Adv LOVO/Stream Best MAE | Adv LOFO Best MAE | Adv Exact % (LOVO/S5) | Pen LOVO/Stream Best MAE | Pen LOFO Best MAE | Pen Exact % (LOVO/S5) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    hyb_feat_tag = "60-d + blind state" if rep["final_hparams"]["use_state_context"] else "48-d core CV"
    for lbl, entry in (
        ("Prior `v2` Pure-CV (`09cb271`, `a518b42 + train_v1`, `$0`)", c216["prior_v2_pure_cv"]),
        ("Prior `v2` Hybrid Single (`09cb271`, `+ D1`)", c216["prior_v2_hybrid_single"]),
        ("Prior `v2` Hybrid Dual-Cache (`09cb271`, `+ D1`)", c216["prior_v2_hybrid_dual"]),
        ("**DEC10 `v7` Pure-CV (5-Fold Stream-CV / 4-Fold LOFO on 410, `$0`)**", c216["v7_pure_cv_from_410"]),
        ("**DEC10 `v7` Pure-CV (12-Fold LOVO / 4-Fold LOFO on 410, `$0`)**", c216["v7_pure_cv_lovo12"]),
        (f"**DEC10 `v7` Hybrid (`410 scaleaug {hyb_feat_tag} + 990 cached D1`, `$0` new API)**", c216["v7_hybrid_lovo12"]),
    ):
        if entry is None:
            continue
        lines.append(
            f"| {lbl} | **{entry['adv_lovo']['mean_mae_best']:.4f}** | **{entry['adv_lofo']['mean_mae_best']:.4f}** | "
            f"{entry['adv_lovo']['exact_match_pct']:.1f}% | **{entry['pen_lovo']['mean_mae_best']:.4f}** | "
            f"**{entry['pen_lofo']['mean_mae_best']:.4f}** | {entry['pen_lovo']['exact_match_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 5. IBJJF Tie-Break Winner Accuracy (`PTS -> ADV -> Fewer PEN`)",
        "",
        "| Evaluation Cohort & System | Non-Sub Score-Decided Exact / Best | Points-Tied All Exact / Best | Points-Tied Non-Sub Exact / Best | All Scoreboard-Leader Exact / Best |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for lbl, key in (
        ("410 `train_cal`: GT Points + `v7` Pure-CV OOF (5-Fold, Bayesian)", "all410_gt_pts_plus_v7_s5_prob"),
        ("410 `train_cal`: GT Points + `v7` Pure-CV OOF (4-Fold LOFO, Bayesian)", "all410_gt_pts_plus_v7_lofo_prob"),
        ("Cal 216: `v6.2` Pure-CV Points + `ADV=0, PEN=0` (LOVO)", "cal216_v62_pts_only_lovo"),
        ("Cal 216: `v6.2` Pure-CV Points + `v7` Pure-CV (LOVO, Bayesian)", "cal216_v62_plus_v7_pure_prob_lovo"),
        ("Cal 216: `v6.2` Pure-CV Points + `v7` Pure-CV (LOFO, Bayesian)", "cal216_v62_plus_v7_pure_prob_lofo"),
        ("Cal 216: Tier-4 `919239e` Points + `v7` Pure-CV (LOVO, Bayesian)", "cal216_t4_plus_v7_pure_prob_lovo"),
        ("Cal 216: Tier-4 `919239e` Points + `v7` Hybrid (LOVO, Bayesian)", "cal216_t4_plus_v7_hyb_prob_lovo"),
        ("Cal 216: Tier-4 `919239e` Points + `v7` Hybrid (LOFO, Bayesian)", "cal216_t4_plus_v7_hyb_prob_lofo"),
    ):
        w = tb.get(key)
        if not w:
            continue
        ns = w["non_sub_score_decided"]
        pt = w["points_tied_decided_all"]
        pt_ns = w["points_tied_decided_non_sub"]
        al = w["all_scoreboard_leader"]
        lines.append(
            f"| {lbl} | **{ns['exact_side_acc_pct']:.1f}%** / {ns['best_side_acc_pct']:.1f}% ({ns['exact_side_hits']}/{ns['n']}) | "
            f"**{pt['exact_side_acc_pct']:.1f}%** / {pt['best_side_acc_pct']:.1f}% ({pt['exact_side_hits']}/{pt['n']}) | "
            f"**{pt_ns['exact_side_acc_pct']:.1f}%** / {pt_ns['best_side_acc_pct']:.1f}% ({pt_ns['exact_side_hits']}/{pt_ns['n']}) | "
            f"**{al['exact_side_acc_pct']:.1f}%** / {al['best_side_acc_pct']:.1f}% ({al['exact_side_hits']}/{al['n']}) |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="DEC10 v7 Adv/Pen & IBJJF Tie-Break Evaluator (410 train_cal).")
    parser.add_argument("--gold-pin", type=Path, default=DEFAULT_GOLD_PIN)
    parser.add_argument("--states-jsonl", type=Path, default=DEFAULT_STATES_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.perf_counter()

    records = load_train_cal_records(args.gold_pin)
    allowed_ids = {str(r["match_id"]) for r in records}
    unique_streams = sorted({str(r["video_id"]) for r in records})
    logger.info("Loaded %d Dec10_Data_Pin train_cal matches across %d streams (0 heldout).", len(records), len(unique_streams))

    states_by_id = load_blind_states_for_ids(args.states_jsonl, allowed_ids)
    logger.info("Loaded %d/%d blind state records from %s", len(states_by_id), len(records), args.states_jsonl)

    items = load_dec10_train_cal_corpus(records, states_by_id, DEFAULT_SCALEAUG_CACHES)
    logger.info("Extracted & enriched %d bouts in %.1fs", len(items), time.perf_counter() - t0)

    # Build fold assignments
    stream_to_fold = build_stratified_stream_folds(items, n_folds=5)
    stream5_folds = {str(d["match_id"]): f"fold_{stream_to_fold[str(d['video_id'])]}" for d in items}
    lofo_folds = {str(d["match_id"]): str(d["hud_template"]) for d in items}

    # Log 5-fold balance
    fold_counts: dict[str, int] = defaultdict(int)
    fold_streams: dict[str, set[str]] = defaultdict(set)
    for d in items:
        fid = stream5_folds[str(d["match_id"])]
        fold_counts[fid] += 1
        fold_streams[fid].add(str(d["video_id"]))
    logger.info(
        "5-Fold Stream-CV balance: %s",
        {k: f"{fold_counts[k]} matches / {len(fold_streams[k])} streams" for k in sorted(fold_counts)},
    )

    # Run all 6 clean ablations across 410 matches (both 5-Fold Stream-CV and 4-Fold LOFO)
    ablation_specs: list[tuple[str, bool, float, float, float | None, str, bool]] = [
        ("v2_48d_unified_fixed", False, 12.0, 16.0, None, "unified", False),
        ("v2_48d_multidomain_fixed", False, 12.0, 16.0, None, "multi_domain_w075", False),
        ("v7_60d_uniform_l2_fixed", True, 12.0, 16.0, None, "unified", False),
        ("v7_60d_block_l2_fixed", True, 6.0, 6.0, 200.0, "unified", False),
        ("v7_60d_block_l2_nested", True, 6.0, 6.0, 200.0, "unified", True),
        ("v2_48d_nested_tuned", False, 6.0, 6.0, None, "unified", True),
    ]

    ablations_410: dict[str, Any] = {}
    ablation_runs: dict[str, dict[str, Any]] = {}

    for name, use_sc, l2_adv, l2_pen, l2_st, bmode, do_nested in ablation_specs:
        ta = time.perf_counter()
        s5_adv = run_cv_experiment(
            items,
            stream5_folds,
            cand_key="adv_cands",
            gt_key="gt_adv",
            kind_lbl="advantage",
            use_state_context=use_sc,
            l2_cv=l2_adv,
            l2_state=l2_st,
            bag_mode=bmode,
            nested_tune=do_nested,
        )
        s5_pen = run_cv_experiment(
            items,
            stream5_folds,
            cand_key="pen_cands",
            gt_key="gt_pen",
            kind_lbl="penalty",
            use_state_context=use_sc,
            l2_cv=l2_pen,
            l2_state=l2_st,
            bag_mode=bmode,
            nested_tune=do_nested,
        )
        lf_adv = run_cv_experiment(
            items,
            lofo_folds,
            cand_key="adv_cands",
            gt_key="gt_adv",
            kind_lbl="advantage",
            use_state_context=use_sc,
            l2_cv=l2_adv,
            l2_state=l2_st,
            bag_mode=bmode,
            nested_tune=do_nested,
        )
        lf_pen = run_cv_experiment(
            items,
            lofo_folds,
            cand_key="pen_cands",
            gt_key="gt_pen",
            kind_lbl="penalty",
            use_state_context=use_sc,
            l2_cv=l2_pen,
            l2_state=l2_st,
            bag_mode=bmode,
            nested_tune=do_nested,
        )
        ablation_runs[name] = {
            "s5_adv": s5_adv,
            "s5_pen": s5_pen,
            "lf_adv": lf_adv,
            "lf_pen": lf_pen,
            "use_state_context": use_sc,
            "nested_tune": do_nested,
            "l2_adv": l2_adv,
            "l2_pen": l2_pen,
            "l2_state": l2_st,
            "bag_mode": bmode,
        }
        ablations_410[name] = {
            "use_state_context": use_sc,
            "nested_tune": do_nested,
            "l2_state": l2_st,
            "stream5": {
                "adv": s5_adv["metrics"],
                "pen": s5_pen["metrics"],
                "chosen_adv": s5_adv["chosen_per_fold"],
                "chosen_pen": s5_pen["chosen_per_fold"],
            },
            "lofo": {
                "adv": lf_adv["metrics"],
                "pen": lf_pen["metrics"],
                "chosen_adv": lf_adv["chosen_per_fold"],
                "chosen_pen": lf_pen["chosen_per_fold"],
            },
        }
        logger.info(
            "[%s] (%.1fs) Stream-5 Adv=%.4f Pen=%.4f | LOFO-4 Adv=%.4f Pen=%.4f",
            name,
            time.perf_counter() - ta,
            s5_adv["metrics"]["mean_mae_best"],
            s5_pen["metrics"]["mean_mae_best"],
            lf_adv["metrics"]["mean_mae_best"],
            lf_pen["metrics"]["mean_mae_best"],
        )

    # Select winning v7 configuration strictly from 410-match OOF (average of Stream-5 & LOFO Adv + Pen MAE)
    def _rank_key(name: str) -> float:
        r = ablations_410[name]
        return (
            r["stream5"]["adv"]["mean_mae_best"]
            + r["lofo"]["adv"]["mean_mae_best"]
            + r["stream5"]["pen"]["mean_mae_best"]
            + r["lofo"]["pen"]["mean_mae_best"]
        )

    selected_name = min(ablations_410.keys(), key=_rank_key)
    sel_run = ablation_runs[selected_name]
    sel_use_sc = bool(sel_run["use_state_context"])
    logger.info("Selected winning v7 Pure-CV configuration strictly on train_cal OOF: %s", selected_name)

    # Compute full slice breakdowns for selected v7
    v7_slices = {
        "stream5_adv": compute_slice_breakdowns(items, sel_run["s5_adv"]["preds_by_id"], "gt_adv"),
        "lofo_adv": compute_slice_breakdowns(items, sel_run["lf_adv"]["preds_by_id"], "gt_adv"),
        "stream5_pen": compute_slice_breakdowns(items, sel_run["s5_pen"]["preds_by_id"], "gt_pen"),
        "lofo_pen": compute_slice_breakdowns(items, sel_run["lf_pen"]["preds_by_id"], "gt_pen"),
    }

    # Apples-to-apples Cal v2.4 (216) comparison: 12-Fold LOVO & 4-Fold LOFO (Pure-CV and +990 cached D1)
    cal216_items = [d for d in items if d["legacy_split"] == "calibration_v24"]
    cal216_ids = {str(d["match_id"]) for d in cal216_items}
    assert len(cal216_ids) == 216
    lovo12_folds = {str(d["match_id"]): str(d["video_id"]) for d in items}
    verdicts_by_match, n_d1_cached = _load_cached_d1_verdicts(DEFAULT_ADV_PEN_D1_CACHE)

    # Derive canonical L2 / bag_mode from selected config for Cal 216 LOVO-12 & final 410 model
    def _consensus_hparam(chosen_map: dict[str, dict[str, Any]], key: str, default: Any) -> Any:
        vals = [v.get(key) for v in chosen_map.values() if key in v]
        if not vals:
            return default
        if isinstance(vals[0], (int, float)):
            return float(np.median(vals))
        return max(set(vals), key=vals.count)

    final_adv_l2 = float(_consensus_hparam(sel_run["s5_adv"]["chosen_per_fold"], "l2_cv", sel_run["l2_adv"]))
    final_adv_bm = str(_consensus_hparam(sel_run["s5_adv"]["chosen_per_fold"], "bag_mode", sel_run["bag_mode"]))
    final_pen_l2 = float(_consensus_hparam(sel_run["s5_pen"]["chosen_per_fold"], "l2_cv", sel_run["l2_pen"]))
    final_pen_bm = str(_consensus_hparam(sel_run["s5_pen"]["chosen_per_fold"], "bag_mode", sel_run["bag_mode"]))
    final_l2_st = sel_run.get("l2_state")

    c216_pure_lovo_adv = run_cv_experiment(
        items, lovo12_folds, cand_key="adv_cands", gt_key="gt_adv", kind_lbl="advantage",
        use_state_context=sel_use_sc, l2_cv=final_adv_l2, l2_state=final_l2_st, bag_mode=final_adv_bm, eval_subset_ids=cal216_ids,
    )
    c216_pure_lofo_adv = run_cv_experiment(
        items, lofo_folds, cand_key="adv_cands", gt_key="gt_adv", kind_lbl="advantage",
        use_state_context=sel_use_sc, l2_cv=final_adv_l2, l2_state=final_l2_st, bag_mode=final_adv_bm, eval_subset_ids=cal216_ids,
    )
    c216_pure_lovo_pen = run_cv_experiment(
        items, lovo12_folds, cand_key="pen_cands", gt_key="gt_pen", kind_lbl="penalty",
        use_state_context=sel_use_sc, l2_cv=final_pen_l2, l2_state=final_l2_st, bag_mode=final_pen_bm, eval_subset_ids=cal216_ids,
    )
    c216_pure_lofo_pen = run_cv_experiment(
        items, lofo_folds, cand_key="pen_cands", gt_key="gt_pen", kind_lbl="penalty",
        use_state_context=sel_use_sc, l2_cv=final_pen_l2, l2_state=final_l2_st, bag_mode=final_pen_bm, eval_subset_ids=cal216_ids,
    )

    c216_hyb_lovo_adv = run_cv_experiment(
        items, lovo12_folds, cand_key="adv_cands", gt_key="gt_adv", kind_lbl="advantage",
        use_state_context=sel_use_sc, l2_cv=14.0, bag_mode="multi_domain_w075",
        eval_subset_ids=cal216_ids, verdicts_by_match=verdicts_by_match,
    )
    c216_hyb_lofo_adv = run_cv_experiment(
        items, lofo_folds, cand_key="adv_cands", gt_key="gt_adv", kind_lbl="advantage",
        use_state_context=sel_use_sc, l2_cv=14.0, bag_mode="multi_domain_w075",
        eval_subset_ids=cal216_ids, verdicts_by_match=verdicts_by_match,
    )
    c216_hyb_lovo_pen = run_cv_experiment(
        items, lovo12_folds, cand_key="pen_cands", gt_key="gt_pen", kind_lbl="penalty",
        use_state_context=sel_use_sc, l2_cv=18.0, bag_mode="multi_domain_w075",
        eval_subset_ids=cal216_ids, verdicts_by_match=verdicts_by_match,
    )
    c216_hyb_lofo_pen = run_cv_experiment(
        items, lofo_folds, cand_key="pen_cands", gt_key="gt_pen", kind_lbl="penalty",
        use_state_context=sel_use_sc, l2_cv=18.0, bag_mode="multi_domain_w075",
        eval_subset_ids=cal216_ids, verdicts_by_match=verdicts_by_match,
    )

    prior_v2 = json.loads(DEFAULT_V2_REPORT_JSON.read_text(encoding="utf-8")) if DEFAULT_V2_REPORT_JSON.is_file() else None
    cal_v24_216_comparison: dict[str, Any] = {
        "prior_v2_pure_cv": (
            {
                "adv_lovo": prior_v2["ablations"]["a5_train_pure_cv"]["lovo"]["adv"],
                "adv_lofo": prior_v2["ablations"]["a5_train_pure_cv"]["lofo"]["adv"],
                "pen_lovo": prior_v2["ablations"]["a5_train_pure_cv"]["lovo"]["pen"],
                "pen_lofo": prior_v2["ablations"]["a5_train_pure_cv"]["lofo"]["pen"],
            }
            if prior_v2
            else None
        ),
        "prior_v2_hybrid_single": (
            {
                "adv_lovo": prior_v2["ablations"]["a5_train_hybrid"]["lovo"]["adv"],
                "adv_lofo": prior_v2["ablations"]["a5_train_hybrid"]["lofo"]["adv"],
                "pen_lovo": prior_v2["ablations"]["a5_train_hybrid"]["lovo"]["pen"],
                "pen_lofo": prior_v2["ablations"]["a5_train_hybrid"]["lofo"]["pen"],
            }
            if prior_v2
            else None
        ),
        "prior_v2_hybrid_dual": (
            {
                "adv_lovo": prior_v2["ablations"]["dual_train_hybrid"]["lovo"]["adv"],
                "adv_lofo": prior_v2["ablations"]["dual_train_hybrid"]["lofo"]["adv"],
                "pen_lovo": prior_v2["ablations"]["dual_train_hybrid"]["lovo"]["pen"],
                "pen_lofo": prior_v2["ablations"]["dual_train_hybrid"]["lofo"]["pen"],
            }
            if prior_v2
            else None
        ),
        "v7_pure_cv_from_410": {
            "adv_lovo": v7_slices["stream5_adv"]["cal_v24_216"],
            "adv_lofo": v7_slices["lofo_adv"]["cal_v24_216"],
            "pen_lovo": v7_slices["stream5_pen"]["cal_v24_216"],
            "pen_lofo": v7_slices["lofo_pen"]["cal_v24_216"],
        },
        "v7_pure_cv_lovo12": {
            "adv_lovo": c216_pure_lovo_adv["metrics"],
            "adv_lofo": c216_pure_lofo_adv["metrics"],
            "pen_lovo": c216_pure_lovo_pen["metrics"],
            "pen_lofo": c216_pure_lofo_pen["metrics"],
        },
        "v7_hybrid_lovo12": {
            "adv_lovo": c216_hyb_lovo_adv["metrics"],
            "adv_lofo": c216_hyb_lofo_adv["metrics"],
            "pen_lovo": c216_hyb_lovo_pen["metrics"],
            "pen_lofo": c216_hyb_lofo_pen["metrics"],
            "cached_d1_bursts": n_d1_cached,
        },
    }

    # IBJJF Tie-Break Winner Evaluation (410-match GT-pts tie-break + Cal 216 with v6.2 & Tier-4 points)
    gt_pts_410 = {str(d["match_id"]): d["gt_pts"] for d in items}
    v62_lovo_pts = _load_v62_points_shards(DEFAULT_V62_SHARDS_LOVO, cal216_ids)
    v62_lofo_pts = _load_v62_points_shards(DEFAULT_V62_SHARDS_LOFO, cal216_ids)
    cal216_recs = [d["rec"] for d in cal216_items]
    zeros_216 = {mid: (0, 0) for mid in cal216_ids}

    tiebreak_winner_eval: dict[str, Any] = {
        "all410_gt_pts_plus_v7_s5_int": evaluate_ibjjf_tiebreak_winners(
            records, gt_pts_410, sel_run["s5_adv"]["preds_by_id"], sel_run["s5_pen"]["preds_by_id"]
        ),
        "all410_gt_pts_plus_v7_s5_prob": evaluate_ibjjf_tiebreak_winners(
            records,
            gt_pts_410,
            sel_run["s5_adv"]["preds_by_id"],
            sel_run["s5_pen"]["preds_by_id"],
            adv_pmfs_by_id=sel_run["s5_adv"]["pmfs_by_id"],
            pen_pmfs_by_id=sel_run["s5_pen"]["pmfs_by_id"],
        ),
        "all410_gt_pts_plus_v7_lofo_prob": evaluate_ibjjf_tiebreak_winners(
            records,
            gt_pts_410,
            sel_run["lf_adv"]["preds_by_id"],
            sel_run["lf_pen"]["preds_by_id"],
            adv_pmfs_by_id=sel_run["lf_adv"]["pmfs_by_id"],
            pen_pmfs_by_id=sel_run["lf_pen"]["pmfs_by_id"],
        ),
    }
    if len(v62_lovo_pts) == 216 and len(v62_lofo_pts) == 216:
        tiebreak_winner_eval["cal216_v62_pts_only_lovo"] = evaluate_ibjjf_tiebreak_winners(
            cal216_recs, v62_lovo_pts, zeros_216, zeros_216
        )
        tiebreak_winner_eval["cal216_v62_plus_v7_pure_prob_lovo"] = evaluate_ibjjf_tiebreak_winners(
            cal216_recs,
            v62_lovo_pts,
            c216_pure_lovo_adv["preds_by_id"],
            c216_pure_lovo_pen["preds_by_id"],
            adv_pmfs_by_id=c216_pure_lovo_adv["pmfs_by_id"],
            pen_pmfs_by_id=c216_pure_lovo_pen["pmfs_by_id"],
        )
        tiebreak_winner_eval["cal216_v62_plus_v7_pure_prob_lofo"] = evaluate_ibjjf_tiebreak_winners(
            cal216_recs,
            v62_lofo_pts,
            c216_pure_lofo_adv["preds_by_id"],
            c216_pure_lofo_pen["preds_by_id"],
            adv_pmfs_by_id=c216_pure_lofo_adv["pmfs_by_id"],
            pen_pmfs_by_id=c216_pure_lofo_pen["pmfs_by_id"],
        )

    # Reconstruct Tier-4 919239e Points on Cal v2.4 (216) for apples-to-apples comparison
    if DEFAULT_CAL_DATASET.is_file():
        legacy_cal_recs = load_clean_v24_calibration_records(DEFAULT_CAL_DATASET)
        t4_lovo_pts, t4_lofo_pts, _t4_lovo_m, _t4_lofo_m = _reconstruct_tier4_points(legacy_cal_recs)
        tiebreak_winner_eval["cal216_t4_plus_v7_pure_prob_lovo"] = evaluate_ibjjf_tiebreak_winners(
            legacy_cal_recs,
            t4_lovo_pts,
            c216_pure_lovo_adv["preds_by_id"],
            c216_pure_lovo_pen["preds_by_id"],
            adv_pmfs_by_id=c216_pure_lovo_adv["pmfs_by_id"],
            pen_pmfs_by_id=c216_pure_lovo_pen["pmfs_by_id"],
        )
        tiebreak_winner_eval["cal216_t4_plus_v7_hyb_prob_lovo"] = evaluate_ibjjf_tiebreak_winners(
            legacy_cal_recs,
            t4_lovo_pts,
            c216_hyb_lovo_adv["preds_by_id"],
            c216_hyb_lovo_pen["preds_by_id"],
            adv_pmfs_by_id=c216_hyb_lovo_adv["pmfs_by_id"],
            pen_pmfs_by_id=c216_hyb_lovo_pen["pmfs_by_id"],
        )
        tiebreak_winner_eval["cal216_t4_plus_v7_hyb_prob_lofo"] = evaluate_ibjjf_tiebreak_winners(
            legacy_cal_recs,
            t4_lofo_pts,
            c216_hyb_lofo_adv["preds_by_id"],
            c216_hyb_lofo_pen["preds_by_id"],
            adv_pmfs_by_id=c216_hyb_lofo_adv["pmfs_by_id"],
            pen_pmfs_by_id=c216_hyb_lofo_pen["pmfs_by_id"],
        )

    # Train final frozen v7 Pure-CV artifact on ALL 410 train_cal matches (ZERO heldout!)
    assert_no_dec10_heldout_leakage([d["rec"] for d in items])
    full_probes = _fit_probes_for_split(items, ridge=20.0)
    full_adv_model = _fit_pb_on_items(
        items,
        full_probes,
        cand_key="adv_cands",
        gt_key="gt_adv",
        kind_lbl="advantage",
        use_state_context=sel_use_sc,
        l2_cv=final_adv_l2,
        l2_state=final_l2_st,
        bag_mode=final_adv_bm,
    )
    full_pen_model = _fit_pb_on_items(
        items,
        full_probes,
        cand_key="pen_cands",
        gt_key="gt_pen",
        kind_lbl="penalty",
        use_state_context=sel_use_sc,
        l2_cv=final_pen_l2,
        l2_state=final_l2_st,
        bag_mode=final_pen_bm,
    )
    artifact = V7AdvPenModelArtifact(
        adv_model=full_adv_model,
        pen_model=full_pen_model,
        probes=full_probes,
        use_state_context=sel_use_sc,
        metadata={
            "generated_utc": datetime.now(UTC).isoformat(),
            "trained_on": "Dec10_Data_Pin_train_cal_410",
            "n_matches": len(items),
            "n_streams": len(unique_streams),
            "zero_heldout_verified": True,
            "selected_config": selected_name,
            "adv_l2_cv": final_adv_l2,
            "adv_bag_mode": final_adv_bm,
            "pen_l2_cv": final_pen_l2,
            "pen_bag_mode": final_pen_bm,
            "l2_state": final_l2_st,
            "stream5_adv_mae_best": ablations_410[selected_name]["stream5"]["adv"]["mean_mae_best"],
            "lofo_adv_mae_best": ablations_410[selected_name]["lofo"]["adv"]["mean_mae_best"],
            "stream5_pen_mae_best": ablations_410[selected_name]["stream5"]["pen"]["mean_mae_best"],
            "lofo_pen_mae_best": ablations_410[selected_name]["lofo"]["pen"]["mean_mae_best"],
        },
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = save_v7_model_artifact(args.out_dir / "model_v7_train_cal_410.npz", artifact)

    # Round-trip verification on first item
    reloaded = load_v7_model_artifact(npz_path)
    p0 = predict_match_v7(artifact, items[0]["adv_cands"], items[0]["pen_cands"], state_context=items[0]["state_ctx"])
    p1 = predict_match_v7(reloaded, items[0]["adv_cands"], items[0]["pen_cands"], state_context=items[0]["state_ctx"])
    assert p0[0] == p1[0] and p0[1] == p1[1], "Artifact round-trip mismatch!"

    # Save full 410-match OOF predictions (for downstream v7 unified PTS+ADV+PEN tie-break scoring)
    oof_rows: list[dict[str, Any]] = []
    for d in items:
        mid = str(d["match_id"])
        rec = d["rec"]
        oof_rows.append(
            {
                "match_id": mid,
                "video_id": str(d["video_id"]),
                "hud_template": str(d["hud_template"]),
                "legacy_split": str(d["legacy_split"]),
                "age_group": str(d["age_group"]),
                "resolution_tier": str(d["resolution_tier"]),
                "camera_angle_bucket": str(d["camera_angle_bucket"]),
                "stream5_fold": stream5_folds[mid],
                "gt_pts": list(d["gt_pts"]),
                "gt_adv": list(d["gt_adv"]),
                "gt_pen": list(d["gt_pen"]),
                "end_method": str(rec.get("end_method") or ""),
                "winner_side": str(rec.get("winner_side") or ""),
                "stream5_pred_adv": list(sel_run["s5_adv"]["preds_by_id"][mid]),
                "stream5_pred_pen": list(sel_run["s5_pen"]["preds_by_id"][mid]),
                "stream5_pmf_adv_a": [round(float(x), 6) for x in sel_run["s5_adv"]["pmfs_by_id"][mid][0]],
                "stream5_pmf_adv_b": [round(float(x), 6) for x in sel_run["s5_adv"]["pmfs_by_id"][mid][1]],
                "stream5_pmf_pen_a": [round(float(x), 6) for x in sel_run["s5_pen"]["pmfs_by_id"][mid][0]],
                "stream5_pmf_pen_b": [round(float(x), 6) for x in sel_run["s5_pen"]["pmfs_by_id"][mid][1]],
                "lofo_pred_adv": list(sel_run["lf_adv"]["preds_by_id"][mid]),
                "lofo_pred_pen": list(sel_run["lf_pen"]["preds_by_id"][mid]),
                "lofo_pmf_adv_a": [round(float(x), 6) for x in sel_run["lf_adv"]["pmfs_by_id"][mid][0]],
                "lofo_pmf_adv_b": [round(float(x), 6) for x in sel_run["lf_adv"]["pmfs_by_id"][mid][1]],
                "lofo_pmf_pen_a": [round(float(x), 6) for x in sel_run["lf_pen"]["pmfs_by_id"][mid][0]],
                "lofo_pmf_pen_b": [round(float(x), 6) for x in sel_run["lf_pen"]["pmfs_by_id"][mid][1]],
            }
        )

    oof_payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "selected_v7_config": selected_name,
        "n_matches": len(oof_rows),
        "n_streams": len(unique_streams),
        "zero_heldout_verified": True,
        "matches": oof_rows,
    }
    oof_path = args.out_dir / "oof_train_cal_410.json"
    _atomic_write_json(oof_path, oof_payload)

    legacy_counts = {
        k: sum(1 for d in items if d["legacy_split"] == k)
        for k in ("calibration_v24", "train_v1", "heldout_v22")
    }
    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "api_cost_usd": 0.0,
        "corpus": {
            "total_matches": len(items),
            "unique_streams": len(unique_streams),
            "legacy_counts": legacy_counts,
            "states_matched": len(states_by_id),
            "zero_heldout_verified": True,
            "fold_counts": dict(sorted(fold_counts.items())),
        },
        "selected_v7_config": selected_name,
        "final_hparams": {
            "use_state_context": sel_use_sc,
            "adv_l2_cv": final_adv_l2,
            "adv_bag_mode": final_adv_bm,
            "pen_l2_cv": final_pen_l2,
            "pen_bag_mode": final_pen_bm,
            "l2_state": final_l2_st,
        },
        "artifact": {
            "npz_path": str(npz_path.relative_to(REPO_ROOT)),
            "meta_path": str(meta_path.relative_to(REPO_ROOT)),
            "oof_path": str(oof_path.relative_to(REPO_ROOT)),
        },
        "ablations_410": ablations_410,
        "v7_slices": v7_slices,
        "cal_v24_216_comparison": cal_v24_216_comparison,
        "tiebreak_winner_eval": tiebreak_winner_eval,
    }
    eval_json = args.out_dir / "eval.json"
    eval_md = args.out_dir / "eval.md"
    _atomic_write_json(eval_json, report)
    eval_md.write_text(render_markdown(report), encoding="utf-8")

    logger.info("Wrote %s, %s, %s, %s in %.1fs", eval_json, eval_md, oof_path, npz_path, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
