#!/usr/bin/env python3
"""Track B: Complete IBJJF PTS / ADV / PEN + Tie-Break Winner Benchmark & gemini-decision-1 Verifier.

Zero-leakage, calibration-only evaluation across all 216 Clean v2.4 calibration matches:
  1. Pure-CV ($0.00/match) Advantage & Penalty Poisson-Binomial + Bayes-L1 decoder,
     fit strictly inside 12-Fold LOVO (`video_id`) AND 4-Fold LOFO (`hud_template`).
  2. Targeted `gemini-decision-1` (`v1beta`, 0 output tokens, max_budget_usd=0.75) verifier
     over verified masked GCS MP4s (`leakage_check_passed == True`, audio stripped `-an`),
     sending both a 5-frame zoomed referee hand/forearm strip and a 6-second masked clip,
     caching verdicts atomically under `benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/adv_pen_d1/`,
     and deleting temp MP4s immediately in `finally:`.
  3. Unified Complete IBJJF PTS / ADV / PEN + Deterministic Tie-Break Winner Scorecard
     combining `3ed3e3c` Points (`0.6644` LOVO / `0.6759` LOFO) with Pure-CV and
     Decision-1 Hybrid Advantage & Penalty predictions.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.config import get_settings
from rollmetrics.video.adv_pen_scorer import (
    AdvPenCandidate,
    PoissonBinomialCountModel,
    VerificationBurst,
    apply_ibjjf_penalty_cascade,
    build_hybrid_episode_features,
    call_decision1_adv_pen_burst,
    cut_masked_adv_pen_clip_mp4,
    decode_bayes_l1_count,
    evaluate_ibjjf_tiebreak_winners,
    evaluate_score_dimension,
    extract_adv_pen_candidates,
    extract_ref_hand_strip_jpeg,
    make_pair_row,
    match_verdict_to_candidate,
    select_verification_bursts,
)
from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    BudgetExceededError,
    BudgetGuard,
    Decision1VetoConfig,
    EventArbitrationConfig,
    apply_decision1_dispute_veto,
    apply_whole_match_ibjjf_state_constraints,
    arbitrate_v5_and_neon_events,
    assert_masked_calibration_record,
    collect_disputed_events_for_decision1,
    compute_match_score_metrics,
    download_masked_gcs_video,
    load_clean_v24_calibration_records,
    load_cv_evidence,
    load_soft_ibjjf_trajectory,
)
from rollmetrics.video.feature_cache import BoutFeatures

logger = logging.getLogger(__name__)

DEFAULT_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
)
DEFAULT_V5_SHARDS = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/v5_overnight_pure_cv/shards"
DEFAULT_FX2 = REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps"
DEFAULT_NEON_CACHE = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/mode_b"
DEFAULT_PTS_D1_CACHE = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/decision1_disputes"
)
DEFAULT_PTS_VETO_JSON = (
    REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/decision1_veto_eval.json"
)
DEFAULT_D1_CACHE = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/cache/adv_pen_d1"
DEFAULT_OUT_PREFIX = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_cv_neon_v24/adv_pen_eval"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _find_fx2_npz(fx2_dir: Path, match_id: str, mask_version: str) -> Path:
    alt = "v1" if mask_version == "v2" else "v2"
    for mv in (mask_version, alt):
        p = fx2_dir / f"hudmask_{mv}" / match_id / "features.npz"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing fx2 features.npz for {match_id}")


def _load_d1_cache(cache_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not cache_dir.is_dir():
        return out
    for p in sorted(cache_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("burst_key"):
                out[str(d["burst_key"])] = d
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Skipping corrupt adv_pen_d1 cache %s: %s", p.name, exc)
    return out


def collect_adv_pen_d1_verdicts(
    records: list[dict[str, Any]],
    bursts_by_match: dict[str, list[VerificationBurst]],
    cache_dir: Path,
    *,
    max_budget_usd: float = 0.75,
    concurrency: int = 8,
    skip_api: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Downloads each required masked GCS MP4 once, runs gemini-decision-1 on its bursts, and cleans up."""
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
    pending_matches: list[tuple[str, list[VerificationBurst]]] = []
    for mid, blist in sorted(bursts_by_match.items()):
        missing = [b for b in blist if b.burst_key not in cached]
        if missing:
            pending_matches.append((mid, missing))

    logger.info(
        "Adv/Pen Decision-1 collection: %d cached, %d pending matches (%d bursts), prior_spend=$%.4f/$%.2f",
        len(cached),
        len(pending_matches),
        sum(len(v) for _, v in pending_matches),
        guard.spent_conservative_usd,
        guard.max_budget_usd,
    )

    if skip_api or not pending_matches:
        return cached, guard.snapshot()

    from google import genai

    cfg = get_settings()
    api_key = (cfg.gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("ROLLMETRICS_GEMINI_API_KEY / GEMINI_API_KEY is missing.")

    def _process_match(mid: str, missing_bursts: list[VerificationBurst]) -> list[dict[str, Any]]:
        rec = rec_by_id[mid]
        safe_uri = assert_masked_calibration_record(rec)
        guard.check_can_spend(reserve_usd=0.002 * len(missing_bursts))
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        results_m: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix=f"rm_ap_{mid[:14]}_") as tmp_str:
            local_mp4 = Path(tmp_str) / "masked.mp4"
            try:
                download_masked_gcs_video(safe_uri, local_mp4)
                for b in missing_bursts:
                    guard.check_can_spend(reserve_usd=0.002)
                    strip_b, n_f = extract_ref_hand_strip_jpeg(local_mp4, b)
                    clip_b, t0, cdur = cut_masked_adv_pen_clip_mp4(local_mp4, b.t_mid)
                    verdict = call_decision1_adv_pen_burst(
                        client,
                        b,
                        clip_mp4_bytes=clip_b,
                        t0=t0,
                        clip_dur=cdur,
                        hand_strip_jpeg=strip_b,
                        n_strip_frames=n_f,
                        budget_guard=guard,
                    )
                    _atomic_write_json(cache_dir / f"{b.burst_key}.json", verdict)
                    results_m.append(verdict)
            finally:
                with contextlib.suppress(OSError):
                    if local_mp4.exists():
                        local_mp4.unlink()
        return results_m

    done_matches = 0
    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as ex:
        futs = {ex.submit(_process_match, mid, blist): mid for mid, blist in pending_matches}
        for fut in as_completed(futs):
            mid = futs[fut]
            try:
                for v in fut.result():
                    cached[str(v["burst_key"])] = v
                done_matches += 1
                if done_matches % 20 == 0 or done_matches == len(pending_matches):
                    logger.info(
                        "Progress: %d/%d matches done | total_calls=%d | spent=$%.4f/$%.2f",
                        done_matches,
                        len(pending_matches),
                        guard.call_count,
                        guard.spent_conservative_usd,
                        guard.max_budget_usd,
                    )
            except BudgetExceededError as exc:
                logger.error("Decision-1 budget cap reached at %s: %s", mid, exc)
                break
            except Exception:
                logger.exception("Decision-1 match failed for %s", mid)

    return cached, guard.snapshot()


def _reconstruct_3ed3e3c_points_predictions(
    records: list[dict[str, Any]],
    v5_shards_dir: Path,
    fx2_dir: Path,
    neon_cache_dir: Path,
    pts_d1_cache_dir: Path,
    pts_veto_json: Path,
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    """Reconstructs exact v5, 3ed3e3c LOVO (0.6644), and 3ed3e3c LOFO (0.6759) Points predictions from cache."""
    veto_meta = json.loads(pts_veto_json.read_text(encoding="utf-8"))
    lovo_fold_cfgs = veto_meta["lovo_12fold"]["fold_configs"]
    lofo_fold_cfgs = veto_meta["lofo_4fold"]["fold_configs"]

    pts_d1_cache: dict[str, dict[str, Any]] = {}
    if pts_d1_cache_dir.is_dir():
        for p in pts_d1_cache_dir.glob("*.json"):
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("dispute_key"):
                pts_d1_cache[str(d["dispute_key"])] = d

    arb_cfg = EventArbitrationConfig()
    v5_pts: dict[str, tuple[int, int]] = {}
    lovo_pts: dict[str, tuple[int, int]] = {}
    lofo_pts: dict[str, tuple[int, int]] = {}

    for rec in records:
        mid = str(rec["match_id"])
        cv_ev = load_cv_evidence(rec, v5_shards_dir, fx2_dir)
        v5_pts[mid] = (int(cv_ev.cv_pts_a), int(cv_ev.cv_pts_b))

        neon_path = neon_cache_dir / f"{mid}.json"
        raw_parsed = json.loads(neon_path.read_text(encoding="utf-8")).get("raw_parsed") or {}
        _, arb_events, _ = arbitrate_v5_and_neon_events(cv_ev, raw_parsed, config=arb_cfg)
        sg = load_soft_ibjjf_trajectory(rec, fx2_dir)
        _, sg_events, _ = apply_whole_match_ibjjf_state_constraints(arb_events, cv_ev, sg)
        disps = collect_disputed_events_for_decision1(cv_ev, sg_events, include_agreed_val_disagree=True)
        v5_tot = int(cv_ev.cv_pts_a) + int(cv_ev.cv_pts_b)

        for target_dict, fold_cfgs, gkey in (
            (lovo_pts, lovo_fold_cfgs, "video_id"),
            (lofo_pts, lofo_fold_cfgs, "hud_template"),
        ):
            fc = fold_cfgs[str(rec[gkey])]
            d1_cfg = Decision1VetoConfig(
                neon_only_min_ref_p=float(fc["neon_only_min_ref_p"]),
                neon_only_max_p0=1.01,
                neon_only_max_v5_tot=int(fc["neon_only_max_v5_tot"]),
                neon_only_max_neon_conf=float(fc["neon_only_max_neon_conf"]),
                resignal_veto_p=float(fc["resignal_veto_p"]),
                val_override_min_p=float(fc["val_override_min_p"]),
            )
            (pa, pb), _, _ = apply_decision1_dispute_veto(
                sg_events,
                disps,
                pts_d1_cache,
                config=d1_cfg,
                v5_total_pts=v5_tot,
            )
            target_dict[mid] = (int(pa), int(pb))

    return v5_pts, lovo_pts, lofo_pts


def _build_bags(
    items: list[dict[str, Any]],
    cand_key: str,
    gt_key: str,
    *,
    student_only: bool = False,
) -> list[tuple[np.ndarray, int]]:
    bags: list[tuple[np.ndarray, int]] = []
    for d in items:
        for side_idx, side_lbl in ((0, "A"), (1, "B")):
            feats = [
                c.features
                for c in d[cand_key]
                if c.athlete == side_lbl and (not student_only or c.is_student)
            ]
            y = int(d[gt_key][side_idx])
            if feats:
                bags.append((np.stack(feats), y))
    return bags


def _compute_inner_oof_cv_logits(
    train_items: list[dict[str, Any]],
    cand_key: str,
    gt_key: str,
    *,
    l2: float,
    student_only: bool,
    n_inner_folds: int = 4,
) -> dict[tuple[str, int], float]:
    """Computes leak-free grouped inner-fold OOF Pure-CV logits for every episode inside a training fold."""
    vids = sorted({str(d["video_id"]) for d in train_items})
    vid_to_fold = {v: i % min(n_inner_folds, len(vids)) for i, v in enumerate(vids)}
    out: dict[tuple[str, int], float] = {}
    for fi in range(min(n_inner_folds, len(vids))):
        in_tr = [d for d in train_items if vid_to_fold[str(d["video_id"])] != fi]
        in_val = [d for d in train_items if vid_to_fold[str(d["video_id"])] == fi]
        model = PoissonBinomialCountModel.fit(
            _build_bags(in_tr, cand_key, gt_key, student_only=student_only),
            l2=l2,
            maxiter=120,
        )
        for d in in_val:
            mid = str(d["match_id"])
            cands = d[cand_key]
            valid_idx = [i for i, c in enumerate(cands) if (not student_only or c.is_student)]
            if valid_idx:
                x_mat = np.stack([cands[i].features for i in valid_idx])
                logits = model.predict_logits(x_mat)
                for idx_c, lg in zip(valid_idx, logits, strict=True):
                    out[(mid, idx_c)] = float(lg)
    return out


def run_oof_adv_pen_evaluation(
    items: list[dict[str, Any]],
    verdicts_by_match: dict[str, list[dict[str, Any]]],
    *,
    group_key: str,
) -> dict[str, Any]:
    """Runs strict leak-free OOF evaluation for Pure-CV and Decision-1 Hybrid Adv/Pen models."""
    groups = sorted({str(d[group_key]) for d in items})

    pure_cv_adv_preds: dict[str, tuple[int, int]] = {}
    pure_cv_pen_preds: dict[str, tuple[int, int]] = {}
    pure_cv_adv_probs: dict[str, tuple[list[float], list[float]]] = {}
    pure_cv_pen_probs: dict[str, tuple[list[float], list[float]]] = {}
    hyb_adv_preds: dict[str, tuple[int, int]] = {}
    hyb_pen_preds: dict[str, tuple[int, int]] = {}
    hyb_adv_probs: dict[str, tuple[list[float], list[float]]] = {}
    hyb_pen_probs: dict[str, tuple[list[float], list[float]]] = {}
    hyb_casc_adv_preds: dict[str, tuple[int, int]] = {}
    d1_only_adv_preds: dict[str, tuple[int, int]] = {}
    d1_only_pen_preds: dict[str, tuple[int, int]] = {}

    fold_diagnostics: dict[str, Any] = {}

    for g in groups:
        tr = [d for d in items if str(d[group_key]) != g]
        te = [d for d in items if str(d[group_key]) == g]

        # 1) Pure-CV Advantage & Penalty models (inner-OOF selects best l2 strictly on training fold)
        adv_inner_cache: dict[tuple[float, bool], dict[tuple[str, int], float]] = {}
        best_adv_cfg = (15.0, True)
        best_adv_inner_err = 1e9
        for l2_cand in (10.0, 20.0, 35.0):
            for stu_only in (True, False):
                inner_lg = _compute_inner_oof_cv_logits(
                    tr, "adv_cands", "gt_adv", l2=l2_cand, student_only=stu_only
                )
                adv_inner_cache[(l2_cand, stu_only)] = inner_lg
                err_sum = 0.0
                for d in tr:
                    mid = str(d["match_id"])
                    pa_p = [
                        1.0 / (1.0 + np.exp(-inner_lg[(mid, i)]))
                        for i, c in enumerate(d["adv_cands"])
                        if c.athlete == "A" and (mid, i) in inner_lg
                    ]
                    pb_p = [
                        1.0 / (1.0 + np.exp(-inner_lg[(mid, i)]))
                        for i, c in enumerate(d["adv_cands"])
                        if c.athlete == "B" and (mid, i) in inner_lg
                    ]
                    pa = decode_bayes_l1_count(pa_p, 0.50)
                    pb = decode_bayes_l1_count(pb_p, 0.50)
                    ga, gb = d["gt_adv"]
                    err_sum += compute_match_score_metrics(ga, gb, pa, pb)["err_best"]
                if err_sum < best_adv_inner_err:
                    best_adv_inner_err = err_sum
                    best_adv_cfg = (l2_cand, stu_only)

        adv_l2, adv_stu_only = best_adv_cfg
        adv_cv_model = PoissonBinomialCountModel.fit(
            _build_bags(tr, "adv_cands", "gt_adv", student_only=adv_stu_only),
            l2=adv_l2,
        )

        pen_inner_cache: dict[float, dict[tuple[str, int], float]] = {}
        best_pen_l2 = 15.0
        best_pen_inner_err = 1e9
        for l2_cand in (8.0, 15.0, 30.0):
            inner_lg = _compute_inner_oof_cv_logits(
                tr, "pen_cands", "gt_pen", l2=l2_cand, student_only=False
            )
            pen_inner_cache[l2_cand] = inner_lg
            err_sum = 0.0
            for d in tr:
                mid = str(d["match_id"])
                pa_p = [
                    1.0 / (1.0 + np.exp(-inner_lg[(mid, i)]))
                    for i, c in enumerate(d["pen_cands"])
                    if c.athlete == "A" and (mid, i) in inner_lg
                ]
                pb_p = [
                    1.0 / (1.0 + np.exp(-inner_lg[(mid, i)]))
                    for i, c in enumerate(d["pen_cands"])
                    if c.athlete == "B" and (mid, i) in inner_lg
                ]
                pa = decode_bayes_l1_count(pa_p, 0.50)
                pb = decode_bayes_l1_count(pb_p, 0.50)
                ga, gb = d["gt_pen"]
                err_sum += compute_match_score_metrics(ga, gb, pa, pb)["err_best"]
            if err_sum < best_pen_inner_err:
                best_pen_inner_err = err_sum
                best_pen_l2 = l2_cand

        pen_cv_model = PoissonBinomialCountModel.fit(
            _build_bags(tr, "pen_cands", "gt_pen", student_only=False),
            l2=best_pen_l2,
        )

        # Predict Pure-CV on held-out fold
        for d in te:
            mid = str(d["match_id"])
            # Adv Pure-CV
            pa_x = [
                c.features for c in d["adv_cands"] if c.athlete == "A" and (not adv_stu_only or c.is_student)
            ]
            pb_x = [
                c.features for c in d["adv_cands"] if c.athlete == "B" and (not adv_stu_only or c.is_student)
            ]
            pa, pa_pr = adv_cv_model.predict_count(np.stack(pa_x)) if pa_x else (0, np.zeros(0))
            pb, pb_pr = adv_cv_model.predict_count(np.stack(pb_x)) if pb_x else (0, np.zeros(0))
            pure_cv_adv_preds[mid] = (pa, pb)
            pure_cv_adv_probs[mid] = (pa_pr.tolist(), pb_pr.tolist())

            # Pen Pure-CV
            qa_x = [c.features for c in d["pen_cands"] if c.athlete == "A"]
            qb_x = [c.features for c in d["pen_cands"] if c.athlete == "B"]
            qa, qa_pr = pen_cv_model.predict_count(np.stack(qa_x)) if qa_x else (0, np.zeros(0))
            qb, qb_pr = pen_cv_model.predict_count(np.stack(qb_x)) if qb_x else (0, np.zeros(0))
            pure_cv_pen_preds[mid] = (qa, qb)
            pure_cv_pen_probs[mid] = (qa_pr.tolist(), qb_pr.tolist())

        # 2) Hybrid Pure-CV + Decision-1 models (strictly stacked on leak-free inner-OOF CV logits!)
        adv_tr_inner_lg = adv_inner_cache[(adv_l2, False)]
        adv_cv_full_model = PoissonBinomialCountModel.fit(
            _build_bags(tr, "adv_cands", "gt_adv", student_only=False),
            l2=adv_l2,
        )
        pen_tr_inner_lg = pen_inner_cache[best_pen_l2]

        def _fit_and_eval_hybrid(
            train_fold: list[dict[str, Any]],
            test_fold: list[dict[str, Any]],
            cand_key: str,
            gt_key: str,
            kind_lbl: str,
            tr_inner_lg: dict[tuple[str, int], float],
            cv_full_model: PoissonBinomialCountModel,
            out_hyb: dict[str, tuple[int, int]],
            out_hyb_probs: dict[str, tuple[list[float], list[float]]],
            out_d1_only: dict[str, tuple[int, int]],
            l2_grid: tuple[float, ...] = (3.0, 8.0, 20.0),
        ) -> float:
            # Build hybrid bags for training fold using inner-OOF CV logits
            def _make_hyb_bags(
                subset: list[dict[str, Any]],
                use_inner: bool,
                d1_only_flag: bool = False,
            ) -> list[tuple[np.ndarray, int]]:
                bags: list[tuple[np.ndarray, int]] = []
                for d in subset:
                    mid = str(d["match_id"])
                    vlist = verdicts_by_match.get(mid, [])
                    cands: list[AdvPenCandidate] = d[cand_key]
                    if not cands:
                        continue
                    all_lg = (
                        None
                        if use_inner
                        else cv_full_model.predict_logits(np.stack([c.features for c in cands]))
                    )
                    for side_idx, side_lbl in ((0, "A"), (1, "B")):
                        rows_h: list[np.ndarray] = []
                        for ci, c in enumerate(cands):
                            if c.athlete != side_lbl:
                                continue
                            v = match_verdict_to_candidate(c, vlist)
                            if d1_only_flag and v is None:
                                continue
                            cv_l = tr_inner_lg[(mid, ci)] if use_inner else float(all_lg[ci])
                            hf = build_hybrid_episode_features(cv_l, c, v, kind=kind_lbl)
                            if d1_only_flag:
                                # Keep only D1 columns (indices 3..7)
                                hf = hf[3:8]
                            rows_h.append(hf)
                        if rows_h:
                            bags.append((np.stack(rows_h), int(d[gt_key][side_idx])))
                return bags

            # Select best hybrid l2 via 4-fold grouped inner CV on train_fold
            vids_h = sorted({str(d["video_id"]) for d in train_fold})
            n_hf = min(4, len(vids_h))
            v2f_h = {v: i % n_hf for i, v in enumerate(vids_h)}
            best_hl2 = l2_grid[1]
            best_herr = 1e9
            for hl2 in l2_grid:
                err_s = 0.0
                for fi in range(n_hf):
                    itr = [d for d in train_fold if v2f_h[str(d["video_id"])] != fi]
                    ival = [d for d in train_fold if v2f_h[str(d["video_id"])] == fi]
                    hm = PoissonBinomialCountModel.fit(
                        _make_hyb_bags(itr, True, False), l2=hl2, maxiter=120
                    )
                    for d in ival:
                        mid = str(d["match_id"])
                        vlist = verdicts_by_match.get(mid, [])
                        cands = d[cand_key]
                        preds_s = []
                        for side_lbl in ("A", "B"):
                            rows_h = []
                            for ci, c in enumerate(cands):
                                if c.athlete != side_lbl:
                                    continue
                                v = match_verdict_to_candidate(c, vlist)
                                rows_h.append(
                                    build_hybrid_episode_features(
                                        tr_inner_lg[(mid, ci)], c, v, kind=kind_lbl
                                    )
                                )
                            preds_s.append(hm.predict_count(np.stack(rows_h))[0] if rows_h else 0)
                        ga, gb = d[gt_key]
                        err_s += compute_match_score_metrics(ga, gb, preds_s[0], preds_s[1])["err_best"]
                if err_s < best_herr:
                    best_herr = err_s
                    best_hl2 = hl2

            hyb_model = PoissonBinomialCountModel.fit(_make_hyb_bags(train_fold, True, False), l2=best_hl2)
            d1_only_bags = _make_hyb_bags(train_fold, True, True)
            d1_model = (
                PoissonBinomialCountModel.fit(d1_only_bags, l2=8.0) if d1_only_bags else None
            )

            for d in test_fold:
                mid = str(d["match_id"])
                vlist = verdicts_by_match.get(mid, [])
                cands = d[cand_key]
                all_lg = (
                    cv_full_model.predict_logits(np.stack([c.features for c in cands]))
                    if cands
                    else np.zeros(0)
                )
                preds_h = []
                probs_h: list[list[float]] = []
                preds_d1 = []
                for side_lbl in ("A", "B"):
                    rows_h = []
                    rows_d1 = []
                    for ci, c in enumerate(cands):
                        if c.athlete != side_lbl:
                            continue
                        v = match_verdict_to_candidate(c, vlist)
                        hf = build_hybrid_episode_features(float(all_lg[ci]), c, v, kind=kind_lbl)
                        rows_h.append(hf)
                        if v is not None:
                            rows_d1.append(hf[3:8])
                    if rows_h:
                        cnt_h, pr_h = hyb_model.predict_count(np.stack(rows_h))
                        preds_h.append(cnt_h)
                        probs_h.append(pr_h.tolist())
                    else:
                        preds_h.append(0)
                        probs_h.append([])
                    preds_d1.append(
                        d1_model.predict_count(np.stack(rows_d1))[0]
                        if (d1_model is not None and rows_d1)
                        else 0
                    )
                out_hyb[mid] = (preds_h[0], preds_h[1])
                out_hyb_probs[mid] = (probs_h[0], probs_h[1])
                out_d1_only[mid] = (preds_d1[0], preds_d1[1])
            return best_hl2

        hyb_adv_l2 = _fit_and_eval_hybrid(
            tr, te, "adv_cands", "gt_adv", "advantage", adv_tr_inner_lg, adv_cv_full_model, hyb_adv_preds, hyb_adv_probs, d1_only_adv_preds
        )
        hyb_pen_l2 = _fit_and_eval_hybrid(
            tr, te, "pen_cands", "gt_pen", "penalty", pen_tr_inner_lg, pen_cv_model, hyb_pen_preds, hyb_pen_probs, d1_only_pen_preds
        )

        # Apply IBJJF Art. 7.2 Penalty Cascade invariant (2nd penalty -> >= 1 Advantage to opponent)
        for d in te:
            mid = str(d["match_id"])
            aa, ab = hyb_adv_preds[mid]
            pa, pb = hyb_pen_preds[mid]
            hyb_casc_adv_preds[mid] = apply_ibjjf_penalty_cascade(aa, ab, pa, pb)

        fold_diagnostics[g] = {
            "pure_cv_adv_l2": adv_l2,
            "pure_cv_adv_student_only": adv_stu_only,
            "pure_cv_pen_l2": best_pen_l2,
            "hybrid_adv_l2": hyb_adv_l2,
            "hybrid_pen_l2": hyb_pen_l2,
        }

    def _score_dict(preds: dict[str, tuple[int, int]], gt_key: str) -> dict[str, Any]:
        rows = [
            make_pair_row(
                d["rec"],
                int(d[gt_key][0]),
                int(d[gt_key][1]),
                int(preds[str(d["match_id"])][0]),
                int(preds[str(d["match_id"])][1]),
            )
            for d in items
        ]
        return evaluate_score_dimension(rows)

    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "fold_diagnostics": fold_diagnostics,
        "advantage": {
            "pure_cv": _score_dict(pure_cv_adv_preds, "gt_adv"),
            "decision1_only": _score_dict(d1_only_adv_preds, "gt_adv"),
            "hybrid_cv_d1": _score_dict(hyb_adv_preds, "gt_adv"),
            "hybrid_cv_d1_cascade": _score_dict(hyb_casc_adv_preds, "gt_adv"),
        },
        "penalty": {
            "pure_cv": _score_dict(pure_cv_pen_preds, "gt_pen"),
            "decision1_only": _score_dict(d1_only_pen_preds, "gt_pen"),
            "hybrid_cv_d1": _score_dict(hyb_pen_preds, "gt_pen"),
        },
        "preds": {
            "pure_cv_adv": pure_cv_adv_preds,
            "pure_cv_pen": pure_cv_pen_preds,
            "pure_cv_adv_probs": pure_cv_adv_probs,
            "pure_cv_pen_probs": pure_cv_pen_probs,
            "hybrid_adv": hyb_adv_preds,
            "hybrid_adv_cascade": hyb_casc_adv_preds,
            "hybrid_pen": hyb_pen_preds,
            "hybrid_adv_probs": hyb_adv_probs,
            "hybrid_pen_probs": hyb_pen_probs,
        },
    }


def _fmt_dim_row(label: str, m: dict[str, Any], cost_str: str) -> str:
    return (
        f"| {label} | {cost_str} | **{m['mean_mae_best']:.4f}** | {m['mean_mae_exact_side']:.4f} | "
        f"{m['median_err']:.2f} | {m['p90_err']:.2f} | {m['exact_match_pct']:.1f}% | "
        f"{m['le_1_pct']:.1f}% | {m['side_consistency_pct']:.1f}% | "
        f"{m['pred_total_events']}/{m['gt_total_events']} |"
    )


def render_markdown(report: dict[str, Any]) -> str:
    sp = report["decision1_spend"]
    lovo = report["lovo_12fold"]
    lofo = report["lofo_4fold"]
    base = report["baselines"]
    pts_m = report["points_3ed3e3c"]
    win = report["tiebreak_winner_scorecard"]

    lines = [
        "# RollMetrics Track B: Complete IBJJF `PTS / ADV / PEN` + Tie-Break Winner Benchmark (v2.4 Clean 216)",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        "",
        "## Dataset & API Spend Audit",
        f"- **Dataset**: `{report['dataset']}` (`{report['clean_calibration_count']}` Clean `v2.4` calibration matches; zero heldout access).",
        f"- **Advantages prevalence**: `{report['dataset_stats']['matches_with_adv']} / 216` (`{report['dataset_stats']['matches_with_adv_pct']:.1f}%`), `{report['dataset_stats']['gt_total_adv']}` total events.",
        f"- **Penalties prevalence**: `{report['dataset_stats']['matches_with_pen']} / 216` (`{report['dataset_stats']['matches_with_pen_pct']:.1f}%`), `{report['dataset_stats']['gt_total_pen']}` total events.",
        f"- **Points-tied matches decided by ADV/PEN**: `{report['dataset_stats']['points_tied_decided_ap']} / 216` (`{report['dataset_stats']['points_tied_decided_ap_pct']:.1f}%`; `{report['dataset_stats']['points_tied_decided_non_sub']}` non-submission).",
        f"- **Total `gemini-decision-1` bursts verified**: `{sp['total_bursts']}` across `{sp['unique_matches']}` matches (safety-blocked: `{sp['blocked_bursts']}`).",
        f"- **Total `gemini-decision-1` input tokens**: `{sp['total_input_tokens']:,}` | **Total actual spend**: **${sp['total_cost_usd']:.5f}** (`${sp['mean_cost_per_burst_usd']:.5f}`/burst, `${sp['mean_cost_per_216_match_usd']:.5f}`/match across 216 bouts; hard cap `$0.75`).",
        f"- **Mean latency per burst**: `{sp['mean_latency_ms']:.0f} ms` | **Zero-leakage**: 100% masked GCS MP4s (`leakage_check_passed == True`), audio stripped (`-an`), temp MP4s unlinked in `finally:`.",
        "",
        "## 1. Advantages Benchmark (All 216 Clean v2.4 Matches)",
        "",
        "| System | API $/Match | Best MAE | Exact-Side MAE | Median | p90 | Exact % | <=1 % | Side Cons. | Pred/GT |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_dim_row("Zero Baseline", base["zero_adv"], "$0.00000"),
        _fmt_dim_row("Pure-CV `v5` Heuristic Baseline", base["v5_adv"], "$0.00000"),
        _fmt_dim_row("**Pure-CV Poisson-Binomial (12-Fold LOVO)**", lovo["advantage"]["pure_cv"], "$0.00000"),
        _fmt_dim_row("**Pure-CV Poisson-Binomial (4-Fold LOFO)**", lofo["advantage"]["pure_cv"], "$0.00000"),
        _fmt_dim_row("`gemini-decision-1` Only (12-Fold LOVO)", lovo["advantage"]["decision1_only"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        _fmt_dim_row("**Pure-CV + Decision-1 Hybrid (12-Fold LOVO)**", lovo["advantage"]["hybrid_cv_d1"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        _fmt_dim_row("**Pure-CV + Decision-1 Hybrid (4-Fold LOFO)**", lofo["advantage"]["hybrid_cv_d1"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        _fmt_dim_row("Hybrid + IBJJF Penalty Cascade (12-Fold LOVO)", lovo["advantage"]["hybrid_cv_d1_cascade"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        _fmt_dim_row("Hybrid + IBJJF Penalty Cascade (4-Fold LOFO)", lofo["advantage"]["hybrid_cv_d1_cascade"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        "",
        "## 2. Penalties Benchmark (All 216 Clean v2.4 Matches)",
        "",
        "| System | API $/Match | Best MAE | Exact-Side MAE | Median | p90 | Exact % | <=1 % | Side Cons. | Pred/GT |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_dim_row("Zero Baseline", base["zero_pen"], "$0.00000"),
        _fmt_dim_row("Pure-CV `v5` Heuristic Baseline", base["v5_pen"], "$0.00000"),
        _fmt_dim_row("**Pure-CV Poisson-Binomial (12-Fold LOVO)**", lovo["penalty"]["pure_cv"], "$0.00000"),
        _fmt_dim_row("**Pure-CV Poisson-Binomial (4-Fold LOFO)**", lofo["penalty"]["pure_cv"], "$0.00000"),
        _fmt_dim_row("`gemini-decision-1` Only (12-Fold LOVO)", lovo["penalty"]["decision1_only"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        _fmt_dim_row("**Pure-CV + Decision-1 Hybrid (12-Fold LOVO)**", lovo["penalty"]["hybrid_cv_d1"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        _fmt_dim_row("**Pure-CV + Decision-1 Hybrid (4-Fold LOFO)**", lofo["penalty"]["hybrid_cv_d1"], f"${sp['mean_cost_per_216_match_usd']:.5f}"),
        "",
        "## 3. Unified Complete IBJJF `PTS / ADV / PEN` Scorecard (216 Clean Matches)",
        "",
        "| Dimension | System (12-Fold LOVO) | Best MAE | Exact-Side MAE | Median | Exact % | <=1 % | 4-Fold LOFO Best MAE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Points** | `3ed3e3c` L2A + SG + Decision-1 Veto | **{pts_m['lovo_12fold']['mean_mae_best']:.4f}** | {pts_m['lovo_12fold']['mean_mae_exact_side']:.4f} | {pts_m['lovo_12fold']['median_err']:.2f} | {pts_m['lovo_12fold']['exact_match_pct']:.1f}% | {pts_m['lovo_12fold']['le_1_pct']:.1f}% | **{pts_m['lofo_4fold']['mean_mae_best']:.4f}** |",
        f"| **Advantages** | Pure-CV Poisson-Binomial (`$0.00`) | **{lovo['advantage']['pure_cv']['mean_mae_best']:.4f}** | {lovo['advantage']['pure_cv']['mean_mae_exact_side']:.4f} | {lovo['advantage']['pure_cv']['median_err']:.2f} | {lovo['advantage']['pure_cv']['exact_match_pct']:.1f}% | {lovo['advantage']['pure_cv']['le_1_pct']:.1f}% | **{lofo['advantage']['pure_cv']['mean_mae_best']:.4f}** |",
        f"| **Advantages** | Pure-CV + Decision-1 Hybrid | **{lovo['advantage']['hybrid_cv_d1']['mean_mae_best']:.4f}** | {lovo['advantage']['hybrid_cv_d1']['mean_mae_exact_side']:.4f} | {lovo['advantage']['hybrid_cv_d1']['median_err']:.2f} | {lovo['advantage']['hybrid_cv_d1']['exact_match_pct']:.1f}% | {lovo['advantage']['hybrid_cv_d1']['le_1_pct']:.1f}% | **{lofo['advantage']['hybrid_cv_d1']['mean_mae_best']:.4f}** |",
        f"| **Penalties** | Pure-CV Poisson-Binomial (`$0.00`) | **{lovo['penalty']['pure_cv']['mean_mae_best']:.4f}** | {lovo['penalty']['pure_cv']['mean_mae_exact_side']:.4f} | {lovo['penalty']['pure_cv']['median_err']:.2f} | {lovo['penalty']['pure_cv']['exact_match_pct']:.1f}% | {lovo['penalty']['pure_cv']['le_1_pct']:.1f}% | **{lofo['penalty']['pure_cv']['mean_mae_best']:.4f}** |",
        f"| **Penalties** | Pure-CV + Decision-1 Hybrid | **{lovo['penalty']['hybrid_cv_d1']['mean_mae_best']:.4f}** | {lovo['penalty']['hybrid_cv_d1']['mean_mae_exact_side']:.4f} | {lovo['penalty']['hybrid_cv_d1']['median_err']:.2f} | {lovo['penalty']['hybrid_cv_d1']['exact_match_pct']:.1f}% | {lovo['penalty']['hybrid_cv_d1']['le_1_pct']:.1f}% | **{lofo['penalty']['hybrid_cv_d1']['mean_mae_best']:.4f}** |",
        "",
        "## 4. Deterministic IBJJF Tie-Break Winner Accuracy (`PTS -> ADV -> Fewer PEN`)",
        "",
        "| System | Non-Sub Score-Decided (n=84) Exact / Best | Points-Tied ADV/PEN-Decided All (n=36) Exact / Best | Points-Tied Non-Sub (n=18) Exact / Best | All Scoreboard-Leader (n=182) Exact / Best |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for label, key in (
        ("Pure-CV `v5` Pts + `v5` Adv/Pen (`$0`)", "v5_pts_plus_v5_ap"),
        ("Pure-CV `v5` Pts + New Pure-CV Adv/Pen (`$0`, Posterior Tie-Break, LOVO)", "v5_pts_plus_pure_cv_ap_prob_lovo"),
        ("`3ed3e3c` Pts Only (ADV=0, PEN=0, LOVO)", "sota_pts_only_lovo"),
        ("`3ed3e3c` Pts + `v5` Heuristic Adv/Pen (LOVO)", "sota_pts_plus_v5_ap_lovo"),
        ("`3ed3e3c` Pts + New Pure-CV Adv/Pen (`+$0`, Integer Tie-Break, LOVO)", "sota_pts_plus_pure_cv_ap_lovo"),
        ("**`3ed3e3c` Pts + New Pure-CV Adv/Pen (`+$0`, Bayesian Posterior Tie-Break, LOVO)**", "sota_pts_plus_pure_cv_ap_prob_lovo"),
        ("`3ed3e3c` Pts + Decision-1 Hybrid Adv/Pen (Integer Tie-Break, LOVO)", "sota_pts_plus_hybrid_ap_lovo"),
        ("**`3ed3e3c` Pts + Decision-1 Hybrid Adv/Pen (Bayesian Posterior Tie-Break, LOVO)**", "sota_pts_plus_hybrid_ap_prob_lovo"),
        ("**`3ed3e3c` Pts + Decision-1 Hybrid Adv/Pen (Bayesian Posterior Tie-Break, LOFO)**", "sota_pts_plus_hybrid_ap_prob_lofo"),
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
    lines.append("## 5. Per-Broadcast Breakdown (12-Fold LOVO Hybrid Adv & Pen)")
    lines.append("")
    lines.append("| Broadcast Family | N | Adv v5 MAE | Adv Pure-CV MAE | **Adv Hybrid MAE** | Adv Hybrid Exact | Pen v5 MAE | Pen Pure-CV MAE | **Pen Hybrid MAE** | Pen Hybrid Exact |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for fam in BROADCAST_FAMILIES:
        av5 = base["v5_adv"]["by_family"][fam]
        acv = lovo["advantage"]["pure_cv"]["by_family"][fam]
        ahy = lovo["advantage"]["hybrid_cv_d1"]["by_family"][fam]
        pv5 = base["v5_pen"]["by_family"][fam]
        pcv = lovo["penalty"]["pure_cv"]["by_family"][fam]
        phy = lovo["penalty"]["hybrid_cv_d1"]["by_family"][fam]
        lines.append(
            f"| `{fam}` | {ahy['n']} | {av5['mean_mae_best']:.4f} | {acv['mean_mae_best']:.4f} | "
            f"**{ahy['mean_mae_best']:.4f}** | {ahy['exact_match_pct']:.1f}% | "
            f"{pv5['mean_mae_best']:.4f} | {pcv['mean_mae_best']:.4f} | "
            f"**{phy['mean_mae_best']:.4f}** | {phy['exact_match_pct']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Track B: Complete IBJJF PTS/ADV/PEN & Decision-1 benchmark.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--v5-shards", type=Path, default=DEFAULT_V5_SHARDS)
    parser.add_argument("--fx2-dir", type=Path, default=DEFAULT_FX2)
    parser.add_argument("--neon-cache", type=Path, default=DEFAULT_NEON_CACHE)
    parser.add_argument("--pts-d1-cache", type=Path, default=DEFAULT_PTS_D1_CACHE)
    parser.add_argument("--pts-veto-json", type=Path, default=DEFAULT_PTS_VETO_JSON)
    parser.add_argument("--d1-cache", type=Path, default=DEFAULT_D1_CACHE)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--max-budget-usd", type=float, default=0.75)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--skip-api", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    records = load_clean_v24_calibration_records(args.dataset)
    logger.info("Loaded %d Clean v2.4 calibration matches (zero heldout).", len(records))

    # 1. Extract Pure-CV Advantage & Penalty candidates and deduplicated verification bursts
    items: list[dict[str, Any]] = []
    bursts_by_match: dict[str, list[VerificationBurst]] = {}
    v5_adv_preds: dict[str, tuple[int, int]] = {}
    v5_pen_preds: dict[str, tuple[int, int]] = {}

    for rec in records:
        mid = str(rec["match_id"])
        gt = rec["ground_truth"]
        npz_path = _find_fx2_npz(args.fx2_dir, mid, str(rec.get("mask_version") or "v2"))
        bf = BoutFeatures.load(npz_path)
        hw_raw = bf.meta.get("frame_hw", (720, 1280))
        frame_hw = (max(1, int(hw_raw[0])), max(1, int(hw_raw[1])))
        adv_c, pen_c = extract_adv_pen_candidates(bf, mid)
        bursts = select_verification_bursts(mid, frame_hw, adv_c, pen_c)
        if bursts:
            bursts_by_match[mid] = bursts

        v5_row = json.loads((args.v5_shards / f"{mid}.json").read_text(encoding="utf-8"))
        v5_adv_preds[mid] = (int(v5_row["cv_adv"][0]), int(v5_row["cv_adv"][1]))
        v5_pen_preds[mid] = (int(v5_row["cv_pen"][0]), int(v5_row["cv_pen"][1]))

        items.append(
            {
                "rec": rec,
                "match_id": mid,
                "video_id": str(rec["video_id"]),
                "hud_template": str(rec["hud_template"]),
                "gt_pts": (int(gt["points_a"]), int(gt["points_b"])),
                "gt_adv": (int(gt["adv_a"]), int(gt["adv_b"])),
                "gt_pen": (int(gt["pen_a"]), int(gt["pen_b"])),
                "adv_cands": adv_c,
                "pen_cands": pen_c,
            }
        )

    total_bursts_planned = sum(len(v) for v in bursts_by_match.values())
    logger.info(
        "Extracted candidates: adv=%d, pen=%d | planned D1 bursts=%d across %d matches",
        sum(len(d["adv_cands"]) for d in items),
        sum(len(d["pen_cands"]) for d in items),
        total_bursts_planned,
        len(bursts_by_match),
    )

    # 2. Collect gemini-decision-1 verdicts (strictly masked GCS MP4s, atomic cache, hard $0.75 cap)
    cached_verdicts, budget_snap = collect_adv_pen_d1_verdicts(
        records,
        bursts_by_match,
        args.d1_cache,
        max_budget_usd=args.max_budget_usd,
        concurrency=args.concurrency,
        skip_api=args.skip_api,
    )

    verdicts_by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_reason: Counter[str] = Counter()
    latencies: list[float] = []
    blocked_n = 0
    total_tokens = 0
    total_cost = 0.0
    for v in cached_verdicts.values():
        verdicts_by_match[str(v["match_id"])].append(v)
        by_reason[str(v.get("reason") or "unknown")] += 1
        latencies.append(float(v.get("latency_ms", 0.0)))
        if bool(v.get("blocked", False)):
            blocked_n += 1
        total_tokens += int(v.get("input_tokens", 0))
        total_cost += float(v.get("cost_usd", 0.0))

    n_v = len(cached_verdicts)
    spend_summary = {
        "total_bursts": n_v,
        "unique_matches": len(verdicts_by_match),
        "blocked_bursts": blocked_n,
        "by_reason": dict(by_reason),
        "total_input_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 6),
        "mean_cost_per_burst_usd": round(total_cost / max(1, n_v), 6),
        "mean_cost_per_216_match_usd": round(total_cost / max(1, len(records)), 6),
        "mean_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        "budget_guard": budget_snap,
    }
    logger.info(
        "Decision-1 summary: %d bursts, %d blocked, %d tokens, $%.5f total ($%.5f/match), mean %.0f ms",
        n_v,
        blocked_n,
        total_tokens,
        total_cost,
        spend_summary["mean_cost_per_216_match_usd"],
        spend_summary["mean_latency_ms"],
    )

    # 3. Run strict 12-Fold LOVO and 4-Fold LOFO for Pure-CV & Decision-1 Hybrid Adv/Pen
    lovo_res = run_oof_adv_pen_evaluation(items, verdicts_by_match, group_key="video_id")
    lofo_res = run_oof_adv_pen_evaluation(items, verdicts_by_match, group_key="hud_template")

    # 4. Compute baselines (Zero and v5 heuristic)
    zero_adv_rows = [make_pair_row(d["rec"], d["gt_adv"][0], d["gt_adv"][1], 0, 0) for d in items]
    zero_pen_rows = [make_pair_row(d["rec"], d["gt_pen"][0], d["gt_pen"][1], 0, 0) for d in items]
    v5_adv_rows = [
        make_pair_row(d["rec"], d["gt_adv"][0], d["gt_adv"][1], *v5_adv_preds[d["match_id"]])
        for d in items
    ]
    v5_pen_rows = [
        make_pair_row(d["rec"], d["gt_pen"][0], d["gt_pen"][1], *v5_pen_preds[d["match_id"]])
        for d in items
    ]

    # 5. Reconstruct exact 3ed3e3c Points predictions & evaluate Unified Tie-Break Winner Scorecard
    v5_pts_preds, sota_pts_lovo, sota_pts_lofo = _reconstruct_3ed3e3c_points_predictions(
        records,
        args.v5_shards,
        args.fx2_dir,
        args.neon_cache,
        args.pts_d1_cache,
        args.pts_veto_json,
    )
    pts_lovo_rows = [
        make_pair_row(d["rec"], d["gt_pts"][0], d["gt_pts"][1], *sota_pts_lovo[d["match_id"]])
        for d in items
    ]
    pts_lofo_rows = [
        make_pair_row(d["rec"], d["gt_pts"][0], d["gt_pts"][1], *sota_pts_lofo[d["match_id"]])
        for d in items
    ]
    pts_lovo_metrics = evaluate_score_dimension(pts_lovo_rows)
    pts_lofo_metrics = evaluate_score_dimension(pts_lofo_rows)
    logger.info(
        "Reconstructed 3ed3e3c Points: LOVO Best MAE=%.4f (Exact=%.1f%%), LOFO Best MAE=%.4f (Exact=%.1f%%)",
        pts_lovo_metrics["mean_mae_best"],
        pts_lovo_metrics["exact_match_pct"],
        pts_lofo_metrics["mean_mae_best"],
        pts_lofo_metrics["exact_match_pct"],
    )

    zero_map = {str(r["match_id"]): (0, 0) for r in records}
    tiebreak_scorecard = {
        "v5_pts_plus_v5_ap": evaluate_ibjjf_tiebreak_winners(
            records, v5_pts_preds, v5_adv_preds, v5_pen_preds
        ),
        "v5_pts_plus_pure_cv_ap_prob_lovo": evaluate_ibjjf_tiebreak_winners(
            records,
            v5_pts_preds,
            lovo_res["preds"]["pure_cv_adv"],
            lovo_res["preds"]["pure_cv_pen"],
            adv_probs_by_id=lovo_res["preds"]["pure_cv_adv_probs"],
            pen_probs_by_id=lovo_res["preds"]["pure_cv_pen_probs"],
        ),
        "sota_pts_only_lovo": evaluate_ibjjf_tiebreak_winners(
            records, sota_pts_lovo, zero_map, zero_map
        ),
        "sota_pts_plus_v5_ap_lovo": evaluate_ibjjf_tiebreak_winners(
            records, sota_pts_lovo, v5_adv_preds, v5_pen_preds
        ),
        "sota_pts_plus_pure_cv_ap_lovo": evaluate_ibjjf_tiebreak_winners(
            records, sota_pts_lovo, lovo_res["preds"]["pure_cv_adv"], lovo_res["preds"]["pure_cv_pen"]
        ),
        "sota_pts_plus_pure_cv_ap_prob_lovo": evaluate_ibjjf_tiebreak_winners(
            records,
            sota_pts_lovo,
            lovo_res["preds"]["pure_cv_adv"],
            lovo_res["preds"]["pure_cv_pen"],
            adv_probs_by_id=lovo_res["preds"]["pure_cv_adv_probs"],
            pen_probs_by_id=lovo_res["preds"]["pure_cv_pen_probs"],
        ),
        "sota_pts_plus_hybrid_ap_lovo": evaluate_ibjjf_tiebreak_winners(
            records, sota_pts_lovo, lovo_res["preds"]["hybrid_adv"], lovo_res["preds"]["hybrid_pen"]
        ),
        "sota_pts_plus_hybrid_ap_prob_lovo": evaluate_ibjjf_tiebreak_winners(
            records,
            sota_pts_lovo,
            lovo_res["preds"]["hybrid_adv"],
            lovo_res["preds"]["hybrid_pen"],
            adv_probs_by_id=lovo_res["preds"]["hybrid_adv_probs"],
            pen_probs_by_id=lovo_res["preds"]["hybrid_pen_probs"],
        ),
        "sota_pts_plus_hybrid_ap_prob_lofo": evaluate_ibjjf_tiebreak_winners(
            records,
            sota_pts_lofo,
            lofo_res["preds"]["hybrid_adv"],
            lofo_res["preds"]["hybrid_pen"],
            adv_probs_by_id=lofo_res["preds"]["hybrid_adv_probs"],
            pen_probs_by_id=lofo_res["preds"]["hybrid_pen_probs"],
        ),
    }

    matches_with_adv = sum(1 for d in items if (d["gt_adv"][0] + d["gt_adv"][1]) > 0)
    matches_with_pen = sum(1 for d in items if (d["gt_pen"][0] + d["gt_pen"][1]) > 0)
    pts_tied_ap = tiebreak_scorecard["sota_pts_only_lovo"]["points_tied_decided_all"]["n"]
    pts_tied_ns = tiebreak_scorecard["sota_pts_only_lovo"]["points_tied_decided_non_sub"]["n"]

    # Strip large per-match pred dicts from serialized OOF blocks after storing compact per-match summary
    lovo_out = {k: v for k, v in lovo_res.items() if k != "preds"}
    lofo_out = {k: v for k, v in lofo_res.items() if k != "preds"}

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset.relative_to(REPO_ROOT)),
        "clean_calibration_count": len(records),
        "dataset_stats": {
            "matches_with_adv": matches_with_adv,
            "matches_with_adv_pct": round(100.0 * matches_with_adv / len(records), 1),
            "gt_total_adv": sum(d["gt_adv"][0] + d["gt_adv"][1] for d in items),
            "matches_with_pen": matches_with_pen,
            "matches_with_pen_pct": round(100.0 * matches_with_pen / len(records), 1),
            "gt_total_pen": sum(d["gt_pen"][0] + d["gt_pen"][1] for d in items),
            "points_tied_decided_ap": pts_tied_ap,
            "points_tied_decided_ap_pct": round(100.0 * pts_tied_ap / len(records), 1),
            "points_tied_decided_non_sub": pts_tied_ns,
        },
        "decision1_spend": spend_summary,
        "baselines": {
            "zero_adv": evaluate_score_dimension(zero_adv_rows),
            "zero_pen": evaluate_score_dimension(zero_pen_rows),
            "v5_adv": evaluate_score_dimension(v5_adv_rows),
            "v5_pen": evaluate_score_dimension(v5_pen_rows),
        },
        "points_3ed3e3c": {
            "lovo_12fold": pts_lovo_metrics,
            "lofo_4fold": pts_lofo_metrics,
        },
        "lovo_12fold": lovo_out,
        "lofo_4fold": lofo_out,
        "tiebreak_winner_scorecard": tiebreak_scorecard,
    }

    json_path = Path(f"{args.out_prefix}.json")
    md_path = Path(f"{args.out_prefix}.md")
    _atomic_write_json(json_path, report)
    md_path.write_text(render_markdown(report), encoding="utf-8")
    logger.info("Wrote %s and %s", json_path, md_path)

    # Print headline summary
    print("\n=== HEADLINE SUMMARY (v2.4 Clean 216) ===")
    print(
        f"Adv  MAE: v5={report['baselines']['v5_adv']['mean_mae_best']:.4f} -> "
        f"PureCV LOVO={lovo_out['advantage']['pure_cv']['mean_mae_best']:.4f} (LOFO={lofo_out['advantage']['pure_cv']['mean_mae_best']:.4f}) -> "
        f"Hybrid LOVO={lovo_out['advantage']['hybrid_cv_d1']['mean_mae_best']:.4f} (LOFO={lofo_out['advantage']['hybrid_cv_d1']['mean_mae_best']:.4f})"
    )
    print(
        f"Pen  MAE: v5={report['baselines']['v5_pen']['mean_mae_best']:.4f} -> "
        f"PureCV LOVO={lovo_out['penalty']['pure_cv']['mean_mae_best']:.4f} (LOFO={lofo_out['penalty']['pure_cv']['mean_mae_best']:.4f}) -> "
        f"Hybrid LOVO={lovo_out['penalty']['hybrid_cv_d1']['mean_mae_best']:.4f} (LOFO={lofo_out['penalty']['hybrid_cv_d1']['mean_mae_best']:.4f})"
    )
    w0 = tiebreak_scorecard["sota_pts_only_lovo"]
    w1 = tiebreak_scorecard["sota_pts_plus_pure_cv_ap_prob_lovo"]
    w2 = tiebreak_scorecard["sota_pts_plus_hybrid_ap_prob_lovo"]
    w3 = tiebreak_scorecard["sota_pts_plus_hybrid_ap_prob_lofo"]
    print(
        f"Winner (Non-Sub n=84): Pts-only={w0['non_sub_score_decided']['exact_side_acc_pct']:.1f}% -> "
        f"+PureCV-Post={w1['non_sub_score_decided']['exact_side_acc_pct']:.1f}% -> "
        f"+Hybrid-Post LOVO={w2['non_sub_score_decided']['exact_side_acc_pct']:.1f}% "
        f"(LOFO={w3['non_sub_score_decided']['exact_side_acc_pct']:.1f}%)"
    )
    print(
        f"Winner (Pts-Tied n=36): Pts-only={w0['points_tied_decided_all']['exact_side_acc_pct']:.1f}% -> "
        f"+PureCV-Post={w1['points_tied_decided_all']['exact_side_acc_pct']:.1f}% -> "
        f"+Hybrid-Post LOVO={w2['points_tied_decided_all']['exact_side_acc_pct']:.1f}% "
        f"(LOFO={w3['points_tied_decided_all']['exact_side_acc_pct']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
