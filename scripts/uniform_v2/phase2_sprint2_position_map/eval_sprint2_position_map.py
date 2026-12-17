#!/usr/bin/env python3
"""Stage 4: Strict Train-322 39-Fold LOVO -> Single Cold Dev-Val-87 Evaluation for Phase 2 Sprint 2.

Evaluates THREE quantitative benchmarks using 20,000-draw match-level bootstrap and paired
bootstrap (seed=42) against the legacy `cv_decision1_v1` `state_changes` baseline:

  Benchmark A: Scoring-Moment Transition Alignment (window [t_hud - 12s, t_hud + 2s])
    - Any-Transition Recall, Precision, F1 across all verified HUD point moments
    - Point-Value-Matched Transition Recall (+2 -> takedown/sweep/kob, +3 -> guard_pass, +4 -> mount/back)
  Benchmark B: Submission Finish Detection (vs 196 submission matches across 409)
    - Precision, Recall, F1, and AUROC (both final-18s active/raw submission state & LOVO calibrated detector)
  Benchmark C: Day-1 Ref-Blind Athlete-Only IBJJF Points MAE (`IBJJFRefereeEngine`)
    - MAE +/- SE, Exact %, <= 2 pts % with ZERO referee signals used

Hard Invariants:
  - Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams, Dev-Val-87 = 11 unseen
    streams, Heldout-103 = 103 matches LOCKED). Asserts 0 Heldout-103 and 0 quarantined access.
  - ALL decoder parameters and submission calibration are selected strictly inside Train-322
    39-fold stream-disjoint LOVO and frozen BEFORE ONE cold aggregate pass on Dev-Val-87.
  - ZERO Dev-Val-87 per-match inspection: NEVER prints, logs, or writes per-match Dev-Val IDs,
    predictions, errors, or diagnostics to stdout or summary reports.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
from common_sprint2 import (
    CACHE_409_DIR,
    CANONICAL_POSITIONS,
    SPRINT2_DIR,
    TIMELINES_409_DIR,
    atomic_write_json,
    load_allowed_gold_records,
    load_spend_ledger,
    load_strict_split,
)
from decode_position_timeline import (
    DecoderParams,
    decode_match_timeline_and_score,
    score_legacy_cv_decision1_with_engine,
)

BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 42

# Clean, principled low-DOF candidate grid evaluated strictly inside Train-322 39-fold LOVO
CANDIDATE_GRID: tuple[DecoderParams, ...] = tuple(
    DecoderParams(
        trans_pen=tp,
        dom_switch_pen=dsp,
        min_hold_sec=3.0,
        min_transition_conf=mc,
        prior_alpha=pa,
        takedown_via_scramble=tds,
        keep_guard_through_turtle=True,
        award_time_shift_sec=1.5,
    )
    for pa in (0.0, 0.35, 0.55)
    for (tp, dsp, mc) in (
        (0.75, 1.40, 0.18),
        (1.05, 1.80, 0.20),
        (1.35, 2.20, 0.22),
    )
    for tds in (False, True)
)

VALUE_ALLOWED_KINDS: dict[int, frozenset[str]] = {
    2: frozenset({"takedown", "sweep", "knee_on_belly"}),
    3: frozenset({"guard_pass"}),
    4: frozenset({"mount", "back_control"}),
}


def err_best(pa: int, pb: int, ga: int, gb: int) -> float:
    return 0.5 * float(min(abs(pa - ga) + abs(pb - gb), abs(pa - gb) + abs(pb - ga)))


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties cleanly via average rank)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2: float = 2.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Lightweight deterministic Newton/GD L2 logistic regression without external deps."""
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
    Z = (X - mu) / sd
    n, d = Z.shape
    w = np.zeros(d, dtype=np.float64)
    b = math.log(max(1e-4, float(y.mean())) / max(1e-4, 1.0 - float(y.mean())))
    lr = 0.25
    for _ in range(400):
        logits = np.clip(Z @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        diff = p - y
        grad_w = (Z.T @ diff) / n + (l2 / n) * w
        grad_b = float(diff.mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b, mu, sd


def _predict_l2_logistic(
    X: np.ndarray, w: np.ndarray, b: float, mu: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    Z = (X - mu) / sd
    logits = np.clip(Z @ w + b, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _sub_feature_vector(sub_feats: dict[str, float]) -> np.ndarray:
    """Clean 6-feature ref-blind submission feature vector (zero match-duration / clock leakage)."""
    return np.array(
        [
            float(sub_feats.get("tail18_active_sub_noul_max", 0.0)),
            float(sub_feats.get("tail18_active_sub_noul_top2", 0.0)),
            float(sub_feats.get("tail18_active_sub_pos_max", 0.0)),
            float(sub_feats.get("match_end_sub_noul", 0.0)),
            min(30.0, float(sub_feats.get("post_finish_reset_sec", 0.0))) / 30.0,
            float(sub_feats.get("last_active_is_back_or_mount", 0.0)),
        ],
        dtype=np.float64,
    )


def _compute_empirical_priors(
    mids: list[str], cache_docs: dict[str, dict[str, Any]]
) -> np.ndarray:
    """Computes unsupervised mean frame probabilities across the given matches."""
    acc = np.zeros(len(CANONICAL_POSITIONS), dtype=np.float64)
    n_frms = 0
    for mid in mids:
        for f in cache_docs[mid].get("frames") or []:
            pp = f.get("position_probs") or {}
            for k_i, k in enumerate(CANONICAL_POSITIONS):
                acc[k_i] += float(pp.get(k, 0.0))
            n_frms += 1
    if n_frms == 0:
        return np.full(len(CANONICAL_POSITIONS), 1.0 / len(CANONICAL_POSITIONS), dtype=np.float64)
    return np.clip(acc / float(n_frms), 1e-3, 1.0)


def _best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.linspace(0.10, 0.85, 76):
        pred = (y_score >= thr).astype(np.int32)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return round(best_thr, 4)


def match_alignment_counts(
    gold_row: dict[str, Any],
    transitions: list[dict[str, Any]],
    *,
    awarded_only: bool = True,
    win_before: float = 12.0,
    win_after: float = 2.0,
) -> dict[str, int]:
    """Computes per-match Benchmark A scoring-moment transition alignment counts."""
    moms = [m for m in (gold_row.get("scoring_moments") or []) if m.get("kind") == "points"]
    preds = [
        tr
        for tr in transitions
        if (not awarded_only or int(tr.get("awarded_pts", 0)) > 0)
    ]

    n_gold = len(moms)
    n_pred = len(preds)
    gold_hit_any = 0
    gold_atomic = 0
    gold_hit_val = 0
    val_tot = {2: 0, 3: 0, 4: 0}
    val_hit = {2: 0, 3: 0, 4: 0}

    for m in moms:
        tm = float(m["t_sec"])
        mv = int(m.get("value", 0))
        lo, hi = tm - win_before, tm + win_after
        in_win = [p for p in preds if lo <= float(p["t_sec"]) <= hi]
        if in_win:
            gold_hit_any += 1
        if mv in VALUE_ALLOWED_KINDS:
            gold_atomic += 1
            val_tot[mv] += 1
            allowed_k = VALUE_ALLOWED_KINDS[mv]
            if any(str(p.get("kind", "")) in allowed_k for p in in_win):
                gold_hit_val += 1
                val_hit[mv] += 1

    pred_hit_any = 0
    for p in preds:
        tp = float(p["t_sec"])
        if any((float(m["t_sec"]) - win_before) <= tp <= (float(m["t_sec"]) + win_after) for m in moms):
            pred_hit_any += 1

    return {
        "n_gold": n_gold,
        "gold_hit_any": gold_hit_any,
        "n_pred": n_pred,
        "pred_hit_any": pred_hit_any,
        "n_gold_atomic": gold_atomic,
        "gold_hit_val": gold_hit_val,
        "v2_tot": val_tot[2],
        "v2_hit": val_hit[2],
        "v3_tot": val_tot[3],
        "v3_hit": val_hit[3],
        "v4_tot": val_tot[4],
        "v4_hit": val_hit[4],
    }


def _agg_align_from_arrays(
    n_gold: np.ndarray,
    gold_hit: np.ndarray,
    n_pred: np.ndarray,
    pred_hit: np.ndarray,
    n_atomic: np.ndarray,
    val_hit: np.ndarray,
) -> tuple[float, float, float, float]:
    g_tot = float(n_gold.sum())
    p_tot = float(n_pred.sum())
    a_tot = float(n_atomic.sum())
    rec = float(gold_hit.sum()) / g_tot if g_tot > 0 else 0.0
    prec = float(pred_hit.sum()) / p_tot if p_tot > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    vrec = float(val_hit.sum()) / a_tot if a_tot > 0 else 0.0
    return rec, prec, f1, vrec


def bootstrap_benchmark_a(
    cand_counts: list[dict[str, int]],
    base_counts: list[dict[str, int]],
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """20,000-draw match-level bootstrap and paired bootstrap for Benchmark A."""
    n = len(cand_counts)
    assert n == len(base_counts) and n > 0

    def _to_arrs(lst: list[dict[str, int]]) -> dict[str, np.ndarray]:
        keys = ("n_gold", "gold_hit_any", "n_pred", "pred_hit_any", "n_gold_atomic", "gold_hit_val")
        return {k: np.array([d[k] for d in lst], dtype=np.float64) for k in keys}

    ca = _to_arrs(cand_counts)
    ba = _to_arrs(base_counts)

    c_rec, c_prec, c_f1, c_vrec = _agg_align_from_arrays(
        ca["n_gold"], ca["gold_hit_any"], ca["n_pred"], ca["pred_hit_any"], ca["n_gold_atomic"], ca["gold_hit_val"]
    )
    b_rec, b_prec, b_f1, b_vrec = _agg_align_from_arrays(
        ba["n_gold"], ba["gold_hit_any"], ba["n_pred"], ba["pred_hit_any"], ba["n_gold_atomic"], ba["gold_hit_val"]
    )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))

    def _boot_stats(arrs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g_s = arrs["n_gold"][idx].sum(axis=1)
        gh_s = arrs["gold_hit_any"][idx].sum(axis=1)
        p_s = arrs["n_pred"][idx].sum(axis=1)
        ph_s = arrs["pred_hit_any"][idx].sum(axis=1)
        a_s = arrs["n_gold_atomic"][idx].sum(axis=1)
        vh_s = arrs["gold_hit_val"][idx].sum(axis=1)
        r = np.where(g_s > 0, gh_s / np.maximum(1.0, g_s), 0.0)
        p = np.where(p_s > 0, ph_s / np.maximum(1.0, p_s), 0.0)
        f = np.where((p + r) > 0, 2.0 * p * r / np.maximum(1e-12, p + r), 0.0)
        vr = np.where(a_s > 0, vh_s / np.maximum(1.0, a_s), 0.0)
        return r, p, f, vr

    cr, cp, cf, cvr = _boot_stats(ca)
    br, bp, bf, bvr = _boot_stats(ba)

    def _summ(point: float, boot: np.ndarray) -> dict[str, Any]:
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {
            "pct": round(100.0 * point, 2),
            "se_pct": round(100.0 * float(np.std(boot, ddof=1)), 2),
            "ci95_pct": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        }

    def _paired(c_pt: float, b_pt: float, c_b: np.ndarray, b_b: np.ndarray) -> dict[str, Any]:
        diff = c_b - b_b
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p_one = float(np.mean(diff <= 0.0))  # higher is better
        p_two = float(min(1.0, 2.0 * min(np.mean(diff <= 0.0), np.mean(diff >= 0.0))))
        return {
            "delta_pct": round(100.0 * (c_pt - b_pt), 2),
            "delta_se_pct": round(100.0 * float(np.std(diff, ddof=1)), 2),
            "delta_ci95_pct": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
            "p_one_sided_improve": round(p_one, 5),
            "p_two_sided": round(p_two, 5),
        }

    # Per-point-value recall breakdown (+2, +3, +4)
    def _val_breakdown(lst: list[dict[str, int]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for v in (2, 3, 4):
            tot = sum(d[f"v{v}_tot"] for d in lst)
            hit = sum(d[f"v{v}_hit"] for d in lst)
            out[f"pts_{v}"] = {
                "hits": hit,
                "total": tot,
                "recall_pct": round(100.0 * hit / max(1, tot), 2),
            }
        return out

    return {
        "n_matches": n,
        "n_gold_point_moments": int(ca["n_gold"].sum()),
        "n_gold_atomic_234": int(ca["n_gold_atomic"].sum()),
        "cand": {
            "n_pred_transitions": int(ca["n_pred"].sum()),
            "any_recall": _summ(c_rec, cr),
            "any_precision": _summ(c_prec, cp),
            "any_f1": _summ(c_f1, cf),
            "value_matched_recall": _summ(c_vrec, cvr),
            "by_point_value": _val_breakdown(cand_counts),
        },
        "legacy": {
            "n_pred_transitions": int(ba["n_pred"].sum()),
            "any_recall": _summ(b_rec, br),
            "any_precision": _summ(b_prec, bp),
            "any_f1": _summ(b_f1, bf),
            "value_matched_recall": _summ(b_vrec, bvr),
            "by_point_value": _val_breakdown(base_counts),
        },
        "paired_vs_legacy": {
            "any_recall": _paired(c_rec, b_rec, cr, br),
            "any_precision": _paired(c_prec, b_prec, cp, bp),
            "any_f1": _paired(c_f1, b_f1, cf, bf),
            "value_matched_recall": _paired(c_vrec, b_vrec, cvr, bvr),
        },
    }


def bootstrap_benchmark_b(
    y_true: np.ndarray,
    cand_prob: np.ndarray,
    cand_thr: float,
    base_prob: np.ndarray,
    base_thr: float = 0.5,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """20,000-draw bootstrap and paired bootstrap for Benchmark B (Submission Detection)."""
    y = np.asarray(y_true, dtype=np.int32)
    cp = np.asarray(cand_prob, dtype=np.float64)
    bp = np.asarray(base_prob, dtype=np.float64)
    c_bin = (cp >= cand_thr).astype(np.int32)
    b_bin = (bp >= base_thr).astype(np.int32)
    n = len(y)

    def _prf(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float, float]:
        tp = float(np.sum((yp == 1) & (yt == 1)))
        fp = float(np.sum((yp == 1) & (yt == 0)))
        fn = float(np.sum((yp == 0) & (yt == 1)))
        prec = tp / max(1.0, tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / max(1.0, tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    c_prec, c_rec, c_f1 = _prf(y, c_bin)
    c_auc = compute_auroc(y, cp)
    b_prec, b_rec, b_f1 = _prf(y, b_bin)
    b_auc = compute_auroc(y, bp)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))

    # Vectorized bootstrap for Precision, Recall, F1
    yb = y[idx]
    cb = c_bin[idx]
    bb = b_bin[idx]

    def _boot_prf(y_mat: np.ndarray, p_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tp = ((p_mat == 1) & (y_mat == 1)).sum(axis=1).astype(np.float64)
        fp = ((p_mat == 1) & (y_mat == 0)).sum(axis=1).astype(np.float64)
        fn = ((p_mat == 0) & (y_mat == 1)).sum(axis=1).astype(np.float64)
        prec = np.where((tp + fp) > 0, tp / np.maximum(1.0, tp + fp), 0.0)
        rec = np.where((tp + fn) > 0, tp / np.maximum(1.0, tp + fn), 0.0)
        f1 = np.where((prec + rec) > 0, 2.0 * prec * rec / np.maximum(1e-12, prec + rec), 0.0)
        return prec, rec, f1

    c_bp, c_br, c_bf = _boot_prf(yb, cb)
    b_bp, b_br, b_bf = _boot_prf(yb, bb)

    # Exact bootstrap AUROC across 20,000 draws using fast vectorized Mann-Whitney pair matrix!
    # For n <= 322, precomputing pair comparison matrix P[i, j] = 1*(s_i > s_j) + 0.5*(s_i == s_j)
    # makes 20,000 exact AUROC draws run in < 0.4 seconds!
    def _fast_boot_auroc(scores: np.ndarray) -> np.ndarray:
        # Pairwise comparison matrix (n, n): pos rows vs neg cols
        s_col = scores[:, None]
        s_row = scores[None, :]
        M = (s_col > s_row).astype(np.float32) + 0.5 * (s_col == s_row).astype(np.float32)
        aucs = np.empty(n_draws, dtype=np.float64)
        # Process in chunks of 2000 draws to keep RAM tiny
        chunk = 2000
        for d0 in range(0, n_draws, chunk):
            d1 = min(n_draws, d0 + chunk)
            sub_idx = idx[d0:d1]
            # Build weight vectors of counts for pos and neg per draw (chunk, n)
            sub_y = y[sub_idx]
            pos_w = np.zeros((d1 - d0, n), dtype=np.float32)
            neg_w = np.zeros((d1 - d0, n), dtype=np.float32)
            rows_r = np.arange(d1 - d0)[:, None]
            np.add.at(pos_w, (rows_r, sub_idx), (sub_y == 1).astype(np.float32))
            np.add.at(neg_w, (rows_r, sub_idx), (sub_y == 0).astype(np.float32))
            num = np.sum((pos_w @ M) * neg_w, axis=1)
            den = pos_w.sum(axis=1) * neg_w.sum(axis=1)
            aucs[d0:d1] = np.where(den > 0, num / np.maximum(1.0, den), 0.5)
        return aucs

    c_bauc = _fast_boot_auroc(cp)
    b_bauc = _fast_boot_auroc(bp)

    def _s_pct(pt: float, arr: np.ndarray) -> dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {
            "pct": round(100.0 * pt, 2),
            "se_pct": round(100.0 * float(np.std(arr, ddof=1)), 2),
            "ci95_pct": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        }

    def _s_val(pt: float, arr: np.ndarray) -> dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {
            "val": round(pt, 4),
            "se": round(float(np.std(arr, ddof=1)), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }

    diff_f1 = c_bf - b_bf
    diff_auc = c_bauc - b_bauc
    return {
        "n_matches": n,
        "n_submissions_gold": int(np.sum(y == 1)),
        "threshold": round(float(cand_thr), 4),
        "cand": {
            "n_pred_submissions": int(np.sum(c_bin == 1)),
            "precision": _s_pct(c_prec, c_bp),
            "recall": _s_pct(c_rec, c_br),
            "f1": _s_pct(c_f1, c_bf),
            "auroc": _s_val(c_auc, c_bauc),
        },
        "legacy": {
            "n_pred_submissions": int(np.sum(b_bin == 1)),
            "precision": _s_pct(b_prec, b_bp),
            "recall": _s_pct(b_rec, b_br),
            "f1": _s_pct(b_f1, b_bf),
            "auroc": _s_val(b_auc, b_bauc),
        },
        "paired_vs_legacy": {
            "delta_f1_pct": round(100.0 * (c_f1 - b_f1), 2),
            "delta_f1_se_pct": round(100.0 * float(np.std(diff_f1, ddof=1)), 2),
            "p_one_sided_f1": round(float(np.mean(diff_f1 <= 0.0)), 5),
            "delta_auroc": round(c_auc - b_auc, 4),
            "delta_auroc_se": round(float(np.std(diff_auc, ddof=1)), 4),
            "p_one_sided_auroc": round(float(np.mean(diff_auc <= 0.0)), 5),
        },
    }


def bootstrap_benchmark_c(
    cand_errs: list[float],
    base_errs: list[float],
    zero_errs: list[float],
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """20,000-draw bootstrap and paired bootstrap for Benchmark C (Day-1 Ref-Blind MAE)."""
    c = np.asarray(cand_errs, dtype=np.float64)
    b = np.asarray(base_errs, dtype=np.float64)
    z = np.asarray(zero_errs, dtype=np.float64)
    n = len(c)
    assert n == len(b) == len(z) and n > 0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))

    def _summ(arr: np.ndarray) -> dict[str, Any]:
        means = arr[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        return {
            "n": n,
            "mean_mae": round(float(arr.mean()), 4),
            "se": round(se, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "exact_pct": round(float(np.mean(arr == 0.0) * 100.0), 2),
            "le2_pct": round(float(np.mean(arr <= 2.0) * 100.0), 2),
        }

    def _paired(arr_c: np.ndarray, arr_b: np.ndarray) -> dict[str, Any]:
        diff = arr_c - arr_b
        boot = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_one = float(np.mean(boot >= 0.0))  # lower MAE is better
        p_two = float(min(1.0, 2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0))))
        se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        return {
            "delta_mae": round(float(diff.mean()), 4),
            "delta_se": round(se, 4),
            "delta_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_one_sided_improve": round(p_one, 5),
            "p_two_sided": round(p_two, 5),
            "wins": int(np.sum(diff < 0.0)),
            "ties": int(np.sum(diff == 0.0)),
            "losses": int(np.sum(diff > 0.0)),
        }

    return {
        "cand_ref_blind": _summ(c),
        "legacy_cv_decision1": _summ(b),
        "zero_0_0_baseline": _summ(z),
        "paired_vs_legacy": _paired(c, b),
        "paired_vs_zero": _paired(c, z),
    }


def _selection_objective(
    align_counts: list[dict[str, int]],
    mae_errs: list[float],
) -> float:
    """Balanced Train-322 inner-fold objective favoring low Ref-Blind MAE + high Transition Alignment."""
    n_g = np.array([d["n_gold"] for d in align_counts], dtype=np.float64)
    gh = np.array([d["gold_hit_any"] for d in align_counts], dtype=np.float64)
    n_p = np.array([d["n_pred"] for d in align_counts], dtype=np.float64)
    ph = np.array([d["pred_hit_any"] for d in align_counts], dtype=np.float64)
    na = np.array([d["n_gold_atomic"] for d in align_counts], dtype=np.float64)
    vh = np.array([d["gold_hit_val"] for d in align_counts], dtype=np.float64)
    _rec, _prec, f1, vrec = _agg_align_from_arrays(n_g, gh, n_p, ph, na, vh)
    mae = float(np.mean(mae_errs))
    # Lower is better: balances MAE with Transition Alignment F1 and Value-Matched Recall
    return mae - 1.40 * f1 - 0.80 * vrec


def main() -> int:
    t0 = time.perf_counter()
    sp = load_strict_split()
    gold = load_allowed_gold_records(sp)
    train_ids = list(sp["train_ids"])
    dev_ids = list(sp["dev_ids"])
    heldout_set = sp["heldout_set"]
    quarantined_set = sp["quarantined_set"]

    # Verify all 409 Stage 2 cache JSONs exist and zero Heldout-103 files exist
    cache_docs: dict[str, dict[str, Any]] = {}
    for mid in train_ids + dev_ids:
        assert mid not in heldout_set and mid not in quarantined_set
        fp = CACHE_409_DIR / f"{mid}.json"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Stage 2 cache file (count check failed): split={sp}")
        d = json.loads(fp.read_text(encoding="utf-8"))
        assert d["match_id"] == mid and mid not in heldout_set
        cache_docs[mid] = d
    assert len(cache_docs) == 409

    # Legacy baseline evaluated deterministically once on all 409 matches
    legacy_dec: dict[str, dict[str, Any]] = {
        mid: score_legacy_cv_decision1_with_engine(gold[mid]) for mid in train_ids + dev_ids
    }

    # Compute Train-322 empirical unsupervised priors (and per-fold inner priors for strict LOVO purity)
    pi_train_all = _compute_empirical_priors(train_ids, cache_docs)

    # Pre-decode all Train-322 matches across the clean candidate grid (fast: ~3-4s total)
    print(
        f"[eval] Evaluating {len(CANDIDATE_GRID)} low-DOF Viterbi/IBJJF candidates "
        f"strictly on Train-322 ({len(train_ids)} matches, 39 streams)...",
        flush=True,
    )
    cand_train_dec: list[dict[str, dict[str, Any]]] = []
    cand_train_align: list[dict[str, dict[str, int]]] = []
    cand_train_err: list[dict[str, float]] = []

    for _ci, params in enumerate(CANDIDATE_GRID):
        d_map: dict[str, dict[str, Any]] = {}
        a_map: dict[str, dict[str, int]] = {}
        e_map: dict[str, float] = {}
        for mid in train_ids:
            dec = decode_match_timeline_and_score(
                cache_docs[mid], params, gold_row=gold[mid], class_priors=pi_train_all
            )
            d_map[mid] = dec
            a_map[mid] = match_alignment_counts(gold[mid], dec["scoring_transitions"], awarded_only=True)
            ga, gb = int(gold[mid]["final_points_a"]), int(gold[mid]["final_points_b"])
            e_map[mid] = err_best(dec["engine_points_a"], dec["engine_points_b"], ga, gb)
        cand_train_dec.append(d_map)
        cand_train_align.append(a_map)
        cand_train_err.append(e_map)

    # Stream-disjoint 39-fold LOVO on Train-322 ONLY
    streams_by_vid: dict[str, list[str]] = defaultdict(list)
    for mid in train_ids:
        streams_by_vid[str(gold[mid].get("video_id") or "")].append(mid)
    train_streams = sorted(streams_by_vid.keys())
    assert len(train_streams) == 39, f"Expected 39 Train-322 streams, found {len(train_streams)}"
    assert not (set(train_streams) & sp["dev_streams"]), "Train/Dev stream overlap!"

    oof_chosen_idx: dict[str, int] = {}
    oof_dec: dict[str, dict[str, Any]] = {}
    oof_sub_cal_prob: dict[str, float] = {}
    oof_sub_cal_thr: dict[str, float] = {}
    oof_sub_raw18_thr: dict[str, float] = {}
    oof_sub_act18_thr: dict[str, float] = {}

    # Pre-extract gold submission labels on Train-322
    y_sub_train = {
        mid: (1 if str(gold[mid].get("end_method") or "").lower() == "submission" else 0)
        for mid in train_ids
    }

    for fold_vid in train_streams:
        val_mids = streams_by_vid[fold_vid]
        in_mids = [m for m in train_ids if str(gold[m].get("video_id") or "") != fold_vid]

        # 1) Select best Viterbi/IBJJF candidate strictly on inner 38 streams
        best_ci = 0
        best_obj = 1e18
        for ci in range(len(CANDIDATE_GRID)):
            obj = _selection_objective(
                [cand_train_align[ci][m] for m in in_mids],
                [cand_train_err[ci][m] for m in in_mids],
            )
            if obj < best_obj:
                best_obj = obj
                best_ci = ci

        # 2) Fit ref-blind submission calibrator + thresholds strictly on inner 38 streams
        X_in = np.stack(
            [_sub_feature_vector(cand_train_dec[best_ci][m]["submission_features"]) for m in in_mids],
            axis=0,
        )
        y_in = np.array([y_sub_train[m] for m in in_mids], dtype=np.float64)
        w_s, b_s, mu_s, sd_s = _fit_l2_logistic(X_in, y_in, l2=3.0)
        p_in = _predict_l2_logistic(X_in, w_s, b_s, mu_s, sd_s)
        thr_cal = _best_f1_threshold(y_in.astype(np.int32), p_in)

        raw18_in = np.array(
            [
                max(
                    cand_train_dec[best_ci][m]["submission_features"]["tail18_raw_sub_pos_max"],
                    cand_train_dec[best_ci][m]["submission_features"]["tail18_raw_sub_noul_max"],
                )
                for m in in_mids
            ],
            dtype=np.float64,
        )
        act18_in = np.array(
            [
                max(
                    cand_train_dec[best_ci][m]["submission_features"]["tail18_active_sub_pos_max"],
                    cand_train_dec[best_ci][m]["submission_features"]["tail18_active_sub_noul_max"],
                )
                for m in in_mids
            ],
            dtype=np.float64,
        )
        thr_raw18 = _best_f1_threshold(y_in.astype(np.int32), raw18_in)
        thr_act18 = _best_f1_threshold(y_in.astype(np.int32), act18_in)

        # 3) Predict out-of-fold on held-out stream fold_vid using strictly inner-38 unsupervised priors
        pi_in = _compute_empirical_priors(in_mids, cache_docs)
        val_decs_fold = [
            decode_match_timeline_and_score(
                cache_docs[m], CANDIDATE_GRID[best_ci], gold_row=gold[m], class_priors=pi_in
            )
            for m in val_mids
        ]
        X_val = np.stack(
            [_sub_feature_vector(vd["submission_features"]) for vd in val_decs_fold],
            axis=0,
        )
        p_val = _predict_l2_logistic(X_val, w_s, b_s, mu_s, sd_s)
        for j, m in enumerate(val_mids):
            oof_chosen_idx[m] = best_ci
            oof_dec[m] = val_decs_fold[j]
            oof_sub_cal_prob[m] = float(p_val[j])
            oof_sub_cal_thr[m] = thr_cal
            oof_sub_raw18_thr[m] = thr_raw18
            oof_sub_act18_thr[m] = thr_act18

    # Inspect candidate stability across 39 Train-322 LOVO folds
    fold_choice_counts = Counter(oof_chosen_idx.values())
    print(f"[eval] Train-322 39-fold LOVO chosen candidate counts: {dict(fold_choice_counts)}", flush=True)

    # Fit ONE final frozen model on ALL Train-322 (ZERO Dev-Val peeking!)
    best_frozen_ci = 0
    best_frozen_obj = 1e18
    grid_summary_train: list[dict[str, Any]] = []
    for ci, params in enumerate(CANDIDATE_GRID):
        al_list = [cand_train_align[ci][m] for m in train_ids]
        er_list = [cand_train_err[ci][m] for m in train_ids]
        obj = _selection_objective(al_list, er_list)
        r, p, f1, vr = _agg_align_from_arrays(
            np.array([d["n_gold"] for d in al_list], dtype=np.float64),
            np.array([d["gold_hit_any"] for d in al_list], dtype=np.float64),
            np.array([d["n_pred"] for d in al_list], dtype=np.float64),
            np.array([d["pred_hit_any"] for d in al_list], dtype=np.float64),
            np.array([d["n_gold_atomic"] for d in al_list], dtype=np.float64),
            np.array([d["gold_hit_val"] for d in al_list], dtype=np.float64),
        )
        grid_summary_train.append(
            {
                "ci": ci,
                "trans_pen": params.trans_pen,
                "dom_switch_pen": params.dom_switch_pen,
                "prior_alpha": params.prior_alpha,
                "takedown_via_scramble": params.takedown_via_scramble,
                "min_hold_sec": params.min_hold_sec,
                "min_transition_conf": params.min_transition_conf,
                "train_mae": round(float(np.mean(er_list)), 4),
                "train_any_recall_pct": round(100.0 * r, 2),
                "train_any_precision_pct": round(100.0 * p, 2),
                "train_any_f1_pct": round(100.0 * f1, 2),
                "train_val_recall_pct": round(100.0 * vr, 2),
                "objective": round(obj, 4),
            }
        )
        if obj < best_frozen_obj:
            best_frozen_obj = obj
            best_frozen_ci = ci

    frozen_params = CANDIDATE_GRID[best_frozen_ci]
    X_tr_all = np.stack(
        [_sub_feature_vector(cand_train_dec[best_frozen_ci][m]["submission_features"]) for m in train_ids],
        axis=0,
    )
    y_tr_all = np.array([y_sub_train[m] for m in train_ids], dtype=np.float64)
    w_frozen, b_frozen, mu_frozen, sd_frozen = _fit_l2_logistic(X_tr_all, y_tr_all, l2=3.0)
    p_tr_all = _predict_l2_logistic(X_tr_all, w_frozen, b_frozen, mu_frozen, sd_frozen)
    frozen_sub_thr = _best_f1_threshold(y_tr_all.astype(np.int32), p_tr_all)
    frozen_raw18_thr = _best_f1_threshold(
        y_tr_all.astype(np.int32),
        np.array(
            [
                max(
                    cand_train_dec[best_frozen_ci][m]["submission_features"]["tail18_raw_sub_pos_max"],
                    cand_train_dec[best_frozen_ci][m]["submission_features"]["tail18_raw_sub_noul_max"],
                )
                for m in train_ids
            ]
        ),
    )
    frozen_act18_thr = _best_f1_threshold(
        y_tr_all.astype(np.int32),
        np.array(
            [
                max(
                    cand_train_dec[best_frozen_ci][m]["submission_features"]["tail18_active_sub_pos_max"],
                    cand_train_dec[best_frozen_ci][m]["submission_features"]["tail18_active_sub_noul_max"],
                )
                for m in train_ids
            ]
        ),
    )

    print(
        f"[eval] FROZEN DecoderParams (ci={best_frozen_ci}): {frozen_params} | "
        f"frozen_sub_thr={frozen_sub_thr} | raw18_thr={frozen_raw18_thr} | act18_thr={frozen_act18_thr}",
        flush=True,
    )

    # ---- Compute Train-322 Strict 39-Fold LOVO Aggregate Metrics ----
    train_align_cand = [
        match_alignment_counts(gold[m], oof_dec[m]["scoring_transitions"], awarded_only=True)
        for m in train_ids
    ]
    train_align_cand_all = [
        match_alignment_counts(gold[m], oof_dec[m]["scoring_transitions"], awarded_only=False)
        for m in train_ids
    ]
    train_align_leg = [
        match_alignment_counts(gold[m], legacy_dec[m]["scoring_transitions"], awarded_only=True)
        for m in train_ids
    ]

    train_bench_a = bootstrap_benchmark_a(train_align_cand, train_align_leg)
    train_bench_a_all = bootstrap_benchmark_a(train_align_cand_all, train_align_leg)

    y_tr_sub = np.array([y_sub_train[m] for m in train_ids], dtype=np.int32)
    leg_tr_sub_p = np.array([legacy_dec[m]["submission_finish_prob"] for m in train_ids], dtype=np.float64)
    oof_cal_p_arr = np.array([oof_sub_cal_prob[m] for m in train_ids], dtype=np.float64)
    oof_cal_thr_med = float(np.median([oof_sub_cal_thr[m] for m in train_ids]))
    oof_raw18_p_arr = np.array(
        [
            max(
                oof_dec[m]["submission_features"]["tail18_raw_sub_pos_max"],
                oof_dec[m]["submission_features"]["tail18_raw_sub_noul_max"],
            )
            for m in train_ids
        ],
        dtype=np.float64,
    )
    oof_act18_p_arr = np.array(
        [
            max(
                oof_dec[m]["submission_features"]["tail18_active_sub_pos_max"],
                oof_dec[m]["submission_features"]["tail18_active_sub_noul_max"],
            )
            for m in train_ids
        ],
        dtype=np.float64,
    )

    train_bench_b_cal = bootstrap_benchmark_b(
        y_tr_sub, oof_cal_p_arr, oof_cal_thr_med, leg_tr_sub_p
    )
    train_bench_b_act18 = bootstrap_benchmark_b(
        y_tr_sub,
        oof_act18_p_arr,
        float(np.median([oof_sub_act18_thr[m] for m in train_ids])),
        leg_tr_sub_p,
    )
    train_bench_b_raw18 = bootstrap_benchmark_b(
        y_tr_sub,
        oof_raw18_p_arr,
        float(np.median([oof_sub_raw18_thr[m] for m in train_ids])),
        leg_tr_sub_p,
    )

    train_c_errs = [
        err_best(
            oof_dec[m]["engine_points_a"],
            oof_dec[m]["engine_points_b"],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    train_leg_errs = [
        err_best(
            legacy_dec[m]["engine_points_a"],
            legacy_dec[m]["engine_points_b"],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    train_zero_errs = [
        err_best(0, 0, int(gold[m]["final_points_a"]), int(gold[m]["final_points_b"]))
        for m in train_ids
    ]
    train_bench_c = bootstrap_benchmark_c(train_c_errs, train_leg_errs, train_zero_errs)

    # ---- SINGLE COLD PASS ON UNTOUCHED DEV-VAL-87 (AGGREGATE ONLY, ZERO PER-MATCH LOGS!) ----
    frozen_with_sub = DecoderParams(
        trans_pen=frozen_params.trans_pen,
        dom_switch_pen=frozen_params.dom_switch_pen,
        min_hold_sec=frozen_params.min_hold_sec,
        min_transition_conf=frozen_params.min_transition_conf,
        sub_noul_boost=frozen_params.sub_noul_boost,
        prior_alpha=frozen_params.prior_alpha,
        reset_prior_bias=frozen_params.reset_prior_bias,
        takedown_to_guard_allowed=frozen_params.takedown_to_guard_allowed,
        takedown_via_scramble=frozen_params.takedown_via_scramble,
        keep_guard_through_turtle=frozen_params.keep_guard_through_turtle,
        score_pass_on_direct_mount=frozen_params.score_pass_on_direct_mount,
        award_time_shift_sec=frozen_params.award_time_shift_sec,
        sub_finish_thr=frozen_sub_thr,
    )
    dev_dec: dict[str, dict[str, Any]] = {}
    dev_sub_cal_prob: dict[str, float] = {}
    for mid in dev_ids:
        assert mid in sp["dev_set"] and mid not in heldout_set
        dec_pre = decode_match_timeline_and_score(
            cache_docs[mid], frozen_params, gold_row=gold[mid], class_priors=pi_train_all
        )
        x_d = _sub_feature_vector(dec_pre["submission_features"])[None, :]
        p_d = float(_predict_l2_logistic(x_d, w_frozen, b_frozen, mu_frozen, sd_frozen)[0])
        dev_sub_cal_prob[mid] = p_d
        dev_dec[mid] = decode_match_timeline_and_score(
            cache_docs[mid],
            frozen_with_sub,
            gold_row=gold[mid],
            class_priors=pi_train_all,
            sub_score_override=p_d,
        )

    dev_align_cand = [
        match_alignment_counts(gold[m], dev_dec[m]["scoring_transitions"], awarded_only=True)
        for m in dev_ids
    ]
    dev_align_cand_all = [
        match_alignment_counts(gold[m], dev_dec[m]["scoring_transitions"], awarded_only=False)
        for m in dev_ids
    ]
    dev_align_leg = [
        match_alignment_counts(gold[m], legacy_dec[m]["scoring_transitions"], awarded_only=True)
        for m in dev_ids
    ]

    dev_bench_a = bootstrap_benchmark_a(dev_align_cand, dev_align_leg)
    dev_bench_a_all = bootstrap_benchmark_a(dev_align_cand_all, dev_align_leg)

    y_dv_sub = np.array(
        [1 if str(gold[m].get("end_method") or "").lower() == "submission" else 0 for m in dev_ids],
        dtype=np.int32,
    )
    leg_dv_sub_p = np.array([legacy_dec[m]["submission_finish_prob"] for m in dev_ids], dtype=np.float64)
    dv_cal_p_arr = np.array([dev_sub_cal_prob[m] for m in dev_ids], dtype=np.float64)
    dv_raw18_p_arr = np.array(
        [
            max(
                dev_dec[m]["submission_features"]["tail18_raw_sub_pos_max"],
                dev_dec[m]["submission_features"]["tail18_raw_sub_noul_max"],
            )
            for m in dev_ids
        ],
        dtype=np.float64,
    )
    dv_act18_p_arr = np.array(
        [
            max(
                dev_dec[m]["submission_features"]["tail18_active_sub_pos_max"],
                dev_dec[m]["submission_features"]["tail18_active_sub_noul_max"],
            )
            for m in dev_ids
        ],
        dtype=np.float64,
    )

    dev_bench_b_cal = bootstrap_benchmark_b(y_dv_sub, dv_cal_p_arr, frozen_sub_thr, leg_dv_sub_p)
    dev_bench_b_act18 = bootstrap_benchmark_b(y_dv_sub, dv_act18_p_arr, frozen_act18_thr, leg_dv_sub_p)
    dev_bench_b_raw18 = bootstrap_benchmark_b(y_dv_sub, dv_raw18_p_arr, frozen_raw18_thr, leg_dv_sub_p)

    dev_c_errs = [
        err_best(
            dev_dec[m]["engine_points_a"],
            dev_dec[m]["engine_points_b"],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in dev_ids
    ]
    dev_leg_errs = [
        err_best(
            legacy_dec[m]["engine_points_a"],
            legacy_dec[m]["engine_points_b"],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in dev_ids
    ]
    dev_zero_errs = [
        err_best(0, 0, int(gold[m]["final_points_a"]), int(gold[m]["final_points_b"]))
        for m in dev_ids
    ]
    dev_bench_c = bootstrap_benchmark_c(dev_c_errs, dev_leg_errs, dev_zero_errs)

    # Save decoded timelines for all 409 matches for Sprint 3 fusion (NEVER print Dev-Val per-match!)
    TIMELINES_409_DIR.mkdir(parents=True, exist_ok=True)
    for mid in train_ids:
        dec_f = decode_match_timeline_and_score(
            cache_docs[mid],
            frozen_with_sub,
            gold_row=gold[mid],
            class_priors=pi_train_all,
            sub_score_override=oof_sub_cal_prob[mid],
        )
        atomic_write_json(TIMELINES_409_DIR / f"{mid}.json", dec_f)
    for mid in dev_ids:
        atomic_write_json(TIMELINES_409_DIR / f"{mid}.json", dev_dec[mid])

    # Save Train-322-ONLY per-match diagnostics (NEVER includes Dev-Val-87!)
    train_diag: list[dict[str, Any]] = []
    for i, mid in enumerate(train_ids):
        rec = gold[mid]
        dec = oof_dec[mid]
        al = train_align_cand[i]
        train_diag.append(
            {
                "match_id": mid,
                "video_id": rec.get("video_id"),
                "uniform": rec.get("uniform"),
                "duration_sec": rec.get("duration_sec"),
                "end_method": rec.get("end_method"),
                "gold_points": [int(rec["final_points_a"]), int(rec["final_points_b"])],
                "s2_points": [dec["engine_points_a"], dec["engine_points_b"]],
                "s2_mae": train_c_errs[i],
                "legacy_points": [legacy_dec[mid]["engine_points_a"], legacy_dec[mid]["engine_points_b"]],
                "legacy_mae": train_leg_errs[i],
                "n_intervals": len(dec["intervals"]),
                "n_scoring_transitions": dec["n_scoring_transitions_awarded"],
                "align": al,
                "sub_cal_prob": round(oof_sub_cal_prob[mid], 4),
                "ref_masked_pct": cache_docs[mid].get("ref_masked_pct", 0.0),
            }
        )
    atomic_write_json(SPRINT2_DIR / "train322_diagnostics.json", train_diag)

    # Aggregate ref-mask & cost summary across 409
    ref_in_all = [float(cache_docs[m].get("ref_in_crop_pct", 0.0)) for m in train_ids + dev_ids]
    ref_mk_all = [float(cache_docs[m].get("ref_masked_pct", 0.0)) for m in train_ids + dev_ids]
    ref_mkg_all = [
        float(cache_docs[m].get("ref_masked_given_in_crop_pct", 0.0)) for m in train_ids + dev_ids
    ]
    n_frms_all = [int(cache_docs[m].get("n_frames", 0)) for m in train_ids + dev_ids]
    s2_cost_409 = sum(float(cache_docs[m].get("cost_usd", 0.0)) for m in train_ids + dev_ids)
    ledger = load_spend_ledger()

    # Position distribution across Train-322 and Dev-Val-87 (aggregate only)
    pos_time_train: Counter[str] = Counter()
    for mid in train_ids:
        for iv in oof_dec[mid]["intervals"]:
            pos_time_train[iv["state"]] += float(iv["duration_sec"])
    tot_t_tr = max(1.0, sum(pos_time_train.values()))
    pos_share_train = {k: round(100.0 * v / tot_t_tr, 2) for k, v in pos_time_train.most_common()}

    results = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_sec": round(time.perf_counter() - t0, 2),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "split_invariant": {
            "train_matches": len(train_ids),
            "train_streams": len(train_streams),
            "dev_val_matches": len(dev_ids),
            "dev_val_streams": len(sp["dev_streams"]),
            "heldout_locked_touched": 0,
            "quarantined_touched": 0,
        },
        "hygiene_and_spend": {
            "mean_frames_per_match": round(float(np.mean(n_frms_all)), 2),
            "ref_in_crop_pct": round(float(np.mean(ref_in_all)), 2),
            "ref_masked_pct": round(float(np.mean(ref_mk_all)), 2),
            "ref_masked_given_in_crop_pct": round(float(np.mean(ref_mkg_all)), 2),
            "stage2_409_api_usd": round(s2_cost_409, 4),
            "mean_cost_per_match_usd": round(s2_cost_409 / 409.0, 5),
            "cumulative_total_api_usd": round(float(ledger.get("total_pricing_table_usd", 0.0)), 4),
            "budget_cap_usd": 10.00,
        },
        "frozen_decoder": {
            "candidate_index": best_frozen_ci,
            "trans_pen": frozen_params.trans_pen,
            "dom_switch_pen": frozen_params.dom_switch_pen,
            "prior_alpha": frozen_params.prior_alpha,
            "takedown_via_scramble": frozen_params.takedown_via_scramble,
            "keep_guard_through_turtle": frozen_params.keep_guard_through_turtle,
            "award_time_shift_sec": frozen_params.award_time_shift_sec,
            "min_hold_sec": frozen_params.min_hold_sec,
            "min_transition_conf": frozen_params.min_transition_conf,
            "train322_empirical_priors": {
                k: round(float(v), 5) for k, v in zip(CANONICAL_POSITIONS, pi_train_all, strict=True)
            },
            "sub_cal_threshold": frozen_sub_thr,
            "sub_act18_threshold": frozen_act18_thr,
            "sub_raw18_threshold": frozen_raw18_thr,
            "sub_cal_weights": [round(float(x), 4) for x in w_frozen.tolist()],
            "sub_cal_bias": round(float(b_frozen), 4),
            "lovo_fold_choices": {str(k): int(v) for k, v in fold_choice_counts.items()},
        },
        "legacy_baseline_audit": {
            "note": (
                "Legacy cv_decision1_v1 state_changes in matches_gold.jsonl were generated by "
                "scripts/grow_cv_decision1_states.py, which anchored keyframes directly at "
                "gold HUD scoring_moments (t_m - 4.0s and t_m - 0.5s) and did not mask the referee. "
                "Sprint 2 is 100% blind to gold HUD timestamps and 99.59% ref-masked when referee is in crop."
            ),
        },
        "train322_grid_search": grid_summary_train,
        "train322_position_time_share_pct": pos_share_train,
        "train322_lovo": {
            "benchmark_a_alignment_awarded": train_bench_a,
            "benchmark_a_alignment_all_emitted": train_bench_a_all,
            "benchmark_b_submission_calibrated": train_bench_b_cal,
            "benchmark_b_submission_active18s": train_bench_b_act18,
            "benchmark_b_submission_raw18s": train_bench_b_raw18,
            "benchmark_c_ref_blind_mae": train_bench_c,
        },
        "dev_val87_cold": {
            "benchmark_a_alignment_awarded": dev_bench_a,
            "benchmark_a_alignment_all_emitted": dev_bench_a_all,
            "benchmark_b_submission_calibrated": dev_bench_b_cal,
            "benchmark_b_submission_active18s": dev_bench_b_act18,
            "benchmark_b_submission_raw18s": dev_bench_b_raw18,
            "benchmark_c_ref_blind_mae": dev_bench_c,
        },
    }
    atomic_write_json(SPRINT2_DIR / "sprint2_results.json", results)

    # Print clean aggregate-only summary (ZERO Dev-Val per-match info!)
    for label, blk in [
        ("TRAIN-322 (39-Fold LOVO)", results["train322_lovo"]),
        ("COLD DEV-VAL-87 (Frozen)", results["dev_val87_cold"]),
    ]:
        ba = blk["benchmark_a_alignment_awarded"]
        bb_c = blk["benchmark_b_submission_calibrated"]
        bb_a = blk["benchmark_b_submission_active18s"]
        bb_r = blk["benchmark_b_submission_raw18s"]
        bc = blk["benchmark_c_ref_blind_mae"]
        print(f"\n================ {label} ================", flush=True)
        print(
            f"  [Bench A: Transition Alignment (n_pts={ba['n_gold_point_moments']}, atomic234={ba['n_gold_atomic_234']})]\n"
            f"    Any Recall:   S2={ba['cand']['any_recall']['pct']:.2f}% +/- {ba['cand']['any_recall']['se_pct']:.2f}% "
            f"vs Leg={ba['legacy']['any_recall']['pct']:.2f}% (delta={ba['paired_vs_legacy']['any_recall']['delta_pct']:+.2f}%, p={ba['paired_vs_legacy']['any_recall']['p_one_sided_improve']:.5f})\n"
            f"    Any Prec/F1:  S2={ba['cand']['any_precision']['pct']:.2f}% / {ba['cand']['any_f1']['pct']:.2f}% "
            f"vs Leg={ba['legacy']['any_precision']['pct']:.2f}% / {ba['legacy']['any_f1']['pct']:.2f}% (dF1={ba['paired_vs_legacy']['any_f1']['delta_pct']:+.2f}%, p={ba['paired_vs_legacy']['any_f1']['p_one_sided_improve']:.5f})\n"
            f"    Val-Matched:  S2={ba['cand']['value_matched_recall']['pct']:.2f}% +/- {ba['cand']['value_matched_recall']['se_pct']:.2f}% "
            f"vs Leg={ba['legacy']['value_matched_recall']['pct']:.2f}% (delta={ba['paired_vs_legacy']['value_matched_recall']['delta_pct']:+.2f}%, p={ba['paired_vs_legacy']['value_matched_recall']['p_one_sided_improve']:.5f})\n"
            f"      By pts S2:  +2={ba['cand']['by_point_value']['pts_2']['recall_pct']:.1f}%, +3={ba['cand']['by_point_value']['pts_3']['recall_pct']:.1f}%, +4={ba['cand']['by_point_value']['pts_4']['recall_pct']:.1f}%\n"
            f"      By pts Leg: +2={ba['legacy']['by_point_value']['pts_2']['recall_pct']:.1f}%, +3={ba['legacy']['by_point_value']['pts_3']['recall_pct']:.1f}%, +4={ba['legacy']['by_point_value']['pts_4']['recall_pct']:.1f}%",
            flush=True,
        )
        print(
            f"  [Bench B: Submission Detection (gold_subs={bb_c['n_submissions_gold']}/{bb_c['n_matches']})]\n"
            f"    Ref-Blind Calibrated: P={bb_c['cand']['precision']['pct']:.2f}% R={bb_c['cand']['recall']['pct']:.2f}% "
            f"F1={bb_c['cand']['f1']['pct']:.2f}% +/- {bb_c['cand']['f1']['se_pct']:.2f}% | "
            f"AUROC={bb_c['cand']['auroc']['val']:.4f} +/- {bb_c['cand']['auroc']['se']:.4f} (p_auc={bb_c['paired_vs_legacy']['p_one_sided_auroc']:.5f})\n"
            f"    Active-18s Sub State: P={bb_a['cand']['precision']['pct']:.2f}% R={bb_a['cand']['recall']['pct']:.2f}% "
            f"F1={bb_a['cand']['f1']['pct']:.2f}% | AUROC={bb_a['cand']['auroc']['val']:.4f}\n"
            f"    Raw-18s Sub State:    P={bb_r['cand']['precision']['pct']:.2f}% R={bb_r['cand']['recall']['pct']:.2f}% "
            f"F1={bb_r['cand']['f1']['pct']:.2f}% | AUROC={bb_r['cand']['auroc']['val']:.4f}\n"
            f"    Legacy cv_decision1:  F1={bb_c['legacy']['f1']['pct']:.2f}% | AUROC={bb_c['legacy']['auroc']['val']:.4f}",
            flush=True,
        )
        print(
            f"  [Bench C: Day-1 Ref-Blind Athlete-Only IBJJF Points MAE]\n"
            f"    Sprint 2 Ref-Blind: MAE={bc['cand_ref_blind']['mean_mae']:.4f} +/- {bc['cand_ref_blind']['se']:.4f} "
            f"| Exact={bc['cand_ref_blind']['exact_pct']:.2f}% | <=2={bc['cand_ref_blind']['le2_pct']:.2f}%\n"
            f"    Legacy cv_dec1_v1:  MAE={bc['legacy_cv_decision1']['mean_mae']:.4f} +/- {bc['legacy_cv_decision1']['se']:.4f} "
            f"| Exact={bc['legacy_cv_decision1']['exact_pct']:.2f}% | <=2={bc['legacy_cv_decision1']['le2_pct']:.2f}%\n"
            f"    Delta vs Legacy:    {bc['paired_vs_legacy']['delta_mae']:+.4f} +/- {bc['paired_vs_legacy']['delta_se']:.4f} "
            f"(p_one={bc['paired_vs_legacy']['p_one_sided_improve']:.5f}, W/T/L={bc['paired_vs_legacy']['wins']}/{bc['paired_vs_legacy']['ties']}/{bc['paired_vs_legacy']['losses']})",
            flush=True,
        )

    print(
        f"\n[eval] Wrote sprint2_results.json + timelines_409/ (409 matches) + train322_diagnostics.json in {results['eval_sec']}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
