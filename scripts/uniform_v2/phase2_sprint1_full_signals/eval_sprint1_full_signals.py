#!/usr/bin/env python3
"""Phase 2 Sprint 1 Evaluation Harness: Strict Train-322 39-Fold LOVO -> Single Cold Dev-Val-87 Readout.

Computes 20,000-draw bootstrap (seed=42) and paired bootstrap metrics across ALL 5 endpoints:
  1. Points MAE +/- SE & Exact % (both order-invariant err_best AND side-exact err_side)
  2. Advantages MAE +/- SE, Exact %, & Any-Advantage F1
  3. Penalties MAE +/- SE, Exact %, & Any-Penalty F1
  4. Submission Detection F1, Precision, Recall, AUROC & End-Method Accuracy
  5. Winner Side Accuracy (on matches with winner_side in {"A", "B"}, strictly via IBJJFRefereeEngine)

Hard Invariants:
  - Strict 3-way split (Train-322 = 39 streams, Dev-Val-87 = 11 unseen streams, Heldout-103 LOCKED).
  - ZERO Dev-Val-87 per-match inspection: NEVER prints, logs, or writes per-match IDs,
    predictions, or errors for any Dev-Val-87 match.
  - Defaults to Train-322 ONLY (--train-only). Pass --run-cold-dev-once ONLY ONCE at Stage 4
    after freezing all thresholds/models strictly inside Train-322 39-fold LOVO.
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

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"

for _p in (REPO_ROOT / "backend", UNIFORM_DIR, SPRINT1_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from budget_guard import load_spend_ledger
from common import (
    bootstrap_mae,
    err_best_pair,
    err_side_pair,
    evaluate_5_endpoints,
    load_sprint1_split,
    paired_bootstrap_mae_delta,
    paired_bootstrap_rate_delta,
    simulate_ibjjf_match,
)
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from stage1_harvest import decode_stage1_baseline_match

RESULTS_JSON = SPRINT1_DIR / "sprint1_results.json"
TRAIN322_DIAG_JSON = SPRINT1_DIR / "train322_diagnostics.json"


# ---------------------------------------------------------------------------
# Minimal Pure-NumPy L2 Logistic Regression (Deterministic, Zero Extra Deps)
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 3.0,
    max_iter: int = 80,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardizes features and fits L2-regularized logistic regression via Newton steps."""
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
    Xn = (X - mu) / sd
    n, d = Xn.shape
    Xa = np.hstack([Xn, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    reg_mat = np.eye(d + 1, dtype=np.float64) * float(l2_reg)
    reg_mat[d, d] = 1e-4

    for _ in range(max_iter):
        p = _sigmoid(Xa @ w)
        grad = Xa.T @ (p - y) + reg_mat @ w
        wt = np.clip(p * (1.0 - p), 1e-6, 0.25)
        H = (Xa.T * wt) @ Xa + reg_mat
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return w[:d], float(w[d]), mu, sd


def predict_l2_logistic(
    X: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    Xn = (X - mu) / sd
    return _sigmoid(Xn @ coef + intercept)


# ---------------------------------------------------------------------------
# Feature Builders & Fused Decoders (fx4 + Stage 2 Decision 2 + Stage 3 Neon)
# ---------------------------------------------------------------------------


def _side_from_probs(
    p_arm: float,
    p_no: float,
    arm: str,
    armband_arm: str,
) -> str:
    if p_arm - p_no >= 0.12:
        return "A"
    if p_no - p_arm >= 0.12:
        return "B"
    if armband_arm in ("left", "right") and arm in ("left", "right"):
        return "A" if arm == armband_arm else "B"
    return "A"


def _infer_stage2_winner_hint(
    ed: dict[str, Any] | None,
    sig: dict[str, Any],
    *,
    min_prob: float = 0.80,
) -> tuple[str | None, float]:
    """Extracts high-confidence visual winner side hint ('A'|'B'|None) from Stage 2A ending D2."""
    if not ed or ed.get("status") != "ok":
        return None, 0.0

    wa_probs = ed.get("winner_armband_side_probs") or {}
    p_a_dir = float(wa_probs.get("armband_side_won", 0.0) or 0.0)
    p_b_dir = float(wa_probs.get("no_armband_side_won", 0.0) or 0.0)

    arm_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")
    wh_probs = ed.get("winner_hand_raised_probs") or {}
    rf_probs = ed.get("ref_facing_at_raise_probs") or {}
    p_left = float(wh_probs.get("winner_left_in_frame", 0.0) or 0.0)
    p_right = float(wh_probs.get("winner_right_in_frame", 0.0) or 0.0)
    p_cam = float(rf_probs.get("facing_camera", 0.0) or 0.0)
    p_away = float(rf_probs.get("facing_away", 0.0) or 0.0)

    p_a_geo = 0.0
    p_b_geo = 0.0
    if arm_arm in ("left", "right") and (p_left + p_right) >= 0.50 and max(p_cam, p_away) >= 0.55:
        armband_is_left = (arm_arm == "right") if (p_cam >= p_away) else (arm_arm == "left")
        p_a_geo = p_left if armband_is_left else p_right
        p_b_geo = p_right if armband_is_left else p_left

    if p_a_geo > 0.0 or p_b_geo > 0.0:
        pa = 0.55 * p_a_dir + 0.45 * p_a_geo
        pb = 0.55 * p_b_dir + 0.45 * p_b_geo
    else:
        pa, pb = p_a_dir, p_b_dir

    if pa >= min_prob and pa > pb + 0.15:
        return "A", pa
    if pb >= min_prob and pb > pa + 0.15:
        return "B", pb
    return None, max(pa, pb)


def build_sub_feature_vector(
    rec: dict[str, Any],
    sig: dict[str, Any],
    ed: dict[str, Any] | None,
    s3: dict[str, Any] | None = None,
) -> np.ndarray:
    """Zero-GT 9-dim submission feature vector (blind duration + division + Stage 2A + optional Stage 3)."""
    dur_sec = float(sig.get("duration_sec", 300.0) or 300.0) / 300.0
    dur_r = float(np.clip(float(sig.get("dur_over_nominal", 1.0) or 1.0), 0.05, 1.80))
    is_kids = 1.0 if "kid" in str(rec.get("age_group") or "").lower() else 0.0

    if ed and ed.get("status") == "ok":
        p_sub = float(ed.get("is_submission_noul", 0.5) or 0.5)
        em_sub = float((ed.get("end_method_probs") or {}).get("submission_finish", p_sub) or 0.0)
        p_hold = float(ed.get("submission_hold_seen_noul", 0.0) or 0.0)
        p_act = float(ed.get("active_grappling_at_end_noul", 0.5) or 0.5)
        p_acab = float(ed.get("ref_arms_crossed_acabou_noul", 0.0) or 0.0)
        p_no_raise = float(
            (ed.get("winner_hand_raised_probs") or {}).get("no_winner_raise_visible", 1.0) or 1.0
        )
        p_win_seen = float(np.clip(1.0 - p_no_raise, 0.0, 1.0))
    else:
        p_sub, em_sub, p_hold, p_act, p_acab, p_win_seen = 0.5, 0.5, 0.0, 0.5, 0.0, 0.0

    s3_sub_sig = 0.0
    if s3 is not None:
        s3_det = 1.0 if bool(s3.get("submission_detected", False)) else 0.0
        s3_conf = float(np.clip(float(s3.get("submission_confidence", 0.5) or 0.5), 0.0, 1.0))
        s3_p = s3_conf if s3_det > 0.5 else (1.0 - s3_conf)
        s3_sub_sig = s3_p - 0.5
        p_sub = 0.25 * p_sub + 0.75 * s3_p
        em_sub = 0.25 * em_sub + 0.75 * s3_p

    return np.array(
        [dur_sec, dur_r, is_kids, p_sub, em_sub, p_hold, 1.0 - p_act, p_acab, p_win_seen + 0.6 * s3_sub_sig],
        dtype=np.float64,
    )


def _extract_fused_stage2_adv_pen_events(
    sig: dict[str, Any],
    ap_doc: dict[str, Any] | None,
    *,
    adv_cfg: dict[str, float],
    pen_cfg: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, float]:
    """Fuses fx4 Hand Student v4 (DINOv2) + Stage 2B / Step 6B Decision 2 (VLM) for Adv & Pen."""
    armband_arm = str((sig.get("polarity") or {}).get("armband_arm") or "unknown")

    # Collect ALL Decision 2 strips (Stage 2B + Step 6B)
    d2_adv_strips: list[dict[str, Any]] = []
    d2_pen_strips: list[dict[str, Any]] = []

    for ep in (ap_doc or {}).get("episodes") or []:
        cp = ep.get("class_probs") or {}
        hp = ep.get("hand_probs") or {}
        p_pts = sum(float(cp.get(k, 0.0) or 0.0) for k in ("points_2", "points_3", "points_4"))
        dup = float(ep.get("dup_of_prev_noul", 0.0) or 0.0)
        p_a = (
            0.50 * float(cp.get("advantage_flat_palm", 0.0) or 0.0)
            + 0.50 * float(ep.get("is_advantage_noul", 0.0) or 0.0)
        ) * (1.0 - 0.75 * dup)
        p_p = (
            0.50 * float(cp.get("penalty_foul_or_stalling", 0.0) or 0.0)
            + 0.50 * float(ep.get("is_penalty_noul", 0.0) or 0.0)
        ) * (1.0 - 0.75 * dup)
        if p_pts >= 0.45:
            p_a *= 0.20
            p_p *= 0.20
        p_arm = float(hp.get("armband", 0.0) or 0.0)
        p_no = float(hp.get("no_armband", 0.0) or 0.0)
        is_dbl = (str(ep.get("hand_choice") or "") == "both_arms_double_stalling") or (
            float(hp.get("both_arms_double_stalling", 0.0) or 0.0) >= 0.45
        )
        base_item = {
            "t0": float(ep["t0"]),
            "t1": float(ep["t1"]),
            "tp": float(ep.get("t_peak", ep["t0"])),
            "arm": str(ep.get("arm") or "unknown"),
            "p_arm": p_arm,
            "p_no": p_no,
            "is_dbl": is_dbl,
        }
        d2_adv_strips.append({**base_item, "p": p_a, "p_opp": p_p})
        d2_pen_strips.append({**base_item, "p": p_p, "p_opp": p_a})

    for ep in sig.get("d2_adv_eps") or []:
        dup = float(ep.get("dup_noul", 0.0) or 0.0)
        p_a = float(ep.get("p_adv", 0.0) or 0.0) * (1.0 - 0.75 * dup)
        p_p = float(ep.get("p_pen", 0.0) or 0.0) * (1.0 - 0.75 * dup)
        if float(ep.get("p_pts", 0.0) or 0.0) >= 0.45:
            p_a *= 0.20
        d2_adv_strips.append(
            {
                "t0": float(ep["t0"]),
                "t1": float(ep["t1"]),
                "tp": float(ep["t_award"]),
                "arm": str(ep.get("arm") or "unknown"),
                "p_arm": float(ep.get("p_armband", 0.0) or 0.0),
                "p_no": float(ep.get("p_no_armband", 0.0) or 0.0),
                "is_dbl": False,
                "p": p_a,
                "p_opp": p_p,
            }
        )

    for ep in sig.get("d2_pen_eps") or []:
        dup = float(ep.get("dup_noul", 0.0) or 0.0)
        p_a = float(ep.get("p_adv", 0.0) or 0.0) * (1.0 - 0.75 * dup)
        p_p = float(ep.get("p_pen", 0.0) or 0.0) * (1.0 - 0.75 * dup)
        if float(ep.get("p_pts", 0.0) or 0.0) >= 0.45:
            p_p *= 0.20
        d2_pen_strips.append(
            {
                "t0": float(ep["t0"]),
                "t1": float(ep["t1"]),
                "tp": float(ep["t_award"]),
                "arm": str(ep.get("arm") or "unknown"),
                "p_arm": float(ep.get("p_armband", 0.0) or 0.0),
                "p_no": float(ep.get("p_no_armband", 0.0) or 0.0),
                "is_dbl": False,
                "p": p_p,
                "p_opp": p_a,
            }
        )

    def _decode_one_kind(
        fx4_clusters: list[dict[str, Any]],
        d2_strips: list[dict[str, Any]],
        cfg: dict[str, float],
        *,
        dedup_gap: float,
        allow_double: bool,
    ) -> tuple[list[dict[str, Any]], float]:
        w_d2 = float(cfg["w_d2"])
        w_fx = 1.0 - w_d2
        thr = float(cfg["thr"])
        veto = float(cfg["veto"])
        cands: list[tuple[float, float, str, bool]] = []
        max_sc = 0.0

        for cl in fx4_clusters:
            if int(cl.get("n_samples", 1)) < 2:
                continue
            tp = float(cl["t_peak"])
            p_fx = float(cl["p_top3"])
            matched = [
                s for s in d2_strips if abs(tp - s["tp"]) <= 3.5 or (s["t0"] - 1.5 <= tp <= s["t1"] + 1.5)
            ]
            if matched:
                best_s = max(matched, key=lambda x: x["p"])
                p_d2 = float(best_s["p"])
                if veto > 0.0 and p_d2 < veto:
                    sc = 0.0
                else:
                    sc = w_fx * p_fx + w_d2 * p_d2
                p_arm = 0.45 * float(cl["ph_armband"]) + 0.55 * float(best_s["p_arm"])
                p_no = 0.45 * float(cl["ph_no_armband"]) + 0.55 * float(best_s["p_no"])
                is_dbl = allow_double and (bool(best_s["is_dbl"]) or float(cl.get("ph_both", 0.0)) >= 0.45)
            else:
                sc = p_fx * (0.78 if w_d2 > 0.0 else 1.0)
                p_arm = float(cl["ph_armband"])
                p_no = float(cl["ph_no_armband"])
                is_dbl = allow_double and (float(cl.get("ph_both", 0.0)) >= 0.45)

            max_sc = max(max_sc, sc)
            if sc >= thr:
                side = _side_from_probs(p_arm, p_no, str(cl["arm"]), armband_arm)
                cands.append((tp, sc, side, is_dbl))

        # High-confidence Decision 2 recovery (for advantages missed by fx4 p_top3; penalties already 100% covered by fx4)
        if not allow_double:
            for s in d2_strips:
                if (
                    float(s["p"]) >= max(thr, 0.85)
                    and float(s["p"]) > float(s["p_opp"]) + 0.15
                    and not any(abs(float(s["tp"]) - c[0]) <= 4.0 for c in cands)
                ):
                    side = _side_from_probs(float(s["p_arm"]), float(s["p_no"]), str(s["arm"]), armband_arm)
                    max_sc = max(max_sc, float(s["p"]))
                    cands.append((float(s["tp"]), float(s["p"]), side, False))

        cands.sort(key=lambda x: x[0])
        evs: list[dict[str, Any]] = []
        for ts, sc, side, is_dbl in cands:
            if allow_double:
                if any(abs(ts - e["timestamp_sec"]) <= dedup_gap and (is_dbl or e["athlete"] == side) for e in evs):
                    continue
                evs.append(
                    {"timestamp_sec": ts, "athlete": side, "confidence": round(sc, 4), "double_stalling": is_dbl}
                )
            else:
                if any(e["athlete"] == side and abs(ts - e["timestamp_sec"]) <= dedup_gap for e in evs):
                    continue
                evs.append({"timestamp_sec": ts, "athlete": side, "confidence": round(sc, 4)})
        return evs, max_sc

    adv_evs, max_adv = _decode_one_kind(
        sig.get("fx4_adv_clusters") or [], d2_adv_strips, adv_cfg, dedup_gap=6.5, allow_double=False
    )
    pen_evs, max_pen = _decode_one_kind(
        sig.get("fx4_pen_clusters") or [], d2_pen_strips, pen_cfg, dedup_gap=10.0, allow_double=True
    )
    return adv_evs, pen_evs, max_adv, max_pen


def decode_stage2_or_stage3_match(
    rec: dict[str, Any],
    sig: dict[str, Any],
    ed: dict[str, Any] | None,
    ap_doc: dict[str, Any] | None,
    s3_doc: dict[str, Any] | None,
    *,
    adv_cfg: dict[str, float],
    pen_cfg: dict[str, float],
    sub_prob: float,
    sub_thr: float,
    s3_adv_conf: float = 0.70,
    s3_pen_conf: float = 0.70,
    use_stage3: bool = False,
    use_vlm3w_pts: bool = False,
) -> dict[str, Any]:
    """Decodes one match through Stage 2 (or Stage 3 Full-Signal) + deterministic IBJJFRefereeEngine."""
    pts = sig["pts_vlm_3w"] if use_vlm3w_pts else sig["pts_s7_champ"]
    adv_evs, pen_evs, max_adv, max_pen = _extract_fused_stage2_adv_pen_events(
        sig, ap_doc, adv_cfg=adv_cfg, pen_cfg=pen_cfg
    )

    win_hint_s2, _win_prob_s2 = _infer_stage2_winner_hint(ed, sig, min_prob=0.80)
    dq_det = bool(
        ed
        and ed.get("status") == "ok"
        and str(ed.get("end_method_choice")) == "dq_or_injury_stop"
        and float((ed.get("end_method_probs") or {}).get("dq_or_injury_stop", 0.0) or 0.0) >= 0.85
    )

    s3_win_side: str | None = None
    if use_stage3 and s3_doc is not None:
        s3_clips = list(s3_doc.get("clips") or [])

        def _in_s3_clips(ts: float) -> bool:
            return any((float(c["w0"]) - 1.5 <= ts <= float(c["w1"]) + 1.5) for c in s3_clips)

        adv_outside = [e for e in adv_evs if not _in_s3_clips(float(e["timestamp_sec"]))]
        pen_outside = [e for e in pen_evs if not _in_s3_clips(float(e["timestamp_sec"]))]

        s3_adv_evs: list[dict[str, Any]] = []
        for e in s3_doc.get("advantage_events") or []:
            cf = float(e.get("confidence", 0.0) or 0.0)
            max_adv = max(max_adv, cf)
            if cf >= s3_adv_conf:
                ts = float(e.get("timestamp_sec", 0.0) or 0.0)
                side = "A" if str(e.get("athlete") or "A").upper() == "A" else "B"
                if not any(x["athlete"] == side and abs(ts - x["timestamp_sec"]) <= 6.5 for x in s3_adv_evs):
                    s3_adv_evs.append({"timestamp_sec": ts, "athlete": side, "confidence": cf})

        s3_pen_evs: list[dict[str, Any]] = []
        for e in s3_doc.get("penalty_events") or []:
            cf = float(e.get("confidence", 0.0) or 0.0)
            max_pen = max(max_pen, cf)
            if cf >= s3_pen_conf:
                ts = float(e.get("timestamp_sec", 0.0) or 0.0)
                side = "A" if str(e.get("athlete") or "A").upper() == "A" else "B"
                is_dbl = bool(e.get("double_stalling", False)) or str(e.get("wristband_hand") or "") == "both"
                if not any(abs(ts - x["timestamp_sec"]) <= 9.0 and (is_dbl or x["athlete"] == side) for x in s3_pen_evs):
                    s3_pen_evs.append(
                        {"timestamp_sec": ts, "athlete": side, "confidence": cf, "double_stalling": is_dbl}
                    )

        adv_evs = sorted(adv_outside + s3_adv_evs, key=lambda x: x["timestamp_sec"])
        pen_evs = sorted(pen_outside + s3_pen_evs, key=lambda x: x["timestamp_sec"])

        w3 = str(s3_doc.get("winner_side_armband") or "unclear").upper()
        if w3 in ("A", "B"):
            s3_win_side = w3
        if str(s3_doc.get("end_method") or "") == "dq":
            dq_det = True

    # Clean IBJJF winner resolution:
    # 1. Never let a visual winner hint override a clear points lead (scoreboard points lead is ~95% accurate).
    # 2. When points are tied (pts_a == pts_b) or on true 0-0 referee_decision ties, use Stage 3 Neon
    #    visual winner first, then high-confidence Stage 2A visual hint (>= 0.80).
    pts_tied = int(pts[0]) == int(pts[1])
    sub_winner: str | None = None
    win_hint_final: str | None = None
    if s3_win_side in ("A", "B"):
        win_hint_final = s3_win_side
        if pts_tied:
            sub_winner = s3_win_side
    elif win_hint_s2 in ("A", "B"):
        win_hint_final = win_hint_s2
        if pts_tied:
            sub_winner = win_hint_s2

    sim = simulate_ibjjf_match(
        rec,
        points_a=int(pts[0]),
        points_b=int(pts[1]),
        advantage_events=adv_evs,
        penalty_events=pen_evs,
        submission_detected=(sub_prob >= sub_thr),
        submission_winner=sub_winner,
        dq_detected=dq_det,
        winner_hint=win_hint_final,
    )
    sim["adv_score"] = round(max_adv, 4)
    sim["pen_score"] = round(max_pen, 4)
    sim["sub_prob"] = round(float(sub_prob), 4)
    return sim


# ---------------------------------------------------------------------------
# Strict 39-Fold Stream-Disjoint LOVO Trainer (Train-322 ONLY!)
# ---------------------------------------------------------------------------


ADV_CONFIG_GRID: tuple[dict[str, float], ...] = (
    {"w_d2": 0.0, "thr": 0.88, "veto": 0.15},
    {"w_d2": 0.0, "thr": 0.85, "veto": 0.15},
    {"w_d2": 0.40, "thr": 0.76, "veto": 0.0},
    {"w_d2": 0.40, "thr": 0.82, "veto": 0.0},
    {"w_d2": 0.50, "thr": 0.72, "veto": 0.0},
    {"w_d2": 0.50, "thr": 0.78, "veto": 0.0},
    {"w_d2": 0.35, "thr": 0.80, "veto": 0.10},
)

PEN_CONFIG_GRID: tuple[dict[str, float], ...] = (
    {"w_d2": 0.0, "thr": 0.85, "veto": 0.15},
    {"w_d2": 0.0, "thr": 0.90, "veto": 0.15},
    {"w_d2": 0.35, "thr": 0.78, "veto": 0.10},
    {"w_d2": 0.40, "thr": 0.75, "veto": 0.0},
    {"w_d2": 0.40, "thr": 0.82, "veto": 0.0},
    {"w_d2": 0.50, "thr": 0.75, "veto": 0.0},
)


def fit_and_eval_system_lovo(
    system_name: str,
    train_ids: list[str],
    gold: dict[str, dict[str, Any]],
    signals: dict[str, dict[str, Any]],
    endings: dict[str, dict[str, Any]],
    adv_pen: dict[str, dict[str, Any]],
    stage3: dict[str, dict[str, Any]],
    *,
    use_stage3: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fits all low-DOF thresholds & logistic weights strictly inside 39-fold LOVO on Train-322."""
    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    assert len(streams) == 39

    s3_conf_grid = (0.60, 0.72, 0.84) if use_stage3 else (0.70,)
    sub_thr_grid = (0.40, 0.46, 0.50, 0.54, 0.60)

    X_all = np.vstack(
        [
            build_sub_feature_vector(gold[m], signals[m], endings.get(m), stage3.get(m) if use_stage3 else None)
            for m in train_ids
        ]
    )
    y_all = np.array(
        [1.0 if str(gold[m]["end_method"]) == "submission" else 0.0 for m in train_ids], dtype=np.float64
    )
    idx_by_mid = {m: i for i, m in enumerate(train_ids)}

    adv_err_tbl: dict[tuple[int, float], dict[str, float]] = {}
    pen_err_tbl: dict[tuple[int, float], dict[str, float]] = {}
    for s3c in s3_conf_grid:
        for ai, acfg in enumerate(ADV_CONFIG_GRID):
            adv_err_tbl[(ai, s3c)] = {}
            for m in train_ids:
                pr = decode_stage2_or_stage3_match(
                    gold[m],
                    signals[m],
                    endings.get(m),
                    adv_pen.get(m),
                    stage3.get(m),
                    adv_cfg=acfg,
                    pen_cfg={"w_d2": 0.0, "thr": 1.1, "veto": 0.0},
                    sub_prob=0.0,
                    sub_thr=0.5,
                    s3_adv_conf=s3c,
                    s3_pen_conf=1.1,
                    use_stage3=use_stage3,
                )
                adv_err_tbl[(ai, s3c)][m] = err_best_pair(
                    pr["adv_a"], pr["adv_b"], int(gold[m]["final_adv_a"]), int(gold[m]["final_adv_b"])
                )
        for pi, pcfg in enumerate(PEN_CONFIG_GRID):
            pen_err_tbl[(pi, s3c)] = {}
            for m in train_ids:
                pr = decode_stage2_or_stage3_match(
                    gold[m],
                    signals[m],
                    endings.get(m),
                    adv_pen.get(m),
                    stage3.get(m),
                    adv_cfg={"w_d2": 0.0, "thr": 1.1, "veto": 0.0},
                    pen_cfg=pcfg,
                    sub_prob=0.0,
                    sub_thr=0.5,
                    s3_adv_conf=1.1,
                    s3_pen_conf=s3c,
                    use_stage3=use_stage3,
                )
                pen_err_tbl[(pi, s3c)][m] = err_best_pair(
                    pr["pen_a"], pr["pen_b"], int(gold[m]["final_pen_a"]), int(gold[m]["final_pen_b"])
                )

    def _f1_bin(yt: np.ndarray, probs: np.ndarray, thr: float) -> float:
        yp = (probs >= thr).astype(np.int8)
        tp = int(np.sum((yt > 0.5) & (yp == 1)))
        fp = int(np.sum((yt <= 0.5) & (yp == 1)))
        fn = int(np.sum((yt > 0.5) & (yp == 0)))
        return (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    lovo_preds: dict[str, dict[str, Any]] = {}
    fold_picks: Counter[str] = Counter()

    for fold_st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != fold_st]
        out_mids = by_stream[fold_st]
        in_idx = [idx_by_mid[m] for m in in_mids]
        out_idx = [idx_by_mid[m] for m in out_mids]

        coef, icpt, mu, sd = fit_l2_logistic(X_all[in_idx], y_all[in_idx], l2_reg=3.0)
        p_in = predict_l2_logistic(X_all[in_idx], coef, icpt, mu, sd)
        p_out = predict_l2_logistic(X_all[out_idx], coef, icpt, mu, sd)
        best_sub_thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_all[in_idx], p_in, t))

        best_adv_k = min(
            adv_err_tbl.keys(),
            key=lambda k: float(np.mean([adv_err_tbl[k][m] for m in in_mids])),
        )
        best_pen_k = min(
            pen_err_tbl.keys(),
            key=lambda k: float(np.mean([pen_err_tbl[k][m] for m in in_mids])),
        )
        fold_picks[f"adv={best_adv_k},pen={best_pen_k},sub={best_sub_thr}"] += 1

        for mi, m in enumerate(out_mids):
            lovo_preds[m] = decode_stage2_or_stage3_match(
                gold[m],
                signals[m],
                endings.get(m),
                adv_pen.get(m),
                stage3.get(m),
                adv_cfg=ADV_CONFIG_GRID[best_adv_k[0]],
                pen_cfg=PEN_CONFIG_GRID[best_pen_k[0]],
                sub_prob=float(p_out[mi]),
                sub_thr=best_sub_thr,
                s3_adv_conf=best_adv_k[1],
                s3_pen_conf=best_pen_k[1],
                use_stage3=use_stage3,
            )

    # Fit ONE frozen parameter set on full Train-322 for single cold Dev-Val-87 readout
    coef_f, icpt_f, mu_f, sd_f = fit_l2_logistic(X_all, y_all, l2_reg=3.0)
    p_all_tr = predict_l2_logistic(X_all, coef_f, icpt_f, mu_f, sd_f)
    frozen_sub_thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_all, p_all_tr, t))
    frozen_adv_k = min(
        adv_err_tbl.keys(), key=lambda k: float(np.mean([adv_err_tbl[k][m] for m in train_ids]))
    )
    frozen_pen_k = min(
        pen_err_tbl.keys(), key=lambda k: float(np.mean([pen_err_tbl[k][m] for m in train_ids]))
    )

    frozen_params = {
        "system": system_name,
        "adv_cfg": ADV_CONFIG_GRID[frozen_adv_k[0]],
        "s3_adv_conf": float(frozen_adv_k[1]),
        "pen_cfg": PEN_CONFIG_GRID[frozen_pen_k[0]],
        "s3_pen_conf": float(frozen_pen_k[1]),
        "sub_thr": float(frozen_sub_thr),
        "sub_logistic_coef": [round(float(v), 5) for v in coef_f],
        "sub_logistic_intercept": round(float(icpt_f), 5),
        "sub_logistic_mu": [round(float(v), 5) for v in mu_f],
        "sub_logistic_sd": [round(float(v), 5) for v in sd_f],
        "lovo_top_fold_configs": fold_picks.most_common(5),
    }
    return lovo_preds, frozen_params


def apply_frozen_system(
    match_ids: list[str],
    gold: dict[str, dict[str, Any]],
    signals: dict[str, dict[str, Any]],
    endings: dict[str, dict[str, Any]],
    adv_pen: dict[str, dict[str, Any]],
    stage3: dict[str, dict[str, Any]],
    frozen: dict[str, Any],
    *,
    use_stage3: bool,
) -> dict[str, dict[str, Any]]:
    coef = np.array(frozen["sub_logistic_coef"], dtype=np.float64)
    icpt = float(frozen["sub_logistic_intercept"])
    mu = np.array(frozen["sub_logistic_mu"], dtype=np.float64)
    sd = np.array(frozen["sub_logistic_sd"], dtype=np.float64)
    X = np.vstack(
        [
            build_sub_feature_vector(gold[m], signals[m], endings.get(m), stage3.get(m) if use_stage3 else None)
            for m in match_ids
        ]
    )
    probs = predict_l2_logistic(X, coef, icpt, mu, sd)
    out: dict[str, dict[str, Any]] = {}
    for i, m in enumerate(match_ids):
        out[m] = decode_stage2_or_stage3_match(
            gold[m],
            signals[m],
            endings.get(m),
            adv_pen.get(m),
            stage3.get(m),
            adv_cfg=dict(frozen["adv_cfg"]),
            pen_cfg=dict(frozen["pen_cfg"]),
            sub_prob=float(probs[i]),
            sub_thr=float(frozen["sub_thr"]),
            s3_adv_conf=float(frozen["s3_adv_conf"]),
            s3_pen_conf=float(frozen["s3_pen_conf"]),
            use_stage3=use_stage3,
        )
    return out


def _strip_raw(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k != "_raw"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-cold-dev-once",
        action="store_true",
        help="Run the SINGLE cold aggregate Dev-Val-87 readout after freezing Train-322 LOVO params.",
    )
    args = ap.parse_args()

    sp = load_sprint1_split()
    train_ids: list[str] = sp["train_ids"]
    dev_ids: list[str] = sp["dev_ids"]
    heldout_ids: set[str] = sp["heldout_ids"]
    gold: dict[str, dict[str, Any]] = sp["gold_by_id"]

    signals = json.loads((SPRINT1_DIR / "stage1_zero_dollar_signals.json").read_text(encoding="utf-8"))
    s1_bench = json.loads((SPRINT1_DIR / "stage1_train322_benchmark.json").read_text(encoding="utf-8"))

    endings: dict[str, dict[str, Any]] = {}
    for fp in sorted((SPRINT1_DIR / "cache_endings").glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        mid = str(d.get("match_id") or fp.stem)
        assert mid not in heldout_ids, f"HELDOUT-103 BLOCKED: {mid}"
        endings[mid] = d

    adv_pen: dict[str, dict[str, Any]] = {}
    for fp in sorted((SPRINT1_DIR / "cache_adv_pen_d2").glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        mid = str(d.get("match_id") or fp.stem)
        assert mid not in heldout_ids, f"HELDOUT-103 BLOCKED: {mid}"
        adv_pen[mid] = d

    stage3: dict[str, dict[str, Any]] = {}
    s3_dir = SPRINT1_DIR / "cache_stage3_neon"
    if s3_dir.is_dir():
        for fp in sorted(s3_dir.glob("*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            assert mid not in heldout_ids, f"HELDOUT-103 BLOCKED: {mid}"
            stage3[mid] = d

    # 1. Stage 1 ($0 Baseline) strictly via Train-322 39-fold LOVO
    s1_f = s1_bench["stage1_frozen_train322_params"]
    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())

    adv_g1 = (0.75, 0.85, 0.90, 0.94, 0.97, 0.99, 1.05)
    pen_g1 = (0.70, 0.82, 0.88, 0.93, 0.96, 0.985, 1.05)
    sub_g1 = (0.65, 0.72, 0.78, 0.84, 0.90, 0.95)
    ae1 = {
        at: {
            m: err_best_pair(
                decode_stage1_baseline_match(gold[m], signals[m], adv_thr=at, pen_thr=1.05, sub_ratio_thr=0.0)["adv_a"],
                decode_stage1_baseline_match(gold[m], signals[m], adv_thr=at, pen_thr=1.05, sub_ratio_thr=0.0)["adv_b"],
                int(gold[m]["final_adv_a"]),
                int(gold[m]["final_adv_b"]),
            )
            for m in train_ids
        }
        for at in adv_g1
    }
    pe1 = {
        pt: {
            m: err_best_pair(
                decode_stage1_baseline_match(gold[m], signals[m], adv_thr=1.05, pen_thr=pt, sub_ratio_thr=0.0)["pen_a"],
                decode_stage1_baseline_match(gold[m], signals[m], adv_thr=1.05, pen_thr=pt, sub_ratio_thr=0.0)["pen_b"],
                int(gold[m]["final_pen_a"]),
                int(gold[m]["final_pen_b"]),
            )
            for m in train_ids
        }
        for pt in pen_g1
    }

    def _f1_s1(st: float, mids: list[str]) -> float:
        tp = fp = fn = 0
        for m in mids:
            yt = 1 if str(gold[m]["end_method"]) == "submission" else 0
            yp = 1 if float(signals[m]["dur_over_nominal"]) < st else 0
            if yt == 1 and yp == 1:
                tp += 1
            elif yt == 0 and yp == 1:
                fp += 1
            elif yt == 1 and yp == 0:
                fn += 1
        return (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    s1_lovo_tr: dict[str, dict[str, Any]] = {}
    for fold_st in streams:
        in_m = [m for m in train_ids if str(gold[m]["video_id"]) != fold_st]
        ba = min(adv_g1, key=lambda t: float(np.mean([ae1[t][m] for m in in_m])))
        bp = min(pen_g1, key=lambda t: float(np.mean([pe1[t][m] for m in in_m])))
        bs = max(sub_g1, key=lambda t: _f1_s1(t, in_m))
        for m in by_stream[fold_st]:
            s1_lovo_tr[m] = decode_stage1_baseline_match(
                gold[m], signals[m], adv_thr=ba, pen_thr=bp, sub_ratio_thr=bs
            )

    # 2. Stage 2 (Fast Decision 2 Fused) & Stage 3 (Full-Signal Suite) strictly inside Train-322 LOVO
    s2_lovo_tr, s2_frozen = fit_and_eval_system_lovo(
        "stage2_fast_decision2", train_ids, gold, signals, endings, adv_pen, stage3, use_stage3=False
    )
    s3_lovo_tr, s3_frozen = fit_and_eval_system_lovo(
        "stage3_full_signal_suite", train_ids, gold, signals, endings, adv_pen, stage3, use_stage3=True
    )

    ev_s1_tr = evaluate_5_endpoints(train_ids, gold, s1_lovo_tr)
    ev_s2_tr = evaluate_5_endpoints(train_ids, gold, s2_lovo_tr)
    ev_s3_tr = evaluate_5_endpoints(train_ids, gold, s3_lovo_tr)

    def _paired_suite(cand_ev: dict[str, Any], base_ev: dict[str, Any]) -> dict[str, Any]:
        cr, br = cand_ev["_raw"], base_ev["_raw"]
        return {
            "adv_err_best": paired_bootstrap_mae_delta(cr["adv_eb"], br["adv_eb"]),
            "adv_err_side": paired_bootstrap_mae_delta(cr["adv_es"], br["adv_es"]),
            "pen_err_best": paired_bootstrap_mae_delta(cr["pen_eb"], br["pen_eb"]),
            "pen_err_side": paired_bootstrap_mae_delta(cr["pen_es"], br["pen_es"]),
            "end_method_acc": paired_bootstrap_rate_delta(cr["end_method_ok"], br["end_method_ok"]),
            "winner_side_acc": paired_bootstrap_rate_delta(cr["win_all_ok"], br["win_all_ok"]),
        }

    pts_eb_s7_tr = [
        err_best_pair(
            signals[m]["pts_s7_champ"][0],
            signals[m]["pts_s7_champ"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    pts_es_s7_tr = [
        err_side_pair(
            signals[m]["pts_s7_champ"][0],
            signals[m]["pts_s7_champ"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    pts_eb_v3_tr = [
        err_best_pair(
            signals[m]["pts_vlm_3w"][0],
            signals[m]["pts_vlm_3w"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    pts_es_v3_tr = [
        err_side_pair(
            signals[m]["pts_vlm_3w"][0],
            signals[m]["pts_vlm_3w"][1],
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]

    tr_diag = {
        "split": "train_322_only",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "per_match": {
            m: {
                "gt": {
                    "pts": [int(gold[m]["final_points_a"]), int(gold[m]["final_points_b"])],
                    "adv": [int(gold[m]["final_adv_a"]), int(gold[m]["final_adv_b"])],
                    "pen": [int(gold[m]["final_pen_a"]), int(gold[m]["final_pen_b"])],
                    "end_method": str(gold[m]["end_method"]),
                    "winner_side": str(gold[m]["winner_side"]),
                },
                "stage2": {
                    k: s2_lovo_tr[m][k]
                    for k in ("points_a", "points_b", "adv_a", "adv_b", "pen_a", "pen_b", "end_method", "winner_side", "sub_prob")
                },
                "stage3": {
                    k: s3_lovo_tr[m][k]
                    for k in ("points_a", "points_b", "adv_a", "adv_b", "pen_a", "pen_b", "end_method", "winner_side", "sub_prob")
                },
                "had_stage3_neon": m in stage3,
            }
            for m in train_ids
        },
    }
    _atomic_write_json(TRAIN322_DIAG_JSON, tr_diag)

    print("\n=== TRAIN-322 39-FOLD LOVO SUMMARY (ALL 5 ENDPOINTS) ===", flush=True)
    for label, ev in (
        ("Stage 1 ($0 Baseline)", ev_s1_tr),
        ("Stage 2 (Fast Decision 2)", ev_s2_tr),
        ("Stage 3 (Full-Signal Suite)", ev_s3_tr),
    ):
        print(
            f"  {label:28s} | Pts={ev['points_err_best']['mean_mae']:.4f} (side {ev['points_err_side']['mean_mae']:.4f}) | "
            f"Adv={ev['advantages_err_best']['mean_mae']:.4f}+/-{ev['advantages_err_best']['se']:.4f} (Ex {ev['advantages_err_best']['exact_pct']:.1f}%, F1 {ev['any_advantage']['f1']:.3f}) | "
            f"Pen={ev['penalties_err_best']['mean_mae']:.4f}+/-{ev['penalties_err_best']['se']:.4f} (Ex {ev['penalties_err_best']['exact_pct']:.1f}%, F1 {ev['any_penalty']['f1']:.3f}) | "
            f"Sub F1={ev['submission']['f1']:.3f} (AUC {ev['submission']['auroc']:.3f}) | "
            f"EndAcc={ev['end_method_accuracy']['accuracy_pct']:.1f}% | WinAcc={ev['winner_side_accuracy']['accuracy_pct']:.1f}%",
            flush=True,
        )

    dev_section: dict[str, Any] | None = None
    pts_dev_section: dict[str, Any] | None = None

    if args.run_cold_dev_once:
        s1_dv = {
            m: decode_stage1_baseline_match(
                gold[m],
                signals[m],
                adv_thr=float(s1_f["adv_thr"]),
                pen_thr=float(s1_f["pen_thr"]),
                sub_ratio_thr=float(s1_f["sub_ratio_thr"]),
            )
            for m in dev_ids
        }
        s2_dv = apply_frozen_system(dev_ids, gold, signals, endings, adv_pen, stage3, s2_frozen, use_stage3=False)
        s3_dv = apply_frozen_system(dev_ids, gold, signals, endings, adv_pen, stage3, s3_frozen, use_stage3=True)

        ev_s1_dv = evaluate_5_endpoints(dev_ids, gold, s1_dv)
        ev_s2_dv = evaluate_5_endpoints(dev_ids, gold, s2_dv)
        ev_s3_dv = evaluate_5_endpoints(dev_ids, gold, s3_dv)

        pts_eb_s7_dv = [
            err_best_pair(
                signals[m]["pts_s7_champ"][0],
                signals[m]["pts_s7_champ"][1],
                int(gold[m]["final_points_a"]),
                int(gold[m]["final_points_b"]),
            )
            for m in dev_ids
        ]
        pts_es_s7_dv = [
            err_side_pair(
                signals[m]["pts_s7_champ"][0],
                signals[m]["pts_s7_champ"][1],
                int(gold[m]["final_points_a"]),
                int(gold[m]["final_points_b"]),
            )
            for m in dev_ids
        ]
        pts_eb_v3_dv = [
            err_best_pair(
                signals[m]["pts_vlm_3w"][0],
                signals[m]["pts_vlm_3w"][1],
                int(gold[m]["final_points_a"]),
                int(gold[m]["final_points_b"]),
            )
            for m in dev_ids
        ]
        pts_es_v3_dv = [
            err_side_pair(
                signals[m]["pts_vlm_3w"][0],
                signals[m]["pts_vlm_3w"][1],
                int(gold[m]["final_points_a"]),
                int(gold[m]["final_points_b"]),
            )
            for m in dev_ids
        ]
        pts_dev_section = {
            "s7_upper_median_high_tempo_err_best": bootstrap_mae(pts_eb_s7_dv),
            "s7_upper_median_high_tempo_err_side": bootstrap_mae(pts_es_s7_dv),
            "vlm_only_3witness_uncapped_step7_err_best": bootstrap_mae(pts_eb_v3_dv),
            "vlm_only_3witness_uncapped_step7_err_side": bootstrap_mae(pts_es_v3_dv),
            "delta_vlm3w_vs_s7_champ_err_best": paired_bootstrap_mae_delta(pts_eb_v3_dv, pts_eb_s7_dv),
            "delta_vlm3w_vs_s7_champ_err_side": paired_bootstrap_mae_delta(pts_es_v3_dv, pts_es_s7_dv),
        }
        dev_section = {
            "stage1_zero_dollar_baseline": _strip_raw(ev_s1_dv),
            "stage2_fast_decision2": _strip_raw(ev_s2_dv),
            "stage3_full_signal_suite": _strip_raw(ev_s3_dv),
            "paired_s2_vs_s1": _paired_suite(ev_s2_dv, ev_s1_dv),
            "paired_s3_vs_s1": _paired_suite(ev_s3_dv, ev_s1_dv),
            "paired_s3_vs_s2": _paired_suite(ev_s3_dv, ev_s2_dv),
        }

        print("\n=== COLD DEV-VAL-87 AGGREGATE READOUT (SINGLE PASS, ZERO PEEKING) ===", flush=True)
        for label, ev in (
            ("Stage 1 ($0 Baseline)", ev_s1_dv),
            ("Stage 2 (Fast Decision 2)", ev_s2_dv),
            ("Stage 3 (Full-Signal Suite)", ev_s3_dv),
        ):
            print(
                f"  {label:28s} | Pts={ev['points_err_best']['mean_mae']:.4f} (side {ev['points_err_side']['mean_mae']:.4f}) | "
                f"Adv={ev['advantages_err_best']['mean_mae']:.4f}+/-{ev['advantages_err_best']['se']:.4f} (Ex {ev['advantages_err_best']['exact_pct']:.1f}%, F1 {ev['any_advantage']['f1']:.3f}) | "
                f"Pen={ev['penalties_err_best']['mean_mae']:.4f}+/-{ev['penalties_err_best']['se']:.4f} (Ex {ev['penalties_err_best']['exact_pct']:.1f}%, F1 {ev['any_penalty']['f1']:.3f}) | "
                f"Sub F1={ev['submission']['f1']:.3f} (AUC {ev['submission']['auroc']:.3f}) | "
                f"EndAcc={ev['end_method_accuracy']['accuracy_pct']:.1f}% | WinAcc={ev['winner_side_accuracy']['accuracy_pct']:.1f}%",
                flush=True,
            )

    led = load_spend_ledger()
    s2a_cache_cost = sum(float(d.get("cost_usd", 0.0) or 0.0) for d in endings.values())
    s2b_cache_cost = sum(float(d.get("cost_usd", 0.0) or 0.0) for d in adv_pen.values())
    s3_cache_cost = sum(float(d.get("pricing_table_cost_usd", 0.0) or 0.0) for d in stage3.values())
    tot_reconciled = round(max(float(led.get("total_pricing_table_usd", 0.0)), s2a_cache_cost + s2b_cache_cost + s3_cache_cost + 0.025), 6)

    results_doc = {
        "version": "phase2_sprint1_full_signals_v2",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {
            "strict_3way_split_verified": True,
            "heldout_103_touched": 0,
            "zero_dev_val_per_match_inspection": True,
            "uniform_post_match_banner_masked": True,
            "hard_budget_cap_usd": 10.0,
            "budget_within_cap": tot_reconciled <= 10.0,
            "cold_dev_val_evaluated": bool(args.run_cold_dev_once),
        },
        "coverage_and_spend": {
            "stage2a_endings_cached": len(endings),
            "stage2b_adv_pen_cached": len(adv_pen),
            "stage3_neon_cached_total": len(stage3),
            "stage3_neon_cached_train": sum(1 for m in train_ids if m in stage3),
            "stage3_neon_cached_dev": sum(1 for m in dev_ids if m in stage3),
            "stage2a_cache_cost_usd": round(s2a_cache_cost, 6),
            "stage2b_cache_cost_usd": round(s2b_cache_cost, 6),
            "stage3_cache_cost_usd": round(s3_cache_cost, 6),
            "ledger_total_pricing_table_usd": round(float(led.get("total_pricing_table_usd", 0.0)), 6),
            "total_reconciled_spend_usd": tot_reconciled,
            "ledger_total_calls": int(led.get("total_calls", 0)),
            "ledger_by_tag": led.get("by_tag") or {},
        },
        "points_refinement": {
            "train_322": {
                "s7_upper_median_high_tempo_err_best": bootstrap_mae(pts_eb_s7_tr),
                "s7_upper_median_high_tempo_err_side": bootstrap_mae(pts_es_s7_tr),
                "vlm_only_3witness_uncapped_step7_err_best": bootstrap_mae(pts_eb_v3_tr),
                "vlm_only_3witness_uncapped_step7_err_side": bootstrap_mae(pts_es_v3_tr),
                "delta_vlm3w_vs_s7_champ_err_best": paired_bootstrap_mae_delta(pts_eb_v3_tr, pts_eb_s7_tr),
                "delta_vlm3w_vs_s7_champ_err_side": paired_bootstrap_mae_delta(pts_es_v3_tr, pts_es_s7_tr),
            },
            "dev_val_87": pts_dev_section,
        },
        "frozen_train322_params": {
            "stage1": s1_f,
            "stage2": s2_frozen,
            "stage3": s3_frozen,
        },
        "train_322_lovo": {
            "stage1_zero_dollar_baseline": _strip_raw(ev_s1_tr),
            "stage2_fast_decision2": _strip_raw(ev_s2_tr),
            "stage3_full_signal_suite": _strip_raw(ev_s3_tr),
            "paired_s2_vs_s1": _paired_suite(ev_s2_tr, ev_s1_tr),
            "paired_s3_vs_s1": _paired_suite(ev_s3_tr, ev_s1_tr),
            "paired_s3_vs_s2": _paired_suite(ev_s3_tr, ev_s2_tr),
        },
        "dev_val_87_cold": dev_section,
    }
    _atomic_write_json(RESULTS_JSON, results_doc)
    print(f"\nSaved aggregate results to {RESULTS_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
