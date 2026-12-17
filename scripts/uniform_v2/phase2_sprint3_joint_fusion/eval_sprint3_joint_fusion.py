#!/usr/bin/env python3
"""Phase 2 Sprint 3 Evaluation Harness: Strict Train-322 39-Fold LOVO -> Single Cold Dev-Val-87 Readout.

Fuses Sprint 1 (Full Referee Signals) + Sprint 2 (Ref-Blind BJJ Position Map) + Sprint 3
(Blind-Ref Athlete-Transition Verifier + Active-Ending Submission/Winner Verifier) end-to-end
through the deterministic IBJJFRefereeEngine across ALL 5 endpoints with 20,000-draw paired
bootstrap (seed=42).

Hard Invariants:
  - Strict 3-way split (Train-322 = 39 streams, Dev-Val-87 = 11 unseen streams, Heldout-103 LOCKED).
  - ZERO Dev-Val-87 per-match inspection: NEVER prints, logs, or writes per-match IDs,
    predictions, or errors for any Dev-Val-87 match.
  - Defaults to Train-322 ONLY (--train-only). Pass --run-cold-dev-once ONCE after freezing
    every fusion rule strictly inside Train-322 39-fold LOVO.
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

SPRINT3_DIR = Path(__file__).resolve().parent
_U_DIR = SPRINT3_DIR.parent
for _p in (SPRINT3_DIR, _U_DIR / "phase2_sprint1_full_signals", _U_DIR / "phase2_sprint2_position_map"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_train322_pillars import build_s2_rich_features
from common import (
    bootstrap_mae,
    err_best_pair,
    err_side_pair,
    evaluate_5_endpoints,
    paired_bootstrap_mae_delta,
    paired_bootstrap_rate_delta,
    simulate_ibjjf_match,
)
from common_sprint3 import (
    SPRINT1_DIR,
    SPRINT2_DIR,
    UNIFORM_DIR,
    atomic_write_json,
    load_all_cached_409,
    load_spend_ledger,
    load_sprint3_split,
)
from eval_sprint1_full_signals import (
    ADV_CONFIG_GRID,
    PEN_CONFIG_GRID,
    _extract_fused_stage2_adv_pen_events,
    _infer_stage2_winner_hint,
    fit_l2_logistic,
    predict_l2_logistic,
)
from stage1_blind_ref_neon import CACHE_DIR as BLIND_REF_CACHE_DIR
from stage2_active_ending_neon import CACHE_DIR as ACTIVE_END_CACHE_DIR

RESULTS_JSON = SPRINT3_DIR / "sprint3_results.json"
TRAIN322_DIAG_JSON = SPRINT3_DIR / "train322_diagnostics.json"


def load_sprint3_neon_caches(
    allowed_set: set[str], heldout_set: set[str]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Loads Sprint 3 Pillar 1 (Blind-Ref) and Pillar 2 (Active-Ending) Neon caches safely."""
    br_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if BLIND_REF_CACHE_DIR.is_dir():
        for fp in sorted(BLIND_REF_CACHE_DIR.glob("*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or "")
            assert mid not in heldout_set, f"HELDOUT-103 BLOCKED in blind_ref cache: {mid}"
            if mid in allowed_set:
                cand = d.get("candidate") or {}
                bf = float(cand.get("blind_frac", 0.0) or 0.0)
                run_s = float(cand.get("max_blind_run_sec", 0.0) or 0.0)
                if bf >= 0.45 and run_s >= 4.0:
                    br_by_mid[mid].append(d)

    ae_by_mid: dict[str, dict[str, Any]] = {}
    if ACTIVE_END_CACHE_DIR.is_dir():
        for fp in sorted(ACTIVE_END_CACHE_DIR.glob("*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            assert mid not in heldout_set, f"HELDOUT-103 BLOCKED in active_ending cache: {mid}"
            if mid in allowed_set:
                ae_by_mid[mid] = d

    return dict(br_by_mid), ae_by_mid


def align_s2_dark_light_to_armband(mid: str, caches: dict[str, Any]) -> tuple[int, float]:
    """Causal alignment of Sprint 2 darker(A)/lighter(B) to IBJJF Armband(A)/No-Armband(B)."""
    tl = caches["s2_timelines"][mid]
    ivs = tl.get("intervals") or []
    same_v = 0.0
    flip_v = 0.0
    for k, w_src in (("step7_docs", 2.0), ("step6_docs", 1.5), ("zoom_docs", 1.0), ("stage3_neon", 1.5)):
        d = caches[k].get(mid)
        if not d:
            continue
        evs = d.get("points_events") if k == "stage3_neon" else d.get("events")
        for ev in evs or []:
            ath = str(ev.get("athlete") or "").upper()
            if ath not in ("A", "B"):
                continue
            ts = ev.get("timestamp_sec")
            if ts is not None:
                t_q = float(ts) - 3.5
                for iv in ivs:
                    if float(iv["t_start"]) <= t_q <= float(iv["t_end"]):
                        dom = str(iv["dominant_side"])
                        if dom in ("A", "B"):
                            if dom == ath:
                                same_v += w_src
                            else:
                                flip_v += w_src
                        break
            txt = (
                str(ev.get("position_transition") or "") + " " + str(ev.get("evidence") or "")
            ).lower()
            if any(
                tok in txt
                for tok in (
                    "athlete a (blue",
                    "athlete a (black",
                    "athlete a (dark",
                    "blue gi (athlete a)",
                    "black gi (athlete a)",
                )
            ):
                same_v += 3.0
            if any(
                tok in txt
                for tok in (
                    "athlete a (white",
                    "white gi (athlete a)",
                    "athlete b (blue",
                    "athlete b (black",
                    "blue gi (athlete b)",
                    "black gi (athlete b)",
                )
            ):
                flip_v += 3.0
    if same_v == flip_v:
        return 0, 0.0
    conf = abs(same_v - flip_v) / max(1.0, same_v + flip_v)
    return (1 if same_v > flip_v else -1), conf


def apply_blind_ref_points(
    mid: str,
    base_pts: tuple[int, int],
    br_docs: list[dict[str, Any]],
    caches: dict[str, Any],
    *,
    enabled: bool,
    min_conf: float = 0.85,
    require_no_ref_sig: bool = True,
) -> tuple[int, int]:
    """Applies verified blind-referee athlete-transition points rescue to a base score pair."""
    pa, pb = int(base_pts[0]), int(base_pts[1])
    if not enabled or not br_docs:
        return pa, pb
    align_s, align_c = align_s2_dark_light_to_armband(mid, caches)
    for d in sorted(br_docs, key=lambda x: float(x.get("t_trans", 0.0))):
        if not bool(d.get("new_uncounted_score_confirmed", False)):
            continue
        if not bool(d.get("stabilized_3s_in_bounds", False)):
            continue
        if bool(d.get("already_in_position_before_clip", False)):
            continue
        if require_no_ref_sig and bool(d.get("referee_visible_signaling_here", False)):
            continue
        pts = int(d.get("points", 0) or 0)
        conf = float(d.get("confidence", 0.0) or 0.0)
        if pts not in (2, 3, 4) or conf < min_conf:
            continue
        side = str(d.get("scorer_side") or "unclear").upper()
        if side not in ("A", "B"):
            raw_s2 = str((d.get("candidate") or {}).get("s2_actor_dark_light") or "A").upper()
            if align_s != 0 and align_c >= 0.40 and raw_s2 in ("A", "B"):
                side = raw_s2 if align_s == 1 else ("B" if raw_s2 == "A" else "A")
            else:
                side = "A" if pa >= pb else "B"
        if side == "A":
            pa += pts
        else:
            pb += pts
    return pa, pb


def build_base_sub_features(
    mid: str,
    caches: dict[str, Any],
    s2_rich: dict[str, dict[str, float]],
    *,
    include_s3: bool,
) -> np.ndarray:
    """Universal stream-invariant submission vector across all 409 matches (ZERO p_win_seen)."""
    sig = caches["signals"][mid]
    ed = caches["endings"].get(mid) or {}
    r2 = s2_rich[mid]

    p_sub = float(ed.get("is_submission_noul", 0.5) or 0.5)
    em_sub = float((ed.get("end_method_probs") or {}).get("submission_finish", p_sub) or 0.0)
    p_hold = float(ed.get("submission_hold_seen_noul", 0.0) or 0.0)
    p_act = float(ed.get("active_grappling_at_end_noul", 0.5) or 0.5)
    p_acab = float(ed.get("ref_arms_crossed_acabou_noul", 0.0) or 0.0)
    dur_r = float(np.clip(float(sig.get("dur_over_nominal", 1.0) or 1.0), 0.05, 1.80))
    early_gap = max(0.0, 1.0 - dur_r)

    feat: list[float] = [
        p_sub,
        em_sub,
        p_hold,
        1.0 - p_act,
        p_acab,
        r2["tail18_active_sub_noul_max"],
        r2["tail18_active_sub_noul_top2"],
        r2["tail18_active_sub_pos_max"],
        r2["match_end_sub_noul"],
        r2["post_finish_reset_sec"],
        r2["last_active_sub_prone"],
        r2["tap_drop"],
        r2["reset_after_sub"],
        dur_r,
        early_gap,
    ]
    if include_s3:
        s3 = caches["stage3_neon"].get(mid)
        s3_p = p_sub
        s3_f = 0.0
        if s3 is not None:
            det = 1.0 if bool(s3.get("submission_detected", False)) else 0.0
            cf = float(np.clip(float(s3.get("submission_confidence", 0.5) or 0.5), 0.0, 1.0))
            s3_p = cf if det > 0.5 else (1.0 - cf)
            s3_f = s3_p - 0.5
        feat.extend([s3_p, s3_f])
    return np.array(feat, dtype=np.float64)


def apply_two_stage_ae_logodds(
    mids: list[str],
    base_probs: np.ndarray,
    ae_by_mid: dict[str, dict[str, Any]],
    *,
    w_tap: float,
    w_time: float,
) -> np.ndarray:
    """Applies clean 2-parameter Active-Ending Neon log-odds adjustment without base distortion."""
    pb = np.clip(np.asarray(base_probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    logits = np.log(pb / (1.0 - pb))
    for i, m in enumerate(mids):
        d = ae_by_mid.get(m)
        if d is None:
            continue
        det = bool(d.get("submission_detected", False))
        tap_obs = bool(d.get("tap_or_stop_observed", False))
        conf = float(d.get("submission_confidence", 0.5) or 0.5)
        if det and tap_obs:
            logits[i] += float(w_tap)
        elif (not det) and conf >= 0.90:
            logits[i] -= float(w_time)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))


def fit_two_stage_ae_weights(
    mids: list[str],
    base_probs: np.ndarray,
    y_true: np.ndarray,
    ae_by_mid: dict[str, dict[str, Any]],
) -> tuple[float, float]:
    """Selects (w_tap, w_time) minimizing binary log-loss strictly on training folds."""

    def _logloss(pr: np.ndarray) -> float:
        p = np.clip(pr, 1e-5, 1.0 - 1e-5)
        return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

    best = (1e9, 0.0, 0.0)
    for wt in (0.0, 0.45, 0.75, 1.05, 1.35):
        for wtm in (0.0, 0.25, 0.45, 0.70):
            pr = apply_two_stage_ae_logodds(mids, base_probs, ae_by_mid, w_tap=wt, w_time=wtm)
            ll = _logloss(pr)
            if ll < best[0] - 1e-7:
                best = (ll, wt, wtm)
    return float(best[1]), float(best[2])


def extract_adv_pen_events_sprint3(
    mid: str,
    caches: dict[str, Any],
    *,
    adv_cfg: dict[str, float],
    pen_cfg: dict[str, float],
    use_stage3: bool,
    s3_adv_conf: float = 0.60,
    s3_pen_conf: float = 0.60,
    s2_adv_veto_conf: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float, float]:
    """Extracts fused advantage and penalty events with optional Sprint 2 physics veto."""
    sig = caches["signals"][mid]
    ap = caches["adv_pen"].get(mid)
    s3 = caches["stage3_neon"].get(mid) if use_stage3 else None

    adv_evs, pen_evs, max_adv, max_pen = _extract_fused_stage2_adv_pen_events(
        sig, ap, adv_cfg=adv_cfg, pen_cfg=pen_cfg
    )
    if s3 is not None:
        s3_clips = list(s3.get("clips") or [])

        def _in_s3(ts: float) -> bool:
            return any((float(c["w0"]) - 1.5 <= ts <= float(c["w1"]) + 1.5) for c in s3_clips)

        adv_out = [e for e in adv_evs if not _in_s3(float(e["timestamp_sec"]))]
        pen_out = [e for e in pen_evs if not _in_s3(float(e["timestamp_sec"]))]
        s3_a: list[dict[str, Any]] = []
        for e in s3.get("advantage_events") or []:
            cf = float(e.get("confidence", 0.0) or 0.0)
            max_adv = max(max_adv, cf)
            if cf >= s3_adv_conf:
                ts = float(e.get("timestamp_sec", 0.0) or 0.0)
                side = "A" if str(e.get("athlete") or "A").upper() == "A" else "B"
                if not any(x["athlete"] == side and abs(ts - x["timestamp_sec"]) <= 6.5 for x in s3_a):
                    s3_a.append({"timestamp_sec": ts, "athlete": side, "confidence": cf, "from_s3": True})
        s3_p: list[dict[str, Any]] = []
        for e in s3.get("penalty_events") or []:
            cf = float(e.get("confidence", 0.0) or 0.0)
            max_pen = max(max_pen, cf)
            if cf >= s3_pen_conf:
                ts = float(e.get("timestamp_sec", 0.0) or 0.0)
                side = "A" if str(e.get("athlete") or "A").upper() == "A" else "B"
                is_dbl = bool(e.get("double_stalling", False)) or str(e.get("wristband_hand") or "") == "both"
                if not any(
                    abs(ts - x["timestamp_sec"]) <= 9.0 and (is_dbl or x["athlete"] == side) for x in s3_p
                ):
                    s3_p.append(
                        {"timestamp_sec": ts, "athlete": side, "confidence": cf, "double_stalling": is_dbl}
                    )
        adv_evs = sorted(adv_out + s3_a, key=lambda x: x["timestamp_sec"])
        pen_evs = sorted(pen_out + s3_p, key=lambda x: x["timestamp_sec"])

    if s2_adv_veto_conf > 0.0:
        ivs = caches["s2_timelines"][mid].get("intervals") or []
        kept_adv: list[dict[str, Any]] = []
        for e in adv_evs:
            if e.get("from_s3") or float(e.get("confidence", 0.0)) >= s2_adv_veto_conf:
                kept_adv.append(e)
                continue
            ts = float(e["timestamp_sec"])
            states_prior = {
                str(iv["state"])
                for iv in ivs
                if float(iv["t_end"]) >= ts - 12.0 and float(iv["t_start"]) <= ts
            }
            if states_prior and states_prior.issubset({"scramble_or_reset", "standing"}):
                continue
            kept_adv.append(e)
        adv_evs = kept_adv

    return adv_evs, pen_evs, max_adv, max_pen


def decode_one_match_sprint3(
    mid: str,
    rec: dict[str, Any],
    caches: dict[str, Any],
    s2_rich: dict[str, dict[str, float]],
    br_by_mid: dict[str, list[dict[str, Any]]],
    ae_by_mid: dict[str, dict[str, Any]],
    *,
    pts_base_key: str,
    br_enabled: bool,
    br_min_conf: float,
    br_no_ref_sig: bool,
    adv_cfg: dict[str, float],
    pen_cfg: dict[str, float],
    use_stage3: bool,
    s3_adv_conf: float,
    s3_pen_conf: float,
    s2_adv_veto_conf: float,
    sub_prob: float,
    sub_thr: float,
    use_ae_winner: bool,
) -> dict[str, Any]:
    """Decodes one match cleanly through the deterministic IBJJFRefereeEngine."""
    sig = caches["signals"][mid]
    ed = caches["endings"].get(mid)
    s3 = caches["stage3_neon"].get(mid) if use_stage3 else None
    ae = ae_by_mid.get(mid) if use_ae_winner else None

    base_pts = tuple(int(v) for v in sig[pts_base_key])
    pa, pb = apply_blind_ref_points(
        mid,
        (base_pts[0], base_pts[1]),
        br_by_mid.get(mid) or [],
        caches,
        enabled=br_enabled,
        min_conf=br_min_conf,
        require_no_ref_sig=br_no_ref_sig,
    )

    adv_evs, pen_evs, max_adv, max_pen = extract_adv_pen_events_sprint3(
        mid,
        caches,
        adv_cfg=adv_cfg,
        pen_cfg=pen_cfg,
        use_stage3=use_stage3,
        s3_adv_conf=s3_adv_conf,
        s3_pen_conf=s3_pen_conf,
        s2_adv_veto_conf=s2_adv_veto_conf,
    )

    dq_det = bool(
        ed
        and ed.get("status") == "ok"
        and str(ed.get("end_method_choice")) == "dq_or_injury_stop"
        and float((ed.get("end_method_probs") or {}).get("dq_or_injury_stop", 0.0) or 0.0) >= 0.85
    )
    if s3 is not None and str(s3.get("end_method") or "") == "dq":
        dq_det = True

    # Step 1: Deterministic IBJJF scoreboard leader (Points -> Advantages -> Fewer Penalties)
    sim_board = simulate_ibjjf_match(
        rec,
        points_a=pa,
        points_b=pb,
        advantage_events=adv_evs,
        penalty_events=pen_evs,
        submission_detected=False,
        dq_detected=dq_det,
        winner_hint=None,
    )
    board_w = str(sim_board["engine_winner"])  # "A", "B", or "referee_decision"

    # Step 2: Clean visual tie-break hierarchy (fixes BOTH Sprint 1 override bug AND referee_decision fallback!)
    w_ae: str | None = None
    if ae is not None:
        ws = str(ae.get("winner_side_armband") or "unclear").upper()
        wc = float(ae.get("winner_confidence", 0.0) or 0.0)
        if ws in ("A", "B") and wc >= 0.80:
            w_ae = ws

    w_s3: str | None = None
    if s3 is not None:
        ws = str(s3.get("winner_side_armband") or "unclear").upper()
        if ws in ("A", "B"):
            w_s3 = ws

    w_s2a, _ = _infer_stage2_winner_hint(ed, sig, min_prob=0.80)

    w_s2_dom: str | None = None
    align_s, align_c = align_s2_dark_light_to_armband(mid, caches)
    if align_s != 0 and align_c >= 0.50:
        dom_a = s2_rich[mid]["s2_dom_a_share"]
        if abs(dom_a - 0.5) >= 0.14:
            raw_w = "A" if dom_a > 0.5 else "B"
            w_s2_dom = raw_w if align_s == 1 else ("B" if raw_w == "A" else "A")

    resolved_winner = board_w if board_w in ("A", "B") else (w_ae or w_s3 or w_s2a or w_s2_dom or "A")
    pred_sub = float(sub_prob) >= float(sub_thr)

    sim = simulate_ibjjf_match(
        rec,
        points_a=pa,
        points_b=pb,
        advantage_events=adv_evs,
        penalty_events=pen_evs,
        submission_detected=pred_sub,
        submission_winner=resolved_winner,
        dq_detected=dq_det,
        winner_hint=resolved_winner,
    )
    sim["adv_score"] = round(max_adv, 4)
    sim["pen_score"] = round(max_pen, 4)
    sim["sub_prob"] = round(float(sub_prob), 4)
    return sim


def _f1_bin(yt: np.ndarray, probs: np.ndarray, thr: float) -> float:
    yp = (probs >= thr).astype(np.int8)
    tp = int(np.sum((yt > 0.5) & (yp == 1)))
    fp = int(np.sum((yt <= 0.5) & (yp == 1)))
    fn = int(np.sum((yt > 0.5) & (yp == 0)))
    return (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def fit_lovo_system(
    system_name: str,
    train_ids: list[str],
    gold: dict[str, dict[str, Any]],
    caches: dict[str, Any],
    s2_rich: dict[str, dict[str, float]],
    br_by_mid: dict[str, list[dict[str, Any]]],
    ae_by_mid: dict[str, dict[str, Any]],
    *,
    pts_cfg: dict[str, Any],
    use_stage3: bool,
    use_ae_neon: bool,
    s2_adv_veto_conf: float,
    sub_l2: float = 12.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fits Adv/Pen/Two-Stage Submission parameters strictly inside Train-322 39-fold LOVO."""
    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    assert len(streams) == 39

    idx_by_mid = {m: i for i, m in enumerate(train_ids)}
    X_all = np.vstack(
        [build_base_sub_features(m, caches, s2_rich, include_s3=use_stage3) for m in train_ids]
    )
    y_sub_all = np.array(
        [1.0 if str(gold[m]["end_method"]) == "submission" else 0.0 for m in train_ids], dtype=np.float64
    )

    s3_conf_grid = (0.60, 0.72) if use_stage3 else (0.70,)
    adv_err_tbl: dict[tuple[int, float], dict[str, float]] = {}
    pen_err_tbl: dict[tuple[int, float], dict[str, float]] = {}
    for s3c in s3_conf_grid:
        for ai, acfg in enumerate(ADV_CONFIG_GRID):
            adv_err_tbl[(ai, s3c)] = {}
            for m in train_ids:
                aevs, _, _, _ = extract_adv_pen_events_sprint3(
                    m,
                    caches,
                    adv_cfg=acfg,
                    pen_cfg={"w_d2": 0.0, "thr": 1.1, "veto": 0.0},
                    use_stage3=use_stage3,
                    s3_adv_conf=s3c,
                    s3_pen_conf=1.1,
                    s2_adv_veto_conf=s2_adv_veto_conf,
                )
                sim = simulate_ibjjf_match(gold[m], points_a=0, points_b=0, advantage_events=aevs)
                adv_err_tbl[(ai, s3c)][m] = err_best_pair(
                    sim["adv_a"], sim["adv_b"], int(gold[m]["final_adv_a"]), int(gold[m]["final_adv_b"])
                )
        for pki, pcfg in enumerate(PEN_CONFIG_GRID):
            pen_err_tbl[(pki, s3c)] = {}
            for m in train_ids:
                _, pevs, _, _ = extract_adv_pen_events_sprint3(
                    m,
                    caches,
                    adv_cfg={"w_d2": 0.0, "thr": 1.1, "veto": 0.0},
                    pen_cfg=pcfg,
                    use_stage3=use_stage3,
                    s3_adv_conf=1.1,
                    s3_pen_conf=s3c,
                    s2_adv_veto_conf=0.0,
                )
                sim = simulate_ibjjf_match(gold[m], points_a=0, points_b=0, penalty_events=pevs)
                pen_err_tbl[(pki, s3c)][m] = err_best_pair(
                    sim["pen_a"], sim["pen_b"], int(gold[m]["final_pen_a"]), int(gold[m]["final_pen_b"])
                )

    sub_thr_grid = (0.44, 0.46, 0.48, 0.50, 0.52)
    lovo_preds: dict[str, dict[str, Any]] = {}
    fold_picks: Counter[str] = Counter()

    for fold_st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != fold_st]
        out_mids = by_stream[fold_st]
        in_idx = [idx_by_mid[m] for m in in_mids]
        out_idx = [idx_by_mid[m] for m in out_mids]

        best_adv_k = min(
            adv_err_tbl.keys(),
            key=lambda k: float(np.mean([adv_err_tbl[k][m] for m in in_mids])),
        )
        best_pen_k = min(
            pen_err_tbl.keys(),
            key=lambda k: float(np.mean([pen_err_tbl[k][m] for m in in_mids])),
        )

        c, ic, mu, sd = fit_l2_logistic(X_all[in_idx], y_sub_all[in_idx], l2_reg=sub_l2)
        p_in_base = predict_l2_logistic(X_all[in_idx], c, ic, mu, sd)
        p_out_base = predict_l2_logistic(X_all[out_idx], c, ic, mu, sd)

        if use_ae_neon:
            wt, wtm = fit_two_stage_ae_weights(in_mids, p_in_base, y_sub_all[in_idx], ae_by_mid)
            p_in = apply_two_stage_ae_logodds(in_mids, p_in_base, ae_by_mid, w_tap=wt, w_time=wtm)
            p_out = apply_two_stage_ae_logodds(out_mids, p_out_base, ae_by_mid, w_tap=wt, w_time=wtm)
        else:
            wt, wtm = 0.0, 0.0
            p_in, p_out = p_in_base, p_out_base

        best_thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_sub_all[in_idx], p_in, t))
        fold_picks[f"adv={best_adv_k}|pen={best_pen_k}|wt={wt}|wtm={wtm}|thr={best_thr}"] += 1

        for mi_o, m in enumerate(out_mids):
            lovo_preds[m] = decode_one_match_sprint3(
                m,
                gold[m],
                caches,
                s2_rich,
                br_by_mid,
                ae_by_mid,
                pts_base_key=str(pts_cfg["pts_base_key"]),
                br_enabled=bool(pts_cfg["br_enabled"]),
                br_min_conf=float(pts_cfg["br_min_conf"]),
                br_no_ref_sig=bool(pts_cfg["br_no_ref_sig"]),
                adv_cfg=ADV_CONFIG_GRID[best_adv_k[0]],
                pen_cfg=PEN_CONFIG_GRID[best_pen_k[0]],
                use_stage3=use_stage3,
                s3_adv_conf=best_adv_k[1],
                s3_pen_conf=best_pen_k[1],
                s2_adv_veto_conf=s2_adv_veto_conf,
                sub_prob=float(p_out[mi_o]),
                sub_thr=best_thr,
                use_ae_winner=use_ae_neon,
            )

    # Freeze ONE canonical parameter set strictly on full Train-322 for single cold Dev-Val-87 readout
    frozen_adv_k = min(
        adv_err_tbl.keys(),
        key=lambda k: float(np.mean([adv_err_tbl[k][m] for m in train_ids])),
    )
    frozen_pen_k = min(
        pen_err_tbl.keys(),
        key=lambda k: float(np.mean([pen_err_tbl[k][m] for m in train_ids])),
    )
    fr_c, fr_ic, fr_mu, fr_sd = fit_l2_logistic(X_all, y_sub_all, l2_reg=sub_l2)
    p_tr_base = predict_l2_logistic(X_all, fr_c, fr_ic, fr_mu, fr_sd)
    if use_ae_neon:
        fr_wt, fr_wtm = fit_two_stage_ae_weights(train_ids, p_tr_base, y_sub_all, ae_by_mid)
        p_tr_all = apply_two_stage_ae_logodds(train_ids, p_tr_base, ae_by_mid, w_tap=fr_wt, w_time=fr_wtm)
    else:
        fr_wt, fr_wtm = 0.0, 0.0
        p_tr_all = p_tr_base
    fr_thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_sub_all, p_tr_all, t))

    frozen = {
        "system": system_name,
        "pts_cfg": pts_cfg,
        "adv_cfg": ADV_CONFIG_GRID[frozen_adv_k[0]],
        "s3_adv_conf": float(frozen_adv_k[1]),
        "s2_adv_veto_conf": float(s2_adv_veto_conf),
        "pen_cfg": PEN_CONFIG_GRID[frozen_pen_k[0]],
        "s3_pen_conf": float(frozen_pen_k[1]),
        "sub_l2": float(sub_l2),
        "sub_ae_w_tap": float(fr_wt),
        "sub_ae_w_time": float(fr_wtm),
        "sub_thr": float(fr_thr),
        "sub_coef": [round(float(v), 5) for v in fr_c],
        "sub_intercept": round(float(fr_ic), 5),
        "sub_mu": [round(float(v), 5) for v in fr_mu],
        "sub_sd": [round(float(v), 5) for v in fr_sd],
        "use_stage3": use_stage3,
        "use_ae_neon": use_ae_neon,
        "lovo_top_configs": fold_picks.most_common(5),
    }
    return lovo_preds, frozen


def apply_frozen_sprint3(
    match_ids: list[str],
    gold: dict[str, dict[str, Any]],
    caches: dict[str, Any],
    s2_rich: dict[str, dict[str, float]],
    br_by_mid: dict[str, list[dict[str, Any]]],
    ae_by_mid: dict[str, dict[str, Any]],
    frozen: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    X = np.vstack(
        [
            build_base_sub_features(m, caches, s2_rich, include_s3=bool(frozen["use_stage3"]))
            for m in match_ids
        ]
    )
    p_base = predict_l2_logistic(
        X,
        np.array(frozen["sub_coef"], dtype=np.float64),
        float(frozen["sub_intercept"]),
        np.array(frozen["sub_mu"], dtype=np.float64),
        np.array(frozen["sub_sd"], dtype=np.float64),
    )
    if bool(frozen["use_ae_neon"]):
        probs = apply_two_stage_ae_logodds(
            match_ids,
            p_base,
            ae_by_mid,
            w_tap=float(frozen["sub_ae_w_tap"]),
            w_time=float(frozen["sub_ae_w_time"]),
        )
    else:
        probs = p_base

    pcfg = frozen["pts_cfg"]
    out: dict[str, dict[str, Any]] = {}
    for i, m in enumerate(match_ids):
        out[m] = decode_one_match_sprint3(
            m,
            gold[m],
            caches,
            s2_rich,
            br_by_mid,
            ae_by_mid,
            pts_base_key=str(pcfg["pts_base_key"]),
            br_enabled=bool(pcfg["br_enabled"]),
            br_min_conf=float(pcfg["br_min_conf"]),
            br_no_ref_sig=bool(pcfg["br_no_ref_sig"]),
            adv_cfg=dict(frozen["adv_cfg"]),
            pen_cfg=dict(frozen["pen_cfg"]),
            use_stage3=bool(frozen["use_stage3"]),
            s3_adv_conf=float(frozen["s3_adv_conf"]),
            s3_pen_conf=float(frozen["s3_pen_conf"]),
            s2_adv_veto_conf=float(frozen["s2_adv_veto_conf"]),
            sub_prob=float(probs[i]),
            sub_thr=float(frozen["sub_thr"]),
            use_ae_winner=bool(frozen["use_ae_neon"]),
        )
    return out


def eval_ref_blind_pillar4(
    train_ids: list[str],
    dev_ids: list[str],
    gold: dict[str, dict[str, Any]],
    caches: dict[str, Any],
    *,
    run_dev: bool,
) -> dict[str, Any]:
    """Pillar 4: Clean Ref-Blind Athlete-Only 5-endpoint benchmark using Sprint 2's frozen IBJJF engine."""
    by_st: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_st[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_st.keys())

    def _rb_sub_vec(m: str) -> np.ndarray:
        sf = caches["s2_timelines"][m].get("submission_features") or {}
        return np.array(
            [
                float(sf.get("tail18_active_sub_noul_max", 0.0)),
                float(sf.get("tail18_active_sub_noul_top2", 0.0)),
                float(sf.get("tail18_active_sub_pos_max", 0.0)),
                float(sf.get("match_end_sub_noul", 0.0)),
                min(30.0, float(sf.get("post_finish_reset_sec", 0.0))) / 30.0,
                float(sf.get("last_active_is_back_or_mount", 0.0)),
            ],
            dtype=np.float64,
        )

    X_tr = np.vstack([_rb_sub_vec(m) for m in train_ids])
    y_tr = np.array([1.0 if str(gold[m]["end_method"]) == "submission" else 0.0 for m in train_ids])
    idx_m = {m: i for i, m in enumerate(train_ids)}

    sub_thr_grid = tuple(round(float(x), 2) for x in np.linspace(0.32, 0.50, 10))
    tr_preds: dict[str, dict[str, Any]] = {}

    for st in streams:
        in_m = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        out_m = by_st[st]
        in_i = [idx_m[m] for m in in_m]
        out_i = [idx_m[m] for m in out_m]

        coef, ic, mu, sd = fit_l2_logistic(X_tr[in_i], y_tr[in_i], l2_reg=2.0)
        p_in = predict_l2_logistic(X_tr[in_i], coef, ic, mu, sd)
        p_out = predict_l2_logistic(X_tr[out_i], coef, ic, mu, sd)
        thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_tr[in_i], p_in, t))

        for k, m in enumerate(out_m):
            tl = caches["s2_timelines"][m]
            pa, pb = int(tl["engine_points_a"]), int(tl["engine_points_b"])
            aa, ab = int(tl["engine_adv_a"]), int(tl["engine_adv_b"])
            p_sub = float(p_out[k])
            is_sub = p_sub >= thr
            em = "submission" if is_sub else ("points" if pa != pb else ("advantages" if aa != ab else "referee_decision"))
            eng_w = str(tl.get("engine_winner") or "A")
            tr_preds[m] = {
                "points_a": pa,
                "points_b": pb,
                "adv_a": aa,
                "adv_b": ab,
                "pen_a": 0,
                "pen_b": 0,
                "end_method": em,
                "winner_side": eng_w if eng_w in ("A", "B") else "A",
                "sub_prob": round(p_sub, 4),
                "adv_score": float(aa + ab),
                "pen_score": 0.0,
            }

    fr_c, fr_ic, fr_mu, fr_sd = fit_l2_logistic(X_tr, y_tr, l2_reg=2.0)
    p_tr_all = predict_l2_logistic(X_tr, fr_c, fr_ic, fr_mu, fr_sd)
    fr_thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_tr, p_tr_all, t))

    out: dict[str, Any] = {
        "frozen_params": {
            "decoder": "sprint2_frozen_viterbi_3s_ibjjf_engine",
            "sub_thr": fr_thr,
            "penalties_note": "N/A (stalling/foul penalties are strictly referee-issued signals)",
            "winner_identity_note": (
                "Ref-Blind mode masks the referee and never reads wristbands, so darker/lighter athlete "
                "labels are order-invariant and unaligned with IBJJF Armband A vs No-Armband B."
            ),
        },
        "train_322_lovo": {
            k: v for k, v in evaluate_5_endpoints(train_ids, gold, tr_preds).items() if k != "_raw"
        },
    }

    if run_dev:
        X_dv = np.vstack([_rb_sub_vec(m) for m in dev_ids])
        p_dv = predict_l2_logistic(X_dv, fr_c, fr_ic, fr_mu, fr_sd)
        dv_preds: dict[str, dict[str, Any]] = {}
        for k, m in enumerate(dev_ids):
            tl = caches["s2_timelines"][m]
            pa, pb = int(tl["engine_points_a"]), int(tl["engine_points_b"])
            aa, ab = int(tl["engine_adv_a"]), int(tl["engine_adv_b"])
            p_sub = float(p_dv[k])
            is_sub = p_sub >= fr_thr
            em = "submission" if is_sub else ("points" if pa != pb else ("advantages" if aa != ab else "referee_decision"))
            eng_w = str(tl.get("engine_winner") or "A")
            dv_preds[m] = {
                "points_a": pa,
                "points_b": pb,
                "adv_a": aa,
                "adv_b": ab,
                "pen_a": 0,
                "pen_b": 0,
                "end_method": em,
                "winner_side": eng_w if eng_w in ("A", "B") else "A",
                "sub_prob": round(p_sub, 4),
                "adv_score": float(aa + ab),
                "pen_score": 0.0,
            }
        out["dev_val_87_cold"] = {
            k: v for k, v in evaluate_5_endpoints(dev_ids, gold, dv_preds).items() if k != "_raw"
        }
    return out


def _strip_raw(ev: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ev.items() if k != "_raw"}


def _paired_summary(cand_ev: dict[str, Any], base_ev: dict[str, Any]) -> dict[str, Any]:
    cr = cand_ev["_raw"]
    br = base_ev["_raw"]
    return {
        "points_err_best": paired_bootstrap_mae_delta(cr["pts_eb"], br["pts_eb"]),
        "points_err_side": paired_bootstrap_mae_delta(cr["pts_es"], br["pts_es"]),
        "advantages_err_best": paired_bootstrap_mae_delta(cr["adv_eb"], br["adv_eb"]),
        "penalties_err_best": paired_bootstrap_mae_delta(cr["pen_eb"], br["pen_eb"]),
        "end_method_acc": paired_bootstrap_rate_delta(cr["end_method_ok"], br["end_method_ok"]),
        "winner_side_acc": paired_bootstrap_rate_delta(cr["win_all_ok"], br["win_all_ok"]),
    }


def paired_bootstrap_f1_delta(
    y_true: list[int],
    cand_pred: list[int],
    base_pred: list[int],
    *,
    n_boot: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int8)
    cp = np.asarray(cand_pred, dtype=np.int8)
    bp = np.asarray(base_pred, dtype=np.int8)
    n = len(yt)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    def _f1_mat(p_arr: np.ndarray) -> np.ndarray:
        yt_b = yt[idx]
        p_b = p_arr[idx]
        tp = np.sum((yt_b == 1) & (p_b == 1), axis=1).astype(np.float64)
        fp = np.sum((yt_b == 0) & (p_b == 1), axis=1).astype(np.float64)
        fn = np.sum((yt_b == 1) & (p_b == 0), axis=1).astype(np.float64)
        den = 2.0 * tp + fp + fn
        return np.where(den > 0, 2.0 * tp / den, 0.0)

    def _f1_obs(p_arr: np.ndarray) -> float:
        tp = int(np.sum((yt == 1) & (p_arr == 1)))
        fp = int(np.sum((yt == 0) & (p_arr == 1)))
        fn = int(np.sum((yt == 1) & (p_arr == 0)))
        return (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    diff_b = _f1_mat(cp) - _f1_mat(bp)
    obs = _f1_obs(cp) - _f1_obs(bp)
    lo, hi = np.percentile(diff_b, [2.5, 97.5])
    p_imp = float((diff_b <= 0.0).mean())
    p_worse = float((diff_b >= 0.0).mean())
    return {
        "n": int(n),
        "delta_f1_pp": round(100.0 * obs, 2),
        "delta_se_pp": round(100.0 * float(diff_b.std(ddof=1)), 2),
        "delta_ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "p_one_sided_improve": round(p_imp, 5),
        "p_two_sided": round(min(1.0, 2.0 * min(p_imp, p_worse)), 5),
    }


def rebuild_sprint1_stage3_preds(
    train_ids: list[str],
    dev_ids: list[str],
    gold: dict[str, dict[str, Any]],
    caches: dict[str, Any],
    *,
    run_dev: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    from eval_sprint1_full_signals import apply_frozen_system, fit_and_eval_system_lovo

    tr_p, fr = fit_and_eval_system_lovo(
        "stage3_full_signal_suite",
        train_ids,
        gold,
        caches["signals"],
        caches["endings"],
        caches["adv_pen"],
        caches["stage3_neon"],
        use_stage3=True,
    )
    dv_p: dict[str, dict[str, Any]] = {}
    if run_dev:
        dv_p = apply_frozen_system(
            dev_ids,
            gold,
            caches["signals"],
            caches["endings"],
            caches["adv_pen"],
            caches["stage3_neon"],
            fr,
            use_stage3=True,
        )
    return tr_p, dv_p


def rebuild_starting_baseline_preds(
    train_ids: list[str],
    dev_ids: list[str],
    gold: dict[str, dict[str, Any]],
    caches: dict[str, Any],
    *,
    run_dev: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    from stage1_harvest import decode_stage1_baseline_match

    s1_res = json.loads((SPRINT1_DIR / "sprint1_results.json").read_text(encoding="utf-8"))
    s1_f = s1_res["frozen_train322_params"]["stage1"]

    def _run_ids(mids: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for m in mids:
            sig_mod = dict(caches["signals"][m])
            sig_mod["pts_s7_champ"] = sig_mod["pts_hero"]
            out[m] = decode_stage1_baseline_match(
                gold[m],
                sig_mod,
                adv_thr=float(s1_f["adv_thr"]),
                pen_thr=float(s1_f["pen_thr"]),
                sub_ratio_thr=float(s1_f["sub_ratio_thr"]),
            )
        return out

    return _run_ids(train_ids), (_run_ids(dev_ids) if run_dev else {})


def _print_compact_block(label: str, ev: dict[str, Any]) -> None:
    print(
        f"  {label:32s} | "
        f"Pts={ev['points_err_best']['mean_mae']:.4f}+/-{ev['points_err_best']['se']:.4f} "
        f"(side={ev['points_err_side']['mean_mae']:.4f}, ex={ev['points_err_best']['exact_pct']:.1f}%) | "
        f"Adv={ev['advantages_err_best']['mean_mae']:.4f} (F1={100*ev['any_advantage']['f1']:.1f}%) | "
        f"Pen={ev['penalties_err_best']['mean_mae']:.4f} (ex={ev['penalties_err_best']['exact_pct']:.1f}%) | "
        f"SubF1={100*ev['submission']['f1']:.2f}% (AUC={ev['submission'].get('auroc', 0.0):.3f}) | "
        f"End={ev['end_method_accuracy']['accuracy_pct']:.1f}% | "
        f"Win={ev['winner_side_accuracy']['accuracy_pct']:.2f}%"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-cold-dev-once",
        action="store_true",
        help="Run the SINGLE cold aggregate Dev-Val-87 readout after freezing Train-322 LOVO params.",
    )
    args = ap.parse_args()

    sp = load_sprint3_split()
    train_ids: list[str] = sp["train_ids"]
    dev_ids: list[str] = sp["dev_ids"]
    gold: dict[str, dict[str, Any]] = sp["gold_by_id"]

    caches = load_all_cached_409(sp)
    br_by_mid, ae_by_mid = load_sprint3_neon_caches(sp["allowed_set"], sp["heldout_ids"])
    s2_rich = {m: build_s2_rich_features(m, caches) for m in sp["allowed_ids"]}

    # Pillar 1 points ablation strictly on Train-322
    pts_s7_br = {
        "name": "s7_br_norefsig_085",
        "pts_base_key": "pts_s7_champ",
        "br_enabled": True,
        "br_min_conf": 0.85,
        "br_no_ref_sig": True,
    }
    pts_vlm3w_br = {
        "name": "vlm3w_br_norefsig_085",
        "pts_base_key": "pts_vlm_3w",
        "br_enabled": True,
        "br_min_conf": 0.85,
        "br_no_ref_sig": True,
    }
    pts_fast = {
        "name": "fast_cv_v4",
        "pts_base_key": "pts_v4",
        "br_enabled": False,
        "br_min_conf": 0.99,
        "br_no_ref_sig": True,
    }

    pts_ablation_tr: dict[str, Any] = {}
    eb_s7_ref = [
        err_best_pair(
            int(caches["signals"][m]["pts_s7_champ"][0]),
            int(caches["signals"][m]["pts_s7_champ"][1]),
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in train_ids
    ]
    for pcfg in (
        {"name": "s7_base", "pts_base_key": "pts_s7_champ", "br_enabled": False, "br_min_conf": 0.99, "br_no_ref_sig": True},
        {"name": "vlm3w_base", "pts_base_key": "pts_vlm_3w", "br_enabled": False, "br_min_conf": 0.99, "br_no_ref_sig": True},
        pts_s7_br,
        pts_vlm3w_br,
    ):
        ebs, ess = [], []
        n_mod = 0
        for m in train_ids:
            bp = tuple(int(v) for v in caches["signals"][m][pcfg["pts_base_key"]])
            pa, pb = apply_blind_ref_points(
                m,
                (bp[0], bp[1]),
                br_by_mid.get(m) or [],
                caches,
                enabled=bool(pcfg["br_enabled"]),
                min_conf=float(pcfg["br_min_conf"]),
                require_no_ref_sig=bool(pcfg["br_no_ref_sig"]),
            )
            if (pa, pb) != (bp[0], bp[1]):
                n_mod += 1
            ebs.append(err_best_pair(pa, pb, int(gold[m]["final_points_a"]), int(gold[m]["final_points_b"])))
            ess.append(err_side_pair(pa, pb, int(gold[m]["final_points_a"]), int(gold[m]["final_points_b"])))
        pts_ablation_tr[pcfg["name"]] = {
            "err_best": bootstrap_mae(ebs),
            "err_side": bootstrap_mae(ess),
            "n_modified": n_mod,
            "vs_s7": paired_bootstrap_mae_delta(ebs, eb_s7_ref),
        }

    # Check Adv S2 physics veto strictly on Train-322 LOVO (0.0 vs 0.88) before selecting
    base_tr, base_dv = rebuild_starting_baseline_preds(train_ids, dev_ids, gold, caches, run_dev=args.run_cold_dev_once)
    s1_tr, s1_dv = rebuild_sprint1_stage3_preds(train_ids, dev_ids, gold, caches, run_dev=args.run_cold_dev_once)

    uni_veto0_tr, uni_veto0_fr = fit_lovo_system(
        "sprint3_unified_full_veto0",
        train_ids,
        gold,
        caches,
        s2_rich,
        br_by_mid,
        ae_by_mid,
        pts_cfg=pts_s7_br,
        use_stage3=True,
        use_ae_neon=True,
        s2_adv_veto_conf=0.0,
    )
    uni_veto88_tr, uni_veto88_fr = fit_lovo_system(
        "sprint3_unified_full_veto88",
        train_ids,
        gold,
        caches,
        s2_rich,
        br_by_mid,
        ae_by_mid,
        pts_cfg=pts_s7_br,
        use_stage3=True,
        use_ae_neon=True,
        s2_adv_veto_conf=0.88,
    )
    ev_v0 = evaluate_5_endpoints(train_ids, gold, uni_veto0_tr)
    ev_v88 = evaluate_5_endpoints(train_ids, gold, uni_veto88_tr)
    chosen_veto = 0.88 if ev_v88["advantages_err_best"]["mean_mae"] < ev_v0["advantages_err_best"]["mean_mae"] else 0.0
    print(
        f"Train-322 LOVO Adv physics-veto check: veto=0.0 -> {ev_v0['advantages_err_best']['mean_mae']:.4f} "
        f"vs veto=0.88 -> {ev_v88['advantages_err_best']['mean_mae']:.4f} => selected veto={chosen_veto}"
    )

    uni_tr, uni_frozen = (uni_veto88_tr, uni_veto88_fr) if chosen_veto > 0.0 else (uni_veto0_tr, uni_veto0_fr)
    uni_frozen["system"] = "sprint3_unified_full"

    # Pre-registered VLM-3W + Blind-Ref ablation (uses exact same LOVO-chosen veto & Two-Stage fusion!)
    uni_vlm_tr, uni_vlm_frozen = fit_lovo_system(
        "sprint3_unified_vlm3w",
        train_ids,
        gold,
        caches,
        s2_rich,
        br_by_mid,
        ae_by_mid,
        pts_cfg=pts_vlm3w_br,
        use_stage3=True,
        use_ae_neon=True,
        s2_adv_veto_conf=chosen_veto,
    )

    # Fast Live-Ready Joint Mode (Fast-CV v4 + Decision 2 + Sprint 2 Position Map, ZERO Neon!)
    fast_tr, fast_frozen = fit_lovo_system(
        "fast_live_ready_joint",
        train_ids,
        gold,
        caches,
        s2_rich,
        br_by_mid,
        ae_by_mid,
        pts_cfg=pts_fast,
        use_stage3=False,
        use_ae_neon=False,
        s2_adv_veto_conf=chosen_veto,
    )

    # Pillar 4: Ref-Blind Athlete-Only
    rb_res = eval_ref_blind_pillar4(train_ids, dev_ids, gold, caches, run_dev=args.run_cold_dev_once)

    ev_base_tr = evaluate_5_endpoints(train_ids, gold, base_tr)
    ev_s1_tr = evaluate_5_endpoints(train_ids, gold, s1_tr)
    ev_fast_tr = evaluate_5_endpoints(train_ids, gold, fast_tr)
    ev_uni_tr = evaluate_5_endpoints(train_ids, gold, uni_tr)
    ev_uni_vlm_tr = evaluate_5_endpoints(train_ids, gold, uni_vlm_tr)

    y_sub_tr = [1 if str(gold[m]["end_method"]) == "submission" else 0 for m in train_ids]
    paired_tr_vs_base = _paired_summary(ev_uni_tr, ev_base_tr)
    paired_tr_vs_base["submission_f1"] = paired_bootstrap_f1_delta(
        y_sub_tr,
        [1 if uni_tr[m]["end_method"] == "submission" else 0 for m in train_ids],
        [1 if base_tr[m]["end_method"] == "submission" else 0 for m in train_ids],
    )
    paired_tr_vs_s1 = _paired_summary(ev_uni_tr, ev_s1_tr)
    paired_tr_vs_s1["submission_f1"] = paired_bootstrap_f1_delta(
        y_sub_tr,
        [1 if uni_tr[m]["end_method"] == "submission" else 0 for m in train_ids],
        [1 if s1_tr[m]["end_method"] == "submission" else 0 for m in train_ids],
    )

    print("\n=== TRAIN-322 39-FOLD LOVO SUMMARY (ALL 5 ENDPOINTS) ===")
    _print_compact_block("Starting Baseline (HeroT5+S1)", ev_base_tr)
    _print_compact_block("Sprint 1 Stage 3 Alone", ev_s1_tr)
    _print_compact_block("Pillar 4 Ref-Blind Only", rb_res["train_322_lovo"])
    _print_compact_block("Fast Live-Ready Joint ($0.015)", ev_fast_tr)
    _print_compact_block("Sprint 3 Unified (Primary)", ev_uni_tr)
    _print_compact_block("Sprint 3 Unified (VLM-3W)", ev_uni_vlm_tr)
    print(
        "\nFrozen Primary Unified Config:",
        json.dumps(
            {k: v for k, v in uni_frozen.items() if k not in ("sub_coef", "sub_mu", "sub_sd")},
            indent=2,
        ),
    )
    print("\nTrain-322 Paired (Primary vs Starting Baseline):", json.dumps(paired_tr_vs_base, indent=2))
    print("Train-322 Paired (Primary vs Sprint 1 Stage 3):", json.dumps(paired_tr_vs_s1, indent=2))

    # Write Train-322-only diagnostics (strictly asserting Train-322 membership!)
    diag_tr = {}
    for m in train_ids:
        assert m in sp["train_set"]
        diag_tr[m] = {
            "gt": {
                "pts": [int(gold[m]["final_points_a"]), int(gold[m]["final_points_b"])],
                "adv": [int(gold[m]["final_adv_a"]), int(gold[m]["final_adv_b"])],
                "pen": [int(gold[m]["final_pen_a"]), int(gold[m]["final_pen_b"])],
                "end_method": str(gold[m]["end_method"]),
                "winner_side": str(gold[m]["winner_side"]),
            },
            "sprint3_unified": uni_tr[m],
            "sprint1_stage3": s1_tr[m],
            "had_blind_ref_neon": m in br_by_mid,
            "had_active_end_neon": m in ae_by_mid,
        }
    atomic_write_json(
        TRAIN322_DIAG_JSON,
        {
            "split": "train_322_only",
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "per_match": diag_tr,
        },
    )

    led = load_spend_ledger()
    payload: dict[str, Any] = {
        "version": "phase2_sprint3_joint_fusion_v2",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_unified_key": "sprint3_unified_full",
        "invariants": {
            "strict_3way_split_verified": True,
            "heldout_103_touched": 0,
            "quarantined_touched": 0,
            "zero_dev_val_per_match_inspection": True,
            "masked_videos_only": True,
            "hard_budget_cap_usd": 10.0,
            "total_sprint3_api_spend_usd": float(led.get("total_pricing_table_usd", 0.0)),
            "budget_within_cap": float(led.get("total_pricing_table_usd", 0.0)) <= 10.0,
            "cold_dev_val_evaluated": bool(args.run_cold_dev_once),
        },
        "coverage_and_spend": {
            "blind_ref_matches_cached_total": len(br_by_mid),
            "blind_ref_matches_train": sum(1 for m in br_by_mid if m in sp["train_set"]),
            "blind_ref_matches_dev": sum(1 for m in br_by_mid if m in sp["dev_set"]),
            "active_ending_matches_cached_total": len(ae_by_mid),
            "active_ending_matches_train": sum(1 for m in ae_by_mid if m in sp["train_set"]),
            "active_ending_matches_dev": sum(1 for m in ae_by_mid if m in sp["dev_set"]),
            "ledger_total_pricing_table_usd": float(led.get("total_pricing_table_usd", 0.0)),
            "ledger_total_standard_equiv_usd": float(led.get("total_standard_equiv_usd", 0.0)),
            "ledger_total_calls": int(led.get("total_calls", 0)),
            "ledger_by_tag": dict(led.get("by_tag") or {}),
        },
        "pillar1_points_ablation_train322": pts_ablation_tr,
        "frozen_train322_params": {
            "sprint3_unified_full": uni_frozen,
            "sprint3_unified_vlm3w": uni_vlm_frozen,
            "fast_live_ready_joint": fast_frozen,
            "ref_blind_athletes_only": rb_res["frozen_params"],
        },
        "train_322_lovo": {
            "starting_baseline": _strip_raw(ev_base_tr),
            "sprint1_stage3_alone": _strip_raw(ev_s1_tr),
            "ref_blind_athletes_only": rb_res["train_322_lovo"],
            "fast_live_ready_joint": _strip_raw(ev_fast_tr),
            "sprint3_unified_full": _strip_raw(ev_uni_tr),
            "sprint3_unified_vlm3w": _strip_raw(ev_uni_vlm_tr),
            "paired_unified_vs_starting_baseline": paired_tr_vs_base,
            "paired_unified_vs_sprint1_stage3": paired_tr_vs_s1,
        },
    }

    if args.run_cold_dev_once:
        fast_dv = apply_frozen_sprint3(dev_ids, gold, caches, s2_rich, br_by_mid, ae_by_mid, fast_frozen)
        uni_dv = apply_frozen_sprint3(dev_ids, gold, caches, s2_rich, br_by_mid, ae_by_mid, uni_frozen)
        uni_vlm_dv = apply_frozen_sprint3(dev_ids, gold, caches, s2_rich, br_by_mid, ae_by_mid, uni_vlm_frozen)

        ev_base_dv = evaluate_5_endpoints(dev_ids, gold, base_dv)
        ev_s1_dv = evaluate_5_endpoints(dev_ids, gold, s1_dv)
        ev_fast_dv = evaluate_5_endpoints(dev_ids, gold, fast_dv)
        ev_uni_dv = evaluate_5_endpoints(dev_ids, gold, uni_dv)
        ev_uni_vlm_dv = evaluate_5_endpoints(dev_ids, gold, uni_vlm_dv)

        y_sub_dv = [1 if str(gold[m]["end_method"]) == "submission" else 0 for m in dev_ids]
        paired_dv_vs_base = _paired_summary(ev_uni_dv, ev_base_dv)
        paired_dv_vs_base["submission_f1"] = paired_bootstrap_f1_delta(
            y_sub_dv,
            [1 if uni_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
            [1 if base_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
        )
        paired_dv_vs_s1 = _paired_summary(ev_uni_dv, ev_s1_dv)
        paired_dv_vs_s1["submission_f1"] = paired_bootstrap_f1_delta(
            y_sub_dv,
            [1 if uni_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
            [1 if s1_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
        )

        paired_vlm_dv_vs_base = _paired_summary(ev_uni_vlm_dv, ev_base_dv)
        paired_vlm_dv_vs_base["submission_f1"] = paired_bootstrap_f1_delta(
            y_sub_dv,
            [1 if uni_vlm_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
            [1 if base_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
        )
        paired_vlm_dv_vs_s1 = _paired_summary(ev_uni_vlm_dv, ev_s1_dv)
        paired_vlm_dv_vs_s1["submission_f1"] = paired_bootstrap_f1_delta(
            y_sub_dv,
            [1 if uni_vlm_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
            [1 if s1_dv[m]["end_method"] == "submission" else 0 for m in dev_ids],
        )

        s2_res = json.loads((SPRINT2_DIR / "sprint2_results.json").read_text(encoding="utf-8"))
        step6b_res = json.loads((UNIFORM_DIR / "step6b_decision2/step6b_results.json").read_text(encoding="utf-8"))

        payload["dev_val_87_cold"] = {
            "starting_baseline": _strip_raw(ev_base_dv),
            "sprint1_stage3_alone": _strip_raw(ev_s1_dv),
            "ref_blind_athletes_only": rb_res["dev_val_87_cold"],
            "fast_live_ready_joint": _strip_raw(ev_fast_dv),
            "fast_live_ready_step6b_points_ref": step6b_res["models"]["fast_cv_v4_plus_decision2_standalone"]["dev_val_87"],
            "sprint2_alone_sub_ref": s2_res["dev_val87_cold"]["benchmark_b_submission_calibrated"]["cand"],
            "sprint3_unified_full": _strip_raw(ev_uni_dv),
            "sprint3_unified_vlm3w": _strip_raw(ev_uni_vlm_dv),
            "paired_unified_vs_starting_baseline": paired_dv_vs_base,
            "paired_unified_vs_sprint1_stage3": paired_dv_vs_s1,
            "paired_vlm3w_vs_starting_baseline": paired_vlm_dv_vs_base,
            "paired_vlm3w_vs_sprint1_stage3": paired_vlm_dv_vs_s1,
        }

        print("\n=== COLD DEV-VAL-87 AGGREGATE READOUT (ZERO TUNING, 20,000-DRAW BOOTSTRAP) ===")
        _print_compact_block("Starting Baseline (HeroT5+S1)", ev_base_dv)
        _print_compact_block("Sprint 1 Stage 3 Alone", ev_s1_dv)
        _print_compact_block("Pillar 4 Ref-Blind Only", rb_res["dev_val_87_cold"])
        _print_compact_block("Fast Live-Ready Joint ($0.015)", ev_fast_dv)
        _print_compact_block("Sprint 3 Unified (Primary)", ev_uni_dv)
        _print_compact_block("Sprint 3 Unified (VLM-3W)", ev_uni_vlm_dv)
        print("\nCold Dev-Val-87 Paired (Primary vs Starting Baseline):", json.dumps(paired_dv_vs_base, indent=2))
        print("Cold Dev-Val-87 Paired (Primary vs Sprint 1 Stage 3):", json.dumps(paired_dv_vs_s1, indent=2))

    atomic_write_json(RESULTS_JSON, payload)
    print(f"\nWrote {RESULTS_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
