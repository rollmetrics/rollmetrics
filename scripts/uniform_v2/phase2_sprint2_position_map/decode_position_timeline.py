#!/usr/bin/env python3
"""Stage 3: Temporal Viterbi BJJ Position Smoother + IBJJF 3.0s Stabilization -> IBJJFRefereeEngine.

Converts noisy frame-level ref-blind `gemini-decision-2` position and dominant-athlete
probabilities into crisp, timestamped BJJ position intervals:
    [(t_start, t_end, state, dominant_side, confidence), ...]

Then extracts deterministic IBJJF positional transitions (takedown +2, sweep +2,
knee_on_belly +2, guard_pass +3, mount +4, back_control +4, submission) with exact
hold durations and routes EVERY event directly through `IBJJFRefereeEngine`
(`backend/rollmetrics/rules/state_machine.py`).

ZERO referee signals are ever used. All hyperparameters are low-DOF and tuned
strictly via 39-fold stream-disjoint LOVO on Train-322 ONLY.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from common_sprint2 import (
    CANONICAL_POSITIONS,
    GUARD_POSITIONS,
    POSITION_TO_IDX,
    REPO_ROOT,
    TOP_PIN_POSITIONS,
)

if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.rules.schema import (
    AgeDivision,
    AthleteId,
    BeltRank,
    EventKind,
    MatchDivisionConfig,
    RawObservedEvent,
    UniformType,
)
from rollmetrics.rules.state_machine import IBJJFRefereeEngine
from rollmetrics.rules.transitions import state_label

N_STATES = len(CANONICAL_POSITIONS)


@dataclass(frozen=True)
class DecoderParams:
    """Clean low-DOF hyperparameters for Viterbi position smoothing and IBJJF transition extraction."""

    trans_pen: float = 1.05  # Viterbi state-switch penalty (at nominal 3.0s step)
    dom_switch_pen: float = 1.80  # Sticky Viterbi penalty for darker <-> lighter top reversal
    min_hold_sec: float = 3.0  # Minimum interval hold duration for IBJJF 3.0s stabilization
    min_transition_conf: float = 0.20  # Minimum interval confidence for emitting a scoring transition
    sub_noul_boost: float = 0.45  # Weight of dedicated submission_noul blended into submission_attempt log-prob
    prior_alpha: float = 0.35  # Unsupervised empirical class-prior balancing exponent
    reset_prior_bias: float = 0.0  # Optional emission offset on scramble_or_reset
    takedown_to_guard_allowed: bool = False  # If False, direct standing->closed/open guard is a guard pull (0 pts)
    takedown_via_scramble: bool = True  # If True, standing->brief scramble->guard scores takedown (+2)
    keep_guard_through_turtle: bool = True  # IBJJF Art. 4.2: guard->brief turtle->side_control scores pass (+3)
    score_pass_on_direct_mount: bool = False  # If True, guard->mount scores both +3 pass and +4 mount
    award_time_shift_sec: float = 1.5  # Event timestamp shift toward 3.0s stabilization completion
    sub_finish_thr: float = 0.45  # Threshold on ref-blind submission finish score


def build_bjj_transition_cost_matrix() -> np.ndarray:
    """Builds the 11x11 BJJ-legal relative transition cost matrix (0 on diagonal, >=1 off-diagonal).

    Penalizes physically impossible 1-step flickers (e.g. mount -> standing -> mount in 3s)
    while permitting natural BJJ progression (standing -> guard -> side_control -> kob/mount -> back -> sub).
    """
    cost = np.full((N_STATES, N_STATES), 1.45, dtype=np.float64)
    np.fill_diagonal(cost, 0.0)

    def _set(a: str, b: str, val: float, symmetric: bool = False) -> None:
        ia, ib = POSITION_TO_IDX[a], POSITION_TO_IDX[b]
        cost[ia, ib] = val
        if symmetric:
            cost[ib, ia] = val

    # Natural 1-step grappling transitions (cost = 1.0)
    natural_pairs = [
        ("standing", "closed_guard"),
        ("standing", "open_guard"),
        ("standing", "half_guard"),
        ("standing", "turtle"),
        ("standing", "side_control"),
        ("standing", "scramble_or_reset"),
        ("closed_guard", "open_guard"),
        ("closed_guard", "half_guard"),
        ("closed_guard", "side_control"),
        ("closed_guard", "turtle"),
        ("closed_guard", "submission_attempt"),
        ("closed_guard", "scramble_or_reset"),
        ("open_guard", "half_guard"),
        ("open_guard", "side_control"),
        ("open_guard", "knee_on_belly"),
        ("open_guard", "turtle"),
        ("open_guard", "mount"),
        ("open_guard", "back_control"),
        ("open_guard", "submission_attempt"),
        ("open_guard", "scramble_or_reset"),
        ("half_guard", "side_control"),
        ("half_guard", "knee_on_belly"),
        ("half_guard", "mount"),
        ("half_guard", "turtle"),
        ("half_guard", "back_control"),
        ("half_guard", "submission_attempt"),
        ("half_guard", "scramble_or_reset"),
        ("side_control", "knee_on_belly"),
        ("side_control", "mount"),
        ("side_control", "back_control"),
        ("side_control", "turtle"),
        ("side_control", "submission_attempt"),
        ("side_control", "scramble_or_reset"),
        ("knee_on_belly", "mount"),
        ("knee_on_belly", "back_control"),
        ("knee_on_belly", "turtle"),
        ("knee_on_belly", "submission_attempt"),
        ("knee_on_belly", "scramble_or_reset"),
        ("mount", "back_control"),
        ("mount", "turtle"),
        ("mount", "submission_attempt"),
        ("mount", "scramble_or_reset"),
        ("back_control", "turtle"),
        ("back_control", "submission_attempt"),
        ("back_control", "scramble_or_reset"),
        ("turtle", "submission_attempt"),
        ("turtle", "scramble_or_reset"),
        ("submission_attempt", "scramble_or_reset"),
    ]
    for a, b in natural_pairs:
        _set(a, b, 1.0, symmetric=True)

    # Physically unlikely 1-step flickers (high penalty)
    unlikely_pairs = [
        ("standing", "mount", 2.8),
        ("standing", "knee_on_belly", 2.4),
        ("standing", "back_control", 2.2),
        ("standing", "submission_attempt", 2.6),
        ("side_control", "standing", 2.2),
        ("mount", "standing", 2.9),
        ("back_control", "standing", 2.5),
        ("knee_on_belly", "standing", 2.3),
        ("closed_guard", "mount", 1.9),
        ("closed_guard", "back_control", 1.9),
        ("closed_guard", "knee_on_belly", 2.0),
    ]
    for a, b, val in unlikely_pairs:
        _set(a, b, val, symmetric=False)
        if b == "standing":
            _set(b, a, val, symmetric=False)

    return cost


_TRANS_COST_MATRIX = build_bjj_transition_cost_matrix()


def viterbi_decode_positions(
    frames: list[dict[str, Any]],
    params: DecoderParams,
    *,
    class_priors: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    """Runs time-aware Viterbi decoding over the 11 canonical BJJ positions."""
    n = len(frames)
    if n == 0:
        return [], np.zeros((0, N_STATES), dtype=np.float64)

    ts = np.array([float(f["t_sec"]) for f in frames], dtype=np.float64)
    probs = np.zeros((n, N_STATES), dtype=np.float64)
    sub_idx = POSITION_TO_IDX["submission_attempt"]
    rst_idx = POSITION_TO_IDX["scramble_or_reset"]

    for i, f in enumerate(frames):
        pp = f.get("position_probs") or {}
        row = np.array([max(1e-4, float(pp.get(s, 0.0))) for s in CANONICAL_POSITIONS], dtype=np.float64)
        # Blend dedicated submission_noul evidence gently into submission_attempt prob
        if params.sub_noul_boost > 0.0:
            s_noul = float(f.get("submission_noul", 0.0))
            if s_noul > 0.05:
                row[sub_idx] = max(row[sub_idx], params.sub_noul_boost * s_noul)
        row_sum = float(row.sum())
        if row_sum > 0:
            row /= row_sum
        else:
            row[:] = 1.0 / N_STATES
        probs[i] = row

    log_emit = np.log(np.clip(probs, 1e-4, 1.0))
    if params.prior_alpha > 0.0 and class_priors is not None:
        pi_clipped = np.clip(np.asarray(class_priors, dtype=np.float64), 0.035, 1.0)
        log_emit = log_emit - params.prior_alpha * np.log(pi_clipped)[None, :]
    if params.reset_prior_bias != 0.0:
        log_emit[:, rst_idx] += params.reset_prior_bias

    # Initial state prior: matches typically begin standing or scramble_or_reset
    init_prior = np.full(N_STATES, -0.35, dtype=np.float64)
    init_prior[POSITION_TO_IDX["standing"]] = 0.20
    init_prior[POSITION_TO_IDX["scramble_or_reset"]] = 0.20

    dp = np.full((n, N_STATES), -1e18, dtype=np.float64)
    bp = np.zeros((n, N_STATES), dtype=np.int32)
    dp[0] = log_emit[0] + init_prior

    for i in range(1, n):
        dt = max(0.75, float(ts[i] - ts[i - 1]))
        # Shorter dt (e.g. 1.5s dense step) penalizes flickering more strongly than 3.5s step
        dt_scale = float(np.clip(3.0 / dt, 0.70, 1.55))
        step_cost = params.trans_pen * dt_scale * _TRANS_COST_MATRIX  # (S_prev, S_curr)
        scores = dp[i - 1][:, None] - step_cost  # (S_prev, S_curr)
        best_prev = np.argmax(scores, axis=0)
        dp[i] = scores[best_prev, np.arange(N_STATES)] + log_emit[i]
        bp[i] = best_prev

    path = [0] * n
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        path[i] = int(bp[i + 1, path[i + 1]])

    return path, probs


def viterbi_decode_dominant_side(
    frames: list[dict[str, Any]],
    pos_path: list[int],
    params: DecoderParams,
) -> list[str]:
    """Sticky 2-state Viterbi smoother for dominant side (A=darker_gi_or_left, B=lighter_gi_or_right).

    Returns one of {"A", "B", "neutral"} per frame, preventing 1-frame identity flickers
    that would otherwise create false sweeps.
    """
    n = len(frames)
    if n == 0:
        return []

    ts = np.array([float(f["t_sec"]) for f in frames], dtype=np.float64)
    # States: 0 = darker_gi_or_left ("A"), 1 = lighter_gi_or_right ("B")
    log_emit = np.zeros((n, 2), dtype=np.float64)
    p_neutral = np.zeros(n, dtype=np.float64)

    for i, f in enumerate(frames):
        dp_d = f.get("dominant_probs") or {}
        pa = max(1e-3, float(dp_d.get("darker_gi_or_left", 0.0)))
        pb = max(1e-3, float(dp_d.get("lighter_gi_or_right", 0.0)))
        pn = float(dp_d.get("neutral_equal", 0.0))
        p_neutral[i] = pn
        # When frame is neutral/standing/reset, emit weak uniform signal so sticky Viterbi bridges cleanly
        st = CANONICAL_POSITIONS[pos_path[i]]
        if st in ("standing", "scramble_or_reset") or (pa + pb) < 0.25:
            log_emit[i, 0] = 0.0
            log_emit[i, 1] = 0.0
        else:
            norm = pa + pb
            log_emit[i, 0] = math.log(max(1e-3, pa / norm))
            log_emit[i, 1] = math.log(max(1e-3, pb / norm))

    dp = np.zeros((n, 2), dtype=np.float64)
    bp = np.zeros((n, 2), dtype=np.int32)
    dp[0] = log_emit[0]

    for i in range(1, n):
        dt = max(0.75, float(ts[i] - ts[i - 1]))
        # Switching dominant athlete across a standing/scramble reset is easier than mid-pin
        prev_st = CANONICAL_POSITIONS[pos_path[i - 1]]
        curr_st = CANONICAL_POSITIONS[pos_path[i]]
        if prev_st in ("standing", "scramble_or_reset") or curr_st in ("standing", "scramble_or_reset"):
            sw_pen = 0.45 * params.dom_switch_pen
        else:
            sw_pen = params.dom_switch_pen * float(np.clip(3.0 / dt, 0.70, 1.45))

        trans = np.array([[0.0, sw_pen], [sw_pen, 0.0]], dtype=np.float64)
        scores = dp[i - 1][:, None] - trans
        best_prev = np.argmax(scores, axis=0)
        dp[i] = scores[best_prev, np.arange(2)] + log_emit[i]
        bp[i] = best_prev

    dom_idx = [0] * n
    dom_idx[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        dom_idx[i] = int(bp[i + 1, dom_idx[i + 1]])

    out: list[str] = []
    for i in range(n):
        st = CANONICAL_POSITIONS[pos_path[i]]
        if st in ("standing", "scramble_or_reset") and p_neutral[i] >= 0.45:
            out.append("neutral")
        else:
            out.append("A" if dom_idx[i] == 0 else "B")
    return out


def build_position_intervals(
    frames: list[dict[str, Any]],
    pos_path: list[int],
    dom_path: list[str],
    probs: np.ndarray,
    duration_sec: float,
) -> list[dict[str, Any]]:
    """Merges consecutive identical (state, dominant_side) frames into crisp intervals."""
    n = len(frames)
    if n == 0:
        return []
    ts = [float(f["t_sec"]) for f in frames]

    def _span_bounds(i0: int, i1: int) -> tuple[float, float]:
        t_start = 0.0 if i0 == 0 else 0.5 * (ts[i0 - 1] + ts[i0])
        t_end = duration_sec if i1 == n - 1 else 0.5 * (ts[i1] + ts[i1 + 1])
        return round(float(t_start), 2), round(float(max(t_start, t_end)), 2)

    intervals: list[dict[str, Any]] = []
    i0 = 0
    while i0 < n:
        st_idx = pos_path[i0]
        st = CANONICAL_POSITIONS[st_idx]
        dom = dom_path[i0]
        i1 = i0
        while i1 + 1 < n and pos_path[i1 + 1] == st_idx and (
            st in ("standing", "scramble_or_reset") or dom_path[i1 + 1] == dom
        ):
            i1 += 1
        t_s, t_e = _span_bounds(i0, i1)
        seg_probs = probs[i0 : i1 + 1, st_idx]
        seg_subs = [float(frames[k].get("submission_noul", 0.0)) for k in range(i0, i1 + 1)]
        seg_sub_p = [
            float((frames[k].get("position_probs") or {}).get("submission_attempt", 0.0))
            for k in range(i0, i1 + 1)
        ]
        intervals.append(
            {
                "idx_start": i0,
                "idx_end": i1,
                "n_frames": i1 - i0 + 1,
                "t_start": t_s,
                "t_end": t_e,
                "t_mid": round(0.5 * (t_s + t_e), 2),
                "t_first_frame": round(ts[i0], 2),
                "duration_sec": round(max(0.0, t_e - t_s), 2),
                "state": st,
                "state_label": state_label(st),
                "dominant_side": "neutral" if st in ("standing", "scramble_or_reset") else dom,
                "confidence": round(float(np.mean(seg_probs)), 4),
                "max_confidence": round(float(np.max(seg_probs)), 4),
                "max_sub_noul": round(max(seg_subs), 4),
                "max_sub_prob": round(max(seg_sub_p), 4),
            }
        )
        i0 = i1 + 1

    return intervals


def extract_submission_features(
    doc: dict[str, Any],
    intervals: list[dict[str, Any]],
) -> dict[str, float]:
    """Computes pure ref-blind submission finish signals from the timeline and frame probs."""
    frames = doc.get("frames") or []
    dur = float(doc.get("duration_sec", 0.0))
    if not frames:
        return {
            "t_last_active": 0.0,
            "tail18_raw_sub_pos_max": 0.0,
            "tail18_raw_sub_noul_max": 0.0,
            "tail18_active_sub_pos_max": 0.0,
            "tail18_active_sub_noul_max": 0.0,
            "tail18_active_sub_noul_top2": 0.0,
            "tail18_has_viterbi_sub": 0.0,
            "match_end_sub_noul": 0.0,
            "post_finish_reset_sec": 0.0,
            "last_active_is_back_or_mount": 0.0,
        }

    # Find last active grappling timestamp (before post-match standup/hug scramble_or_reset)
    t_last_active = dur
    last_active_state = "standing"
    for iv in reversed(intervals):
        if iv["state"] not in ("scramble_or_reset", "standing"):
            t_last_active = float(iv["t_end"])
            last_active_state = str(iv["state"])
            break
    else:
        for iv in reversed(intervals):
            if iv["state"] != "scramble_or_reset":
                t_last_active = float(iv["t_end"])
                last_active_state = str(iv["state"])
                break

    post_finish_reset_sec = max(0.0, dur - t_last_active)

    raw_pos, raw_noul = [], []
    act_pos, act_noul = [], []
    for f in frames:
        ts = float(f["t_sec"])
        ps = float((f.get("position_probs") or {}).get("submission_attempt", 0.0))
        sn = float(f.get("submission_noul", 0.0))
        if ts >= dur - 18.0:
            raw_pos.append(ps)
            raw_noul.append(sn)
        if (t_last_active - 18.0) <= ts <= (t_last_active + 3.0):
            act_pos.append(ps)
            act_noul.append(sn)

    act_noul_sorted = sorted(act_noul, reverse=True)
    top2_noul = float(np.mean(act_noul_sorted[:2])) if act_noul_sorted else 0.0

    has_vit_sub = any(
        iv["state"] == "submission_attempt"
        and (
            iv["t_end"] >= dur - 18.0
            or (iv["t_end"] >= t_last_active - 18.0 and iv["t_start"] <= t_last_active + 3.0)
        )
        for iv in intervals
    )

    m_end = doc.get("match_end_submission_noul")
    m_end_f = float(m_end) if m_end is not None else 0.0

    return {
        "t_last_active": round(t_last_active, 2),
        "tail18_raw_sub_pos_max": round(max(raw_pos) if raw_pos else 0.0, 5),
        "tail18_raw_sub_noul_max": round(max(raw_noul) if raw_noul else 0.0, 5),
        "tail18_active_sub_pos_max": round(max(act_pos) if act_pos else 0.0, 5),
        "tail18_active_sub_noul_max": round(max(act_noul) if act_noul else 0.0, 5),
        "tail18_active_sub_noul_top2": round(top2_noul, 5),
        "tail18_has_viterbi_sub": 1.0 if has_vit_sub else 0.0,
        "match_end_sub_noul": round(m_end_f, 5),
        "post_finish_reset_sec": round(post_finish_reset_sec, 2),
        "last_active_is_back_or_mount": 1.0
        if last_active_state in ("back_control", "mount", "submission_attempt")
        else 0.0,
    }


def _make_division_config(gold_row: dict[str, Any] | None, duration_sec: float) -> MatchDivisionConfig:
    uni = UniformType.NOGI if str((gold_row or {}).get("uniform", "gi")).lower() == "nogi" else UniformType.GI
    belt_str = str((gold_row or {}).get("belt", "black")).lower()
    belt_map = {
        "white": BeltRank.WHITE,
        "blue": BeltRank.BLUE,
        "purple": BeltRank.PURPLE,
        "brown": BeltRank.BROWN,
        "black": BeltRank.BLACK,
    }
    belt = belt_map.get(belt_str, BeltRank.BLACK)
    return MatchDivisionConfig(
        ruleset="ibjjf_v6_1",
        uniform=uni,
        belt=belt,
        age_division=AgeDivision.ADULT,
        duration_sec=max(60, round(duration_sec)),
        athlete_a_name="Darker/Left Athlete",
        athlete_b_name="Lighter/Right Athlete",
    )


def decode_match_timeline_and_score(
    doc: dict[str, Any],
    params: DecoderParams,
    *,
    gold_row: dict[str, Any] | None = None,
    class_priors: np.ndarray | None = None,
    sub_score_override: float | None = None,
) -> dict[str, Any]:
    """Decodes one match's ref-blind position timeline and runs it through IBJJFRefereeEngine."""
    frames = doc.get("frames") or []
    dur = float(doc.get("duration_sec", 300.0))
    pos_path, probs = viterbi_decode_positions(frames, params, class_priors=class_priors)
    dom_path = viterbi_decode_dominant_side(frames, pos_path, params)
    intervals = build_position_intervals(frames, pos_path, dom_path, probs, dur)
    sub_feats = extract_submission_features(doc, intervals)

    # Default ref-blind submission finish probability (can be calibrated cleanly in LOVO)
    if sub_score_override is not None:
        sub_finish_prob = float(sub_score_override)
    else:
        sub_finish_prob = (
            0.40 * sub_feats["match_end_sub_noul"]
            + 0.40 * sub_feats["tail18_active_sub_noul_max"]
            + 0.20 * sub_feats["tail18_active_sub_pos_max"]
        )

    engine = IBJJFRefereeEngine(_make_division_config(gold_row, dur))

    # Track BJJ grappling context to emit deterministic IBJJF RawObservedEvents
    last_active_state: str = "init"
    last_active_side: str = "neutral"
    last_active_end_t: float = 0.0
    in_guard_context: bool = False
    guard_top_side: str = "neutral"
    scored_in_pin_chain: set[tuple[str, EventKind]] = set()
    passed_in_chain: bool = False
    saw_short_scramble: bool = False

    transitions_out: list[dict[str, Any]] = []

    def _to_ath(side_s: str) -> AthleteId:
        return AthleteId.ATHLETE_B if side_s == "B" else AthleteId.ATHLETE_A

    for iv in intervals:
        st = str(iv["state"])
        side = str(iv["dominant_side"])
        t_ev = min(float(iv["t_end"]), float(iv["t_first_frame"]) + params.award_time_shift_sec)
        hold_dur = float(iv["duration_sec"])
        conf = float(iv["confidence"])

        if st == "scramble_or_reset":
            # Long reset (> 6.5s) clears guard/pin chains (e.g. out-of-bounds restart or pre/post match)
            # without inventing a false standing state (prevents spurious takedowns after mid-ground resets).
            if hold_dur > 6.5:
                in_guard_context = False
                guard_top_side = "neutral"
                scored_in_pin_chain.clear()
                passed_in_chain = False
                last_active_state = "reset"
                last_active_side = "neutral"
                saw_short_scramble = False
            else:
                saw_short_scramble = True
            engine.ingest_event(
                RawObservedEvent(
                    timestamp_sec=t_ev,
                    actor=AthleteId.ATHLETE_A,
                    kind=EventKind.POSITION_CHANGE,
                    hold_duration_sec=hold_dur,
                    confidence=conf,
                    position_after=state_label(st),
                    summary="Scramble or reset.",
                )
            )
            continue

        if st == "standing":
            in_guard_context = False
            guard_top_side = "neutral"
            scored_in_pin_chain.clear()
            passed_in_chain = False
            last_active_state = "standing"
            last_active_side = "neutral"
            last_active_end_t = float(iv["t_end"])
            saw_short_scramble = False
            engine.ingest_event(
                RawObservedEvent(
                    timestamp_sec=t_ev,
                    actor=AthleteId.ATHLETE_A,
                    kind=EventKind.POSITION_CHANGE,
                    hold_duration_sec=hold_dur,
                    confidence=conf,
                    position_after="Standing",
                    summary="Standing exchange.",
                )
            )
            continue

        gap_from_prev = max(0.0, float(iv["t_start"]) - last_active_end_t)
        emitted_events: list[tuple[EventKind, int, str]] = []

        # Effective hold duration fed into IBJJFRefereeEngine: if confidence < min_transition_conf or
        # hold_dur < min_hold_sec, cap hold_dur below 3.0s so IBJJFRefereeEngine enforces stabilization strictly.
        eff_hold = hold_dur
        if hold_dur < params.min_hold_sec or conf < params.min_transition_conf:
            eff_hold = min(hold_dur, 2.0)

        # 1) Transition FROM standing -> ground (takedown vs guard pull)
        if last_active_state == "standing" and side in ("A", "B"):
            scored_in_pin_chain.clear()
            passed_in_chain = False
            if st in ("side_control", "knee_on_belly", "mount", "back_control", "turtle", "half_guard"):
                emitted_events.append((EventKind.TAKEDOWN, 2, f"Takedown to {state_label(st)}"))
                # If takedown landed directly into mount or back_control, also score the dominant pin
                if st == "mount":
                    emitted_events.append((EventKind.MOUNT, 4, "Mount after takedown"))
                elif st == "back_control":
                    emitted_events.append((EventKind.BACK_CONTROL, 4, "Back control after takedown"))
                elif st == "knee_on_belly":
                    emitted_events.append((EventKind.KNEE_ON_BELLY, 2, "Knee on belly after takedown"))
            elif st in ("closed_guard", "open_guard") and (
                params.takedown_to_guard_allowed
                or (params.takedown_via_scramble and saw_short_scramble)
            ):
                emitted_events.append((EventKind.TAKEDOWN, 2, f"Takedown into {state_label(st)}"))

        # 2) Guard states: detect SWEEP (top/bottom reversal from prior guard!) or guard recovery
        elif st in GUARD_POSITIONS:
            if (
                in_guard_context
                and guard_top_side in ("A", "B")
                and side in ("A", "B")
                and side != guard_top_side
                and gap_from_prev <= 10.0
            ):
                emitted_events.append((EventKind.SWEEP, 2, f"Sweep to top {state_label(st)}"))
            # Entering guard resets opponent's prior pin chain
            scored_in_pin_chain.clear()
            passed_in_chain = False

        # 3) Top Pin states (side_control, knee_on_belly, mount, back_control)
        elif st in TOP_PIN_POSITIONS and side in ("A", "B"):
            # Case 3a: Sweep directly from bottom guard to top pin!
            if (
                in_guard_context
                and guard_top_side in ("A", "B")
                and side != guard_top_side
                and gap_from_prev <= 10.0
            ):
                scored_in_pin_chain.clear()
                passed_in_chain = True  # Sweep to side control does not also score guard pass
                emitted_events.append((EventKind.SWEEP, 2, f"Sweep directly to {state_label(st)}"))
                if st == "mount":
                    emitted_events.append((EventKind.MOUNT, 4, "Mount from sweep"))
                elif st == "back_control":
                    emitted_events.append((EventKind.BACK_CONTROL, 4, "Back control from sweep"))
                elif st == "knee_on_belly":
                    emitted_events.append((EventKind.KNEE_ON_BELLY, 2, "Knee on belly from sweep"))
            else:
                # Case 3b: Guard pass (from guard -> side_control / kob / mount by same top athlete)
                if (
                    in_guard_context
                    and not passed_in_chain
                    and (guard_top_side in ("neutral", side))
                    and st in ("side_control", "knee_on_belly", "mount")
                ):
                    if st != "mount" or params.score_pass_on_direct_mount:
                        emitted_events.append(
                            (EventKind.GUARD_PASS, 3, f"Guard pass to {state_label(st)}")
                        )
                    passed_in_chain = True

                # If dominant side reversed from a prior pin (escape/reversal to top pin)
                if last_active_side in ("A", "B") and side != last_active_side:
                    scored_in_pin_chain.clear()
                    passed_in_chain = True

                # Case 3c: Dominant pin scoring (KOB +2, Mount +4, Back Control +4)
                if st == "knee_on_belly" and (side, EventKind.KNEE_ON_BELLY) not in scored_in_pin_chain:
                    emitted_events.append((EventKind.KNEE_ON_BELLY, 2, "Knee on belly"))
                elif st == "mount" and (side, EventKind.MOUNT) not in scored_in_pin_chain:
                    emitted_events.append((EventKind.MOUNT, 4, "Mount"))
                elif st == "back_control" and (side, EventKind.BACK_CONTROL) not in scored_in_pin_chain:
                    emitted_events.append((EventKind.BACK_CONTROL, 4, "Back control"))

        # 4) Turtle: reversal from guard to top turtle can be a sweep; resets pin chain on escape
        elif st == "turtle" and side in ("A", "B"):
            if (
                in_guard_context
                and guard_top_side in ("A", "B")
                and side != guard_top_side
                and gap_from_prev <= 10.0
            ):
                emitted_events.append((EventKind.SWEEP, 2, "Sweep to top turtle"))
            scored_in_pin_chain.clear()
            passed_in_chain = False

        # Ingest emitted events into deterministic IBJJFRefereeEngine
        if emitted_events:
            for ev_kind, nominal_pts, summary_txt in emitted_events:
                adj = engine.ingest_event(
                    RawObservedEvent(
                        timestamp_sec=t_ev,
                        actor=_to_ath(side),
                        kind=ev_kind,
                        hold_duration_sec=eff_hold,
                        in_bounds=True,
                        confidence=conf,
                        position_after=state_label(st),
                        summary=summary_txt,
                    )
                )
                if adj.awarded_points > 0:
                    scored_in_pin_chain.add((side, ev_kind))
                transitions_out.append(
                    {
                        "t_sec": t_ev,
                        "t_end": float(iv["t_end"]),
                        "from_state": last_active_state,
                        "to_state": st,
                        "kind": ev_kind.value,
                        "nominal_pts": nominal_pts,
                        "awarded_pts": int(adj.awarded_points),
                        "awarded_adv": int(adj.awarded_advantages),
                        "actor": side,
                        "hold_dur_sec": hold_dur,
                        "confidence": conf,
                        "summary": summary_txt,
                    }
                )
        else:
            engine.ingest_event(
                RawObservedEvent(
                    timestamp_sec=t_ev,
                    actor=_to_ath(side if side in ("A", "B") else "A"),
                    kind=EventKind.POSITION_CHANGE,
                    hold_duration_sec=hold_dur,
                    confidence=conf,
                    position_after=state_label(st),
                    summary=f"Position: {state_label(st)}",
                )
            )

        # Update positional context after ingesting interval
        if st in GUARD_POSITIONS:
            in_guard_context = True
            if side in ("A", "B"):
                guard_top_side = side
        elif st in TOP_PIN_POSITIONS or st == "turtle" and not (
            params.keep_guard_through_turtle
            and in_guard_context
            and hold_dur <= 10.0
            and side == guard_top_side
        ):
            in_guard_context = False

        last_active_state = st
        if side in ("A", "B"):
            last_active_side = side
        last_active_end_t = float(iv["t_end"])
        saw_short_scramble = False

    # Submission finish event into IBJJFRefereeEngine if above threshold
    pred_sub = sub_finish_prob >= params.sub_finish_thr
    if pred_sub:
        sub_actor = last_active_side if last_active_side in ("A", "B") else "A"
        engine.ingest_event(
            RawObservedEvent(
                timestamp_sec=float(sub_feats["t_last_active"]),
                actor=_to_ath(sub_actor),
                kind=EventKind.SUBMISSION,
                hold_duration_sec=3.0,
                confidence=float(np.clip(sub_finish_prob, 0.0, 1.0)),
                position_after="Submission",
                summary="Ref-blind athlete submission finish detected.",
            )
        )

    snap = engine.finalize_regulation()

    return {
        "match_id": str(doc["match_id"]),
        "split": str(doc.get("split", "")),
        "duration_sec": dur,
        "intervals": intervals,
        "scoring_transitions": transitions_out,
        "submission_features": sub_feats,
        "submission_finish_prob": round(float(sub_finish_prob), 5),
        "pred_submission": bool(pred_sub),
        "engine_points_a": int(snap.athlete_a.points),
        "engine_points_b": int(snap.athlete_b.points),
        "engine_adv_a": int(snap.athlete_a.advantages),
        "engine_adv_b": int(snap.athlete_b.advantages),
        "engine_winner": str(snap.winner),
        "engine_win_method": str(snap.win_method),
        "n_scoring_transitions_awarded": sum(1 for tr in transitions_out if tr["awarded_pts"] > 0),
        "n_scoring_transitions_all": len(transitions_out),
    }


def score_legacy_cv_decision1_with_engine(
    gold_row: dict[str, Any],
) -> dict[str, Any]:
    """Runs legacy cv_decision1_v1 state_changes through IBJJFRefereeEngine for apples-to-apples comparison."""
    dur = float(gold_row.get("duration_sec", 300.0))
    scs = gold_row.get("state_changes") or []
    engine = IBJJFRefereeEngine(_make_division_config(gold_row, dur))

    type_to_event: dict[str, tuple[EventKind, int]] = {
        "takedown": (EventKind.TAKEDOWN, 2),
        "sweep": (EventKind.SWEEP, 2),
        "knee_on_belly": (EventKind.KNEE_ON_BELLY, 2),
        "guard_pass": (EventKind.GUARD_PASS, 3),
        "mount_entry": (EventKind.MOUNT, 4),
        "mount": (EventKind.MOUNT, 4),
        "back_take": (EventKind.BACK_CONTROL, 4),
        "back_control": (EventKind.BACK_CONTROL, 4),
    }

    transitions_out: list[dict[str, Any]] = []
    for sc in scs:
        ttype = str(sc.get("transition_type") or "")
        ts = float(sc.get("t_sec", 0.0))
        top_s = str(sc.get("top_side") or "")
        actor_s = "B" if "right" in top_s.lower() else "A"
        actor = AthleteId.ATHLETE_B if actor_s == "B" else AthleteId.ATHLETE_A
        conf = float(sc.get("confidence", 0.5))
        to_st = str(sc.get("to_state") or "")
        from_st = str(sc.get("from_state") or "")

        if ttype in type_to_event:
            ev_kind, nom_pts = type_to_event[ttype]
            adj = engine.ingest_event(
                RawObservedEvent(
                    timestamp_sec=ts,
                    actor=actor,
                    kind=ev_kind,
                    hold_duration_sec=3.0,
                    confidence=conf,
                    position_after=state_label(to_st),
                    summary=f"Legacy {ttype}",
                )
            )
            transitions_out.append(
                {
                    "t_sec": ts,
                    "from_state": from_st,
                    "to_state": to_st,
                    "kind": ev_kind.value,
                    "nominal_pts": nom_pts,
                    "awarded_pts": int(adj.awarded_points),
                    "actor": actor_s,
                    "confidence": conf,
                }
            )
        else:
            engine.ingest_event(
                RawObservedEvent(
                    timestamp_sec=ts,
                    actor=actor,
                    kind=EventKind.POSITION_CHANGE,
                    hold_duration_sec=3.0,
                    confidence=conf,
                    position_after=state_label(to_st),
                    summary=f"Legacy {ttype}",
                )
            )

    snap = engine.finalize_regulation()
    has_legacy_sub = any(
        "sub" in str(sc.get("transition_type") or "").lower()
        or "sub" in str(sc.get("to_state") or "").lower()
        for sc in scs
    )
    return {
        "match_id": str(gold_row["match_id"]),
        "scoring_transitions": transitions_out,
        "pred_submission": has_legacy_sub,
        "submission_finish_prob": 1.0 if has_legacy_sub else 0.0,
        "engine_points_a": int(snap.athlete_a.points),
        "engine_points_b": int(snap.athlete_b.points),
        "engine_winner": str(snap.winner),
    }
