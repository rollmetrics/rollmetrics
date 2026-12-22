"""Production 11-state Viterbi BJJ position timeline decoder and summary utilities.

Promoted from the validated Phase 2 ref-blind position mapping pipeline so both
live/offline model pipelines and sparse event timelines emit a unified, continuous
position timeline and top-control summary for Film Review.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from rollmetrics.rules.schema import AthleteId, EventKind, RawObservedEvent

CANONICAL_POSITIONS: tuple[str, ...] = (
    "standing",
    "closed_guard",
    "open_guard",
    "half_guard",
    "side_control",
    "knee_on_belly",
    "mount",
    "back_control",
    "turtle",
    "submission_attempt",
    "scramble_or_reset",
)

POSITION_TO_IDX: dict[str, int] = {pos: idx for idx, pos in enumerate(CANONICAL_POSITIONS)}
N_STATES = len(CANONICAL_POSITIONS)

GUARD_POSITIONS: frozenset[str] = frozenset({"closed_guard", "open_guard", "half_guard"})
TOP_PIN_POSITIONS: frozenset[str] = frozenset(
    {"side_control", "knee_on_belly", "mount", "back_control"}
)

POSITION_LABELS: dict[str, str] = {
    "standing": "Standing",
    "closed_guard": "Closed Guard",
    "open_guard": "Open Guard",
    "half_guard": "Half Guard",
    "side_control": "Side Control",
    "knee_on_belly": "Knee on Belly",
    "mount": "Mount",
    "back_control": "Back Control",
    "turtle": "Turtle",
    "submission_attempt": "Submission",
    "scramble_or_reset": "Scramble",
}

POSITION_CATEGORY: dict[str, str] = {
    "standing": "neutral",
    "scramble_or_reset": "neutral",
    "closed_guard": "guard",
    "open_guard": "guard",
    "half_guard": "guard",
    "turtle": "guard",
    "side_control": "top",
    "knee_on_belly": "top",
    "mount": "dominant",
    "back_control": "dominant",
    "submission_attempt": "submission",
}

_STATE_ALIASES: dict[str, str] = {
    "de_la_riva": "open_guard",
    "butterfly_guard": "open_guard",
    "scramble": "scramble_or_reset",
    "submission": "submission_attempt",
}


def normalize_canonical_position(state: str) -> str:
    """Map rule-graph or free-form position slugs onto the 11 canonical states."""
    key = (state or "").strip().lower().replace(" ", "_").replace("-", "_")
    if key in POSITION_TO_IDX:
        return key
    if key in _STATE_ALIASES:
        return _STATE_ALIASES[key]
    return "scramble_or_reset"


def position_label(state: str) -> str:
    norm = normalize_canonical_position(state)
    return POSITION_LABELS[norm]


def position_category(state: str) -> str:
    norm = normalize_canonical_position(state)
    return POSITION_CATEGORY[norm]


@dataclass(frozen=True)
class PositionDecoderParams:
    """Low-DOF hyperparameters validated on stream-disjoint training splits."""

    trans_pen: float = 1.05
    dom_switch_pen: float = 1.80
    min_hold_sec: float = 3.0
    min_transition_conf: float = 0.20
    sub_noul_boost: float = 0.45
    prior_alpha: float = 0.35
    reset_prior_bias: float = 0.0
    takedown_to_guard_allowed: bool = False
    takedown_via_scramble: bool = True
    keep_guard_through_turtle: bool = True
    award_time_shift_sec: float = 1.5
    sub_finish_thr: float = 0.45


class PositionSegment(BaseModel):
    """Single contiguous BJJ position interval along match video time."""

    t_start: float
    t_end: float
    duration_sec: float
    state: str
    label: str
    category: str
    dominant_side: Literal["A", "B", "neutral"] = "neutral"
    confidence: float = 1.0


class PositionTimeShare(BaseModel):
    """Aggregate time share spent in one canonical BJJ position."""

    state: str
    label: str
    category: str
    duration_sec: float
    pct: float


class PositionSummary(BaseModel):
    """Aggregate match position distribution and top-control balance."""

    total_duration_sec: float = 0.0
    segment_count: int = 0
    dominant_position: str = "standing"
    dominant_position_label: str = "Standing"
    top_control_pct_a: float = 0.0
    top_control_pct_b: float = 0.0
    time_by_position: list[PositionTimeShare] = Field(default_factory=list)


def build_bjj_transition_cost_matrix() -> np.ndarray:
    """Build the 11x11 BJJ-legal relative transition cost matrix."""
    cost = np.full((N_STATES, N_STATES), 1.45, dtype=np.float64)
    np.fill_diagonal(cost, 0.0)

    def _set(a: str, b: str, val: float, symmetric: bool = False) -> None:
        ia, ib = POSITION_TO_IDX[a], POSITION_TO_IDX[b]
        cost[ia, ib] = val
        if symmetric:
            cost[ib, ia] = val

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
    params: PositionDecoderParams = PositionDecoderParams(),
    *,
    class_priors: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    """Decode frame-level position probabilities with time-aware Viterbi smoothing."""
    n = len(frames)
    if n == 0:
        return [], np.zeros((0, N_STATES), dtype=np.float64)

    ts = np.array([float(f["t_sec"]) for f in frames], dtype=np.float64)
    probs = np.zeros((n, N_STATES), dtype=np.float64)
    sub_idx = POSITION_TO_IDX["submission_attempt"]
    rst_idx = POSITION_TO_IDX["scramble_or_reset"]

    for i, frame in enumerate(frames):
        pp = frame.get("position_probs") or {}
        row = np.array(
            [max(1e-4, float(pp.get(s, 0.0))) for s in CANONICAL_POSITIONS],
            dtype=np.float64,
        )
        if params.sub_noul_boost > 0.0:
            s_noul = float(frame.get("submission_noul", 0.0))
            if s_noul > 0.05:
                row[sub_idx] = max(row[sub_idx], params.sub_noul_boost * s_noul)
        row /= float(row.sum())
        probs[i] = row

    log_emit = np.log(np.clip(probs, 1e-4, 1.0))
    if params.prior_alpha > 0.0 and class_priors is not None:
        pi_clipped = np.clip(np.asarray(class_priors, dtype=np.float64), 0.035, 1.0)
        log_emit = log_emit - params.prior_alpha * np.log(pi_clipped)[None, :]
    if params.reset_prior_bias != 0.0:
        log_emit[:, rst_idx] += params.reset_prior_bias

    init_prior = np.full(N_STATES, -0.35, dtype=np.float64)
    init_prior[POSITION_TO_IDX["standing"]] = 0.20
    init_prior[POSITION_TO_IDX["scramble_or_reset"]] = 0.20

    dp = np.full((n, N_STATES), -1e18, dtype=np.float64)
    bp = np.zeros((n, N_STATES), dtype=np.int32)
    dp[0] = log_emit[0] + init_prior

    for i in range(1, n):
        dt = max(0.75, float(ts[i] - ts[i - 1]))
        dt_scale = float(np.clip(3.0 / dt, 0.70, 1.55))
        step_cost = params.trans_pen * dt_scale * _TRANS_COST_MATRIX
        scores = dp[i - 1][:, None] - step_cost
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
    params: PositionDecoderParams = PositionDecoderParams(),
) -> list[str]:
    """Decode dominant athlete side with sticky 2-state Viterbi smoothing."""
    n = len(frames)
    if n == 0:
        return []

    ts = np.array([float(f["t_sec"]) for f in frames], dtype=np.float64)
    log_emit = np.zeros((n, 2), dtype=np.float64)
    p_neutral = np.zeros(n, dtype=np.float64)

    for i, frame in enumerate(frames):
        dp_d = frame.get("dominant_probs") or {}
        pa = max(1e-3, float(dp_d.get("darker_gi_or_left", 0.0)))
        pb = max(1e-3, float(dp_d.get("lighter_gi_or_right", 0.0)))
        p_neutral[i] = float(dp_d.get("neutral_equal", 0.0))
        st = CANONICAL_POSITIONS[pos_path[i]]
        if st not in ("standing", "scramble_or_reset") and (pa + pb) >= 0.25:
            norm = pa + pb
            log_emit[i, 0] = math.log(max(1e-3, pa / norm))
            log_emit[i, 1] = math.log(max(1e-3, pb / norm))

    dp = np.zeros((n, 2), dtype=np.float64)
    bp = np.zeros((n, 2), dtype=np.int32)
    dp[0] = log_emit[0]

    for i in range(1, n):
        dt = max(0.75, float(ts[i] - ts[i - 1]))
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


def build_position_segments(
    frames: list[dict[str, Any]],
    pos_path: list[int],
    dom_path: list[str],
    probs: np.ndarray,
    duration_sec: float,
) -> list[PositionSegment]:
    """Merge consecutive identical (state, dominant_side) frames into contiguous segments."""
    n = len(frames)
    if n == 0:
        return []
    ts = [float(f["t_sec"]) for f in frames]
    total_dur = max(duration_sec, ts[-1])

    segments: list[PositionSegment] = []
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
        t_s = 0.0 if i0 == 0 else 0.5 * (ts[i0 - 1] + ts[i0])
        t_e = total_dur if i1 == n - 1 else 0.5 * (ts[i1] + ts[i1 + 1])
        t_s_r = round(float(t_s), 2)
        t_e_r = round(float(max(t_s, t_e)), 2)
        dom_out: Literal["A", "B", "neutral"] = (
            "neutral" if st in ("standing", "scramble_or_reset") or dom not in ("A", "B") else dom  # type: ignore[assignment]
        )
        segments.append(
            PositionSegment(
                t_start=t_s_r,
                t_end=t_e_r,
                duration_sec=round(max(0.0, t_e_r - t_s_r), 2),
                state=st,
                label=POSITION_LABELS[st],
                category=POSITION_CATEGORY[st],
                dominant_side=dom_out,
                confidence=round(float(np.mean(probs[i0 : i1 + 1, st_idx])), 4),
            )
        )
        i0 = i1 + 1
    return segments


def extract_scoring_events_from_segments(
    segments: list[PositionSegment],
    *,
    params: PositionDecoderParams = PositionDecoderParams(),
    submission_finish_score: float = 0.0,
) -> list[RawObservedEvent]:
    """Convert contiguous position segments into IBJJF RawObservedEvent candidates."""
    events: list[RawObservedEvent] = []
    last_active_state = "init"
    last_active_side = "neutral"
    last_active_end_t = 0.0
    in_guard_context = False
    guard_top_side = "neutral"
    scored_in_pin_chain: set[tuple[str, EventKind]] = set()
    passed_in_chain = False
    saw_short_scramble = False

    def _to_ath(side_s: str) -> AthleteId:
        return AthleteId.ATHLETE_B if side_s == "B" else AthleteId.ATHLETE_A

    for seg in segments:
        st = seg.state
        side = seg.dominant_side
        t_ev = round(min(seg.t_end, seg.t_start + params.award_time_shift_sec), 2)
        hold_dur = seg.duration_sec
        conf = seg.confidence

        if st == "scramble_or_reset":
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
            events.append(
                RawObservedEvent(
                    timestamp_sec=t_ev,
                    actor=AthleteId.ATHLETE_A,
                    kind=EventKind.POSITION_CHANGE,
                    hold_duration_sec=hold_dur,
                    confidence=conf,
                    position_after=POSITION_LABELS[st],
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
            last_active_end_t = seg.t_end
            saw_short_scramble = False
            events.append(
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

        gap_from_prev = max(0.0, seg.t_start - last_active_end_t)
        emitted: list[tuple[EventKind, str]] = []
        eff_hold = hold_dur if (hold_dur >= params.min_hold_sec and conf >= params.min_transition_conf) else min(hold_dur, 2.0)

        if last_active_state == "standing" and side in ("A", "B"):
            scored_in_pin_chain.clear()
            passed_in_chain = False
            if st in ("side_control", "knee_on_belly", "mount", "back_control", "turtle", "half_guard"):
                emitted.append((EventKind.TAKEDOWN, f"Takedown to {POSITION_LABELS[st]}"))
                if st == "mount":
                    emitted.append((EventKind.MOUNT, "Mount after takedown"))
                elif st == "back_control":
                    emitted.append((EventKind.BACK_CONTROL, "Back control after takedown"))
                elif st == "knee_on_belly":
                    emitted.append((EventKind.KNEE_ON_BELLY, "Knee on belly after takedown"))
            elif st in ("closed_guard", "open_guard") and (
                params.takedown_to_guard_allowed or (params.takedown_via_scramble and saw_short_scramble)
            ):
                emitted.append((EventKind.TAKEDOWN, f"Takedown into {POSITION_LABELS[st]}"))
        elif st in GUARD_POSITIONS:
            if (
                in_guard_context
                and guard_top_side in ("A", "B")
                and side in ("A", "B")
                and side != guard_top_side
                and gap_from_prev <= 10.0
            ):
                emitted.append((EventKind.SWEEP, f"Sweep to top {POSITION_LABELS[st]}"))
            scored_in_pin_chain.clear()
            passed_in_chain = False
        elif st in TOP_PIN_POSITIONS and side in ("A", "B"):
            if (
                in_guard_context
                and guard_top_side in ("A", "B")
                and side != guard_top_side
                and gap_from_prev <= 10.0
            ):
                scored_in_pin_chain.clear()
                passed_in_chain = True
                emitted.append((EventKind.SWEEP, f"Sweep directly to {POSITION_LABELS[st]}"))
                if st == "mount":
                    emitted.append((EventKind.MOUNT, "Mount from sweep"))
                elif st == "back_control":
                    emitted.append((EventKind.BACK_CONTROL, "Back control from sweep"))
                elif st == "knee_on_belly":
                    emitted.append((EventKind.KNEE_ON_BELLY, "Knee on belly from sweep"))
            else:
                if (
                    in_guard_context
                    and not passed_in_chain
                    and guard_top_side in ("neutral", side)
                    and st in ("side_control", "knee_on_belly")
                ):
                    emitted.append((EventKind.GUARD_PASS, f"Guard pass to {POSITION_LABELS[st]}"))
                    passed_in_chain = True
                if last_active_side in ("A", "B") and side != last_active_side:
                    scored_in_pin_chain.clear()
                    passed_in_chain = True
                if st == "knee_on_belly" and (side, EventKind.KNEE_ON_BELLY) not in scored_in_pin_chain:
                    emitted.append((EventKind.KNEE_ON_BELLY, "Knee on belly"))
                elif st == "mount" and (side, EventKind.MOUNT) not in scored_in_pin_chain:
                    emitted.append((EventKind.MOUNT, "Mount"))
                elif st == "back_control" and (side, EventKind.BACK_CONTROL) not in scored_in_pin_chain:
                    emitted.append((EventKind.BACK_CONTROL, "Back control"))
        elif st == "turtle" and side in ("A", "B"):
            if (
                in_guard_context
                and guard_top_side in ("A", "B")
                and side != guard_top_side
                and gap_from_prev <= 10.0
            ):
                emitted.append((EventKind.SWEEP, "Sweep to top turtle"))
            if not params.keep_guard_through_turtle:
                in_guard_context = False
                guard_top_side = "neutral"
            scored_in_pin_chain.clear()
            passed_in_chain = False

        if emitted:
            for ev_kind, summary_txt in emitted:
                events.append(
                    RawObservedEvent(
                        timestamp_sec=t_ev,
                        actor=_to_ath(side),
                        kind=ev_kind,
                        hold_duration_sec=eff_hold,
                        in_bounds=True,
                        confidence=conf,
                        position_after=POSITION_LABELS[st],
                        summary=summary_txt,
                    )
                )
                if eff_hold >= params.min_hold_sec:
                    scored_in_pin_chain.add((side, ev_kind))
        else:
            events.append(
                RawObservedEvent(
                    timestamp_sec=t_ev,
                    actor=_to_ath(side),
                    kind=EventKind.POSITION_CHANGE,
                    hold_duration_sec=hold_dur,
                    confidence=conf,
                    position_after=POSITION_LABELS[st],
                    summary=f"Position held: {POSITION_LABELS[st]}.",
                )
            )

        if st in GUARD_POSITIONS:
            in_guard_context = True
            guard_top_side = side
        elif st in TOP_PIN_POSITIONS:
            in_guard_context = False
            guard_top_side = side
        elif st != "turtle":
            in_guard_context = False
            guard_top_side = "neutral"

        last_active_state = st
        last_active_side = side
        last_active_end_t = seg.t_end
        saw_short_scramble = False

    if submission_finish_score >= params.sub_finish_thr and segments:
        last_seg = next(
            (s for s in reversed(segments) if s.state not in ("scramble_or_reset", "standing")),
            segments[-1],
        )
        events.append(
            RawObservedEvent(
                timestamp_sec=last_seg.t_end,
                actor=_to_ath(last_seg.dominant_side),
                kind=EventKind.SUBMISSION,
                hold_duration_sec=max(last_seg.duration_sec, params.min_hold_sec),
                in_bounds=True,
                submission_locked=True,
                tap_detected=True,
                confidence=round(min(1.0, submission_finish_score), 4),
                position_after=POSITION_LABELS[last_seg.state],
                summary="Submission finish detected.",
            )
        )

    return events


def summarize_position_segments(
    segments: list[PositionSegment],
    total_duration_sec: float | None = None,
) -> PositionSummary:
    """Compute dominant position, top-control shares, and time breakdown."""
    if not segments:
        dur = round(max(0.0, float(total_duration_sec or 0.0)), 2)
        return PositionSummary(total_duration_sec=dur)

    by_state: dict[str, float] = {}
    top_a = 0.0
    top_b = 0.0
    seg_total = 0.0
    for seg in segments:
        d = max(0.0, seg.duration_sec)
        seg_total += d
        by_state[seg.state] = by_state.get(seg.state, 0.0) + d
        if seg.state in TOP_PIN_POSITIONS:
            if seg.dominant_side == "A":
                top_a += d
            elif seg.dominant_side == "B":
                top_b += d

    denom = max(float(total_duration_sec or seg_total), seg_total, 1e-6)
    shares = [
        PositionTimeShare(
            state=st,
            label=POSITION_LABELS[st],
            category=POSITION_CATEGORY[st],
            duration_sec=round(dur, 2),
            pct=round(100.0 * dur / denom, 1),
        )
        for st, dur in sorted(by_state.items(), key=lambda kv: kv[1], reverse=True)
    ]
    dom = shares[0]
    return PositionSummary(
        total_duration_sec=round(denom, 2),
        segment_count=len(segments),
        dominant_position=dom.state,
        dominant_position_label=dom.label,
        top_control_pct_a=round(100.0 * top_a / denom, 1),
        top_control_pct_b=round(100.0 * top_b / denom, 1),
        time_by_position=shares,
    )


def decode_position_timeline(
    frames: list[dict[str, Any]],
    *,
    duration_sec: float,
    params: PositionDecoderParams | None = None,
    class_priors: np.ndarray | None = None,
    submission_finish_score: float = 0.0,
) -> dict[str, Any]:
    """Run full Viterbi decoding, event extraction, and summary generation."""
    cfg = params or PositionDecoderParams()
    pos_path, probs = viterbi_decode_positions(frames, cfg, class_priors=class_priors)
    dom_path = viterbi_decode_dominant_side(frames, pos_path, cfg)
    segments = build_position_segments(frames, pos_path, dom_path, probs, duration_sec)
    raw_events = extract_scoring_events_from_segments(
        segments,
        params=cfg,
        submission_finish_score=submission_finish_score,
    )
    summary = summarize_position_segments(segments, total_duration_sec=duration_sec)
    return {
        "position_segments": [s.model_dump() for s in segments],
        "position_summary": summary.model_dump(),
        "raw_events": raw_events,
    }


def _infer_event_position(ev: dict[str, Any], edge_to_state: str | None) -> tuple[str, Literal["A", "B", "neutral"]]:
    if edge_to_state:
        st = normalize_canonical_position(edge_to_state)
    else:
        raw_pos = f"{ev.get('position_after') or ''} {ev.get('detail') or ''} {ev.get('call') or ''}".lower()
        if "back" in raw_pos:
            st = "back_control"
        elif "mount" in raw_pos:
            st = "mount"
        elif "knee" in raw_pos or "kob" in raw_pos:
            st = "knee_on_belly"
        elif "pass" in raw_pos or "side" in raw_pos:
            st = "side_control"
        elif "half" in raw_pos:
            st = "half_guard"
        elif "closed" in raw_pos:
            st = "closed_guard"
        elif "guard" in raw_pos:
            st = "open_guard"
        elif "turtle" in raw_pos:
            st = "turtle"
        elif "sub" in raw_pos:
            st = "submission_attempt"
        elif "standing" in raw_pos or "takedown" in raw_pos:
            st = "standing"
        else:
            st = "scramble_or_reset"

    actor = str(ev.get("actor") or "").upper()
    if st in ("standing", "scramble_or_reset"):
        dom: Literal["A", "B", "neutral"] = "neutral"
    elif actor == "B":
        dom = "B"
    elif actor == "A":
        dom = "A"
    else:
        dom = "neutral"
    return st, dom


def derive_position_segments_from_events(
    events: list[dict[str, Any]],
    *,
    duration_sec: float,
    transition_graph: Any | None = None,
) -> tuple[list[PositionSegment], PositionSummary]:
    """Derive continuous non-overlapping [0.0, duration_sec] segments from sparse match events."""
    total_dur = round(max(1.0, float(duration_sec or 300.0)), 2)
    edges = getattr(transition_graph, "edges", None) or (
        transition_graph.get("edges") if isinstance(transition_graph, dict) else []
    )
    edge_by_id: dict[str, str] = {}
    for edge in edges or []:
        ev_id = str(getattr(edge, "event_id", None) or (edge.get("event_id") if isinstance(edge, dict) else "") or "")
        to_st = str(getattr(edge, "to_state", None) or (edge.get("to_state") if isinstance(edge, dict) else "") or "")
        if ev_id and to_st:
            edge_by_id[ev_id] = to_st

    ordered = sorted(
        (e for e in events if isinstance(e, dict)),
        key=lambda e: float(e.get("video_sec") if e.get("video_sec") is not None else e.get("timestamp_sec") or 0.0),
    )
    if not ordered:
        seg = PositionSegment(
            t_start=0.0,
            t_end=total_dur,
            duration_sec=total_dur,
            state="standing",
            label=POSITION_LABELS["standing"],
            category=POSITION_CATEGORY["standing"],
            dominant_side="neutral",
            confidence=1.0,
        )
        return [seg], summarize_position_segments([seg], total_duration_sec=total_dur)

    anchors: list[tuple[float, str, Literal["A", "B", "neutral"]]] = []
    for idx, ev in enumerate(ordered):
        raw_ts = ev.get("video_sec") if ev.get("video_sec") is not None else ev.get("timestamp_sec") or 0.0
        ts = max(0.0, min(total_dur, float(raw_ts)))
        ev_id = str(ev.get("id") or ev.get("event_id") or f"ev-{idx + 1}")
        st, dom = _infer_event_position(ev, edge_by_id.get(ev_id))
        anchors.append((ts, st, dom))

    raw_spans: list[tuple[float, float, str, Literal["A", "B", "neutral"]]] = []
    if anchors[0][0] > 0.0:
        raw_spans.append((0.0, anchors[0][0], "standing", "neutral"))
    for idx, (ts, st, dom) in enumerate(anchors):
        t_end = anchors[idx + 1][0] if idx + 1 < len(anchors) else total_dur
        if t_end > ts:
            raw_spans.append((ts, t_end, st, dom))
    if not raw_spans:
        st, dom = anchors[-1][1], anchors[-1][2]
        raw_spans.append((0.0, total_dur, st, dom))

    # Merge adjacent spans that share the same (state, dominant_side)
    merged: list[PositionSegment] = []
    for t_s, t_e, st, dom in raw_spans:
        t_s_r = round(t_s, 2)
        t_e_r = round(max(t_s, t_e), 2)
        if merged and merged[-1].state == st and merged[-1].dominant_side == dom:
            prev = merged[-1]
            merged[-1] = prev.model_copy(
                update={
                    "t_end": t_e_r,
                    "duration_sec": round(max(0.0, t_e_r - prev.t_start), 2),
                }
            )
        else:
            merged.append(
                PositionSegment(
                    t_start=t_s_r,
                    t_end=t_e_r,
                    duration_sec=round(max(0.0, t_e_r - t_s_r), 2),
                    state=st,
                    label=POSITION_LABELS[st],
                    category=POSITION_CATEGORY[st],
                    dominant_side=dom,
                    confidence=1.0,
                )
            )
    return merged, summarize_position_segments(merged, total_duration_sec=total_dur)
