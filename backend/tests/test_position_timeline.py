"""Unit and integration tests for production 11-state Viterbi BJJ position timeline module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rollmetrics.config import Settings
from rollmetrics.rules.schema import AthleteId, BeltRank, EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.video.analyzer import MatchAnalyzer
from rollmetrics.video.position_timeline import (
    CANONICAL_POSITIONS,
    PositionDecoderParams,
    PositionSegment,
    build_bjj_transition_cost_matrix,
    build_position_segments,
    decode_position_timeline,
    derive_position_segments_from_events,
    extract_scoring_events_from_segments,
    normalize_canonical_position,
    position_category,
    position_label,
    summarize_position_segments,
    viterbi_decode_dominant_side,
    viterbi_decode_positions,
)


def _frame(
    t_sec: float,
    pos: str,
    *,
    dom: str = "A",
    sub_noul: float = 0.0,
) -> dict[str, Any]:
    probs = {p: 0.01 for p in CANONICAL_POSITIONS}
    probs[pos] = 0.90
    if dom == "A":
        dom_p = {"darker_gi_or_left": 0.90, "lighter_gi_or_right": 0.05, "neutral_equal": 0.05}
    elif dom == "B":
        dom_p = {"darker_gi_or_left": 0.05, "lighter_gi_or_right": 0.90, "neutral_equal": 0.05}
    else:
        dom_p = {"darker_gi_or_left": 0.10, "lighter_gi_or_right": 0.10, "neutral_equal": 0.80}
    return {
        "t_sec": t_sec,
        "position_probs": probs,
        "dominant_probs": dom_p,
        "submission_noul": sub_noul,
    }


def test_position_labels_categories_and_cost_matrix() -> None:
    assert normalize_canonical_position("de_la_riva") == "open_guard"
    assert normalize_canonical_position("butterfly_guard") == "open_guard"
    assert normalize_canonical_position("scramble") == "scramble_or_reset"
    assert normalize_canonical_position("submission") == "submission_attempt"
    assert normalize_canonical_position("unknown_spot") == "scramble_or_reset"
    assert position_label("closed_guard") == "Closed Guard"
    assert position_category("mount") == "dominant"
    assert position_category("side_control") == "top"
    assert position_category("half_guard") == "guard"
    assert position_category("standing") == "neutral"
    assert position_category("submission_attempt") == "submission"

    mat = build_bjj_transition_cost_matrix()
    assert mat.shape == (len(CANONICAL_POSITIONS), len(CANONICAL_POSITIONS))
    assert np.allclose(np.diag(mat), 0.0)
    assert mat[CANONICAL_POSITIONS.index("standing"), CANONICAL_POSITIONS.index("mount")] > 2.0


def test_viterbi_decode_empty_and_with_priors_and_sub_boost() -> None:
    empty_path, empty_probs = viterbi_decode_positions([])
    assert empty_path == [] and empty_probs.shape == (0, len(CANONICAL_POSITIONS))
    assert viterbi_decode_dominant_side([], []) == []
    assert build_position_segments([], [], [], empty_probs, 10.0) == []

    frames = [
        _frame(0.0, "standing", dom="neutral"),
        _frame(3.0, "standing", dom="neutral"),
        _frame(6.0, "closed_guard", dom="A"),
        _frame(9.0, "closed_guard", dom="A"),
        _frame(12.0, "side_control", dom="A"),
        _frame(15.0, "side_control", dom="A", sub_noul=0.95),
    ]
    priors = np.full(len(CANONICAL_POSITIONS), 1.0 / len(CANONICAL_POSITIONS))
    params = PositionDecoderParams(reset_prior_bias=-0.1, sub_noul_boost=0.8)
    pos_path, probs = viterbi_decode_positions(frames, params, class_priors=priors)
    assert len(pos_path) == len(frames)
    assert probs.shape == (len(frames), len(CANONICAL_POSITIONS))
    dom_path = viterbi_decode_dominant_side(frames, pos_path, params)
    assert dom_path[0] == "neutral"
    assert dom_path[2] == "A"

    segs = build_position_segments(frames, pos_path, dom_path, probs, duration_sec=20.0)
    assert segs[0].t_start == 0.0
    assert segs[-1].t_end == 20.0
    assert all(s.duration_sec >= 0.0 for s in segs)


def test_extract_scoring_events_covers_full_ibjjf_graph() -> None:
    def _seg(t0: float, t1: float, st: str, dom: str = "A", conf: float = 0.9) -> PositionSegment:
        return PositionSegment(
            t_start=t0,
            t_end=t1,
            duration_sec=round(t1 - t0, 2),
            state=st,
            label=position_label(st),
            category=position_category(st),
            dominant_side=dom,  # type: ignore[arg-type]
            confidence=conf,
        )

    # Takedown via short scramble into closed guard, sweep to mount, long reset, standing -> KOB/back/mount,
    # guard -> turtle -> side control pass, reversal sweep to guard, sweep to turtle, short sub-3s pin
    segments = [
        _seg(0.0, 4.0, "standing", "neutral"),
        _seg(4.0, 6.0, "scramble_or_reset", "neutral"),
        _seg(6.0, 12.0, "closed_guard", "A"),
        _seg(12.0, 18.0, "mount", "B"),
        _seg(18.0, 26.0, "scramble_or_reset", "neutral"),
        _seg(26.0, 30.0, "standing", "neutral"),
        _seg(30.0, 36.0, "mount", "A"),
        _seg(36.0, 40.0, "standing", "neutral"),
        _seg(40.0, 46.0, "back_control", "B"),
        _seg(46.0, 50.0, "standing", "neutral"),
        _seg(50.0, 56.0, "knee_on_belly", "A"),
        _seg(56.0, 62.0, "half_guard", "A"),
        _seg(62.0, 68.0, "turtle", "A"),
        _seg(68.0, 74.0, "side_control", "A"),
        _seg(74.0, 80.0, "knee_on_belly", "A"),
        _seg(80.0, 86.0, "mount", "A"),
        _seg(86.0, 92.0, "back_control", "A"),
        _seg(92.0, 98.0, "back_control", "B"),
        _seg(98.0, 104.0, "open_guard", "A"),
        _seg(104.0, 110.0, "closed_guard", "B"),
        _seg(110.0, 116.0, "knee_on_belly", "A"),
        _seg(116.0, 122.0, "closed_guard", "B"),
        _seg(122.0, 128.0, "back_control", "A"),
        _seg(128.0, 134.0, "closed_guard", "A"),
        _seg(134.0, 140.0, "turtle", "B"),
        _seg(140.0, 146.0, "closed_guard", "A"),
        _seg(146.0, 152.0, "side_control", "A"),
        _seg(152.0, 154.0, "mount", "A", conf=0.5),
    ]
    evs = extract_scoring_events_from_segments(segments, submission_finish_score=0.80)
    kinds = [e.kind for e in evs]
    assert EventKind.TAKEDOWN in kinds
    assert EventKind.SWEEP in kinds
    assert EventKind.GUARD_PASS in kinds
    assert EventKind.KNEE_ON_BELLY in kinds
    assert EventKind.MOUNT in kinds
    assert EventKind.BACK_CONTROL in kinds
    assert EventKind.SUBMISSION in kinds
    short_mount = [e for e in evs if e.timestamp_sec >= 152.0 and e.kind == EventKind.MOUNT]
    assert short_mount and short_mount[0].hold_duration_sec <= 2.0

    # Also cover keep_guard_through_turtle=False branch
    evs_no_keep = extract_scoring_events_from_segments(
        [_seg(0.0, 6.0, "closed_guard", "A"), _seg(6.0, 12.0, "turtle", "A"), _seg(12.0, 18.0, "side_control", "A")],
        params=PositionDecoderParams(keep_guard_through_turtle=False),
    )
    assert EventKind.GUARD_PASS not in [e.kind for e in evs_no_keep]

    # Empty summary
    empty_sum = summarize_position_segments([], total_duration_sec=120.0)
    assert empty_sum.total_duration_sec == 120.0 and empty_sum.segment_count == 0


def test_derive_position_segments_and_full_decode_integration() -> None:
    empty_segs, empty_sum = derive_position_segments_from_events([], duration_sec=90.0)
    assert len(empty_segs) == 1 and empty_segs[0].state == "standing"
    assert empty_sum.total_duration_sec == 90.0

    events = [
        {"id": "e1", "video_sec": 10.0, "actor": "A", "call": "+2 PTS", "detail": "Takedown"},
        {"id": "e2", "video_sec": 25.0, "actor": "A", "call": "+3 PTS", "detail": "Guard Pass"},
        {"id": "e3", "video_sec": 40.0, "actor": "A", "call": "+4 PTS", "detail": "Mount"},
        {"id": "e4", "video_sec": 55.0, "actor": "A", "call": "+4 PTS", "detail": "Mount"},
        {"id": "e5", "video_sec": 70.0, "actor": "B", "call": "+4 PTS", "detail": "Back Control"},
        {"id": "e6", "video_sec": 80.0, "actor": "B", "call": "+2 PTS", "detail": "Knee on Belly"},
        {"id": "e7", "video_sec": 95.0, "actor": "A", "call": "TRANSITION", "detail": "Half Guard"},
        {"id": "e8", "video_sec": 110.0, "actor": "A", "call": "TRANSITION", "detail": "Closed Guard"},
        {"id": "e9", "video_sec": 120.0, "actor": "A", "call": "TRANSITION", "detail": "Open Guard"},
        {"id": "e10", "video_sec": 130.0, "actor": "A", "call": "TRANSITION", "detail": "Turtle"},
        {"id": "e11", "video_sec": 140.0, "actor": "B", "call": "SUB", "detail": "Submission"},
        {"id": "e12", "video_sec": 145.0, "actor": "C", "call": "OTHER", "detail": "Reset"},
    ]
    segs, summary = derive_position_segments_from_events(events, duration_sec=160.0)
    assert segs[0].t_start == 0.0 and segs[-1].t_end == 160.0
    assert summary.top_control_pct_a > 0.0
    assert summary.top_control_pct_b > 0.0
    assert len(summary.time_by_position) >= 3

    # Also cover zero-width clamped anchor fallback
    one_segs, _ = derive_position_segments_from_events(
        [{"id": "e_end", "video_sec": 500.0, "actor": "A", "call": "BACK", "detail": "Back"}],
        duration_sec=100.0,
    )
    assert len(one_segs) == 1

    decoded = decode_position_timeline(
        [
            _frame(0.0, "standing", dom="neutral"),
            _frame(4.0, "side_control", dom="A"),
            _frame(10.0, "mount", dom="A"),
        ],
        duration_sec=20.0,
    )
    assert decoded["position_segments"]
    assert decoded["position_summary"]["segment_count"] == len(decoded["position_segments"])
    assert decoded["raw_events"]


@pytest.mark.asyncio
async def test_match_analyzer_and_main_persist_position_timeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rollmetrics.main as main_mod

    cfg = Settings(environment="test", runtime_dir=tmp_path / "runtime")
    analyzer = MatchAnalyzer(settings=cfg)
    div = MatchDivisionConfig(
        ruleset="ibjjf_v6_1",
        uniform="gi",
        belt=BeltRank.BLUE,
        athlete_a_name="Alpha",
        athlete_b_name="Beta",
    )

    # 1. Sparse events path
    res_sparse = analyzer.analyze_event_stream(
        events=[
            RawObservedEvent(
                timestamp_sec=15.0,
                actor=AthleteId.ATHLETE_A,
                kind=EventKind.GUARD_PASS,
                hold_duration_sec=3.5,
                position_after="Side Control",
            )
        ],
        division=div,
        source_meta={"scoring_mode": "full_var"},
    )
    assert res_sparse["position_segments"]
    assert res_sparse["scoring_breakdown"]["scoring_mode"] == "full_var"
    assert res_sparse["scoring_breakdown"]["points_a"] == 3

    # 2. Explicit position_frames Viterbi path
    res_frames = analyzer.analyze_event_stream(
        events=[],
        division=div,
        source_meta={
            "position_frames": [
                _frame(0.0, "standing", dom="neutral"),
                _frame(5.0, "closed_guard", dom="A"),
                _frame(10.0, "mount", dom="A"),
            ]
        },
    )
    assert res_frames["position_summary"]["dominant_position"] in CANONICAL_POSITIONS

    # 3. scoring_mode="pure_cv" routes straight to analyze_video_pure_cv
    called: list[str] = []
    monkeypatch.setattr(
        analyzer,
        "analyze_video_pure_cv",
        lambda src, division: called.append(str(src)) or {"ok": True},
    )
    out_cv = await analyzer.analyze_video(tmp_path / "dummy.mp4", div, scoring_mode="pure_cv")
    assert out_cv == {"ok": True} and len(called) == 1

    # 4. _persist_analyzed_match and _apply_curriculum_to_match preserve/derive positions
    persisted = main_mod._persist_analyzed_match(
        cfg,
        res_sparse,
        owner_email="a@example.com",
        bucket="my_matches",
        title="Alpha vs Beta",
        belt=BeltRank.BLUE,
        uniform="gi",
        athlete_a_name="Alpha",
        athlete_b_name="Beta",
        athlete_a_gi="white",
        athlete_b_gi="blue",
        video_path="",
        video_url="",
    )
    assert persisted["scoring_mode"] == "full_var"
    assert persisted["position_segments"]
    assert persisted["position_summary"]["segment_count"] >= 1

    legacy_match: dict[str, Any] = {
        "id": "legacy_m1",
        "belt": "blue",
        "athlete_a": {"name": "A"},
        "athlete_b": {"name": "B"},
        "regulation_sec": 300.0,
        "events": [{"id": "e1", "video_sec": 20.0, "actor": "A", "call": "+2 PTS", "detail": "Takedown"}],
    }
    main_mod._apply_curriculum_to_match(legacy_match, cfg, academy_id="ibjjf-adult-gi", allow_private_cta=False)
    assert legacy_match["position_segments"]
    assert legacy_match["position_summary"]["segment_count"] >= 1
