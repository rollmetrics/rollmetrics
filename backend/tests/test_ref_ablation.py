"""Tests for time-gated walkout masking and referee hand-signal leakage ablation."""

from __future__ import annotations

from PIL import Image, ImageDraw
from rollmetrics.evals.scoreboard_bench.ref_ablation import (
    detect_standing_referee_box,
    evaluate_pre_signal_cutoff,
)
from rollmetrics.evals.scoreboard_bench.schema import (
    OVERLAY_PRESETS,
    CompactScore,
    GroundTruthMatchLabel,
    MatchPredictionRecord,
    PredictedScoreEvent,
    ScoreDeltaEvent,
)


def test_flograppling_walkout_box_is_time_gated() -> None:
    preset = OVERLAY_PRESETS["flograppling_lower_bar"]
    assert preset.mask_boxes[0].active_until_sec is None  # scoreboard always masked
    assert preset.mask_boxes[1].active_until_sec == 20.0  # walkout card time-gated
    assert preset.mask_boxes[2].active_until_sec is None  # watermark always masked


def test_pre_signal_cutoff_detects_referee_signal_dependency() -> None:
    label = GroundTruthMatchLabel(
        match_id="m1",
        video_id="v1",
        active_bout_start_sec=0.0,
        active_bout_end_sec=300.0,
        events=[
            ScoreDeltaEvent(match_elapsed_sec=60.0, video_sec=60.0, athlete="A", pts_delta=2),
            ScoreDeltaEvent(match_elapsed_sec=140.0, video_sec=140.0, athlete="B", pts_delta=3),
        ],
        final_score_a=CompactScore(points=2),
        final_score_b=CompactScore(points=3),
        winner="B",
        method="points",
    )
    ref_signals = [58.0, 138.0]

    # Model 1 predicts from grappling stabilization BEFORE ref raises fingers
    grappling_pred = MatchPredictionRecord(
        match_id="m1",
        model_id="grappling-model",
        events=[
            PredictedScoreEvent(match_elapsed_sec=55.0, video_sec=55.0, athlete="A", pts_delta=2),
            PredictedScoreEvent(match_elapsed_sec=135.0, video_sec=135.0, athlete="B", pts_delta=3),
        ],
    )
    r_good = evaluate_pre_signal_cutoff(grappling_pred, label, ref_signal_times=ref_signals, lead_sec=1.5)
    assert r_good.full_mat_event_f1 == 1.0
    assert r_good.pre_signal_event_f1 == 1.0
    assert r_good.ref_signal_dependency_gap == 0.0

    # Model 2 waits until AFTER referee raises fingers
    ref_cheating_pred = MatchPredictionRecord(
        match_id="m1",
        model_id="ref-reader-model",
        events=[
            PredictedScoreEvent(match_elapsed_sec=59.0, video_sec=59.0, athlete="A", pts_delta=2),
            PredictedScoreEvent(match_elapsed_sec=139.0, video_sec=139.0, athlete="B", pts_delta=3),
        ],
    )
    r_cheat = evaluate_pre_signal_cutoff(ref_cheating_pred, label, ref_signal_times=ref_signals, lead_sec=1.5)
    assert r_cheat.full_mat_event_f1 == 1.0
    assert r_cheat.pre_signal_event_f1 == 0.0
    assert r_cheat.ref_signal_dependency_gap == 1.0
    assert r_cheat.events_after_signal == 2


def test_detect_standing_referee_box_on_synthetic_mat() -> None:
    # Blue tatami mat with a standing black-shirt referee on the left
    img = Image.new("RGB", (320, 180), (60, 120, 210))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 25, 68, 135], fill=(15, 16, 18))
    box = detect_standing_referee_box(img)
    assert box is not None
    assert box.x0 < 0.15
    assert box.x1 > 0.18
    assert box.y0 < 0.20
    assert box.y1 > 0.65


def test_reconcile_winner_never_overrides_points_lead_and_dedupe_cooldown() -> None:
    from rollmetrics.evals.scoreboard_bench.runner import _reconcile_observed_winner
    from rollmetrics.evals.scoreboard_bench.stabilization_verifier import dedupe_rapid_duplicate_events
    from rollmetrics.rules.schema import AthleteId, EventKind, RawObservedEvent

    rec = MatchPredictionRecord(
        match_id="m2",
        model_id="test",
        final_score_a=CompactScore(points=2),
        final_score_b=CompactScore(points=0),
        winner="A",
        method="points",
    )
    # Noisy observed_winner='B' must NOT flip a deterministic 2-0 points lead
    out = _reconcile_observed_winner(rec, "B", "points")
    assert out.winner == "A"
    # Confirmed submission SHOULD still override
    out_sub = _reconcile_observed_winner(rec, "B", "submission")
    assert out_sub.winner == "B"
    assert out_sub.method == "submission"

    # Rapid duplicate guard_pass within 8s should be collapsed to 1 event
    evs = [
        RawObservedEvent(timestamp_sec=40.0, actor=AthleteId("A"), kind=EventKind.GUARD_PASS, hold_duration_sec=3.0),
        RawObservedEvent(timestamp_sec=44.0, actor=AthleteId("A"), kind=EventKind.GUARD_PASS, hold_duration_sec=3.0),
        RawObservedEvent(timestamp_sec=95.0, actor=AthleteId("A"), kind=EventKind.GUARD_PASS, hold_duration_sec=3.0),
    ]
    cleaned = dedupe_rapid_duplicate_events(evs, cooldown_sec=8.0)
    assert len(cleaned) == 2
    assert [e.timestamp_sec for e in cleaned] == [40.0, 95.0]
