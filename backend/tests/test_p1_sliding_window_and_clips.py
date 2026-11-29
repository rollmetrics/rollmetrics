"""P1 tests: overlapping sliding-window event deduplication (EXP-06) and clips-v1 kappa audit (EXP-11)."""

from __future__ import annotations

from pathlib import Path

import pytest
from rollmetrics.evals.clips_v1.schema import (
    RefereeVote,
    TemporalClipEntry,
    classify_consensus_status,
    compute_cohen_kappa,
    compute_fleiss_kappa,
)
from rollmetrics.rules.schema import EventKind, RawObservedEvent
from rollmetrics.rules.temporal_smoother import deduplicate_overlapping_raw_events


def test_deduplicate_overlapping_raw_events_merges_boundary_duplicates() -> None:
    events = [
        RawObservedEvent(
            timestamp_sec=32.0,
            actor="A",
            kind=EventKind.GUARD_PASS,
            hold_duration_sec=3.2,
            confidence=0.82,
        ),
        RawObservedEvent(
            timestamp_sec=34.5,
            actor="A",
            kind=EventKind.GUARD_PASS,
            hold_duration_sec=3.8,
            confidence=0.91,
        ),
        RawObservedEvent(
            timestamp_sec=45.0,
            actor="A",
            kind=EventKind.MOUNT,
            hold_duration_sec=3.5,
            confidence=0.90,
        ),
        RawObservedEvent(
            timestamp_sec=52.0,
            actor="B",
            kind=EventKind.SWEEP,
            hold_duration_sec=3.1,
            confidence=0.88,
        ),
    ]
    merged = deduplicate_overlapping_raw_events(events, merge_window_sec=4.0)
    assert len(merged) == 3
    assert merged[0].kind == EventKind.GUARD_PASS
    assert merged[0].confidence == pytest.approx(0.91)
    assert merged[0].hold_duration_sec == pytest.approx(3.8)
    assert [e.kind for e in merged] == [EventKind.GUARD_PASS, EventKind.MOUNT, EventKind.SWEEP]


def test_clips_v1_kappa_and_consensus(tmp_path: Path) -> None:
    assert compute_cohen_kappa(["mount:A", "sweep:B", "guard_pass:A"], ["mount:A", "sweep:B", "guard_pass:A"]) == 1.0
    fleiss = compute_fleiss_kappa(
        [
            ["mount:A", "mount:A", "mount:A"],
            ["sweep:B", "sweep:B", "sweep:B"],
            ["guard_pass:A", "guard_pass:A", "advantage_near_miss:A"],
            ["takedown:A", "takedown:B", "no_score_scramble:none"],
        ]
    )
    assert fleiss == pytest.approx(0.4915, abs=1e-3)

    unanimous_votes = [
        RefereeVote(referee_id="r1", event_class="mount", athlete="A", ibjjf_points=4, hold_duration_sec=3.5),
        RefereeVote(referee_id="r2", event_class="mount", athlete="A", ibjjf_points=4, hold_duration_sec=3.4),
        RefereeVote(referee_id="r3", event_class="mount", athlete="A", ibjjf_points=4, hold_duration_sec=3.6),
    ]
    assert classify_consensus_status(unanimous_votes) == "unanimous"

    disputed_votes = [
        RefereeVote(referee_id="r1", event_class="mount", athlete="A", ibjjf_points=4),
        RefereeVote(referee_id="r2", event_class="advantage_near_miss", athlete="A", ibjjf_advantage=1),
        RefereeVote(referee_id="r3", event_class="no_score_scramble", athlete="none"),
    ]
    assert classify_consensus_status(disputed_votes) == "disputed"

    clip = TemporalClipEntry(
        clip_id="clip-001",
        match_id="m-001",
        video_id="vid12345678",
        url="https://youtu.be/vid12345678",
        clip_start_sec=10.0,
        clip_end_sec=18.0,
        t_entry_sec=11.5,
        t_stabilized_sec=14.8,
        hold_duration_sec=3.3,
        event_class="mount",
        athlete="A",
        ibjjf_points=4,
        hard_slice_tags=["3s_near_miss"],
        referee_votes=unanimous_votes,
        consensus_status="unanimous",
        leakage_verified=True,
    )
    labels_p = tmp_path / "labels.jsonl"
    labels_p.write_text(clip.model_dump_json() + "\n", encoding="utf-8")
    assert labels_p.exists()
