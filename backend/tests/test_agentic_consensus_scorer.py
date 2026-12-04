"""Offline unit tests for agentic_consensus_scorer, v2_runner, and CLI integration."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from rollmetrics.cli import build_parser
from rollmetrics.config import Settings
from rollmetrics.evals.scoreboard_bench import v2_runner
from rollmetrics.evals.scoreboard_bench.schema import (
    CompactScore,
    GroundTruthMatchLabel,
    MatchManifestEntry,
    NormalizedBox,
)
from rollmetrics.evals.scoreboard_bench.splits import build_deterministic_splits, write_splits_manifest
from rollmetrics.rules.schema import AthleteId, EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.video import agentic_consensus_scorer as acs
from rollmetrics.video.global_var_scorer import IdentityAnchorCard


def _ev(
    ts: float,
    actor: str = "A",
    kind: str = "guard_pass",
    hold: float = 3.2,
    conf: float = 0.9,
    in_bounds: bool = True,
    summary: str = "",
) -> RawObservedEvent:
    return RawObservedEvent(
        timestamp_sec=ts,
        actor=AthleteId(actor),
        kind=EventKind(kind),
        hold_duration_sec=hold,
        confidence=conf,
        in_bounds=in_bounds,
        summary=summary,
    )


def _div() -> MatchDivisionConfig:
    return MatchDivisionConfig(
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
    )


def test_polling_helper_covers_immediate_queued_dict_failed_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Immediate completed object
    imm_client = types.SimpleNamespace(
        interactions=types.SimpleNamespace(
            create=lambda **kw: types.SimpleNamespace(id="i1", status="completed", output_text="{}"),
            get=lambda **_kw: (_ for _ in ()).throw(AssertionError("should not poll")),
        )
    )
    res = acs._create_and_poll_interaction(imm_client, {"model": "gemini-4-neon"}, poll_interval_sec=0.0)
    assert res.status == "completed"
    res_sync = acs._create_and_poll_interaction(
        imm_client, {"model": "gemini-4-carbon"}, background=False, poll_interval_sec=0.0
    )
    assert res_sync.status == "completed"

    # 2. Dict response polling: queued -> in_progress -> completed
    poll_states = iter(
        [
            {"id": "i2", "status": "in_progress"},
            {"id": "i2", "status": "completed", "text": '{"events": []}'},
        ]
    )
    sleep_calls: list[float] = []
    monkeypatch.setattr(acs.time, "sleep", lambda s: sleep_calls.append(s))
    dict_client = types.SimpleNamespace(
        interactions=types.SimpleNamespace(
            create=lambda **kw: {"id": "i2", "status": "queued", "bg": kw.get("background")},
            get=lambda id: next(poll_states),
        )
    )
    res2 = acs._create_and_poll_interaction(dict_client, {"model": "gemini-4-neon"}, poll_interval_sec=0.01)
    assert res2["status"] == "completed"
    assert len(sleep_calls) == 2

    # 3. Immediate terminal failure without id
    fail_imm = types.SimpleNamespace(
        interactions=types.SimpleNamespace(
            create=lambda **_kw: {"status": "failed"},
        )
    )
    with pytest.raises(RuntimeError, match="status=failed"):
        acs._create_and_poll_interaction(fail_imm, {"model": "gemini-4-neon"}, poll_interval_sec=0.0)

    # 4. Terminal failure during polling
    fail_poll = types.SimpleNamespace(
        interactions=types.SimpleNamespace(
            create=lambda **_kw: types.SimpleNamespace(id="i3", status="in_progress"),
            get=lambda id: types.SimpleNamespace(id=id, status="cancelled"),
        )
    )
    with pytest.raises(RuntimeError, match="status=cancelled"):
        acs._create_and_poll_interaction(fail_poll, {"model": "gemini-4-neon"}, poll_interval_sec=0.0)

    # 5. Timeout during polling
    ticks = iter([0.0, 2.0, 5.0])
    monkeypatch.setattr(acs.time, "monotonic", lambda: next(ticks))
    slow_client = types.SimpleNamespace(
        interactions=types.SimpleNamespace(
            create=lambda **_kw: types.SimpleNamespace(id="i4", status="in_progress"),
            get=lambda id: types.SimpleNamespace(id=id, status="in_progress"),
        )
    )
    with pytest.raises(TimeoutError, match="Timed out polling"):
        acs._create_and_poll_interaction(
            slow_client,
            {"model": "gemini-4-neon"},
            poll_interval_sec=0.0,
            poll_timeout_sec=1.0,
        )


def test_upload_and_wait_active_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vid = tmp_path / "match.mp4"
    vid.write_bytes(b"mp4")

    # Processing -> ACTIVE
    states = iter(
        [
            types.SimpleNamespace(name="files/u1", uri="https://f/u1", state="PROCESSING"),
            types.SimpleNamespace(name="files/u1", uri="https://f/u1", state="ACTIVE"),
        ]
    )
    sleep_calls: list[float] = []
    monkeypatch.setattr(acs.time, "sleep", lambda s: sleep_calls.append(s))
    c_ok = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: next(states),
            get=lambda name: next(states),
        )
    )
    up = acs._upload_and_wait_active(c_ok, vid, poll_interval_sec=0.05)
    assert up.uri == "https://f/u1"
    assert len(sleep_calls) == 1

    # FAILED
    c_fail = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/u2", uri="https://f/u2", state="FAILED"),
        )
    )
    with pytest.raises(RuntimeError, match="File API processing failed"):
        acs._upload_and_wait_active(c_fail, vid, poll_interval_sec=0.0)

    # Timeout
    ticks = iter([0.0, 10.0])
    monkeypatch.setattr(acs.time, "monotonic", lambda: next(ticks))
    c_timeout = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/u3", uri="https://f/u3", state="PROCESSING"),
            get=lambda name: types.SimpleNamespace(name=name, uri="https://f/u3", state="PROCESSING"),
        )
    )
    with pytest.raises(TimeoutError, match="Timed out waiting"):
        acs._upload_and_wait_active(c_timeout, vid, poll_interval_sec=0.0, timeout_sec=1.0)


def test_prompt_builders_ref_visible_and_ref_masked() -> None:
    anchor = IdentityAnchorCard(
        athlete_a_markers="Blue Gi",
        athlete_b_markers="White Gi",
        green_yellow_athlete="A",
    )
    p_ref = acs.build_clean_ibjjf_consensus_prompt(_div(), anchor, 300.0, allow_referee_signals=True)
    assert "REFEREE AND GRAPPLING EVIDENCE" in p_ref
    assert "Wristband Rule" in p_ref

    p_masked = acs.build_clean_ibjjf_consensus_prompt(_div(), anchor, 300.0, allow_referee_signals=False)
    assert "PURE GRAPPLING MECHANICS ONLY" in p_masked
    assert "Wristband Rule" not in p_masked

    cl = acs.ConsensusEventCluster(
        actor=AthleteId.ATHLETE_A,
        kind=EventKind.GUARD_PASS,
        pass_indices={0, 1},
        events=[_ev(45.0, "A", "guard_pass", 3.1), _ev(47.0, "A", "guard_pass", 3.3)],
    )
    tb_empty = acs.build_carbon_tiebreaker_prompt(
        cl,
        start_sec=36.0,
        end_sec=56.0,
        num_passes=3,
        locked_events=[],
        anchor=anchor,
        division=_div(),
        allow_referee_signals=False,
    )
    assert "None yet." in tb_empty
    assert "legs_cleared_for_3s" in tb_empty
    assert "is_physical_tap_not_horn" in tb_empty

    tb_locked = acs.build_carbon_tiebreaker_prompt(
        cl,
        start_sec=36.0,
        end_sec=56.0,
        num_passes=3,
        locked_events=[_ev(18.0, "A", "takedown", 3.2)],
        anchor=anchor,
        division=_div(),
        allow_referee_signals=True,
    )
    assert "t=18.0s: Athlete A -> `takedown`" in tb_locked
    assert "Foreground center referee signals" in tb_locked


def test_cluster_consensus_point_events_prevents_same_pass_vote_inflation() -> None:
    # Pass 0 emits TWO guard_pass events within 16s -> must count as only 1 vote for pass 0!
    pass0 = [_ev(40.0, "A", "guard_pass", 2.4), _ev(44.0, "A", "guard_pass", 3.1), _ev(80.0, "B", "mount", 3.5)]
    pass1 = [_ev(46.0, "A", "guard_pass", 3.2), _ev(83.0, "B", "mount", 3.4)]
    pass2 = [_ev(82.0, "B", "mount", 3.6), _ev(90.0, "A", "advantage", 2.0)]

    clusters = acs.cluster_consensus_point_events([pass0, pass1, pass2], cluster_window_sec=16.0)
    # 1. guard_pass cluster with pass0 + pass1 (2 votes), plus second pass0 event in its own 1-vote cluster
    # 2. mount cluster with pass0 + pass1 + pass2 (3/3 unanimous)
    mount_cl = [c for c in clusters if c.kind == EventKind.MOUNT]
    assert len(mount_cl) == 1
    assert mount_cl[0].vote_count == 3
    assert mount_cl[0].center_sec == 82.0
    rep = mount_cl[0].representative_event
    assert rep.actor == AthleteId.ATHLETE_B
    assert rep.hold_duration_sec == 3.5

    gp_clusters = [c for c in clusters if c.kind == EventKind.GUARD_PASS]
    assert max(c.vote_count for c in gp_clusters) == 2
    # Confirm no <2.6s hold truncation happened
    all_holds = [e.hold_duration_sec for c in gp_clusters for e in c.events]
    assert 2.4 in all_holds


def test_resolve_carbon_tiebreaker_verdict_biomechanical_guards() -> None:
    cl_gp = acs.ConsensusEventCluster(
        actor=AthleteId.ATHLETE_A,
        kind=EventKind.GUARD_PASS,
        pass_indices={0},
        events=[_ev(50.0, "A", "guard_pass", 3.0)],
    )
    # Reject verdict
    assert acs.resolve_carbon_tiebreaker_verdict({"verdict": "reject"}, cl_gp, start_sec=40.0, end_sec=60.0) is None

    # Downgrade to advantage (invalid actor falls back to cluster actor, ts clamped)
    dg = acs.resolve_carbon_tiebreaker_verdict(
        {"verdict": "downgrade_advantage", "confirmed_actor": "Z", "timestamp_sec": 99.0, "hold_duration_sec": 0.0},
        cl_gp,
        start_sec=40.0,
        end_sec=60.0,
    )
    assert dg is not None
    assert dg.kind == EventKind.ADVANTAGE
    assert dg.actor == AthleteId.ATHLETE_A
    assert dg.timestamp_sec == 60.0
    assert dg.hold_duration_sec == 2.0

    # Confirm guard_pass blocked by already_past_guard_before_window=True
    assert (
        acs.resolve_carbon_tiebreaker_verdict(
            {
                "verdict": "confirm",
                "confirmed_actor": "A",
                "confirmed_kind": "guard_pass",
                "timestamp_sec": 50.0,
                "hold_duration_sec": 3.5,
                "legs_cleared_for_3s": True,
                "already_past_guard_before_window": True,
            },
            cl_gp,
            start_sec=40.0,
            end_sec=60.0,
        )
        is None
    )

    # Confirm guard_pass downgraded when legs_cleared_for_3s=False
    dg_legs = acs.resolve_carbon_tiebreaker_verdict(
        {
            "verdict": "confirm",
            "confirmed_actor": "A",
            "confirmed_kind": "guard_pass",
            "timestamp_sec": 51.0,
            "hold_duration_sec": 3.2,
            "legs_cleared_for_3s": False,
            "already_past_guard_before_window": False,
        },
        cl_gp,
        start_sec=40.0,
        end_sec=60.0,
    )
    assert dg_legs is not None and dg_legs.kind == EventKind.ADVANTAGE

    # Confirm back_control downgraded when both_hooks_or_body_triangle_for_3s=False
    dg_back = acs.resolve_carbon_tiebreaker_verdict(
        {
            "verdict": "confirm",
            "confirmed_actor": "B",
            "confirmed_kind": "back_control",
            "timestamp_sec": 52.0,
            "hold_duration_sec": 4.0,
            "both_hooks_or_body_triangle_for_3s": False,
        },
        cl_gp,
        start_sec=40.0,
        end_sec=60.0,
    )
    assert dg_back is not None and dg_back.kind == EventKind.ADVANTAGE and dg_back.actor == AthleteId.ATHLETE_B

    # Confirm sweep rejected when bottom_had_active_guard_before_sweep=False
    assert (
        acs.resolve_carbon_tiebreaker_verdict(
            {
                "verdict": "confirm",
                "confirmed_actor": "A",
                "confirmed_kind": "sweep",
                "timestamp_sec": 48.0,
                "hold_duration_sec": 3.3,
                "bottom_had_active_guard_before_sweep": False,
            },
            cl_gp,
            start_sec=40.0,
            end_sec=60.0,
        )
        is None
    )

    # Confirm submission rejected when is_physical_tap_not_horn=False
    assert (
        acs.resolve_carbon_tiebreaker_verdict(
            {
                "verdict": "confirm",
                "confirmed_actor": "A",
                "confirmed_kind": "submission",
                "timestamp_sec": 58.0,
                "hold_duration_sec": 1.0,
                "is_physical_tap_not_horn": False,
            },
            cl_gp,
            start_sec=40.0,
            end_sec=60.0,
        )
        is None
    )

    # Invalid kind returns None
    assert (
        acs.resolve_carbon_tiebreaker_verdict(
            {"verdict": "confirm", "confirmed_kind": "not_a_real_kind"},
            cl_gp,
            start_sec=40.0,
            end_sec=60.0,
        )
        is None
    )

    # Clean confirm passes through with exact hold_duration_sec (no <2.6s truncation!)
    ok_ev = acs.resolve_carbon_tiebreaker_verdict(
        {
            "verdict": "confirm",
            "confirmed_actor": "A",
            "confirmed_kind": "guard_pass",
            "timestamp_sec": 50.5,
            "hold_duration_sec": 2.4,
            "legs_cleared_for_3s": True,
            "already_past_guard_before_window": False,
        },
        cl_gp,
        start_sec=40.0,
        end_sec=60.0,
    )
    assert ok_ev is not None
    assert ok_ev.kind == EventKind.GUARD_PASS
    assert ok_ev.hold_duration_sec == 2.4


def test_merge_consensus_advantages_and_penalties_blocks_phantom_single_pass_penalty() -> None:
    pass0 = [
        _ev(30.0, "A", "minor_foul", 0.0, 0.9),  # 2/3 consensus penalty (with pass1 at 45.0s, within 24s)
        _ev(100.0, "B", "minor_foul", 0.0, 0.95),  # 1/3 phantom penalty -> MUST BE DROPPED
        _ev(150.0, "A", "double_stalling", 0.0, 0.9),  # 2/3 double_stalling
        _ev(60.0, "A", "advantage", 2.0, 0.8),  # 2/3 consensus advantage
        _ev(120.0, "B", "advantage", 2.0, 0.95),  # 1/3 high-conf advantage -> kept
        _ev(180.0, "B", "advantage", 2.0, 0.65),  # 1/3 low-conf advantage -> dropped
        _ev(200.0, "A", "advantage", 2.0, 0.95),  # near existing Carbon advantage at 204s -> suppressed
    ]
    pass1 = [
        _ev(45.0, "A", "minor_foul", 0.0, 0.85),
        _ev(158.0, "B", "double_stalling", 0.0, 0.9),
        _ev(66.0, "A", "advantage", 2.0, 0.85),
    ]
    pass2: list[RawObservedEvent] = []

    merged = acs.merge_consensus_advantages_and_penalties(
        [pass0, pass1, pass2],
        num_passes=3,
        existing_events=[_ev(204.0, "A", "advantage", 2.0, 0.9)],
    )
    kinds = [(e.actor.value, e.kind.value, e.timestamp_sec) for e in merged]
    assert ("A", "minor_foul", 37.5) in kinds
    assert ("A", "double_stalling", 154.0) in kinds
    assert ("A", "advantage", 63.0) in kinds
    assert ("B", "advantage", 120.0) in kinds
    # Phantom single-pass penalty at 100s and low-conf advantage at 180s and dup at 200s excluded
    assert not any(e.timestamp_sec == 100.0 for e in merged)
    assert not any(e.timestamp_sec == 180.0 for e in merged)
    assert not any(e.timestamp_sec == 200.0 for e in merged)

    # Tiebreak leader helper
    assert acs._resolve_tiebreak_leader(["A", "A", "B"], num_passes=3) == "A"
    assert acs._resolve_tiebreak_leader(["B", "B"], num_passes=3) == "B"
    assert acs._resolve_tiebreak_leader(["A", "B"], num_passes=3) == "even"


def test_score_video_agentic_consensus_end_to_end_and_cleanup(tmp_path: Path) -> None:
    vid = tmp_path / "bout.mp4"
    vid.write_bytes(b"mp4")

    # Missing API key error when no client injected
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        acs.score_video_agentic_consensus(
            vid,
            _div(),
            settings=Settings(gemini_api_key=""),
        )

    stage1_payloads = [
        # Pass 0: takedown (3/3), guard_pass (2/3 split), sweep (1/3 split), phantom penalty (1/3)
        {
            "events": [
                {"timestamp_sec": 20.0, "actor": "A", "kind": "takedown", "hold_duration_sec": 3.2, "in_bounds": True, "confidence": 0.95},
                {"timestamp_sec": 60.0, "actor": "A", "kind": "guard_pass", "hold_duration_sec": 2.4, "in_bounds": True, "confidence": 0.85},
                {"timestamp_sec": 110.0, "actor": "B", "kind": "sweep", "hold_duration_sec": 3.0, "in_bounds": True, "confidence": 0.75},
                {"timestamp_sec": 140.0, "actor": "B", "kind": "minor_foul", "hold_duration_sec": 0.0, "in_bounds": True, "confidence": 0.80},
            ],
            "positional_dominance_leader": "A",
        },
        # Pass 1: takedown (3/3), guard_pass (2/3 split)
        {
            "events": [
                {"timestamp_sec": 21.0, "actor": "A", "kind": "takedown", "hold_duration_sec": 3.4, "in_bounds": True, "confidence": 0.92},
                {"timestamp_sec": 62.0, "actor": "A", "kind": "guard_pass", "hold_duration_sec": 3.1, "in_bounds": True, "confidence": 0.88},
            ],
            "positional_dominance_leader": "A",
        },
        # Pass 2: takedown (3/3) only
        {
            "events": [
                {"timestamp_sec": 19.5, "actor": "A", "kind": "takedown", "hold_duration_sec": 3.3, "in_bounds": True, "confidence": 0.93},
            ],
            "positional_dominance_leader": "even",
        },
    ]

    deleted_files: list[str] = []
    create_calls: list[dict[str, Any]] = []
    s1_idx = 0

    def _fake_create(**kw: Any) -> Any:
        nonlocal s1_idx
        create_calls.append(kw)
        model = kw["model"]
        assert kw.get("background") is True
        if model == "gemini-4-neon":
            payload = stage1_payloads[s1_idx]
            s1_idx += 1
            return types.SimpleNamespace(
                id=f"s1_{s1_idx}",
                status="completed",
                output_text=json.dumps(payload),
                usage=types.SimpleNamespace(total_input_tokens=1000, total_output_tokens=200, total_thought_tokens=100),
            )
        # Carbon tie-breaker: confirm guard_pass around 61s, reject sweep around 110s
        vid_blk = next(it for it in kw["input"] if it.get("type") == "video")
        assert vid_blk["resolution"] == "high"
        assert vid_blk["processing"]["type"] == "static"
        assert vid_blk["processing"]["fps"] == 4.0
        start_s = float(vid_blk["processing"]["start_offset"].rstrip("s"))
        if start_s < 80.0:
            tb_out = {
                "verdict": "confirm",
                "confirmed_actor": "A",
                "confirmed_kind": "guard_pass",
                "timestamp_sec": 61.0,
                "hold_duration_sec": 3.2,
                "in_bounds": True,
                "confidence": 0.94,
                "legs_cleared_for_3s": True,
                "both_hooks_or_body_triangle_for_3s": False,
                "bottom_had_active_guard_before_sweep": False,
                "already_past_guard_before_window": False,
                "is_physical_tap_not_horn": False,
                "reason": "Clean side control >=3s",
            }
        else:
            tb_out = {
                "verdict": "reject",
                "confirmed_actor": "B",
                "confirmed_kind": "sweep",
                "timestamp_sec": 110.0,
                "hold_duration_sec": 0.0,
                "in_bounds": True,
                "confidence": 0.90,
                "legs_cleared_for_3s": False,
                "both_hooks_or_body_triangle_for_3s": False,
                "bottom_had_active_guard_before_sweep": False,
                "already_past_guard_before_window": False,
                "is_physical_tap_not_horn": False,
                "reason": "Escaped turtle, not a sweep",
            }
        return types.SimpleNamespace(
            id="tb_1",
            status="completed",
            output_text=json.dumps(tb_out),
            usage=types.SimpleNamespace(total_input_tokens=500, total_output_tokens=150, total_thought_tokens=80),
        )

    fake_client = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/main_1", uri="https://f/main_1", state="ACTIVE"),
            get=lambda name: types.SimpleNamespace(name=name, uri="https://f/main_1", state="ACTIVE"),
            delete=lambda name: deleted_files.append(name),
        ),
        interactions=types.SimpleNamespace(create=_fake_create),
    )

    out = acs.score_video_agentic_consensus(
        vid,
        _div(),
        total_dur_override=180.0,
        genai_client=fake_client,
        poll_interval_sec=0.0,
        allow_referee_signals=True,
    )
    assert deleted_files == ["files/main_1"]
    assert out.num_passes == 3
    assert out.unanimous_clusters == 1  # takedown 3/3
    assert out.disputed_clusters == 2  # guard_pass 2/3 + sweep 1/3
    assert out.carbon_calls == 2
    assert out.tiebreak_leader == "A"
    assert [(e.actor.value, e.kind.value) for e in out.events] == [("A", "takedown"), ("A", "guard_pass")]
    assert out.cost_usd > 0.0

    # Verify Stage 1 calls used temperature=0.25, thinking_level="medium", processing="agentic"
    neon_calls = [c for c in create_calls if c["model"] == "gemini-4-neon"]
    assert len(neon_calls) == 3
    for nc in neon_calls:
        assert nc["generation_config"] == {"temperature": 0.25, "thinking_level": "medium"}
        vblk = next(it for it in nc["input"] if it.get("type") == "video")
        assert vblk["processing"] == "agentic"

    # Verify Carbon calls used thinking_level="medium"
    carbon_calls = [c for c in create_calls if c["model"] == "gemini-4-carbon"]
    assert len(carbon_calls) == 2
    for cc in carbon_calls:
        assert cc["generation_config"] == {"thinking_level": "medium"}


def test_file_always_deleted_in_finally_on_stage1_error_and_anchor_image_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vid = tmp_path / "bout2.mp4"
    vid.write_bytes(b"mp4")

    # Force anchor_jpeg to be non-empty so image input branch is exercised
    monkeypatch.setattr(
        acs,
        "ground_athlete_identities",
        lambda *_a, **_kw: IdentityAnchorCard(
            athlete_a_markers="Black Gi",
            athlete_b_markers="Black Gi (Yellow Belt)",
            green_yellow_athlete="B",
            anchor_jpeg=b"fakejpg",
        ),
    )

    deleted_files: list[str] = []

    def _boom(**_kw: Any) -> Any:
        raise RuntimeError("transient fatal")

    fake_client = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/err_1", uri="https://f/err_1", state="ACTIVE"),
            delete=lambda name: deleted_files.append(name),
        ),
        interactions=types.SimpleNamespace(create=_boom),
    )
    with pytest.raises(RuntimeError, match="transient fatal"):
        acs.score_video_agentic_consensus(
            vid,
            _div(),
            num_passes=1,
            total_dur_override=120.0,
            genai_client=fake_client,
            poll_interval_sec=0.0,
        )
    assert deleted_files == ["files/err_1"]

    # Also test anchor_jpeg sent to both Neon and Carbon + end_sec <= start_sec clamp when center == total_dur
    sent_inputs: list[list[dict[str, Any]]] = []

    def _ok_create(**kw: Any) -> Any:
        sent_inputs.append(kw["input"])
        if kw["model"] == "gemini-4-neon":
            # Pass 0 emits mount at t=120.0, Pass 1 emits nothing -> 1/2 split right at end of clip
            evs = (
                [{"timestamp_sec": 120.0, "actor": "A", "kind": "mount", "hold_duration_sec": 3.1, "in_bounds": True, "confidence": 0.9}]
                if len(sent_inputs) == 1
                else []
            )
            return types.SimpleNamespace(id="n", status="completed", output_text=json.dumps({"events": evs, "positional_dominance_leader": "even"}))
        return types.SimpleNamespace(
            id="c",
            status="completed",
            output_text=json.dumps({"verdict": "reject"}),
        )

    fake_client2 = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/ok_2", uri="https://f/ok_2", state="ACTIVE"),
            delete=lambda name: deleted_files.append(name),
        ),
        interactions=types.SimpleNamespace(create=_ok_create),
    )
    out2 = acs.score_video_agentic_consensus(
        vid,
        _div(),
        num_passes=2,
        tiebreaker_window_half_sec=0.0,
        total_dur_override=120.0,
        genai_client=fake_client2,
        poll_interval_sec=0.0,
        allow_referee_signals=False,
    )
    assert out2.carbon_calls == 1
    assert any(any(it.get("type") == "image" for it in inp) for inp in sent_inputs)


def test_v2_runner_and_cli_wire_agentic_consensus(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1. CLI accepts --strategy agentic_consensus
    parser = build_parser()
    parsed = parser.parse_args(
        ["encyclopedia", "eval-v2", "--split", "calibration", "--model", "gemini-4-neon", "--strategy", "agentic_consensus", "--ref-masked"]
    )
    assert parsed.strategy == "agentic_consensus"
    assert parsed.ref_masked is True

    # 2. v2_runner dispatches strategy="agentic_consensus" with allow_referee_signals correctly
    v2_dir = tmp_path / "scoreboard_v2"
    v2_dir.mkdir(parents=True)
    entry = MatchManifestEntry(
        match_id="sbv2_ac_1",
        video_id="vid_ac_1",
        url="https://example.com/ac1",
        start_sec=0.0,
        end_sec=120.0,
        athlete_a="Alpha",
        athlete_b="Beta",
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        division="Adult Black",
        belt="black",
        uniform="gi",
        age_division="adult",
        event_group="worlds_2025",
    )
    gt = GroundTruthMatchLabel(
        match_id="sbv2_ac_1",
        video_id="vid_ac_1",
        active_bout_start_sec=0.0,
        active_bout_end_sec=120.0,
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        events=[],
        final_score_a=CompactScore(points=0),
        final_score_b=CompactScore(points=0),
        winner="A",
        method="advantages",
    )
    (v2_dir / "matches.jsonl").write_text(entry.model_dump_json() + "\n", encoding="utf-8")
    (v2_dir / "labels.jsonl").write_text(gt.model_dump_json() + "\n", encoding="utf-8")
    splits = build_deterministic_splits([entry], calibration_ratio=1.0)
    write_splits_manifest(v2_dir / "splits.json", splits)

    captured_allow_ref: list[bool] = []

    def _fake_consensus(**kw: Any) -> acs.AgenticConsensusOutput:
        captured_allow_ref.append(bool(kw.get("allow_referee_signals")))
        return acs.AgenticConsensusOutput(
            events=[],
            tiebreak_leader="A",
            num_passes=3,
            unanimous_clusters=0,
            disputed_clusters=0,
            carbon_calls=0,
            input_tokens=100,
            output_tokens=20,
            thought_tokens=10,
            latency_ms=50.0,
            cost_usd=0.01,
        )

    monkeypatch.setattr(acs, "score_video_agentic_consensus", _fake_consensus)

    class _FakeVault:
        def __init__(self, bucket: str) -> None:
            self.bucket = bucket

        def download_file(self, _remote: str, dst: Path) -> None:
            dst.write_bytes(b"mp4")

    monkeypatch.setattr(v2_runner, "GCSVault", _FakeVault)
    monkeypatch.setattr(v2_runner, "_extract_mid_frame", lambda _p: MagicMock())
    monkeypatch.setattr(
        v2_runner,
        "detect_standing_referee_box",
        lambda _im: NormalizedBox(x0=0.4, y0=0.1, x1=0.6, y1=0.7),
    )
    monkeypatch.setattr(
        v2_runner,
        "render_ref_ablated_clip",
        lambda _src, dst, _box, mode="blur": dst.write_bytes(mode.encode("ascii")),
    )

    cfg = Settings(runtime_dir=tmp_path / "runtime", gemini_api_key="test-key")
    report = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split="calibration",
        model_id="gemini-4-neon",
        prompt_variant="id_locked_v2",
        strategy="agentic_consensus",
        ref_masked=True,
        settings=cfg,
    )
    assert report["strategy"] == "agentic_consensus"
    assert report["ref_masked_applied"] == 1
    assert captured_allow_ref == [False]
    assert report["diagnostics"]["per_match"][0]["pred_winner"] == "A"


def test_genai_client_auto_instantiation_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = lambda **_kw: types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/auto", uri="https://f/auto", state="ACTIVE"),
            delete=lambda name: None,
        ),
        interactions=types.SimpleNamespace(
            create=lambda **_ikw: types.SimpleNamespace(
                id="auto1",
                status="completed",
                output_text='{"events": [], "positional_dominance_leader": "even"}',
            )
        ),
    )
    fake_types = types.SimpleNamespace(HttpOptions=lambda **kw: kw)
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setattr(sys.modules["google"], "genai", fake_genai, raising=False)
    vid = tmp_path / "auto.mp4"
    vid.write_bytes(b"mp4")
    auto_out = acs.score_video_agentic_consensus(
        vid,
        _div(),
        num_passes=1,
        total_dur_override=60.0,
        poll_interval_sec=0.0,
        settings=Settings(gemini_api_key="valid-key"),
    )
    assert auto_out.events == []


def test_carbon_tiebreaker_timeout_falls_back_to_neon_majority(tmp_path: Path) -> None:
    vid = tmp_path / "timeout_fallback.mp4"
    vid.write_bytes(b"mp4")
    stage1_payloads = [
        {"events": [
            {"timestamp_sec": 30.0, "actor": "A", "kind": "takedown", "hold_duration_sec": 3.5, "in_bounds": True, "confidence": 0.9},
            {"timestamp_sec": 80.0, "actor": "B", "kind": "sweep", "hold_duration_sec": 3.0, "in_bounds": True, "confidence": 0.7},
        ], "positional_dominance_leader": "A"},
        {"events": [
            {"timestamp_sec": 31.0, "actor": "A", "kind": "takedown", "hold_duration_sec": 3.4, "in_bounds": True, "confidence": 0.9},
        ], "positional_dominance_leader": "A"},
        {"events": [], "positional_dominance_leader": "even"},
    ]
    s1_idx = 0

    def _fake_create(**kw: Any) -> Any:
        nonlocal s1_idx
        if kw["model"] == "gemini-4-neon":
            payload = stage1_payloads[s1_idx]
            s1_idx += 1
            return types.SimpleNamespace(id=f"p{s1_idx}", status="completed", output_text=json.dumps(payload))
        raise TimeoutError("Carbon tie-breaker timed out")

    fake_client = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/tf", uri="https://f/tf", state="ACTIVE"),
            delete=lambda name: None,
        ),
        interactions=types.SimpleNamespace(create=_fake_create),
    )
    out = acs.score_video_agentic_consensus(
        vid,
        _div(),
        total_dur_override=120.0,
        genai_client=fake_client,
        poll_interval_sec=0.0,
    )
    # 2/3 takedown kept via Neon majority fallback; 1/3 sweep dropped; zero bout crash
    assert [(e.actor.value, e.kind.value) for e in out.events] == [("A", "takedown")]
    assert out.carbon_calls == 0


def test_should_apply_som_overlay_and_prompt_block() -> None:
    from rollmetrics.rules.schema import UniformType

    cl_two = acs.ConsensusEventCluster(
        actor=AthleteId.ATHLETE_A,
        kind=EventKind.SWEEP,
        pass_indices={0, 1},
        events=[_ev(40.0, "A", "sweep"), _ev(42.0, "A", "sweep")],
    )
    cl_one = acs.ConsensusEventCluster(
        actor=AthleteId.ATHLETE_B,
        kind=EventKind.GUARD_PASS,
        pass_indices={0},
        events=[_ev(70.0, "B", "guard_pass")],
    )
    distinct_anchor = IdentityAnchorCard(athlete_a_markers="Blue Gi", athlete_b_markers="White Gi")
    same_anchor = IdentityAnchorCard(athlete_a_markers="Black Gi", athlete_b_markers="Black Gi")

    nogi_div = MatchDivisionConfig(
        uniform=UniformType.NOGI,
        athlete_a_appearance="Black rashguard",
        athlete_b_appearance="Blue rashguard",
    )
    assert acs.should_apply_mat_tracker(nogi_div) is True
    assert acs.should_apply_mat_tracker(
        MatchDivisionConfig(athlete_a_appearance="Black Gi", athlete_b_appearance="Black Gi")
    ) is True
    assert acs.should_apply_mat_tracker(_div()) is False

    assert acs.should_apply_som_overlay(nogi_div, distinct_anchor, cl_two) is True
    assert acs.should_apply_som_overlay(_div(), same_anchor, cl_two) is True
    assert acs.should_apply_som_overlay(_div(), distinct_anchor, cl_one) is True
    assert acs.should_apply_som_overlay(_div(), distinct_anchor, cl_two) is False

    som_prompt = acs.build_carbon_tiebreaker_prompt(
        cl_one,
        start_sec=60.0,
        end_sec=80.0,
        num_passes=3,
        locked_events=[],
        anchor=same_anchor,
        division=_div(),
        allow_referee_signals=True,
        som_overlay_active=True,
    )
    assert "SET-OF-MARK TRACKING OVERLAY ACTIVE" in som_prompt
    assert "[A] Cyan | [B] Amber" in som_prompt


def test_mat_tracker_and_som_overlay_integration_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vid = tmp_path / "source.mp4"
    vid.write_bytes(b"src-mp4")

    # Happy path: mat_tracker renders tracked mp4 and som_overlay renders disputed clip
    tracked_calls: list[str] = []
    som_calls: list[tuple[float, float]] = []

    def _fake_tracker(src: Path, out: Path, *, ref_mode: str = "visible", **_kw: Any) -> Any:
        tracked_calls.append(ref_mode)
        out.write_bytes(b"tracked-mp4")
        return types.SimpleNamespace(output_path=out)

    def _fake_som(src: Path, out: Path, *, start_sec: float, end_sec: float, **_kw: Any) -> Any:
        som_calls.append((start_sec, end_sec))
        out.write_bytes(b"som-mp4")
        return types.SimpleNamespace(output_path=out)

    monkeypatch.setattr(acs, "render_tracked_mat_video", _fake_tracker)
    monkeypatch.setattr(acs, "render_som_replay_clip", _fake_som)
    monkeypatch.setattr(
        acs,
        "ground_athlete_identities",
        lambda vpath, *_a, **_kw: IdentityAnchorCard(
            athlete_a_markers="Black Gi",
            athlete_b_markers="Black Gi",
            anchor_jpeg=b"",
        ),
    )

    uploaded_paths: list[str] = []
    deleted_names: list[str] = []
    tb_video_blocks: list[dict[str, Any]] = []
    s1_idx = 0

    def _fake_upload(file: str) -> Any:
        uploaded_paths.append(file)
        tag = f"files/u{len(uploaded_paths)}"
        return types.SimpleNamespace(name=tag, uri=f"https://f/{tag}", state="ACTIVE")

    def _fake_create(**kw: Any) -> Any:
        nonlocal s1_idx
        if kw["model"] == "gemini-4-neon":
            evs = (
                [{"timestamp_sec": 50.0, "actor": "A", "kind": "sweep", "hold_duration_sec": 3.2, "in_bounds": True, "confidence": 0.85}]
                if s1_idx == 0
                else []
            )
            s1_idx += 1
            return types.SimpleNamespace(id=f"n{s1_idx}", status="completed", output_text=json.dumps({"events": evs, "positional_dominance_leader": "A"}))
        vblk = next(it for it in kw["input"] if it.get("type") == "video")
        tb_video_blocks.append(vblk)
        return types.SimpleNamespace(
            id="c1",
            status="completed",
            output_text=json.dumps(
                {
                    "verdict": "confirm",
                    "confirmed_actor": "A",
                    "confirmed_kind": "sweep",
                    "timestamp_sec": 50.0,
                    "hold_duration_sec": 3.2,
                    "in_bounds": True,
                    "confidence": 0.92,
                    "legs_cleared_for_3s": True,
                    "both_hooks_or_body_triangle_for_3s": False,
                    "bottom_had_active_guard_before_sweep": True,
                    "already_past_guard_before_window": False,
                    "is_physical_tap_not_horn": False,
                }
            ),
        )

    fake_client = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=_fake_upload,
            delete=lambda name: deleted_names.append(name),
        ),
        interactions=types.SimpleNamespace(create=_fake_create),
    )

    out = acs.score_video_agentic_consensus(
        vid,
        MatchDivisionConfig(athlete_a_appearance="Black Gi", athlete_b_appearance="Black Gi"),
        num_passes=2,
        total_dur_override=120.0,
        allow_referee_signals=False,
        use_mat_tracker=True,
        use_som_overlay=True,
        genai_client=fake_client,
        poll_interval_sec=0.0,
    )
    assert out.mat_tracker_applied is True
    assert out.som_overlay_clips == 1
    assert tracked_calls == ["masked"]
    assert som_calls == [(40.0, 60.0)]
    assert len(uploaded_paths) == 2
    assert uploaded_paths[0].endswith("tracked_720p.mp4")
    assert "som_cl0" in uploaded_paths[1]
    assert set(deleted_names) == {"files/u1", "files/u2"}
    assert "start_offset" not in tb_video_blocks[0]["processing"]
    assert [(e.actor.value, e.kind.value) for e in out.events] == [("A", "sweep")]

    # Fallback paths: both mat_tracker and som_overlay raise RuntimeError -> graceful fallback
    monkeypatch.setattr(
        acs,
        "render_tracked_mat_video",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("tracker boom")),
    )
    monkeypatch.setattr(
        acs,
        "render_som_replay_clip",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("som boom")),
    )
    s1_idx = 0
    uploaded_paths.clear()
    deleted_names.clear()
    tb_video_blocks.clear()

    out_fb = acs.score_video_agentic_consensus(
        vid,
        MatchDivisionConfig(athlete_a_appearance="Black Gi", athlete_b_appearance="Black Gi"),
        num_passes=2,
        total_dur_override=120.0,
        allow_referee_signals=True,
        use_mat_tracker=True,
        use_som_overlay=True,
        genai_client=fake_client,
        poll_interval_sec=0.0,
    )
    assert out_fb.mat_tracker_applied is False
    assert out_fb.som_overlay_clips == 0
    assert uploaded_paths == [str(vid)]
    assert deleted_names == ["files/u1"]
    assert tb_video_blocks[0]["processing"]["start_offset"] == "40.0s"


def test_v2_runner_and_cli_wire_agentic_consensus_tracked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = build_parser()
    parsed = parser.parse_args(
        ["encyclopedia", "eval-v2", "--split", "calibration", "--model", "gemini-4-neon", "--strategy", "agentic_consensus_tracked"]
    )
    assert parsed.strategy == "agentic_consensus_tracked"

    v2_dir = tmp_path / "sbv2_tracked"
    v2_dir.mkdir(parents=True)
    entry = MatchManifestEntry(
        match_id="sbv2_act_1",
        video_id="vid_act_1",
        url="https://example.com/act1",
        start_sec=0.0,
        end_sec=120.0,
        athlete_a="Alpha",
        athlete_b="Beta",
        athlete_a_appearance="Black Gi",
        athlete_b_appearance="Black Gi",
        division="Adult Black",
        belt="black",
        uniform="gi",
        age_division="adult",
        event_group="worlds_2025",
    )
    gt = GroundTruthMatchLabel(
        match_id="sbv2_act_1",
        video_id="vid_act_1",
        active_bout_start_sec=0.0,
        active_bout_end_sec=120.0,
        athlete_a_appearance="Black Gi",
        athlete_b_appearance="Black Gi",
        events=[],
        final_score_a=CompactScore(points=0),
        final_score_b=CompactScore(points=0),
        winner="A",
        method="advantages",
    )
    (v2_dir / "matches.jsonl").write_text(entry.model_dump_json() + "\n", encoding="utf-8")
    (v2_dir / "labels.jsonl").write_text(gt.model_dump_json() + "\n", encoding="utf-8")
    splits = build_deterministic_splits([entry], calibration_ratio=1.0)
    write_splits_manifest(v2_dir / "splits.json", splits)

    captured_flags: list[tuple[bool, bool]] = []

    def _fake_consensus(**kw: Any) -> acs.AgenticConsensusOutput:
        captured_flags.append((bool(kw.get("use_mat_tracker")), bool(kw.get("use_som_overlay"))))
        return acs.AgenticConsensusOutput(events=[], tiebreak_leader="A", mat_tracker_applied=True, som_overlay_clips=1)

    monkeypatch.setattr(acs, "score_video_agentic_consensus", _fake_consensus)

    class _FakeVault:
        def __init__(self, bucket: str) -> None:
            self.bucket = bucket

        def download_file(self, _remote: str, dst: Path) -> None:
            dst.write_bytes(b"mp4")

    monkeypatch.setattr(v2_runner, "GCSVault", _FakeVault)
    cfg = Settings(runtime_dir=tmp_path / "runtime", gemini_api_key="test-key")
    report = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split="calibration",
        model_id="gemini-4-neon",
        prompt_variant="id_locked_v2",
        strategy="agentic_consensus_tracked",
        ref_masked=False,
        settings=cfg,
    )
    assert report["strategy"] == "agentic_consensus_tracked"
    assert captured_flags == [(True, True)]


def test_cross_kind_suppression_carbon_guards_and_mixed_grappling_pass(tmp_path: Path) -> None:
    # 1. Cross-kind mutual exclusion: takedown+sweep <= 8s, mount+back_control <= 4s
    raw = [
        _ev(94.5, "A", "takedown", 3.2, conf=0.80),
        _ev(94.5, "A", "sweep", 3.5, conf=0.92),  # higher conf replaces takedown
        _ev(105.0, "A", "takedown", 3.2, conf=0.90),  # > 8s later, kept
        _ev(105.5, "B", "sweep", 3.2, conf=0.90),  # different actor, kept
        _ev(467.0, "A", "back_control", 3.4, conf=0.95),
        _ev(467.5, "A", "mount", 3.1, conf=0.82),  # lower conf within 4s, dropped
    ]
    deduped = acs.suppress_cross_kind_duplicates(raw)
    assert [(e.actor.value, e.kind.value, e.timestamp_sec) for e in deduped] == [
        ("A", "sweep", 94.5),
        ("A", "takedown", 105.0),
        ("B", "sweep", 105.5),
        ("A", "back_control", 467.0),
    ]

    # 2. Carbon guards: takedown_initiated_before_guard_pull=False -> reject; stabilized_3s_in_bounds=False -> advantage
    cl_td = acs.ConsensusEventCluster(
        actor=AthleteId.ATHLETE_A,
        kind=EventKind.TAKEDOWN,
        pass_indices={0},
        events=[_ev(20.0, "A", "takedown", 3.1)],
    )
    assert (
        acs.resolve_carbon_tiebreaker_verdict(
            {
                "verdict": "confirm",
                "confirmed_actor": "A",
                "confirmed_kind": "takedown",
                "timestamp_sec": 20.0,
                "hold_duration_sec": 3.1,
                "takedown_initiated_before_guard_pull": False,
                "stabilized_3s_in_bounds": True,
            },
            cl_td,
            start_sec=10.0,
            end_sec=30.0,
        )
        is None
    )
    dg_unstab = acs.resolve_carbon_tiebreaker_verdict(
        {
            "verdict": "confirm",
            "confirmed_actor": "A",
            "confirmed_kind": "sweep",
            "timestamp_sec": 22.0,
            "hold_duration_sec": 2.8,
            "bottom_had_active_guard_before_sweep": True,
            "stabilized_3s_in_bounds": False,
        },
        cl_td,
        start_sec=10.0,
        end_sec=30.0,
    )
    assert dg_unstab is not None
    assert dg_unstab.kind == EventKind.ADVANTAGE
    assert dg_unstab.hold_duration_sec == 2.5

    # 3. Mixed 1-of-3 pure-grappling Stage-1 pass
    vid = tmp_path / "mixed.mp4"
    vid.write_bytes(b"mp4")
    seen_prompts: list[str] = []

    def _fake_create(**kw: Any) -> Any:
        txt_blk = next(it["text"] for it in kw["input"] if it.get("type") == "text")
        seen_prompts.append(txt_blk)
        return types.SimpleNamespace(
            id="m",
            status="completed",
            output_text='{"events": [], "positional_dominance_leader": "even"}',
        )

    fake_client = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/m1", uri="https://f/m1", state="ACTIVE"),
            delete=lambda name: None,
        ),
        interactions=types.SimpleNamespace(create=_fake_create),
    )
    acs.score_video_agentic_consensus(
        vid,
        _div(),
        num_passes=3,
        total_dur_override=120.0,
        allow_referee_signals=True,
        mixed_grappling_pass=True,
        genai_client=fake_client,
        poll_interval_sec=0.0,
    )
    assert len(seen_prompts) == 3
    ref_prompts = [p for p in seen_prompts if "BIOMECHANICAL-FIRST" in p]
    pure_prompts = [p for p in seen_prompts if "PURE GRAPPLING MECHANICS ONLY" in p]
    assert len(ref_prompts) == 2
    assert len(pure_prompts) == 1


def test_ref_authority_mode_override_majority_protection_and_v2_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rollmetrics.video.ref_gesture_detector import RefWristbandAnchor

    wb = RefWristbandAnchor(
        wristband_arm="right",
        wristband_athlete="A",
        bare_arm="left",
        bare_arm_athlete="B",
        confidence=0.95,
        source="identity_card",
    )
    anchor = IdentityAnchorCard(
        athlete_a_markers="Blue Gi (Green/Yellow belt)",
        athlete_b_markers="White Gi",
        green_yellow_athlete="A",
    )
    cl_one = acs.ConsensusEventCluster(
        actor=AthleteId.ATHLETE_A,
        kind=EventKind.MOUNT,
        pass_indices={0},
        events=[_ev(60.0, "A", "mount", 3.1, summary="mount")],
    )
    cl_two = acs.ConsensusEventCluster(
        actor=AthleteId.ATHLETE_A,
        kind=EventKind.GUARD_PASS,
        pass_indices={0, 1},
        events=[_ev(45.0, "A", "guard_pass", 3.2), _ev(46.0, "A", "guard_pass", 3.1)],
    )

    # 1. hard_bouts_only blocks 1/3 Contrast-Gi SoM overlay
    assert acs.should_apply_som_overlay(_div(), anchor, cl_one, hard_bouts_only=True) is False

    # 2. Stage-1 & Tie-breaker prompts include asymmetric occlusion rule and wristband lock
    p1 = acs.build_clean_ibjjf_consensus_prompt(
        _div(), anchor, 300.0, allow_referee_signals=True, wristband_anchor=wb, ref_authority_mode=True
    )
    assert "ASYMMETRIC REFEREE-OCCLUSION RULE" in p1
    assert "Wristband Lock" in p1

    tb_p = acs.build_carbon_tiebreaker_prompt(
        cl_one,
        start_sec=50.0,
        end_sec=70.0,
        num_passes=3,
        locked_events=[],
        anchor=anchor,
        division=_div(),
        allow_referee_signals=True,
        wristband_anchor=wb,
        ref_authority_mode=True,
    )
    assert "REFEREE-AUTHORITY FIELDS" in tb_p
    assert "CRITICAL ASYMMETRIC RULE" in tb_p

    # 3. Referee-override: visible 4-finger vertical signal overrides downgrade_advantage
    overridden = acs.resolve_carbon_tiebreaker_verdict(
        {
            "verdict": "downgrade_advantage",
            "confirmed_actor": "A",
            "confirmed_kind": "mount",
            "timestamp_sec": 60.5,
            "hold_duration_sec": 2.7,
            "confidence": 0.85,
            "referee_upper_body_visible": True,
            "ref_gesture_kind": "four_fingers_vertical",
            "ref_signaling_arm": "right",
            "ref_finger_count": 4,
            "ref_gesture_confidence": 0.90,
            "reason": "mount with 4 fingers raised",
        },
        cl_one,
        start_sec=50.0,
        end_sec=70.0,
        num_passes=3,
        allow_referee_signals=True,
        wristband_anchor=wb,
        ref_authority_mode=True,
    )
    assert overridden is not None
    assert overridden.kind == EventKind.MOUNT
    assert overridden.actor == AthleteId.ATHLETE_A

    # 4. 2/3 majority protected from stabilized_3s_in_bounds=False when ref occluded
    kept_maj = acs.resolve_carbon_tiebreaker_verdict(
        {
            "verdict": "confirm",
            "confirmed_actor": "A",
            "confirmed_kind": "guard_pass",
            "timestamp_sec": 45.5,
            "hold_duration_sec": 3.1,
            "legs_cleared_for_3s": True,
            "already_past_guard_before_window": False,
            "stabilized_3s_in_bounds": False,
            "referee_upper_body_visible": False,
        },
        cl_two,
        start_sec=35.0,
        end_sec=55.0,
        num_passes=3,
        allow_referee_signals=True,
        wristband_anchor=wb,
        ref_authority_mode=True,
    )
    assert kept_maj is not None and kept_maj.kind == EventKind.GUARD_PASS

    # 1/3 minority still downgraded when stabilized_3s_in_bounds=False
    dg_min = acs.resolve_carbon_tiebreaker_verdict(
        {
            "verdict": "confirm",
            "confirmed_actor": "A",
            "confirmed_kind": "mount",
            "timestamp_sec": 60.5,
            "hold_duration_sec": 3.1,
            "stabilized_3s_in_bounds": False,
            "referee_upper_body_visible": False,
        },
        cl_one,
        start_sec=50.0,
        end_sec=70.0,
        num_passes=3,
        allow_referee_signals=True,
        wristband_anchor=wb,
        ref_authority_mode=True,
    )
    assert dg_min is not None and dg_min.kind == EventKind.ADVANTAGE

    # 5. End-to-end score_video_agentic_consensus with ref_authority_mode=True + Neon tie-breaker
    vid = tmp_path / "ref_auth.mp4"
    vid.write_bytes(b"mp4")
    monkeypatch.setattr(acs, "ground_athlete_identities", lambda *_a, **_kw: anchor)
    s1_idx = 0
    seen_schemas: list[dict[str, Any]] = []

    def _fake_create(**kw: Any) -> Any:
        nonlocal s1_idx
        schema = kw["response_format"]["schema"]
        seen_schemas.append(schema)
        if schema is acs.GLOBAL_PROPOSAL_SCHEMA:
            evs = (
                [{"timestamp_sec": 60.0, "actor": "A", "kind": "mount", "hold_duration_sec": 3.2, "in_bounds": True, "confidence": 0.9}]
                if s1_idx == 0
                else []
            )
            s1_idx += 1
            return types.SimpleNamespace(id=f"ra{s1_idx}", status="completed", output_text=json.dumps({"events": evs, "positional_dominance_leader": "A"}))
        return types.SimpleNamespace(
            id="ra_tb",
            status="completed",
            output_text=json.dumps(
                {
                    "verdict": "confirm",
                    "confirmed_actor": "A",
                    "confirmed_kind": "mount",
                    "timestamp_sec": 60.0,
                    "hold_duration_sec": 3.2,
                    "in_bounds": True,
                    "confidence": 0.9,
                    "legs_cleared_for_3s": True,
                    "both_hooks_or_body_triangle_for_3s": False,
                    "bottom_had_active_guard_before_sweep": False,
                    "already_past_guard_before_window": False,
                    "is_physical_tap_not_horn": False,
                    "takedown_initiated_before_guard_pull": True,
                    "stabilized_3s_in_bounds": True,
                    "referee_upper_body_visible": False,
                    "ref_gesture_kind": "ref_occluded",
                    "ref_signaling_arm": "none",
                    "ref_finger_count": 0,
                    "ref_gesture_confidence": 0.0,
                }
            ),
        )

    fake_client = types.SimpleNamespace(
        files=types.SimpleNamespace(
            upload=lambda file: types.SimpleNamespace(name="files/ra1", uri="https://f/ra1", state="ACTIVE"),
            delete=lambda name: None,
        ),
        interactions=types.SimpleNamespace(create=_fake_create),
    )
    out = acs.score_video_agentic_consensus(
        vid,
        _div(),
        primary_model="gemini-4-neon",
        tiebreaker_model="gemini-4-neon",
        num_passes=2,
        total_dur_override=120.0,
        allow_referee_signals=True,
        som_hard_bouts_only=True,
        ref_authority_mode=True,
        genai_client=fake_client,
        poll_interval_sec=0.0,
    )
    assert out.wristband_locked is True
    assert acs.REF_AUTH_TIEBREAKER_SCHEMA in seen_schemas
    assert [(e.actor.value, e.kind.value) for e in out.events] == [("A", "mount")]

    # 6. v2_runner dispatches agentic_consensus_ref_auth with Neon tie-breaker + ref_authority_mode=True
    parser = build_parser()
    assert parser.parse_args(["encyclopedia", "eval-v2", "--strategy", "agentic_consensus_ref_auth"]).strategy == "agentic_consensus_ref_auth"
    v2_dir = tmp_path / "sbv2_ra"
    v2_dir.mkdir(parents=True)
    entry = MatchManifestEntry(
        match_id="sbv2_ra_1",
        video_id="vid_ra_1",
        url="https://example.com/ra1",
        start_sec=0.0,
        end_sec=120.0,
        athlete_a="Alpha",
        athlete_b="Beta",
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        division="Adult Black",
        belt="black",
        uniform="gi",
        age_division="adult",
        event_group="worlds_2025",
    )
    gt = GroundTruthMatchLabel(
        match_id="sbv2_ra_1",
        video_id="vid_ra_1",
        active_bout_start_sec=0.0,
        active_bout_end_sec=120.0,
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        events=[],
        final_score_a=CompactScore(points=0),
        final_score_b=CompactScore(points=0),
        winner="A",
        method="advantages",
    )
    (v2_dir / "matches.jsonl").write_text(entry.model_dump_json() + "\n", encoding="utf-8")
    (v2_dir / "labels.jsonl").write_text(gt.model_dump_json() + "\n", encoding="utf-8")
    write_splits_manifest(v2_dir / "splits.json", build_deterministic_splits([entry], calibration_ratio=1.0))

    captured_kw: dict[str, Any] = {}

    def _capture_consensus(**kw: Any) -> acs.AgenticConsensusOutput:
        captured_kw.update(kw)
        return acs.AgenticConsensusOutput(events=[], tiebreak_leader="A", wristband_locked=True)

    monkeypatch.setattr(acs, "score_video_agentic_consensus", _capture_consensus)

    class _FakeVault:
        def __init__(self, bucket: str) -> None:
            self.bucket = bucket

        def download_file(self, _remote: str, dst: Path) -> None:
            dst.write_bytes(b"mp4")

    monkeypatch.setattr(v2_runner, "GCSVault", _FakeVault)
    report = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split="calibration",
        model_id="gemini-4-neon",
        prompt_variant="id_locked_v2",
        strategy="agentic_consensus_ref_auth",
        ref_masked=False,
        settings=Settings(runtime_dir=tmp_path / "rt", gemini_api_key="test-key"),
    )
    assert report["strategy"] == "agentic_consensus_ref_auth"
    assert captured_kw["tiebreaker_model"] == "gemini-4-neon"
    assert captured_kw["ref_authority_mode"] is True
    assert captured_kw["som_hard_bouts_only"] is True
    assert captured_kw["tiebreaker_background"] is True
