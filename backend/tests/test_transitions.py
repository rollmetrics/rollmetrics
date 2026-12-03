"""Tests for the BJJ positional state-transition graph and transition-first curriculum matcher."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from rollmetrics.config import Settings
from rollmetrics.main import _CTA_INFO_CACHE, _resolve_cta_info
from rollmetrics.rules.transitions import (
    MIN_FOUL_MATCH_SCORE,
    StateTransition,
    build_match_transition_graph,
    build_transition_search_query,
    extract_curriculum_transition,
    score_transition_match,
)


def test_build_match_transition_graph_tracks_roles_and_fouls() -> None:
    events = [
        "ignore-non-dict",
        {"id": "e1", "video_sec": 51, "actor": "A", "call": "GUARD PULL", "detail": "Closed Guard"},
        {"id": "e2", "video_sec": 67, "actor": "B", "call": "+1 PEN", "detail": "Cuff Grip"},
        {"id": "e3", "video_sec": 110, "actor": "A", "call": "+2 PTS", "detail": "Pendulum Sweep"},
        {"id": "e4", "video_sec": 160, "actor": "A", "call": "SUB", "detail": "Armbar"},
    ]
    graph = build_match_transition_graph(
        events,  # type: ignore[arg-type]
        match_id="mc9_semifinal",
        athlete_a_name="Alex Mercer",
        athlete_b_name="Michael Dube",
    )

    assert graph.match_id == "mc9_semifinal"
    assert graph.nodes == ["standing", "closed_guard", "mount", "submission"]
    assert graph.narrative_summary == "Standing -> Closed Guard -> Mount -> Submission"
    assert len(graph.edges) == 4
    assert graph.edges[0].from_state == "standing"
    assert graph.edges[0].to_state == "closed_guard"
    assert graph.edges[0].actor_role == "bottom"
    assert graph.edges[1].is_foul is True
    assert graph.edges[1].transition_type == "grip_foul"
    assert graph.edges[2].transition_type == "sweep"
    assert graph.edges[3].transition_type == "submission"


def test_build_match_transition_graph_covers_all_transition_types() -> None:
    events = [
        {"id": "t1", "video_sec": 10, "actor": "A", "call": "+2 PTS", "detail": "Single Leg Takedown"},
        {"id": "t2", "video_sec": 25, "actor": "B", "call": "ESCAPE", "detail": "Shrimp to Half Guard"},
        {"id": "t3", "video_sec": 40, "actor": "A", "call": "+3 PTS", "detail": "Knee Cut Pass"},
        {"id": "t4", "video_sec": 55, "actor": "A", "call": "+2 PTS", "detail": "Knee on Belly"},
        {"id": "t5", "video_sec": 70, "actor": "A", "call": "+4 PTS", "detail": "Mount"},
        {"id": "t6", "video_sec": 85, "actor": "A", "call": "+4 PTS", "detail": "Back Take"},
        {"id": "t7", "video_sec": 95, "actor": "A", "call": "+1 ADV", "detail": "Rear Naked Choke attempt"},
        {"id": "t8", "video_sec": 105, "actor": "both", "call": "EXCHANGE", "detail": "Turtle scramble"},
        {"id": "t9", "video_sec": 115, "actor": "B", "call": "CONTROL", "detail": "Grip fight"},
    ]
    graph = build_match_transition_graph(events, match_id="full_flow")
    types = [e.transition_type for e in graph.edges]
    assert types == [
        "takedown",
        "escape",
        "pass",
        "knee_on_belly",
        "mount_advance",
        "back_take",
        "submission",
        "control",
        "control",
    ]
    assert "takedown" in graph.edges[0].narrative.lower()
    assert "passed" in graph.edges[2].narrative.lower()
    assert "established" in graph.edges[3].narrative.lower()
    assert "advanced" in graph.edges[4].narrative.lower()
    assert "took" in graph.edges[5].narrative.lower()
    assert "transitioned" in graph.edges[7].narrative.lower()
    assert "Grip fight" in graph.edges[8].narrative


def test_extract_curriculum_transition_for_all_lesson_shapes() -> None:
    pass_lesson = extract_curriculum_transition(
        "CTA (Closed Guard): OPENING THE CLOSED GUARD AND PASSING FROM HALF GUARD",
        position="closed_guard",
    )
    assert pass_lesson["from_state"] == "closed_guard"
    assert pass_lesson["to_state"] == "side_control"
    assert pass_lesson["actor_role"] == "top"
    assert pass_lesson["transition_type"] == "pass"

    sweep_lesson = extract_curriculum_transition("CTA (Closed Guard): PENDULUM SWEEP", position="closed_guard")
    assert sweep_lesson["transition_type"] == "sweep"
    assert sweep_lesson["actor_role"] == "bottom"

    pull_sweep = extract_curriculum_transition("CTA (Closed Guard): DOUBLE ANKLE SWEEP FROM GUARD PULL")
    assert pull_sweep["from_state"] == "standing"
    assert pull_sweep["transition_type"] == "sweep"

    sub_lesson = extract_curriculum_transition("Armbar from Mount", position="mount")
    assert sub_lesson["transition_type"] == "submission"
    assert sub_lesson["actor_role"] == "top"

    esc_lesson = extract_curriculum_transition("Mount Escape Bridge and Roll", position="mount")
    assert esc_lesson["transition_type"] == "escape"
    assert esc_lesson["to_state"] == "open_guard"

    back_lesson = extract_curriculum_transition("Taking the Back from Turtle", position="turtle")
    assert back_lesson["transition_type"] == "back_take"
    assert back_lesson["to_state"] == "back_control"

    td_lesson = extract_curriculum_transition("Single Leg Takedown", position="standing")
    assert td_lesson["transition_type"] == "takedown"

    gp_lesson = extract_curriculum_transition("Guard Pull to De La Riva", position="standing")
    assert gp_lesson["transition_type"] == "guard_pull"
    assert gp_lesson["to_state"] == "de_la_riva"

    # Transcript-only fallbacks
    assert extract_curriculum_transition("Fundamentals 1", text="Opening and passing the knee shield")["transition_type"] == "pass"
    assert extract_curriculum_transition("Fundamentals 2", text="Execute a clean scissor sweep")["transition_type"] == "sweep"
    assert extract_curriculum_transition("Fundamentals 3", text="Finish with cross choke submission")["transition_type"] == "submission"
    assert extract_curriculum_transition("Fundamentals 4", text="Shrimp escape and framing recovery")["transition_type"] == "escape"


def test_transition_matcher_scoring_and_foul_gating() -> None:
    pass_lesson = extract_curriculum_transition("CTA (Closed Guard): OPENING THE CLOSED GUARD AND PASSING FROM HALF GUARD")
    sweep_lesson = extract_curriculum_transition("CTA (Closed Guard): PENDULUM SWEEP")
    foul_lesson = extract_curriculum_transition("CTA (Closed Guard): Breaking Cuff Grips and Penalty Avoidance")
    open_guard_sweep = extract_curriculum_transition("Open Guard Tripod Sweep", position="open_guard")

    top_pass_moment = StateTransition(
        event_id="p1",
        actor="B",
        actor_role="top",
        from_state="closed_guard",
        to_state="side_control",
        transition_type="pass",
        detail="Guard Pass",
        call="+3 PTS",
    )
    assert score_transition_match(top_pass_moment, pass_lesson, lexical_score=0.5) > score_transition_match(
        top_pass_moment, sweep_lesson, lexical_score=0.5
    )

    bottom_sweep_moment = StateTransition(
        event_id="s1",
        actor="A",
        actor_role="bottom",
        from_state="closed_guard",
        to_state="mount",
        transition_type="sweep",
        detail="Pendulum Sweep",
        call="+2 PTS",
    )
    assert score_transition_match(bottom_sweep_moment, sweep_lesson, lexical_score=0.5) > score_transition_match(
        bottom_sweep_moment, pass_lesson, lexical_score=0.5
    )
    # Guard-to-guard partial credit
    assert score_transition_match(bottom_sweep_moment, open_guard_sweep, lexical_score=0.4) > 0.4

    # Guard pull into closed guard links to closed guard sweep
    gp_moment = StateTransition(
        event_id="gp1",
        actor="A",
        actor_role="bottom",
        from_state="standing",
        to_state="closed_guard",
        transition_type="guard_pull",
        detail="Closed Guard",
        call="GUARD PULL",
    )
    assert score_transition_match(gp_moment, sweep_lesson, lexical_score=0.4) > 0.6

    # Pass/escape partial credit
    esc_lesson = extract_curriculum_transition("Closed Guard Retention Escape", position="closed_guard")
    assert score_transition_match(top_pass_moment, esc_lesson, lexical_score=0.3) > 0.2

    # Pure Cuff Grip penalty gates out Pendulum Sweep, allows grip-breaking lesson
    foul_moment = StateTransition(
        event_id="f1",
        actor="B",
        actor_role="top",
        from_state="closed_guard",
        to_state="closed_guard",
        transition_type="grip_foul",
        is_foul=True,
        detail="Cuff Grip",
        call="+1 PEN",
    )
    assert score_transition_match(foul_moment, sweep_lesson, lexical_score=1.0) < MIN_FOUL_MATCH_SCORE
    assert score_transition_match(foul_moment, foul_lesson, lexical_score=0.6) >= MIN_FOUL_MATCH_SCORE

    q = build_transition_search_query(bottom_sweep_moment)
    assert "Closed Guard" in q
    assert "sweep" in q
    assert "Mount" in q


def test_resolve_cta_info_ranks_by_transition_and_gates_fouls(tmp_path: Path, monkeypatch) -> None:
    cfg = Settings(runtime_dir=tmp_path)
    _CTA_INFO_CACHE.clear()

    fake_hits = [
        SimpleNamespace(
            title="CTA (Closed Guard): PENDULUM SWEEP",
            text="Sweep from bottom closed guard to mount.",
            position="closed_guard",
            tags=["sweep"],
            source_url="/api/academies/cta/videos/pendulum.mp4",
            timestamp_sec=12,
            score=5.0,
            metadata={"coaching_cue": "Cross the elbow past the hip line."},
        ),
        SimpleNamespace(
            title="CTA (Closed Guard): OPENING THE CLOSED GUARD AND PASSING FROM HALF GUARD",
            text="Posture up, open closed guard, and pass to side control.",
            position="closed_guard",
            tags=["pass"],
            source_url="/api/academies/cta/videos/open_pass.mp4",
            timestamp_sec=30,
            score=3.0,
            metadata={"coaching_cue": "Control hips and posture before opening."},
        ),
    ]
    monkeypatch.setattr(
        "rollmetrics.knowledge.academies.search_academy_references",
        lambda *_args, **_kwargs: list(fake_hits),
    )

    # Top player passing -> transition matcher overrides higher lexical score of Pendulum Sweep
    pass_t = StateTransition(
        event_id="e-pass",
        actor="B",
        actor_role="top",
        from_state="closed_guard",
        to_state="side_control",
        transition_type="pass",
        detail="Guard Pass",
        call="+3 PTS",
    )
    info = _resolve_cta_info("", "Guard Pass", cfg, academy_id="cta", allow_private_cta=True, transition=pass_t)
    assert info is not None
    assert "OPENING THE CLOSED GUARD" in info["title"]
    assert info["transition_match"]["transition_type"] == "pass"

    # Cached lookup hits _CTA_INFO_CACHE
    info_cached = _resolve_cta_info("", "Guard Pass", cfg, academy_id="cta", allow_private_cta=True, transition=pass_t)
    assert info_cached == info

    # Pure foul -> gated out, returns None instead of Pendulum Sweep
    foul_t = StateTransition(
        event_id="e-foul",
        actor="B",
        actor_role="top",
        from_state="closed_guard",
        to_state="closed_guard",
        transition_type="grip_foul",
        is_foul=True,
        detail="Cuff Grip",
        call="+1 PEN",
    )
    assert _resolve_cta_info("", "Cuff Grip", cfg, academy_id="cta", allow_private_cta=True, transition=foul_t) is None
    assert _resolve_cta_info("", "Cuff Grip", cfg, academy_id="cta", allow_private_cta=True, transition=foul_t) is None
