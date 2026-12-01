"""Tests for the BJJ positional state-transition graph and transition-first curriculum matcher."""

from __future__ import annotations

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
        {"id": "e1", "video_sec": 51, "actor": "A", "call": "GUARD PULL", "detail": "Closed Guard"},
        {"id": "e2", "video_sec": 67, "actor": "B", "call": "+1 PEN", "detail": "Cuff Grip"},
        {"id": "e3", "video_sec": 110, "actor": "A", "call": "+2 PTS", "detail": "Pendulum Sweep"},
        {"id": "e4", "video_sec": 160, "actor": "A", "call": "SUB", "detail": "Armbar"},
    ]
    graph = build_match_transition_graph(
        events,
        match_id="mc9_semifinal",
        athlete_a_name="Alex Rivera",
        athlete_b_name="Michael Dube",
    )

    assert graph.match_id == "mc9_semifinal"
    assert graph.nodes == ["standing", "closed_guard", "mount", "submission"]
    assert graph.narrative_summary == "Standing -> Closed Guard -> Mount -> Submission"
    assert len(graph.edges) == 4

    # Guard pull: A goes to bottom of Closed Guard
    assert graph.edges[0].from_state == "standing"
    assert graph.edges[0].to_state == "closed_guard"
    assert graph.edges[0].actor_role == "bottom"
    assert graph.edges[0].transition_type == "guard_pull"

    # Cuff Grip penalty: B is on top in Closed Guard, no positional transition
    assert graph.edges[1].from_state == "closed_guard"
    assert graph.edges[1].to_state == "closed_guard"
    assert graph.edges[1].actor_role == "top"
    assert graph.edges[1].is_foul is True
    assert graph.edges[1].transition_type == "grip_foul"

    # Sweep: A sweeps from bottom Closed Guard to Mount
    assert graph.edges[2].from_state == "closed_guard"
    assert graph.edges[2].to_state == "mount"
    assert graph.edges[2].actor_role == "bottom"
    assert graph.edges[2].transition_type == "sweep"

    # Submission finish from Mount
    assert graph.edges[3].from_state == "mount"
    assert graph.edges[3].to_state == "submission"
    assert graph.edges[3].transition_type == "submission"


def test_extract_curriculum_transition_for_cta_titles() -> None:
    pass_lesson = extract_curriculum_transition(
        "CTA (Closed Guard): OPENING THE CLOSED GUARD AND PASSING FROM HALF GUARD",
        position="closed_guard",
    )
    assert pass_lesson["from_state"] == "closed_guard"
    assert pass_lesson["to_state"] == "side_control"
    assert pass_lesson["actor_role"] == "top"
    assert pass_lesson["transition_type"] == "pass"

    sweep_lesson = extract_curriculum_transition(
        "CTA (Closed Guard): PENDULUM SWEEP",
        position="closed_guard",
    )
    assert sweep_lesson["from_state"] == "closed_guard"
    assert sweep_lesson["to_state"] == "mount"
    assert sweep_lesson["actor_role"] == "bottom"
    assert sweep_lesson["transition_type"] == "sweep"

    pull_sweep = extract_curriculum_transition(
        "CTA (Closed Guard): DOUBLE ANKLE SWEEP FROM GUARD PULL",
        position="closed_guard",
    )
    assert pull_sweep["from_state"] == "standing"
    assert pull_sweep["actor_role"] == "bottom"
    assert pull_sweep["transition_type"] == "sweep"


def test_transition_matcher_separates_top_vs_bottom_and_gates_fouls() -> None:
    pass_lesson = extract_curriculum_transition(
        "CTA (Closed Guard): OPENING THE CLOSED GUARD AND PASSING FROM HALF GUARD"
    )
    sweep_lesson = extract_curriculum_transition("CTA (Closed Guard): PENDULUM SWEEP")

    # Top player passing closed guard -> must prefer guard pass over pendulum sweep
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

    # Bottom player sweeping from closed guard -> must prefer pendulum sweep over guard pass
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

    # Pure Cuff Grip penalty -> must NOT pass the foul relevance gate for Pendulum Sweep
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

    q = build_transition_search_query(bottom_sweep_moment)
    assert "Closed Guard" in q
    assert "sweep" in q
    assert "Mount" in q
