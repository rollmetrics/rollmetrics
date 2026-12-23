"""Tests for longitudinal Athlete Profiles aggregation and /api/athletes routes."""

from __future__ import annotations

from fastapi.testclient import TestClient
from rollmetrics.athletes import (
    build_athlete_profiles,
    get_athlete_profile,
    normalize_athlete_slug,
)
from rollmetrics.main import create_app


def _sample_matches() -> list[dict]:
    return [
        {
            "id": "match_1",
            "title": "Caio Terra vs. Bruno Malfacine",
            "belt_label": "Black Belt Adult Gi",
            "ruleset": "ibjjf_v6",
            "created_at": "2026-01-10T12:00:00Z",
            "athlete_a": {"name": "Caio Terra", "avatar_url": "/avatars/caio.jpg"},
            "athlete_b": {"name": "Bruno Malfacine"},
            "final_score": {
                "A": {"points": 6, "advantages": 1, "penalties": 0},
                "B": {"points": 2, "advantages": 0, "penalties": 1},
            },
            "position_summary": {
                "total_duration_sec": 100.0,
                "top_control_pct_a": 65.0,
                "top_control_pct_b": 35.0,
                "time_shares": [
                    {"state": "mount", "duration_sec": 60.0},
                    {"state": "standing", "duration_sec": 40.0},
                ],
            },
            "events": [
                {"actor": "A", "call": "+2 PTS", "detail": "Takedown"},
                {"actor": "A", "call": "+4 PTS", "detail": "Mount control"},
                {"actor": "B", "call": "+2 PTS", "detail": "Sweep"},
            ],
        },
        {
            "id": "match_2",
            "title": "Caio Terra vs. Vitor Paschoal",
            "belt_label": "Black Belt Adult Gi",
            "ruleset": "ibjjf_v6",
            "created_at": "2026-02-15T12:00:00Z",
            "athlete_a": {"name": "Vitor Paschoal"},
            "athlete_b": {"name": "Caio Terra"},
            "events": [
                {
                    "actor": "B",
                    "call": "+2 PTS",
                    "detail": "Sweep from De La Riva",
                    "score_a": {"points": 0, "advantages": 0, "penalties": 0},
                    "score_b": {"points": 2, "advantages": 1, "penalties": 0},
                },
                {
                    "actor": "B",
                    "call": "SUB",
                    "detail": "Bow-and-Arrow Choke",
                    "score_a": {"points": 0, "advantages": 0, "penalties": 0},
                    "score_b": {"points": 2, "advantages": 1, "penalties": 0},
                },
            ],
            "position_summary": {
                "total_duration_sec": 50.0,
                "top_control_pct_a": 20.0,
                "top_control_pct_b": 80.0,
                "time_shares": [
                    {"state": "back_control", "duration_sec": 50.0},
                ],
            },
        },
        {
            "id": "match_draw",
            "title": "Draw Match",
            "athlete_a": {"name": "Alex Silva"},
            "athlete_b": {"name": "Opponent"},
            "final_score": {
                "A": {"points": 2, "advantages": 0, "penalties": 0},
                "B": {"points": 2, "advantages": 0, "penalties": 0},
            },
            "events": [
                {"actor": "A", "call": "+3 PTS", "detail": "Guard pass"},
                {"actor": "A", "call": "+2 PTS", "detail": "Knee on belly"},
                {"actor": "A", "call": "+4 PTS", "detail": "Back control"},
                {"actor": "A", "call": "+1 ADV", "detail": "Near pass"},
                {"actor": "A", "call": "+2 PTS", "detail": "Other exchange"},
            ],
        },
    ]


def test_normalize_slug_and_build_athlete_profiles() -> None:
    assert normalize_athlete_slug("  Caio Terra! ") == "caio-terra"
    assert normalize_athlete_slug("   ") == "athlete"

    profiles = build_athlete_profiles(_sample_matches())
    assert profiles[0]["slug"] == "caio-terra"
    caio = profiles[0]
    assert caio["match_count"] == 2
    assert caio["wins"] == 2
    assert caio["losses"] == 0
    assert caio["submissions_won"] == 1
    assert caio["points_scored"] == 8
    assert caio["points_conceded"] == 2
    assert caio["advantages_scored"] == 2
    assert caio["top_control_pct"] == 70.0
    assert caio["avatar_url"] == "/avatars/caio.jpg"
    assert len(caio["recent_matches"]) == 2
    pos_states = {p["state"]: p["pct"] for p in caio["position_time_shares"]}
    assert pos_states["mount"] == 40.0
    assert pos_states["back_control"] == 33.3
    assert pos_states["standing"] == 26.7

    vitor = get_athlete_profile(_sample_matches(), "Vitor Paschoal")
    assert vitor is not None
    assert vitor["losses"] == 1
    assert vitor["submissions_lost"] == 1

    alex = get_athlete_profile(_sample_matches(), "alex-silva")
    assert alex is not None
    assert alex["draws"] == 1
    tech_labels = {t["label"] for t in alex["scoring_breakdown"]}
    assert {"Guard Pass", "Knee on Belly", "Back Control", "Advantage", "Scoring Exchange"}.issubset(
        tech_labels
    )

    # Generic placeholder names like "Opponent" are filtered out
    assert get_athlete_profile(_sample_matches(), "opponent") is None


def test_athletes_api_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    res = client.get("/api/athletes")
    assert res.status_code == 200
    data = res.json()
    assert "athletes" in data
    assert isinstance(data["athletes"], list)

    if data["athletes"]:
        slug = data["athletes"][0]["slug"]
        single = client.get(f"/api/athletes/{slug}")
        assert single.status_code == 200
        assert single.json()["athlete"]["slug"] == slug

    missing = client.get("/api/athletes/does-not-exist-xyz-999")
    assert missing.status_code == 404
