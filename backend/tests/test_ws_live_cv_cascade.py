"""Tests for /ws/live streaming CV cascade (cv_step) WebSocket integration."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.main import _FallbackLiveSession, create_app


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        environment="test",
        allow_local_dev_bypass=True,
        runtime_dir=tmp_path / "runtime",
    )
    return TestClient(create_app(settings))


def test_ws_live_cv_step_sequence_and_finalize(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    with client.websocket_connect("/ws/live") as ws:
        initial = ws.receive_json()
        assert initial["type"] == "hud"

        ws.send_json(
            {
                "type": "init",
                "profile": "local",
                "division": {
                    "uniform": "gi",
                    "belt": "blue",
                    "age_division": "adult",
                    "athlete_a_name": "Athlete A",
                    "athlete_b_name": "Athlete B",
                    "locked_athlete": "A",
                },
            }
        )
        init_hud = ws.receive_json()
        assert init_hud["type"] == "hud"
        assert init_hud["scoreboard"]["athlete_a"]["points"] == 0

        # Standing observation with no referee signal
        ws.send_json(
            {
                "type": "cv_step",
                "timestamp_sec": 1.0,
                "ref_signal": "NONE",
                "ref_conf": 0.1,
                "ref_arm": "right",
                "observables": {
                    "both_upright": True,
                    "both_seated": False,
                    "top_athlete": "none",
                    "facing_same_dir": False,
                    "bottom_turtled": False,
                    "submission_locked": False,
                    "stalling_side": "none",
                },
            }
        )
        standing_hud = ws.receive_json()
        assert standing_hud["type"] == "hud"
        assert standing_hud["model_id"] == "streaming_cv_cascade"
        assert isinstance(standing_hud["latency_ms"], (int, float))
        assert standing_hud["latency_ms"] >= 0.0
        assert standing_hud["scoreboard"]["athlete_a"]["points"] == 0

        # Ground transition + sweep 2_PTS for athlete A (right arm)
        ws.send_json(
            {
                "type": "cv_step",
                "timestamp_sec": 5.0,
                "ref_signal": "2_PTS",
                "ref_conf": 0.80,
                "ref_arm": "right",
                "observables": {
                    "both_upright": False,
                    "both_seated": False,
                    "top_athlete": "athlete_b",
                    "facing_same_dir": False,
                    "bottom_turtled": False,
                    "submission_locked": False,
                    "stalling_side": "none",
                },
            }
        )
        sweep_hud = ws.receive_json()
        assert sweep_hud["type"] == "hud"
        assert sweep_hud["model_id"] == "streaming_cv_cascade"
        assert sweep_hud["latency_ms"] >= 0.0
        assert sweep_hud["scoreboard"]["athlete_a"]["points"] == 2
        assert len(sweep_hud["recent_events"]) == 1

        # Mount 4_PTS for athlete A (right arm)
        ws.send_json(
            {
                "type": "cv_step",
                "timestamp_sec": 9.0,
                "ref_signal": "4_PTS",
                "ref_conf": 0.85,
                "ref_arm": "right",
                "observables": {
                    "both_upright": False,
                    "top_athlete": "athlete_a",
                    "facing_same_dir": False,
                },
            }
        )
        mount_hud = ws.receive_json()
        assert mount_hud["model_id"] == "streaming_cv_cascade"
        assert mount_hud["latency_ms"] >= 0.0
        assert mount_hud["scoreboard"]["athlete_a"]["points"] == 6
        assert len(mount_hud["recent_events"]) == 1
        assert len(mount_hud["scoreboard"]["timeline"]) == 2

        # Penalty fist on athlete B (left arm)
        ws.send_json(
            {
                "type": "cv_step",
                "timestamp_sec": 14.0,
                "ref_signal": "PENALTY_FIST",
                "ref_conf": 0.90,
                "ref_arm": "left",
                "observables": {
                    "both_upright": False,
                    "top_athlete": "athlete_a",
                    "stalling_side": "left",
                },
            }
        )
        pen_hud = ws.receive_json()
        assert pen_hud["model_id"] == "streaming_cv_cascade"
        assert pen_hud["latency_ms"] >= 0.0
        assert pen_hud["scoreboard"]["athlete_b"]["penalties"] == 1

        ws.send_json({"type": "finalize"})
        final_hud = ws.receive_json()
        assert final_hud["type"] == "hud"
        assert final_hud["scoreboard"]["athlete_a"]["points"] == 6
        assert final_hud["scoreboard"]["athlete_b"]["penalties"] == 1
        assert final_hud["cv_cascade_active"] is True
        assert len(final_hud["position_segments"]) >= 1


def test_ws_live_cv_step_minimal_and_partial_defaults(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "hud"

        ws.send_json({"type": "cv_step"})
        minimal = ws.receive_json()
        assert minimal["type"] == "hud"
        assert minimal["model_id"] == "streaming_cv_cascade"
        assert isinstance(minimal["latency_ms"], (int, float))
        assert minimal["latency_ms"] >= 0.0

        ws.send_json(
            {
                "type": "cv_step",
                "timestamp_sec": 2.5,
                "observables": {"both_upright": True},
            }
        )
        partial = ws.receive_json()
        assert partial["type"] == "hud"
        assert partial["model_id"] == "streaming_cv_cascade"
        assert partial["scoreboard"]["elapsed_sec"] >= 2.5

        # Non-dict observables falls back cleanly to empty dict defaults
        ws.send_json(
            {
                "type": "cv_step",
                "timestamp_sec": 3.0,
                "observables": "invalid",
            }
        )
        bad_obs = ws.receive_json()
        assert bad_obs["type"] == "hud"
        assert bad_obs["model_id"] == "streaming_cv_cascade"


def test_ws_live_cv_step_fallback_without_cascade_method(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rollmetrics.video.live_session as live_mod

    monkeypatch.setattr(live_mod, "LiveRefereeSession", _FallbackLiveSession)
    client = _make_client(tmp_path)

    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "hud"
        ws.send_json({"type": "cv_step", "timestamp_sec": 1.0, "ref_signal": "2_PTS", "ref_conf": 0.9})
        hud = ws.receive_json()
        assert hud["type"] == "hud"
        assert hud["model_id"] == "streaming_cv_cascade"
        assert isinstance(hud["latency_ms"], (int, float))
        assert hud["latency_ms"] >= 0.0


def test_ws_live_unsupported_message_type_returns_error(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "hud"
        ws.send_json({"type": "unknown_op"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "unknown_op" in err["detail"]
