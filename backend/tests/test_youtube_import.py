"""Tests for native YouTube URL analysis, clean error handling, and match metadata updates."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from urllib.error import URLError

import pytest
from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.main import create_app
from rollmetrics.providers.gemini_cloud import GeminiCloudProvider
from rollmetrics.rules.schema import AthleteId, EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.video.analyzer import MatchAnalyzer
from rollmetrics.video.ingest import (
    canonical_youtube_url,
    extract_youtube_video_id,
    fetch_youtube_oembed,
)


@pytest.mark.parametrize(
    ("raw_url", "expected_id"),
    [
        ("https://youtu.be/R8atiz8c5qI?si=adJxs2PUABDEAk8b", "R8atiz8c5qI"),
        ("https://www.youtube.com/watch?v=R8atiz8c5qI&t=12s", "R8atiz8c5qI"),
        ("https://youtube.com/shorts/R8atiz8c5qI", "R8atiz8c5qI"),
        ("https://www.youtube.com/live/R8atiz8c5qI?feature=share", "R8atiz8c5qI"),
        ("https://drive.google.com/file/d/abc123/view", None),
        ("/tmp/local_match.mp4", None),
    ],
)
def test_youtube_url_extraction(raw_url: str, expected_id: str | None) -> None:
    assert extract_youtube_video_id(raw_url) == expected_id
    expected_canonical = f"https://www.youtube.com/watch?v={expected_id}" if expected_id else None
    assert canonical_youtube_url(raw_url) == expected_canonical


def test_fetch_youtube_oembed_success_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert fetch_youtube_oembed("not-a-youtube-url") == {}

    class _FakeResp:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"title": "May 6, 2019", "author_name": "Alex"}).encode("utf-8")

    monkeypatch.setattr("rollmetrics.video.ingest.urlopen", lambda *_a, **_kw: _FakeResp())
    ok = fetch_youtube_oembed("https://youtu.be/R8atiz8c5qI")
    assert ok["title"] == "May 6, 2019"
    assert ok["thumbnail_url"] == "https://i.ytimg.com/vi/R8atiz8c5qI/hqdefault.jpg"

    def _fail(*_a: Any, **_kw: Any) -> Any:
        raise URLError("offline")

    monkeypatch.setattr("rollmetrics.video.ingest.urlopen", _fail)
    fb = fetch_youtube_oembed("https://youtu.be/R8atiz8c5qI")
    assert fb == {"thumbnail_url": "https://i.ytimg.com/vi/R8atiz8c5qI/hqdefault.jpg"}


@pytest.mark.asyncio
async def test_gemini_cloud_analyze_youtube_url_direct_and_adjudicator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_inputs: list[Any] = []

    class FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            captured_inputs.append(kwargs)
            return SimpleNamespace(
                output_text=(
                    '{"summary":"No-gi sparring roll","events":['
                    '{"timestamp_sec":12.5,"actor":"A","kind":"takedown","hold_duration_sec":2.8,'
                    '"in_bounds":true,"confidence":0.55,"summary":"Single leg takedown"}'
                    '],"coaching_notes":[]}'
                ),
                usage={"total_input_tokens": 1200, "total_output_tokens": 140},
            )

    fake_client = SimpleNamespace(interactions=FakeInteractions())
    provider = GeminiCloudProvider(
        settings=Settings(gemini_api_key="test-key", tracker_model="gemini-4-neon"),
        client=fake_client,
    )

    async def _fake_adjudicate(**_kw: Any) -> dict[str, Any]:
        return {
            "model_used": "gemini-4-neon",
            "latency_ms": 110.0,
            "input_tokens": 300,
            "output_tokens": 50,
            "telemetry": {"service_tier": "flex", "flex_fallback": True, "estimated_cost_usd": 0.001},
            "rulings": [
                "ignore-non-dict",
                {
                    "event_index": 0,
                    "confirmed_kind": "takedown",
                    "hold_duration_sec": 3.4,
                    "in_bounds": True,
                    "technique_slug": "single_leg",
                    "confidence": 0.91,
                    "ruling_note": "Confirmed 3.4s takedown control",
                },
            ],
            "cta_synthesis": [{"headline": "Finish single leg with head inside"}],
        }

    monkeypatch.setattr(provider, "adjudicate_dispute_or_synthesize", _fake_adjudicate)
    res = await provider.analyze_youtube_url(
        "https://www.youtube.com/watch?v=R8atiz8c5qI",
        division=MatchDivisionConfig(),
    )
    assert len(res.events) == 1
    assert res.events[0].kind == EventKind.TAKEDOWN
    assert res.events[0].hold_duration_sec == 3.4
    assert res.events[0].technique_slug == "single_leg"
    assert res.telemetry["sliding_window_mode"] == "youtube_direct"
    assert len(res.coaching_notes) == 1
    assert captured_inputs[0]["input"][0] == {
        "type": "video",
        "uri": "https://www.youtube.com/watch?v=R8atiz8c5qI",
    }


@pytest.mark.asyncio
async def test_analyzer_routes_cloud_youtube_without_ytdlp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ingest_video_source/yt-dlp should not run for cloud YouTube URLs")

    monkeypatch.setattr("rollmetrics.video.analyzer.ingest_video_source", _boom)
    monkeypatch.setattr(
        "rollmetrics.video.analyzer.fetch_youtube_oembed",
        lambda _url: {
            "title": "May 6, 2019",
            "author_name": "Alex Rivera",
            "thumbnail_url": "https://i.ytimg.com/vi/R8atiz8c5qI/hqdefault.jpg",
        },
    )

    class FakeCloudProvider:
        async def analyze_youtube_url(
            self, youtube_url: str, division: MatchDivisionConfig
        ) -> Any:
            assert youtube_url == "https://www.youtube.com/watch?v=R8atiz8c5qI"
            return SimpleNamespace(
                events=[
                    RawObservedEvent(
                        timestamp_sec=18.0,
                        actor=AthleteId.ATHLETE_A,
                        kind=EventKind.GUARD_PASS,
                        hold_duration_sec=3.5,
                        in_bounds=True,
                        confidence=0.95,
                        summary="Knee cut pass",
                    )
                ],
                coaching_notes=[],
                dispute_rulings=[],
                model_used="gemini-4-neon",
                model_id="gemini-4-neon",
                adjudicator_model_used="",
                summary="Direct YouTube analysis",
                latency_ms=420.0,
                input_tokens=1000,
                output_tokens=100,
                telemetry={"sliding_window_mode": "youtube_direct"},
            )

    monkeypatch.setattr("rollmetrics.video.analyzer.get_vision_provider", lambda **_kw: FakeCloudProvider())
    cfg = Settings(runtime_dir=tmp_path, profile="cloud", gemini_api_key="test-key")
    analyzer = MatchAnalyzer(settings=cfg)
    res = await analyzer.analyze_video(
        "https://youtu.be/R8atiz8c5qI?si=adJxs2PUABDEAk8b",
        division=MatchDivisionConfig(),
        profile="cloud",
    )
    assert res["source_meta"]["youtube_url"] == "https://www.youtube.com/watch?v=R8atiz8c5qI"
    assert res["source_meta"]["youtube_title"] == "May 6, 2019"
    assert len(res["timeline"]) == 1


def test_analyze_url_persists_youtube_match_and_patch_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(
        runtime_dir=tmp_path,
        environment="local",
        profile="cloud",
        gemini_api_key="test-key",
        allow_local_dev_bypass=True,
    )
    app = create_app(settings=cfg)

    async def _fake_analyze_video(
        self: Any,
        source: Any,
        division: Any,
        profile: Any = None,
        sample_fps: float = 0.5,
        use_agentic_loop: bool = True,
    ) -> dict[str, Any]:
        return {
            "snapshot": {
                "division": division.model_dump(mode="json"),
                "timeline": [],
                "winner": "A",
                "win_method": "points",
            },
            "source_meta": {
                "youtube_url": "https://www.youtube.com/watch?v=R8atiz8c5qI",
                "youtube_title": "May 6, 2019",
                "poster_url": "https://i.ytimg.com/vi/R8atiz8c5qI/hqdefault.jpg",
                "video_path": "",
            },
        }

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze_video)
    client = TestClient(app)

    resp = client.post(
        "/api/analyze/url",
        json={
            "url": "https://youtu.be/R8atiz8c5qI?si=adJxs2PUABDEAk8b",
            "profile": "cloud",
            "uniform": "nogi",
            "belt": "purple",
            "ruleset": "adcc",
            "athlete_a_name": "Alex",
            "athlete_b_name": "Alex",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["video_url"] == "https://www.youtube.com/watch?v=R8atiz8c5qI"
    assert body["match"]["title"] == "May 6, 2019"
    match_id = body["match"]["id"]

    # Invalid ID and missing ID errors on PATCH
    assert client.patch("/api/matches/..bad", json={"title": "x"}).status_code == 400
    assert client.patch("/api/matches/nonexistent_id", json={"title": "x"}).status_code == 404

    patch_resp = client.patch(
        f"/api/matches/{match_id}",
        json={
            "title": "No-Gi Roll vs Alex",
            "bucket": "film_study",
            "uniform": "nogi",
            "belt": "purple",
            "ruleset": "adcc",
            "athlete_a_name": "Alex",
            "athlete_b_name": "Alex",
            "athlete_a_gi": "black",
            "athlete_b_gi": "white",
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()["match"]
    assert updated["title"] == "No-Gi Roll vs Alex"
    assert updated["bucket"] == "film_study"
    assert updated["ruleset"] == "adcc"
    assert updated["belt_label"] == "Purple Belt · No-Gi"
    assert updated["athlete_a"]["name"] == "Alex"
    assert updated["athlete_b"]["name"] == "Alex"


def test_analyze_url_errors_return_400_and_422_not_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(
        runtime_dir=tmp_path,
        environment="local",
        profile="local",
        allow_local_dev_bypass=True,
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    async def _raise_val(self: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("Invalid video URL")

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _raise_val)
    r400 = client.post("/api/analyze/url", json={"url": "https://example.com/bad", "profile": "local"})
    assert r400.status_code == 400

    async def _raise_bot(self: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("yt-dlp download failed: ERROR: Sign in to confirm you're not a bot.")

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _raise_bot)
    r422_bot = client.post(
        "/api/analyze/url",
        json={"url": "https://youtu.be/R8atiz8c5qI?si=adJxs2PUABDEAk8b", "profile": "local"},
    )
    assert r422_bot.status_code == 422
    assert "YouTube blocked direct download" in r422_bot.json()["detail"]

    async def _raise_other(self: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("yt-dlp network timeout")

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _raise_other)
    r422_other = client.post(
        "/api/analyze/url",
        json={"url": "https://example.com/clip.mp4", "profile": "local"},
    )
    assert r422_other.status_code == 422
    assert "Could not import video from URL" in r422_other.json()["detail"]
    assert isinstance(io.BytesIO(b""), io.BytesIO)


def test_upload_complete_metadata_overrides_and_patch_forbidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rollmetrics.auth import require_user
    from rollmetrics.storage import RuntimeStateStore

    cfg = Settings(
        runtime_dir=tmp_path,
        environment="local",
        profile="local",
        allow_local_dev_bypass=True,
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    # Seed a local-only match JSON owned by another user to cover fallback load + 403
    matches_dir = tmp_path / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    other_match = {
        "id": "other_user_match",
        "title": "Other",
        "owner_email": "someone_else@example.com",
        "belt": "white",
        "belt_label": "White Belt · Gi",
        "athlete_a": {"name": "A", "belt": "white", "gi": "white"},
        "athlete_b": {"name": "B", "belt": "white", "gi": "blue"},
    }
    (matches_dir / "other_user_match.json").write_text(json.dumps(other_match), encoding="utf-8")
    app.dependency_overrides[require_user] = lambda: {
        "email": "not_owner@example.com",
        "name": "Not Owner",
        "is_admin": False,
        "is_owner": False,
    }
    assert client.patch("/api/matches/other_user_match", json={"title": "Hijack"}).status_code == 403
    app.dependency_overrides.clear()

    # Exercise UploadCompleteRequest metadata overrides
    init_resp = client.post(
        "/api/uploads/init",
        json={
            "filename": "roll.mp4",
            "content_type": "video/mp4",
            "size_bytes": 100,
            "bucket": "my_matches",
            "uniform": "gi",
            "belt": "white",
            "athlete_a_name": "A",
            "athlete_b_name": "B",
        },
    )
    assert init_resp.status_code == 200
    upload_id = init_resp.json()["upload_id"]
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    (tmp_path / "uploads" / f"{upload_id}.mp4").write_bytes(b"fake-mp4")

    async def _fake_analyze(self: Any, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "snapshot": {"division": MatchDivisionConfig().model_dump(mode="json"), "timeline": []},
            "source_meta": {},
        }

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze)
    monkeypatch.setattr("rollmetrics.main._normalize_uploaded_video_720p", lambda p, *_a, **_kw: p)
    comp = client.post(
        "/api/uploads/complete",
        json={
            "upload_id": upload_id,
            "profile": "local",
            "title": "Edited While Uploading",
            "bucket": "film_study",
            "uniform": "nogi",
            "belt": "brown",
            "ruleset": "adcc",
            "athlete_a_name": "Alex",
            "athlete_b_name": "Partner",
            "athlete_a_gi": "black",
            "athlete_b_gi": "white",
        },
    )
    assert comp.status_code == 200
    stored = RuntimeStateStore(cfg).get_record("uploads_meta", upload_id)
    assert stored is not None
    assert stored["title"] == "Edited While Uploading"
    assert stored["uniform"] == "nogi"
    assert stored["belt"] == "brown"
    assert stored["ruleset"] == "adcc"
    assert stored["athlete_a_name"] == "Alex"
    assert stored["athlete_b_name"] == "Partner"

