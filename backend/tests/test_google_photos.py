"""Tests for Google Photos Picker API client and FastAPI upload endpoints."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Self

import httpx
import pytest
from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.main import create_app
from rollmetrics.rules.schema import MatchDivisionConfig
from rollmetrics.video import google_photos as gp_mod
from rollmetrics.video.analyzer import MatchAnalyzer


def test_google_photos_url_and_session_validation() -> None:
    assert gp_mod.is_valid_google_photos_base_url("https://lh3.googleusercontent.com/lr/abc123") is True
    assert gp_mod.is_valid_google_photos_base_url("https://googleusercontent.com/item") is True
    assert gp_mod.is_valid_google_photos_base_url("http://lh3.googleusercontent.com/lr/abc123") is False
    assert gp_mod.is_valid_google_photos_base_url("https://evil.example.com/abc") is False
    assert gp_mod.is_valid_google_photos_base_url("not a url") is False

    assert gp_mod.validate_picker_session_id("sess_1234-abc:def") == "sess_1234-abc:def"
    with pytest.raises(ValueError, match="Invalid Google Photos picker session ID"):
        gp_mod.validate_picker_session_id("../bad")


@pytest.mark.asyncio
async def test_google_photos_client_session_poll_and_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeResp:
        def __init__(self, payload: dict[str, Any] | None = None, chunks: list[bytes] | None = None) -> None:
            self._payload = payload or {}
            self._chunks = chunks or []

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._payload

        async def aiter_bytes(self, chunk_size: int = 1024):
            for ch in self._chunks:
                yield ch

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

    class _FakeAsyncClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        async def post(self, url: str, **_kw: Any) -> _FakeResp:
            assert url.endswith("/sessions")
            return _FakeResp(
                {
                    "id": "gp_sess_1",
                    "pickerUri": "https://photospicker.google.com/s/gp_sess_1",
                    "pollingConfig": {"pollInterval": "3s"},
                    "expireTime": "2026-12-05T00:00:00Z",
                    "mediaItemsSet": False,
                }
            )

        async def get(self, url: str, **_kw: Any) -> _FakeResp:
            if "/mediaItems" in url:
                return _FakeResp(
                    {
                        "mediaItems": [
                            {
                                "id": "item_vid_1",
                                "type": "VIDEO",
                                "mediaFile": {
                                    "filename": "tourney_roll.mov",
                                    "mimeType": "video/quicktime",
                                    "baseUrl": "https://lh3.googleusercontent.com/lr/vid123",
                                },
                            }
                        ]
                    }
                )
            return _FakeResp({"id": "gp_sess_1", "mediaItemsSet": True})

        def stream(self, _method: str, url: str, **_kw: Any) -> _FakeResp:
            assert url.endswith("=dv")
            if "empty" in url:
                return _FakeResp(chunks=[])
            if "huge" in url:
                return _FakeResp(chunks=[b"x" * 200])
            return _FakeResp(chunks=[b"fake-video-", b"bytes"])

    monkeypatch.setattr(gp_mod.httpx, "AsyncClient", _FakeAsyncClient)

    with pytest.raises(ValueError, match="Missing Google Photos access token"):
        await gp_mod.create_picker_session("")
    with pytest.raises(ValueError, match="Missing Google Photos access token"):
        await gp_mod.poll_picker_session("", "gp_sess_1")
    with pytest.raises(ValueError, match="Missing Google Photos access token"):
        await gp_mod.download_google_photos_video("", "https://lh3.googleusercontent.com/x", tmp_path / "a.mp4")
    with pytest.raises(ValueError, match="Invalid Google Photos media URL"):
        await gp_mod.download_google_photos_video("tok", "https://evil.example.com/x", tmp_path / "a.mp4")

    sess = await gp_mod.create_picker_session("tok_abc1234567")
    assert sess["session_id"] == "gp_sess_1"
    assert sess["picker_uri"] == "https://photospicker.google.com/s/gp_sess_1"

    polled = await gp_mod.poll_picker_session("tok_abc1234567", "gp_sess_1")
    assert polled["media_items_set"] is True
    assert polled["item"]["filename"] == "tourney_roll.mov"
    assert polled["item"]["base_url"] == "https://lh3.googleusercontent.com/lr/vid123"

    out = tmp_path / "video.mp4"
    written = await gp_mod.download_google_photos_video(
        "tok_abc1234567",
        "https://lh3.googleusercontent.com/lr/vid123",
        out,
    )
    assert written == len(b"fake-video-bytes")
    assert out.read_bytes() == b"fake-video-bytes"

    with pytest.raises(ValueError, match="empty video stream"):
        await gp_mod.download_google_photos_video(
            "tok_abc1234567",
            "https://lh3.googleusercontent.com/lr/empty",
            tmp_path / "empty.mp4",
        )
    with pytest.raises(ValueError, match="exceeds maximum"):
        await gp_mod.download_google_photos_video(
            "tok_abc1234567",
            "https://lh3.googleusercontent.com/lr/huge",
            tmp_path / "huge.mp4",
            max_bytes=50,
        )


def test_google_photos_fastapi_endpoints_session_poll_and_async_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(environment="local", runtime_dir=tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    async def _fake_create(_tok: str) -> dict[str, Any]:
        return {
            "session_id": "gp_sess_api_1",
            "picker_uri": "https://photospicker.google.com/s/gp_sess_api_1",
            "polling_config": {},
            "expire_time": "",
            "media_items_set": False,
        }

    async def _fake_poll(_tok: str, sid: str) -> dict[str, Any]:
        return {
            "session_id": sid,
            "media_items_set": True,
            "item": {
                "id": "it1",
                "type": "VIDEO",
                "filename": "mat2_final.mov",
                "mime_type": "video/quicktime",
                "base_url": "https://lh3.googleusercontent.com/lr/mat2",
            },
        }

    async def _fake_download(_tok: str, _url: str, dest: Path, **_kw: Any) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-mp4-content")
        return 16

    async def _fake_analyze(self: Any, *_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "snapshot": {"division": MatchDivisionConfig().model_dump(mode="json"), "timeline": []},
            "source_meta": {},
        }

    monkeypatch.setattr(gp_mod, "create_picker_session", _fake_create)
    monkeypatch.setattr(gp_mod, "poll_picker_session", _fake_poll)
    monkeypatch.setattr(gp_mod, "download_google_photos_video", _fake_download)
    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze)
    monkeypatch.setattr("rollmetrics.main._normalize_uploaded_video_720p", lambda p, *_a, **_kw: p)

    # 1. Create picker session
    r_sess = client.post("/api/uploads/google-photos/session", json={"access_token": "tok_1234567890"})
    assert r_sess.status_code == 200
    assert r_sess.json()["session_id"] == "gp_sess_api_1"

    # 2. Poll picker session (missing header -> 400, valid header -> 200)
    assert client.get("/api/uploads/google-photos/session/gp_sess_api_1").status_code == 400
    r_poll = client.get(
        "/api/uploads/google-photos/session/gp_sess_api_1",
        headers={"X-Google-Photos-Token": "tok_1234567890"},
    )
    assert r_poll.status_code == 200
    assert r_poll.json()["item"]["filename"] == "mat2_final.mov"

    # 3. Invalid base_url -> 400
    r_bad = client.post(
        "/api/uploads/google-photos/import",
        json={
            "access_token": "tok_1234567890",
            "base_url": "https://evil.example.com/video.mp4",
        },
    )
    assert r_bad.status_code == 400

    # 4. Async import -> poll job -> completed match
    r_imp = client.post(
        "/api/uploads/google-photos/import",
        json={
            "access_token": "tok_1234567890",
            "base_url": "https://lh3.googleusercontent.com/lr/mat2",
            "filename": "mat2_final.mov",
            "bucket": "my_matches",
            "profile": "local",
            "async_mode": True,
        },
    )
    assert r_imp.status_code == 200
    job_id = r_imp.json()["job_id"]
    assert job_id.startswith("gp_")

    job_body: dict[str, Any] = r_imp.json()
    for _ in range(40):
        poll = client.get(f"/api/uploads/jobs/{job_id}")
        job_body = poll.json()
        if job_body["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert job_body["status"] == "completed"
    assert job_body["match"] is not None
    assert job_body["match"]["title"] == "mat2_final"

    # 5. Sync import + upstream HTTP error handling
    r_sync = client.post(
        "/api/uploads/google-photos/import",
        json={
            "access_token": "tok_1234567890",
            "base_url": "https://lh3.googleusercontent.com/lr/mat2",
            "filename": "mat2.unknownext",
            "bucket": "film_study",
            "profile": "local",
            "async_mode": False,
        },
    )
    assert r_sync.status_code == 200
    assert r_sync.json()["match"]["bucket"] == "film_study"

    async def _http_err(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise httpx.HTTPError("boom")

    monkeypatch.setattr(gp_mod, "create_picker_session", _http_err)
    assert client.post("/api/uploads/google-photos/session", json={"access_token": "tok_1234567890"}).status_code == 502
    monkeypatch.setattr(gp_mod, "poll_picker_session", _http_err)
    assert (
        client.get(
            "/api/uploads/google-photos/session/gp_sess_api_1",
            headers={"X-Google-Photos-Token": "tok_1234567890"},
        ).status_code
        == 502
    )
