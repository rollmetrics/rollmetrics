"""Tests for instant moment keyframe extraction, local/GCS caching, and owner isolation."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.main import (
    _extract_keyframe_jpeg,
    _gcs_get_cached_bytes,
    _gcs_put_cached_bytes,
    create_app,
)
from rollmetrics.storage import RuntimeStateStore


def _make_tiny_mp4(dest: Path) -> Path:
    env_path = f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}"
    ffmpeg = shutil.which("ffmpeg", path=env_path)
    assert ffmpeg is not None, "ffmpeg is required"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=4:size=640x360:rate=30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
            "-loglevel",
            "error",
        ],
        check=True,
    )
    return dest


def test_gcs_cached_bytes_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_bkt = Settings(environment="local", runtime_dir=tmp_path, gcs_bucket="")
    assert _gcs_get_cached_bytes("keyframes/m/0.jpg", no_bkt) is None
    assert _gcs_put_cached_bytes("keyframes/m/0.jpg", b"jpg", "image/jpeg", no_bkt) is False

    bkt = Settings(environment="cloud", runtime_dir=tmp_path, gcs_bucket="test-bkt")
    monkeypatch.setattr("rollmetrics.main._get_gcs_bearer_token", lambda: None)
    assert _gcs_get_cached_bytes("keyframes/m/0.jpg", bkt) is None
    assert _gcs_put_cached_bytes("keyframes/m/0.jpg", b"jpg", "image/jpeg", bkt) is False

    monkeypatch.setattr("rollmetrics.main._get_gcs_bearer_token", lambda: "tok")
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, content=b"\xff\xd8\xff\xe0" + b"x" * 300))
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(200))
    assert _gcs_get_cached_bytes("keyframes/m/0.jpg", bkt) is not None
    assert _gcs_put_cached_bytes("keyframes/m/0.jpg", b"jpg", "image/jpeg", bkt) is True

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("net")))
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("net")))
    assert _gcs_get_cached_bytes("keyframes/m/0.jpg", bkt) is None
    assert _gcs_put_cached_bytes("keyframes/m/0.jpg", b"jpg", "image/jpeg", bkt) is False


def test_match_keyframe_endpoint_extract_cache_gcs_and_privacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = tmp_path / "runtime"
    (rt / "matches").mkdir(parents=True, exist_ok=True)
    src_mp4 = _make_tiny_mp4(rt / "matches" / "mc9_semifinal.mp4")

    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=True,
        runtime_dir=rt,
        gcs_bucket="mock-bkt",
    )
    uploaded: list[str] = []
    gcs_store: dict[str, bytes] = {}
    monkeypatch.setattr("rollmetrics.main._gcs_get_cached_bytes", lambda obj, _s: gcs_store.get(obj))
    monkeypatch.setattr(
        "rollmetrics.main._gcs_put_cached_bytes",
        lambda obj, data, _ct, _s: (uploaded.append(obj), gcs_store.__setitem__(obj, data), True)[2],
    )

    app = create_app(settings=cfg)
    client = TestClient(app)

    # Invalid match id -> 400
    assert client.get("/api/matches/bad$id/keyframe?t=1.0").status_code == 400

    # Private match owned by another user -> 403
    RuntimeStateStore(cfg).put_record(
        "matches",
        "priv_match",
        {"id": "priv_match", "owner_email": "someoneelse@example.com", "private_to_owner": True},
    )
    assert client.get("/api/matches/priv_match/keyframe?t=1.0").status_code == 403

    # Cache miss -> extracts JPEG via ffmpeg and uploads to GCS
    r1 = client.get("/api/matches/mc9_semifinal/keyframe?t=1.4")
    assert r1.status_code == 200
    assert r1.headers.get("content-type") == "image/jpeg"
    assert len(r1.content) > 500
    assert "keyframes/mc9_semifinal/1500.jpg" in uploaded

    # Local disk cache hit
    r2 = client.get("/api/matches/mc9_semifinal/keyframe?t=1.4")
    assert r2.status_code == 200
    assert r2.content == r1.content

    # Delete local file -> GCS cache hit hydrates local disk
    local_kf = rt / "keyframes" / "mc9_semifinal_1500.jpg"
    local_kf.unlink()
    r3 = client.get("/api/matches/mc9_semifinal/keyframe?t=1.4")
    assert r3.status_code == 200
    assert local_kf.is_file()

    # Extraction failure raises 404
    class _FailProc:
        returncode = 1
        stdout = b""
        stderr = b""

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _FailProc())
    with pytest.raises(Exception, match="Unable to extract"):
        _extract_keyframe_jpeg(src_mp4, 1.0, tmp_path / "fail.jpg")


def test_match_poster_gcs_cache_hit_and_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rt = tmp_path / "poster_rt"
    (rt / "matches").mkdir(parents=True, exist_ok=True)
    _make_tiny_mp4(rt / "matches" / "mc9_semifinal.mp4")

    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=True,
        runtime_dir=rt,
        gcs_bucket="mock-bkt",
    )
    uploaded: list[str] = []
    gcs_store: dict[str, bytes] = {}
    monkeypatch.setattr("rollmetrics.main._gcs_get_cached_bytes", lambda obj, _s: gcs_store.get(obj))
    monkeypatch.setattr(
        "rollmetrics.main._gcs_put_cached_bytes",
        lambda obj, data, _ct, _s: (uploaded.append(obj), gcs_store.__setitem__(obj, data), True)[2],
    )

    app = create_app(settings=cfg)
    client = TestClient(app)

    # First call extracts poster via ffmpeg and caches in GCS
    r1 = client.get("/api/matches/mc9_semifinal/poster")
    assert r1.status_code == 200
    assert "posters/mc9_semifinal.jpg" in uploaded

    # Delete local poster -> second call serves straight from GCS cache
    (rt / "posters" / "mc9_semifinal.jpg").unlink()
    r2 = client.get("/api/matches/mc9_semifinal/poster")
    assert r2.status_code == 200
    assert len(r2.content) >= 1000
