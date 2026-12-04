"""Tests for Match Highlight Reel selector, ffmpeg renderer, GCS caching, and async API endpoints."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Self

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.main import (
    _gcs_reel_exists,
    _proxy_gcs_reel_range,
    _upload_reel_to_gcs,
    create_app,
)
from rollmetrics.video.highlight_reel import (
    _detect_mat_action_trajectory,
    _event_priority,
    _extract_motion_cluster,
    _format_score_label,
    _probe_has_audio,
    _smooth_trajectory,
    build_piecewise_linear_expr,
    build_reel_cache_key,
    compute_crop_rect,
    render_highlight_reel,
    select_highlight_clips,
)
from rollmetrics.video.ingest import validate_video_file


def _make_test_mp4(
    dest: Path, *, duration: float = 8.0, with_audio: bool = True, size: str = "640x360"
) -> Path:
    env_path = f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}"
    ffmpeg = shutil.which("ffmpeg", path=env_path)
    assert ffmpeg is not None, "ffmpeg is required for highlight reel tests"
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration={duration}:size={size}:rate=30",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-ar", "48000", "-ac", "2"])
    cmd.extend([str(dest), "-loglevel", "error"])
    subprocess.run(cmd, check=True)
    return dest


def test_select_highlight_clips_ranks_merges_and_filters() -> None:
    assert _event_priority({"call": "BACK TAKE (+4)"}) == 85
    assert _event_priority({"call": "NEAR SUB ADV"}) == 45
    assert _event_priority({"call": "SCRAMBLE"}) == 25
    assert _format_score_label({"pts_a": 2, "pts_b": 0, "adv_a": 1, "adv_b": 0}) == "2(1) - 0(0)"
    assert _format_score_label({}) == ""

    events: list[dict[str, Any]] = [
        {"id": "e1", "video_sec": 10.0, "actor": "A", "call": "PENALTY (STALLING)", "pts_a": 0, "pts_b": 0},
        {"id": "e2", "video_sec": 22.0, "actor": "A", "call": "TAKEDOWN (+2)", "pts_a": 2, "pts_b": 0},
        {"id": "e3", "video_sec": 24.5, "actor": "A", "call": "GUARD PASS (+3)", "pts_a": 5, "pts_b": 0},
        {"id": "e4", "video_sec": 50.0, "actor": "B", "call": "SWEEP (+2)", "pts_a": 5, "pts_b": 2},
        {
            "id": "e5",
            "video_sec": 85.0,
            "actor": "X",
            "call": "SUBMISSION (RNC)",
            "is_finish": True,
            "pts_a": 5,
            "pts_b": 2,
        },
    ]

    clips = select_highlight_clips(
        events,
        video_duration_sec=100.0,
        athlete_filter="invalid",
        athlete_a_name="Alex",
        athlete_b_name="Opponent",
    )
    assert len(clips) == 3
    assert [c.event_id for c in clips] == ["e3", "e4", "e5"]
    assert clips[0].call == "GUARD PASS (+3)"
    assert clips[-1].priority == 100
    assert clips[0].start_sec < clips[1].start_sec < clips[2].start_sec

    only_b = select_highlight_clips(
        events, video_duration_sec=100.0, athlete_filter="B", athlete_b_name="Opponent"
    )
    assert len(only_b) == 1
    assert only_b[0].actor == "B"

    # Duration cap skips extra clips when budget is tight
    capped = select_highlight_clips(events, video_duration_sec=100.0, target_duration_sec=12.0, max_clips=2)
    assert len(capped) == 1

    # Invalid timestamp falls back to 0.0 and tiny duration expands cleanly
    bad_ts = select_highlight_clips(
        [{"id": "b1", "video_sec": "bad", "call": "MOUNT (+4)"}], video_duration_sec=1.5
    )
    assert len(bad_ts) == 1

    all_clips = select_highlight_clips(events, video_duration_sec=100.0, include_all=True)
    assert len(all_clips) == 4

    fallback = select_highlight_clips([], video_duration_sec=12.0, athlete_a_name="Alex")
    assert len(fallback) == 1
    assert fallback[0].start_sec == 0.0


def test_compute_crop_rect_trajectory_and_cache_key() -> None:
    cw, ch, cx, cy = compute_crop_rect(1920, 1080, 720, 1280, action_box=(0.6, 0.2, 0.9, 0.85))
    assert cw % 2 == 0 and ch % 2 == 0
    assert 0 <= cx <= 1920 - cw
    assert 0 <= cy <= 1080 - ch

    # Without action box (landscape -> 9:16, tall -> 9:16, wide -> 16:9, tall -> 16:9)
    assert compute_crop_rect(1920, 1080, 720, 1280, action_box=None)[0] % 2 == 0
    assert compute_crop_rect(600, 1200, 720, 1280, action_box=None)[0] % 2 == 0
    assert compute_crop_rect(1920, 1080, 1280, 720, action_box=None)[0] % 2 == 0
    assert compute_crop_rect(720, 1280, 1280, 720, action_box=None)[0] % 2 == 0

    cw2, ch2, cx2, cy2 = compute_crop_rect(1920, 1080, 1280, 720, action_box=(0.25, 0.25, 0.75, 0.75))
    assert cw2 % 2 == 0 and ch2 % 2 == 0
    assert cw2 <= 1920 and ch2 <= 1080
    assert cx2 >= 0 and cy2 >= 0

    # Motion cluster & trajectory smoothing edge cases
    assert _extract_motion_cluster(np.zeros((8, 8), dtype=np.float32)) is None
    assert _extract_motion_cluster(np.zeros((64, 96), dtype=np.float32)) is None
    synthetic = np.zeros((64, 96), dtype=np.float32)
    synthetic[35:50, 20:42] = 40.0
    cluster = _extract_motion_cluster(synthetic, prev_cx=0.32)
    assert cluster is not None and 0.15 < cluster[0] < 0.55

    assert _smooth_trajectory([(0.0, 0.5, 0.5)]) == [(0.0, 0.5, 0.5)]
    smoothed = _smooth_trajectory([(0.0, 0.2, 0.5), (1.0, 0.8, 0.6), (2.0, 0.8, 0.6)])
    assert len(smoothed) == 3

    assert build_piecewise_linear_expr([], max_val=800) == "0"
    assert build_piecewise_linear_expr([(0.0, 150.0)], max_val=800) == "150"
    assert build_piecewise_linear_expr([(0.0, 100.0), (2.0, 101.0)], max_val=800) == "100"
    pan_expr = build_piecewise_linear_expr([(0.0, 120.0), (2.0, 360.0), (4.0, 500.0)], max_val=800)
    assert pan_expr.startswith("clip(if(lt(t,2.000),")
    assert pan_expr.endswith(",0,800)")

    k1 = build_reel_cache_key(
        "m1",
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=True,
        show_overlays=True,
        clips=[
            {"start_sec": 1.0, "end_sec": 5.0, "actor_name": "A", "call": "Pass", "score_label": "3 - 0"}
        ],
    )
    k2 = build_reel_cache_key(
        "m1",
        aspect_ratio="16:9",
        smart_crop=True,
        keep_audio=True,
        show_overlays=True,
        clips=[
            {"start_sec": 1.0, "end_sec": 5.0, "actor_name": "A", "call": "Pass", "score_label": "3 - 0"}
        ],
    )
    assert len(k1) == 16 and k1 != k2


def test_render_highlight_reel_vertical_landscape_and_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="At least one"):
        render_highlight_reel(tmp_path / "x.mp4", clips=[], output_path=tmp_path / "o.mp4")
    with pytest.raises(ValueError, match="Unsupported aspect"):
        render_highlight_reel(
            tmp_path / "x.mp4",
            clips=[{"start_sec": 0, "end_sec": 2}],
            output_path=tmp_path / "o.mp4",
            aspect_ratio="4:3",
        )

    src_audio = _make_test_mp4(tmp_path / "with_audio.mp4", duration=7.0, with_audio=True)
    assert _probe_has_audio(src_audio) is True
    progress_events: list[tuple[int, str]] = []

    res_916 = render_highlight_reel(
        src_audio,
        clips=[
            {
                "start_sec": 0.5,
                "end_sec": 2.5,
                "actor_name": "Alex",
                "call": "SWEEP (+2)",
                "detail": "Scissor",
                "score_label": "2 - 0",
            },
            {
                "start_sec": 4.0,
                "end_sec": 6.0,
                "actor_name": "Alex",
                "call": "GUARD PASS (+3)",
                "detail": "",
                "score_label": "5 - 0",
            },
        ],
        output_path=tmp_path / "reel_916.mp4",
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=True,
        show_overlays=True,
        show_watermark=True,
        progress_cb=lambda pct, stage: progress_events.append((pct, stage)),
    )
    assert Path(res_916["output_path"]).is_file()
    assert res_916["width"] == 720 and res_916["height"] == 1280
    assert res_916["clip_count"] == 2 and res_916["size_bytes"] > 1000
    assert len(progress_events) >= 3

    # Silent source + keep_audio=True and 16:9 with overlays off & audio off
    src_silent = _make_test_mp4(tmp_path / "silent.mp4", duration=5.0, with_audio=False)
    assert _probe_has_audio(src_silent) is False
    res_169 = render_highlight_reel(
        src_silent,
        clips=[
            {
                "start_sec": 0.5,
                "end_sec": 2.5,
                "actor_name": "A",
                "call": "TAKEDOWN (+2)",
                "score_label": "0 - 0",
            }
        ],
        output_path=tmp_path / "reel_169.mp4",
        aspect_ratio="16:9",
        smart_crop=False,
        keep_audio=False,
        show_overlays=False,
        show_watermark=False,
    )
    assert Path(res_169["output_path"]).is_file()
    assert res_169["width"] == 1280 and res_169["height"] == 720

    res_169_ov = render_highlight_reel(
        src_silent,
        clips=[
            {
                "start_sec": 0.5,
                "end_sec": 2.5,
                "actor_name": "A",
                "call": "TAKEDOWN (+2)",
                "score_label": "2 - 0",
            }
        ],
        output_path=tmp_path / "reel_169_ov.mp4",
        aspect_ratio="16:9",
        smart_crop=False,
        keep_audio=True,
        show_overlays=True,
        show_watermark=True,
    )
    assert Path(res_169_ov["output_path"]).is_file()


@pytest.mark.asyncio
async def test_gcs_reel_helpers_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = tmp_path / "reel.mp4"
    sample.write_bytes(b"0123456789abcdef")

    no_bucket_cfg = Settings(environment="local", runtime_dir=tmp_path, gcs_bucket="")
    assert _upload_reel_to_gcs(sample, "reel.mp4", no_bucket_cfg) is False
    assert _gcs_reel_exists("reel.mp4", no_bucket_cfg) is False

    bucket_cfg = Settings(environment="cloud", runtime_dir=tmp_path, gcs_bucket="test-bucket")
    monkeypatch.setattr("rollmetrics.main._get_gcs_bearer_token", lambda: None)
    assert _upload_reel_to_gcs(sample, "reel.mp4", bucket_cfg) is False
    assert _gcs_reel_exists("reel.mp4", bucket_cfg) is False
    with pytest.raises(Exception, match="not found"):
        await _proxy_gcs_reel_range("reel.mp4", bucket_cfg, None)

    monkeypatch.setattr("rollmetrics.main._get_gcs_bearer_token", lambda: "fake-token")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(200))
    monkeypatch.setattr(httpx, "head", lambda *a, **kw: httpx.Response(200))
    assert _upload_reel_to_gcs(sample, "reel.mp4", bucket_cfg) is True
    assert _gcs_reel_exists("reel.mp4", bucket_cfg) is True

    class _FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def head(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            if "missing" in url:
                return httpx.Response(404)
            return httpx.Response(200, headers={"content-length": "16"})

        async def get(self, url: str, headers: dict[str, str] | None = None) -> httpx.Response:
            if "missing" in url:
                return httpx.Response(404)
            return httpx.Response(206, content=b"0123", headers={"content-range": "bytes 0-3/16"})

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    head_resp = await _proxy_gcs_reel_range("reel.mp4", bucket_cfg, None, head_only=True, download=True)
    assert head_resp.status_code == 200
    assert "attachment" in head_resp.headers.get("content-disposition", "")

    get_resp = await _proxy_gcs_reel_range("reel.mp4", bucket_cfg, "bytes=0-3", download=True)
    assert get_resp.status_code == 206
    assert get_resp.headers.get("content-range") == "bytes 0-3/16"

    with pytest.raises(Exception, match="not found"):
        await _proxy_gcs_reel_range("missing.mp4", bucket_cfg, None, head_only=True)
    with pytest.raises(Exception, match="unavailable"):
        await _proxy_gcs_reel_range("missing.mp4", bucket_cfg, "bytes=0-3")


def test_highlight_reel_api_plan_async_render_cache_and_errors(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    (runtime_dir / "uploads").mkdir(parents=True, exist_ok=True)
    local_copy = _make_test_mp4(runtime_dir / "uploads" / "demo_match.mp4", duration=6.0)

    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=True,
        runtime_dir=runtime_dir,
        gcs_bucket="",
    )
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(cfg).put_record(
        "matches",
        "mc9_semifinal",
        {
            "id": "mc9_semifinal",
            "title": "Highlight Reel Test Match",
            "bucket": "my_matches",
            "owner_email": "coach@example.com",
            "duration_sec": 6.0,
            "athlete_a": {"name": "Athlete A", "belt": "blue", "gi": "white"},
            "athlete_b": {"name": "Athlete B", "belt": "blue", "gi": "blue"},
            "events": [
                {
                    "id": "e1",
                    "video_sec": 2.0,
                    "actor": "A",
                    "call": "+2 PTS",
                    "detail": "Scissor Sweep",
                    "pts_a": 2,
                    "pts_b": 0,
                },
                {
                    "id": "e2",
                    "video_sec": 4.5,
                    "actor": "A",
                    "call": "SUB",
                    "detail": "Armbar",
                    "pts_a": 2,
                    "pts_b": 0,
                },
            ],
        },
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    # 1. Plan endpoint & validation
    plan_resp = client.get("/api/media/highlight-reel/plan/mc9_semifinal")
    assert plan_resp.status_code == 200
    assert len(plan_resp.json()["clips"]) >= 1
    assert client.get("/api/media/highlight-reel/plan/does_not_exist").status_code == 404
    assert client.get("/api/media/highlight-reel/plan/bad$id").status_code == 400

    # Validation on create & jobs & reels
    assert client.post("/api/media/highlight-reel", json={"match_id": "bad$id"}).status_code == 400
    assert client.post("/api/media/highlight-reel", json={"match_id": "missing_id"}).status_code == 404
    assert (
        client.post(
            "/api/media/highlight-reel", json={"match_id": "mc9_semifinal", "clips": []}
        ).status_code
        == 400
    )
    assert client.get("/api/media/highlight-reel/jobs/bad$id").status_code == 400
    assert client.get("/api/media/highlight-reel/jobs/missing_job").status_code == 404
    assert client.get("/api/media/reels/bad.txt").status_code == 400
    assert client.get("/api/media/reels/missing_reel.mp4").status_code == 404

    # 2. Create async highlight reel pointing at local test video
    payload = {
        "match_id": "mc9_semifinal",
        "video_path": str(local_copy),
        "aspect_ratio": "9:16",
        "athlete_filter": "both",
        "smart_crop": True,
        "keep_audio": True,
        "show_overlays": True,
        "show_watermark": True,
        "include_all": False,
        "clips": [
            {
                "event_id": "c1",
                "start_sec": 0.5,
                "end_sec": 2.5,
                "actor": "A",
                "actor_name": "Athlete A",
                "call": "SWEEP (+2)",
                "detail": "Scissor sweep",
                "score_label": "2 - 0",
                "selected": True,
            }
        ],
    }
    create_resp = client.post("/api/media/highlight-reel", json=payload)
    assert create_resp.status_code == 200
    job = create_resp.json()
    assert job["cached"] is False
    job_id = job["job_id"]

    final_job = job
    deadline = time.time() + 25.0
    while final_job["status"] in ("queued", "rendering") and time.time() < deadline:
        time.sleep(0.2)
        poll_resp = client.get(f"/api/media/highlight-reel/jobs/{job_id}")
        assert poll_resp.status_code == 200
        final_job = poll_resp.json()

    assert final_job["status"] == "completed", final_job
    reel_url = final_job["url"]

    # 3. Cache hit on second identical request
    cached_resp = client.post("/api/media/highlight-reel", json=payload)
    assert cached_resp.status_code == 200
    assert cached_resp.json()["cached"] is True

    # 4. HEAD and Range GET on /api/media/reels/{filename}
    head_resp = client.head(reel_url)
    assert head_resp.status_code == 200
    assert head_resp.headers.get("accept-ranges") == "bytes"

    range_resp = client.get(reel_url, headers={"Range": "bytes=0-1023"})
    assert range_resp.status_code == 206
    assert len(range_resp.content) == 1024

    dl_resp = client.get(f"{reel_url}?download=1", headers={"Range": "bytes=0-1023"})
    assert dl_resp.status_code == 206
    assert "attachment" in (dl_resp.headers.get("content-disposition") or "")


def test_highlight_reel_auto_clips_failure_and_edge_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Merge branch where later clip has lower priority but carries a score_label
    merged = select_highlight_clips(
        [
            {"id": "m1", "video_sec": 20.0, "actor": "A", "call": "SUBMISSION", "is_finish": True},
            {"id": "m2", "video_sec": 22.0, "actor": "A", "call": "ADVANTAGE", "pts_a": 2, "pts_b": 0},
        ],
        video_duration_sec=60.0,
    )
    assert len(merged) == 1
    assert merged[0].score_label == "2 - 0"

    # _probe_has_audio FileNotFoundError fallback
    monkeypatch.setattr(
        "rollmetrics.video.highlight_reel.resolve_binary",
        lambda _b: (_ for _ in ()).throw(FileNotFoundError("no ffprobe")),
    )
    assert _probe_has_audio(tmp_path / "none.mp4") is False
    monkeypatch.undo()

    # _detect_mat_action_trajectory non-zero returncode and empty frames
    class _FailProc:
        returncode = 1
        stdout = ""
        stderr = "err"

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _FailProc())
    assert (
        _detect_mat_action_trajectory(
            tmp_path / "x.mp4",
            start_sec=0.0,
            dur_sec=2.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=tmp_path,
            clip_idx=1,
        )
        is None
    )
    monkeypatch.undo()

    # API: auto-selected clips (payload.clips=None), GCS upload on completion, and failed render branch
    runtime_dir = tmp_path / "runtime2"
    (runtime_dir / "uploads").mkdir(parents=True, exist_ok=True)
    local_copy = _make_test_mp4(runtime_dir / "uploads" / "demo2.mp4", duration=6.0)

    uploaded: list[str] = []
    monkeypatch.setattr("rollmetrics.main._gcs_reel_exists", lambda *a, **kw: False)
    monkeypatch.setattr(
        "rollmetrics.main._upload_reel_to_gcs", lambda _p, fn, _s: uploaded.append(fn) or True
    )

    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=True,
        runtime_dir=runtime_dir,
        gcs_bucket="mock-bucket",
    )
    from rollmetrics.storage import RuntimeStateStore

    RuntimeStateStore(cfg).put_record(
        "matches",
        "mc9_semifinal",
        {
            "id": "mc9_semifinal",
            "title": "Highlight Reel Auto Test Match",
            "bucket": "my_matches",
            "owner_email": "coach@example.com",
            "duration_sec": 6.0,
            "athlete_a": {"name": "Athlete A", "belt": "blue", "gi": "white"},
            "athlete_b": {"name": "Athlete B", "belt": "blue", "gi": "blue"},
            "events": [
                {
                    "id": "e1",
                    "video_sec": 2.0,
                    "actor": "A",
                    "call": "+2 PTS",
                    "detail": "Scissor Sweep",
                    "pts_a": 2,
                    "pts_b": 0,
                },
            ],
        },
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    # Auto-selected clips + mocked fast render -> triggers GCS upload
    monkeypatch.setattr(
        "rollmetrics.video.highlight_reel.render_highlight_reel",
        lambda **kw: (
            Path(kw["output_path"]).write_bytes(b"fake-mp4-bytes" * 100),
            {"duration_sec": 5.0, "size_bytes": 1400},
        )[1],
    )
    auto_resp = client.post(
        "/api/media/highlight-reel",
        json={"match_id": "mc9_semifinal", "video_path": str(local_copy)},
    )
    assert auto_resp.status_code == 200
    jid = auto_resp.json()["job_id"]
    for _ in range(40):
        st = client.get(f"/api/media/highlight-reel/jobs/{jid}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed"
    assert len(uploaded) == 1

    # Failed render path -> job status becomes "failed"
    monkeypatch.setattr(
        "rollmetrics.video.highlight_reel.render_highlight_reel",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("ffmpeg exploded")),
    )
    fail_resp = client.post(
        "/api/media/highlight-reel",
        json={
            "match_id": "mc9_semifinal",
            "video_path": str(local_copy),
            "aspect_ratio": "16:9",
        },
    )
    assert fail_resp.status_code == 200
    fjid = fail_resp.json()["job_id"]
    for _ in range(40):
        fst = client.get(f"/api/media/highlight-reel/jobs/{fjid}").json()
        if fst["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert fst["status"] == "failed"
    assert "ffmpeg exploded" in fst["error"]


def test_highlight_reel_remaining_branch_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Tall/narrow source with action_box hits width clamping on 9:16 and height clamping on 16:9
    assert compute_crop_rect(400, 1000, 720, 1280, action_box=(0.1, 0.1, 0.9, 0.9))[0] % 2 == 0
    assert compute_crop_rect(1000, 400, 1280, 720, action_box=(0.1, 0.1, 0.9, 0.9))[0] % 2 == 0

    # Sparse motion cluster (< 8 active pixels) returns None
    sparse = np.zeros((64, 96), dtype=np.float32)
    sparse[40, 40] = 20.0
    assert _extract_motion_cluster(sparse) is None

    # GCS HTTP error paths in _upload_reel_to_gcs and _gcs_reel_exists
    sample = tmp_path / "r.mp4"
    sample.write_bytes(b"abc")
    bucket_cfg = Settings(environment="cloud", runtime_dir=tmp_path, gcs_bucket="bkt")
    monkeypatch.setattr("rollmetrics.main._get_gcs_bearer_token", lambda: "tok")
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("net")))
    monkeypatch.setattr(httpx, "head", lambda *a, **kw: (_ for _ in ()).throw(httpx.ConnectError("net")))
    assert _upload_reel_to_gcs(sample, "r.mp4", bucket_cfg) is False
    assert _gcs_reel_exists("r.mp4", bucket_cfg) is False
    monkeypatch.undo()

    # render_highlight_reel clip failure raises RuntimeError
    src = _make_test_mp4(tmp_path / "src_fail.mp4", duration=3.0, with_audio=False)

    class _BadRun:
        returncode = 1
        stdout = ""
        stderr = "encode failed"

    orig_run = subprocess.run

    def _fail_ffmpeg(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if cmd and "ffmpeg" in str(cmd[0]):
            return _BadRun()
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fail_ffmpeg)
    with pytest.raises(RuntimeError, match="render failed"):
        render_highlight_reel(
            src,
            clips=[{"start_sec": 0.0, "end_sec": 1.5, "call": "Pass", "detail": "Pass"}],
            output_path=tmp_path / "out_fail.mp4",
            aspect_ratio="16:9",
            smart_crop=False,
            keep_audio=False,
            show_overlays=True,
        )


def test_render_highlight_reel_native_portrait_full_bleed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_portrait = _make_test_mp4(
        tmp_path / "portrait_360x640.mp4",
        duration=4.0,
        with_audio=True,
        size="360x640",
    )

    filter_complexes: list[str] = []
    orig_run = subprocess.run

    def _capture_ffmpeg(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "-filter_complex" in cmd:
            fc_idx = cmd.index("-filter_complex")
            if fc_idx + 1 < len(cmd):
                filter_complexes.append(str(cmd[fc_idx + 1]))
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _capture_ffmpeg)

    out_path = tmp_path / "reel_portrait_916.mp4"
    res = render_highlight_reel(
        src_portrait,
        clips=[
            {
                "start_sec": 0.5,
                "end_sec": 2.5,
                "actor_name": "Alex",
                "call": "SWEEP (+2)",
                "detail": "Scissor sweep",
                "score_label": "2 - 0",
            }
        ],
        output_path=out_path,
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=True,
        show_watermark=True,
    )

    assert Path(res["output_path"]).is_file()
    assert res["width"] == 720 and res["height"] == 1280
    assert res["size_bytes"] > 1000

    out_meta = validate_video_file(out_path)
    assert out_meta.width == 720 and out_meta.height == 1280

    assert len(filter_complexes) == 1
    fc = filter_complexes[0]
    assert "scale=720:1280" in fc
    assert "gblur=" not in fc
    assert "scale=720:600" not in fc


def test_detect_action_trajectory_edge_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import types as _types

    from PIL import Image
    from rollmetrics.video import highlight_reel as hr

    vid = tmp_path / "dummy.mp4"
    vid.write_bytes(b"mp4")
    monkeypatch.setattr(hr.subprocess, "run", lambda *_a, **_kw: _types.SimpleNamespace(returncode=0))

    # 1. Fewer than 2 frames -> None
    d1 = tmp_path / "d1"
    d1.mkdir()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(d1 / "track_00_001.jpg")
    assert (
        hr._detect_mat_action_trajectory(
            vid, start_sec=0.0, dur_sec=2.0, ffmpeg_bin="ffmpeg", tmp_dir=d1, clip_idx=0
        )
        is None
    )

    # 2. Tiny frames (<16px) -> None
    d2 = tmp_path / "d2"
    d2.mkdir()
    Image.new("RGB", (8, 8), (10, 10, 10)).save(d2 / "track_00_001.jpg")
    Image.new("RGB", (8, 8), (20, 20, 20)).save(d2 / "track_00_002.jpg")
    assert (
        hr._detect_mat_action_trajectory(
            vid, start_sec=0.0, dur_sec=2.0, ffmpeg_bin="ffmpeg", tmp_dir=d2, clip_idx=0
        )
        is None
    )

    # 3. Mismatched shapes -> empty pair_diffs -> None
    d3 = tmp_path / "d3"
    d3.mkdir()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(d3 / "track_00_001.jpg")
    Image.new("RGB", (80, 64), (20, 20, 20)).save(d3 / "track_00_002.jpg")
    assert (
        hr._detect_mat_action_trajectory(
            vid, start_sec=0.0, dur_sec=2.0, ffmpeg_bin="ffmpeg", tmp_dir=d3, clip_idx=0
        )
        is None
    )

    # 4. Static frames -> overall cluster is None -> None
    d4 = tmp_path / "d4"
    d4.mkdir()
    Image.new("RGB", (64, 64), (50, 50, 50)).save(d4 / "track_00_001.jpg")
    Image.new("RGB", (64, 64), (50, 50, 50)).save(d4 / "track_00_002.jpg")
    assert (
        hr._detect_mat_action_trajectory(
            vid, start_sec=0.0, dur_sec=2.0, ffmpeg_bin="ffmpeg", tmp_dir=d4, clip_idx=0
        )
        is None
    )

    # 5. Moving pair followed by static pair -> exercises fallback prev_cx/prev_cy
    d5 = tmp_path / "d5"
    d5.mkdir()
    im1 = Image.new("RGB", (128, 72), (10, 10, 10))
    im2 = Image.new("RGB", (128, 72), (10, 10, 10))
    for x in range(40, 80):
        for y in range(20, 52):
            im2.putpixel((x, y), (240, 240, 240))
    im1.save(d5 / "track_00_001.jpg")
    im2.save(d5 / "track_00_002.jpg")
    im2.save(d5 / "track_00_003.jpg")
    traj = hr._detect_mat_action_trajectory(
        vid, start_sec=0.0, dur_sec=2.0, ffmpeg_bin="ffmpeg", tmp_dir=d5, clip_idx=0
    )
    assert traj is not None
    overall_box, smoothed = traj
    assert len(overall_box) == 4
    assert len(smoothed) >= 2
