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
    RENDER_PIPELINE_VERSION,
    _detect_mat_action_trajectory,
    _event_priority,
    _extract_motion_cluster,
    _format_score_label,
    _probe_has_audio,
    _probe_video_fps,
    _smooth_trajectory,
    build_piecewise_linear_expr,
    build_reel_cache_key,
    compute_crop_rect,
    render_highlight_reel,
    select_highlight_clips,
)
from rollmetrics.video.ingest import validate_video_file


def _make_test_mp4(
    dest: Path,
    *,
    duration: float = 8.0,
    with_audio: bool = True,
    size: str = "640x360",
    fps: int = 30,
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
        f"testsrc2=duration={duration}:size={size}:rate={fps}",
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


def test_highlight_reel_youtube_fallback_gcs_object_and_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import time

    from fastapi.testclient import TestClient
    from rollmetrics import main as main_mod
    from rollmetrics.config import Settings
    from rollmetrics.main import create_app

    rt = tmp_path / "runtime"
    matches_dir = rt / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)

    yt_match = {
        "id": "ytMatch1234",
        "title": "YouTube Spar",
        "owner_email": "coach@example.com",
        "private_to_owner": False,
        "video_path": "",
        "video_url": "https://www.youtube.com/watch?v=9Mmnn5v4GGc",
        "gcs_object": "",
        "athlete_a": {"name": "Alex", "belt": "blue", "gi": "white"},
        "athlete_b": {"name": "Rival", "belt": "blue", "gi": "blue"},
        "events": [
            {
                "id": "e1",
                "video_sec": 30.0,
                "actor": "A",
                "call": "+2 PTS",
                "detail": "Takedown",
                "pts_a": 2,
                "pts_b": 0,
            }
        ],
    }
    (matches_dir / "ytMatch1234.json").write_text(json.dumps(yt_match), encoding="utf-8")

    missing_match = {
        **yt_match,
        "id": "noSrc123456",
        "video_url": "/api/matches/noSrc123456/video",
    }
    (matches_dir / "noSrc123456.json").write_text(json.dumps(missing_match), encoding="utf-8")

    cfg = Settings(
        environment="test",
        runtime_dir=rt,
        gcs_bucket="",
        allowlist_emails="",
        allow_local_dev_bypass=True,
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Plan reports video_source="youtube" and "unavailable"
    plan_yt = client.get("/api/media/highlight-reel/plan/ytMatch1234")
    assert plan_yt.status_code == 200
    assert plan_yt.json()["video_source"] == "youtube"
    assert plan_yt.json()["youtube_url"] == "https://www.youtube.com/watch?v=9Mmnn5v4GGc"

    plan_missing = client.get("/api/media/highlight-reel/plan/noSrc123456")
    assert plan_missing.status_code == 200
    assert plan_missing.json()["video_source"] == "unavailable"

    # 2. Unavailable match returns clear 404 immediately
    resp_404 = client.post("/api/media/highlight-reel", json={"match_id": "noSrc123456"})
    assert resp_404.status_code == 404
    assert "Upload the MP4" in resp_404.json()["detail"]

    # 3. YouTube match downloads on demand and renders inside background job
    fake_dl = tmp_path / "dl.mp4"
    fake_dl.write_bytes(b"0" * 4096)
    monkeypatch.setattr(
        "rollmetrics.video.ingest.download_video_url",
        lambda _url, output_dir=None: fake_dl,
    )

    def _fake_render(video_path: Path, output_path: Path, **_kw: object) -> dict[str, object]:
        assert video_path.is_file()
        output_path.write_bytes(b"1" * 2048)
        return {"duration_sec": 8.0, "size_bytes": 2048}

    monkeypatch.setattr("rollmetrics.video.highlight_reel.render_highlight_reel", _fake_render)

    created = client.post("/api/media/highlight-reel", json={"match_id": "ytMatch1234"})
    assert created.status_code == 200
    job_id = created.json()["job_id"]
    final = None
    for _ in range(40):
        st = client.get(f"/api/media/highlight-reel/jobs/{job_id}").json()
        if st["status"] in ("completed", "failed"):
            final = st
            break
        time.sleep(0.05)
    assert final is not None and final["status"] == "completed"
    assert (matches_dir / "ytMatch1234.mp4").is_file()

    # 4. YouTube bot-block surfaces clean user-facing error
    (matches_dir / "ytMatch1234.mp4").unlink()
    monkeypatch.setattr(
        "rollmetrics.video.ingest.download_video_url",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError("Sign in to confirm you're not a bot on YouTube")
        ),
    )
    with pytest.raises(RuntimeError, match="YouTube blocked server-side download"):
        main_mod._download_youtube_match_to_cache(
            "ytMatch1234", "https://www.youtube.com/watch?v=9Mmnn5v4GGc", cfg
        )


def test_static_camera_shadow_suppression_pair_blobs_and_contained_gimbal() -> None:
    from rollmetrics.video import highlight_reel as hr

    # 1. Shadow suppression strips soft mat shadows while preserving blue/black gis
    bg = np.full((60, 80, 3), 200.0, dtype=np.float32)
    frame = bg.copy()
    # Soft floor shadow (75% brightness, identical chroma)
    frame[40:52, 20:50] = 150.0
    # Blue gi + black gi foreground pair
    frame[22:40, 30:42] = np.array([25.0, 60.0, 175.0], dtype=np.float32)
    frame[24:40, 42:52] = np.array([20.0, 22.0, 25.0], dtype=np.float32)

    mask = hr._fg_mask_no_shadows(frame, bg)
    assert float(np.mean(mask[42:50, 22:48])) == 0.0
    assert float(np.mean(mask[25:38, 32:50])) > 0.9

    # 2. Foreground pair extraction merges adjacent pair and flags lens-edge walkers
    big_bg = np.full((180, 320, 3), 200.0, dtype=np.float32)
    big_frame = big_bg.copy()
    big_frame[72:118, 130:178] = np.array([25.0, 55.0, 170.0], dtype=np.float32)
    # Giant bystander crossing right edge
    big_frame[0:150, 290:320] = np.array([240.0, 240.0, 235.0], dtype=np.float32)
    big_frame[0:150, 290:320] = np.array([40.0, 40.0, 40.0], dtype=np.float32)

    blobs = hr._extract_foreground_pair_blobs(big_frame, big_bg)
    interior = [b for b in blobs if not b[5]]
    edge_giants = [b for b in blobs if b[5]]
    assert len(interior) == 1
    assert len(edge_giants) == 1
    assert 0.38 < 0.5 * (interior[0][0] + interior[0][2]) < 0.58

    # 3. Deadband gimbal containment guarantees padded athlete box stays inside crop
    times = [0.5, 1.5, 2.5, 3.5, 4.5]
    boxes = [
        (0.40, 0.38, 0.58, 0.62),
        (0.41, 0.39, 0.59, 0.62),
        (0.42, 0.22, 0.60, 0.62),  # sudden stand-up!
        (0.55, 0.26, 0.73, 0.64),  # lateral burst!
        (0.56, 0.36, 0.74, 0.64),
    ]
    cw_n, ch_n = 0.34, 0.54
    path = hr._build_contained_gimbal_path(times, boxes, cw_norm=cw_n, ch_norm=ch_n, dur_sec=5.0)
    assert len(path) == len(times) + 2
    for (_t, cx, cy), (px0, py0, px1, py1) in zip(path[1:-1], boxes, strict=True):
        assert cx - 0.5 * cw_n <= px0 + 1e-3
        assert cx + 0.5 * cw_n >= px1 - 1e-3
        assert cy - 0.5 * ch_n <= py0 + 1e-3
        assert cy + 0.5 * ch_n >= py1 - 1e-3


def test_build_match_background_model_and_static_pair_track(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types as _types

    from PIL import Image
    from rollmetrics.video import highlight_reel as hr

    vid = tmp_path / "static_match.mp4"
    vid.write_bytes(b"mp4")

    # Short video (<15s) skips background model cleanly
    assert (
        hr._build_match_background_model(
            vid, duration_sec=8.0, ffmpeg_bin="ffmpeg", tmp_dir=tmp_path
        )
        is None
    )

    bg_idx = {"n": 0}

    def _fake_ffmpeg(cmd: list[str], **_kw: object) -> object:
        out_arg = cmd[-3]
        if "bg_sample_" in out_arg:
            k = bg_idx["n"]
            bg_idx["n"] += 1
            arr = np.full((180, 320, 3), 205, dtype=np.uint8)
            # Foreground blue/black pair moves across mat so temporal mode recovers clean mat
            x_off = 90 + (k % 5) * 28
            arr[78:116, x_off : x_off + 46] = (25, 65, 175)
            Image.fromarray(arr).save(out_arg)
        elif "fgtrack_" in out_arg:
            prefix = Path(out_arg).parent
            for i in range(6):
                arr = np.full((180, 320, 3), 205, dtype=np.uint8)
                x_off = 120 + i * 6
                # Foreground pair + small nearby limb to exercise depth-aware merging
                arr[76:116, x_off : x_off + 44] = (25, 65, 175)
                arr[88:106, x_off + 47 : x_off + 54] = (20, 22, 26)
                Image.fromarray(arr).save(prefix / f"fgtrack_01_{i + 1:02d}.jpg")
        return _types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(hr.subprocess, "run", _fake_ffmpeg)
    model = hr._build_match_background_model(
        vid, duration_sec=120.0, ffmpeg_bin="ffmpeg", tmp_dir=tmp_path
    )
    assert model is not None
    bg_clean, pair_hist = model
    assert bg_clean.shape == (180, 320, 3)
    assert abs(float(np.sum(pair_hist)) - 1.0) < 1e-4

    tracked = hr._detect_static_camera_pair_track(
        vid,
        start_sec=10.0,
        dur_sec=6.0,
        ffmpeg_bin="ffmpeg",
        tmp_dir=tmp_path,
        clip_idx=1,
        bg_clean=bg_clean,
        pair_hist=pair_hist,
        src_w=1280,
        src_h=720,
        fg_w=720,
        fg_h=720,
    )
    assert tracked is not None
    (cw, ch, cx, cy), traj = tracked
    assert cw % 2 == 0 and ch % 2 == 0
    assert 0 <= cx <= 1280 - cw and 0 <= cy <= 720 - ch
    assert len(traj) == 8


def test_highlight_reel_music_track_resolution_and_mix(tmp_path: Path) -> None:
    from rollmetrics.video import highlight_reel as hr

    assert hr.resolve_music_track_path("none") is None
    assert hr.resolve_music_track_path("unknown_vibe") is None
    boom_path = hr.resolve_music_track_path("boom_bap")
    assert boom_path is not None and boom_path.is_file()
    assert hr.resolve_music_track_path("gritty_phonk") is not None
    assert hr.resolve_music_track_path("kinetic_drive") is not None

    key_none = build_reel_cache_key(
        "m1", aspect_ratio="9:16", smart_crop=True, keep_audio=True, show_overlays=False, music_track="none", clips=[]
    )
    key_boom = build_reel_cache_key(
        "m1", aspect_ratio="9:16", smart_crop=True, keep_audio=True, show_overlays=False, music_track="boom_bap", clips=[]
    )
    assert key_none != key_boom

    src_mp4 = _make_test_mp4(tmp_path / "src.mp4", duration=4.0, with_audio=True)
    out_mp4 = tmp_path / "reel_music.mp4"
    res = render_highlight_reel(
        src_mp4,
        clips=[{"start_sec": 0.5, "end_sec": 3.0, "call": "Sweep", "detail": "Sweep"}],
        output_path=out_mp4,
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=False,
        show_watermark=True,
        music_track="boom_bap",
    )
    assert out_mp4.is_file()
    assert res["has_audio"] is True
    assert res["music_track"] == "boom_bap"

    # Also cover music-only (keep_audio=False) and graceful mix fallback when ffmpeg mix fails
    out_nomat = tmp_path / "reel_music_only.mp4"
    res2 = render_highlight_reel(
        src_mp4,
        clips=[{"start_sec": 0.5, "end_sec": 3.0, "call": "Pass", "detail": "Pass"}],
        output_path=out_nomat,
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=False,
        show_overlays=False,
        show_watermark=False,
        music_track="gritty_phonk",
    )
    assert out_nomat.is_file() and res2["has_audio"] is True


def test_highlight_reel_slowmo_xfade_and_main_source_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import time
    import types as _types

    import httpx
    from fastapi.testclient import TestClient
    from PIL import Image
    from rollmetrics import main as main_mod
    from rollmetrics.config import Settings
    from rollmetrics.main import create_app
    from rollmetrics.video import highlight_reel as hr

    # 1. Slow-mo climax (>=5.5s) + multi-clip xfade + caption fade + music mix
    long_src = _make_test_mp4(tmp_path / "long.mp4", duration=13.0, with_audio=True)
    out_xfade = tmp_path / "xfade.mp4"
    res_xf = render_highlight_reel(
        long_src,
        clips=[
            {"start_sec": 0.0, "end_sec": 6.0, "call": "+2 PTS", "detail": "Sweep"},
            {"start_sec": 6.5, "end_sec": 12.5, "call": "+3 PTS", "detail": "Guard Pass"},
        ],
        output_path=out_xfade,
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=True,
        show_watermark=True,
        music_track="kinetic_drive",
        progress_cb=lambda *_a: None,
    )
    assert out_xfade.is_file() and res_xf["clip_count"] == 2

    # 2. Static tracker edge branches (tiny mask, empty path, clamped safe bounds, non-static camera)
    assert hr._extract_foreground_pair_blobs(np.zeros((8, 8, 3), dtype=np.float32), np.zeros((8, 8, 3), dtype=np.float32)) == []
    assert hr._build_contained_gimbal_path([], [], cw_norm=0.3, ch_norm=0.5, dur_sec=5.0) == []
    tight_path = hr._build_contained_gimbal_path(
        [1.0, 2.0], [(0.1, 0.1, 0.9, 0.9), (0.05, 0.05, 0.95, 0.95)], cw_norm=0.3, ch_norm=0.3, dur_sec=3.0
    )
    assert len(tight_path) == 4

    rng = np.random.default_rng(7)
    shaky_dir = tmp_path / "shaky"
    shaky_dir.mkdir()
    shaky_vid = tmp_path / "shaky.mp4"
    shaky_vid.write_bytes(b"mp4")

    def _fake_shaky(cmd: list[str], **_kw: object) -> object:
        out_arg = cmd[-3]
        if "bg_sample_" in out_arg:
            arr = rng.integers(0, 255, size=(180, 320, 3), dtype=np.uint8)
            Image.fromarray(arr).save(out_arg)
        return _types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(hr.subprocess, "run", _fake_shaky)
    assert hr._build_match_background_model(shaky_vid, duration_sec=60.0, ffmpeg_bin="ffmpeg", tmp_dir=shaky_dir) is None

    monkeypatch.setattr(hr.subprocess, "run", lambda *_a, **_kw: _types.SimpleNamespace(returncode=1, stdout="", stderr="err"))
    assert hr._build_match_background_model(shaky_vid, duration_sec=60.0, ffmpeg_bin="ffmpeg", tmp_dir=shaky_dir) is None
    assert (
        hr._detect_static_camera_pair_track(
            shaky_vid,
            start_sec=0.0,
            dur_sec=5.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=shaky_dir,
            clip_idx=1,
            bg_clean=np.zeros((180, 320, 3), dtype=np.float32),
            pair_hist=np.ones(64, dtype=np.float32) / 64.0,
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )
    monkeypatch.undo()

    # 3. Main helpers: gcs_object lookup, tiny file discard, HTTPError, YT error variants, classify branches
    rt = tmp_path / "rt_main"
    (rt / "matches").mkdir(parents=True)
    (rt / "uploads").mkdir(parents=True)
    rel_vid = rt / "uploads" / "rel_clip.mp4"
    rel_vid.write_bytes(b"0" * 2048)
    cfg_gcs = Settings(
        environment="test",
        runtime_dir=rt,
        gcs_bucket="bkt",
        allowlist_emails="",
        allow_local_dev_bypass=True,
    )
    (rt / "matches" / "customGcs11.json").write_text(
        json.dumps(
            {
                "id": "customGcs11",
                "title": "Custom GCS",
                "owner_email": "coach@example.com",
                "gcs_object": "uploads/abc/raw.mp4",
                "video_path": "",
                "video_url": "/api/matches/customGcs11/video",
                "athlete_a": {"name": "A"},
                "athlete_b": {"name": "B"},
                "events": [{"id": "e1", "video_sec": 20.0, "actor": "A", "call": "+2 PTS", "detail": "Sweep"}],
            }
        ),
        encoding="utf-8",
    )

    assert main_mod._extract_match_youtube_url(None) == ""
    assert main_mod._try_resolve_local_media_video("rel_clip.mp4", cfg_gcs) == rel_vid
    assert main_mod._try_resolve_local_media_video("missing_rel.mp4", cfg_gcs) is None
    assert main_mod._classify_match_video_source("customGcs11", {"gcs_object": "uploads/abc/raw.mp4"}, cfg_gcs)[0] == "gcs"
    assert main_mod._classify_match_video_source("noObj123456", {}, cfg_gcs)[0] == "gcs"

    # Tiny GCS response discarded + HTTPError caught gracefully
    class _TinyResp:
        status_code = 200
        def __enter__(self) -> Self: return self
        def __exit__(self, *_a: object) -> None: return None
        def iter_bytes(self, chunk_size: int = 1024) -> list[bytes]: return [b"tiny"]

    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "tok")
    monkeypatch.setattr(main_mod.httpx, "stream", lambda *_a, **_kw: _TinyResp())
    assert main_mod._download_gcs_match_to_cache("customGcs11", cfg_gcs) is None

    def _boom_stream(*_a: object, **_kw: object) -> object:
        raise httpx.ConnectError("network down")

    monkeypatch.setattr(main_mod.httpx, "stream", _boom_stream)
    assert main_mod._download_gcs_match_to_cache("customGcs11", cfg_gcs) is None

    # YouTube cache hit, GCS upload, private & generic errors
    yt_cached = rt / "matches" / "ytHit123456.mp4"
    yt_cached.write_bytes(b"0" * 2048)
    assert main_mod._download_youtube_match_to_cache("ytHit123456", "https://youtu.be/abc", cfg_gcs) == yt_cached

    fake_dl = tmp_path / "yt_dl2.mp4"
    fake_dl.write_bytes(b"0" * 2048)
    monkeypatch.setattr("rollmetrics.video.ingest.download_video_url", lambda *_a, **_kw: fake_dl)
    uploaded_calls: list[str] = []
    monkeypatch.setattr(main_mod, "_upload_match_mp4_to_gcs", lambda _p, mid, _s: uploaded_calls.append(mid) or f"matches/{mid}.mp4")
    assert main_mod._download_youtube_match_to_cache("ytUp1234567", "https://youtu.be/xyz", cfg_gcs).is_file()
    assert uploaded_calls == ["ytUp1234567"]

    monkeypatch.setattr("rollmetrics.video.ingest.download_video_url", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Video is private")))
    with pytest.raises(RuntimeError, match="private or unavailable"):
        main_mod._download_youtube_match_to_cache("ytPriv12345", "https://youtu.be/p", cfg_gcs)

    monkeypatch.setattr("rollmetrics.video.ingest.download_video_url", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("socket timeout")))
    with pytest.raises(RuntimeError, match="Could not download the YouTube source video"):
        main_mod._download_youtube_match_to_cache("ytErr123456", "https://youtu.be/e", cfg_gcs)

    # Cloud job fails cleanly when GCS download returns None
    monkeypatch.setattr(main_mod, "_download_gcs_match_to_cache", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_mod, "_gcs_reel_exists", lambda *_a, **_kw: False)
    app = create_app(cfg_gcs)
    client = TestClient(app)
    r_fail = client.post("/api/media/highlight-reel", json={"match_id": "customGcs11"})
    assert r_fail.status_code == 200
    jid = r_fail.json()["job_id"]
    for _ in range(40):
        st = client.get(f"/api/media/highlight-reel/jobs/{jid}").json()
        if st["status"] == "failed":
            assert "could not be found in cloud storage" in st["error"]
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Expected highlight reel job to fail cleanly")


def test_attach_match_video_init_gcs_and_multipart_flows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import json

    import rollmetrics.main as main_mod
    from rollmetrics.storage import RuntimeStateStore

    rt = tmp_path / "runtime"
    (rt / "matches").mkdir(parents=True, exist_ok=True)
    email = "coach@example.com"
    user_hash = hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]

    cfg_local = Settings(
        environment="local",
        runtime_dir=rt,
        gcs_bucket="",
        allow_local_dev_bypass=True,
    )
    # Local JSON fallback loader check + missing check
    local_only_path = rt / "matches" / "ytLocalOnly1.json"
    local_only_path.write_text(
        json.dumps(
            {
                "id": "ytLocalOnly1",
                "title": "YouTube Match Local",
                "owner_email": email,
                "video_url": "https://www.youtube.com/watch?v=7IAgX1R-Da8",
                "athlete_a": {"name": "Alex"},
                "athlete_b": {"name": "Rival"},
                "events": [{"id": "e1", "video_sec": 12.0, "actor": "A", "call": "+2 PTS"}],
            }
        ),
        encoding="utf-8",
    )
    assert main_mod._load_stored_match_record(cfg_local, "ytLocalOnly1") is not None
    assert main_mod._load_stored_match_record(cfg_local, "no_such_match") is None
    assert main_mod._gcs_object_exists("", cfg_local) is False

    app_local = create_app(cfg_local)
    client_local = TestClient(app_local)

    # Validation checks: bad match id, missing match (admin bypass -> 404), bad extension
    assert (
        client_local.post(
            "/api/matches/bad$id/attach-video/init",
            json={"filename": "clip.mp4", "content_type": "video/mp4", "size_bytes": 2048},
        ).status_code
        == 400
    )
    assert (
        client_local.post(
            "/api/matches/missingMatch99/attach-video/init",
            json={"filename": "clip.mp4", "content_type": "video/mp4", "size_bytes": 2048},
        ).status_code
        == 404
    )
    assert (
        client_local.post(
            "/api/matches/ytLocalOnly1/attach-video/init",
            json={"filename": "notes.txt", "content_type": "text/plain", "size_bytes": 10},
        ).status_code
        == 400
    )

    # Local mode init returns multipart fallback URL
    init_local = client_local.post(
        "/api/matches/ytLocalOnly1/attach-video/init",
        json={"filename": "match.mp4", "content_type": "video/mp4", "size_bytes": 4096},
    )
    assert init_local.status_code == 200
    assert init_local.json()["upload_strategy"] == "multipart"
    assert init_local.json()["upload_url"] == "/api/matches/ytLocalOnly1/attach-video-file"

    # Multipart validation: bad extension, empty file, 413 too large
    assert (
        client_local.post(
            "/api/matches/ytLocalOnly1/attach-video-file",
            files={"file": ("bad.txt", b"hello", "text/plain")},
        ).status_code
        == 400
    )
    assert (
        client_local.post(
            "/api/matches/ytLocalOnly1/attach-video-file",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        ).status_code
        == 400
    )
    monkeypatch.setattr(main_mod, "ATTACH_VIDEO_MAX_BYTES", 8)
    assert (
        client_local.post(
            "/api/matches/ytLocalOnly1/attach-video-file",
            files={"file": ("big.mp4", b"0" * 32, "video/mp4")},
        ).status_code
        == 413
    )
    monkeypatch.setattr(main_mod, "ATTACH_VIDEO_MAX_BYTES", 500 * 1024 * 1024)

    # Multipart success attaches MP4 locally and preserves youtube_url
    sample_mp4 = _make_test_mp4(tmp_path / "attach_src.mp4", duration=3.0)
    resp_file = client_local.post(
        "/api/matches/ytLocalOnly1/attach-video-file",
        files={"file": ("attach_src.mp4", sample_mp4.read_bytes(), "video/mp4")},
    )
    assert resp_file.status_code == 200
    body_file = resp_file.json()
    assert body_file["video_source"] == "local"
    assert body_file["youtube_url"] == "https://www.youtube.com/watch?v=7IAgX1R-Da8"
    assert body_file["match"]["video_url"] == "/api/matches/ytLocalOnly1/video"
    assert body_file["match"]["youtube_url"] == "https://www.youtube.com/watch?v=7IAgX1R-Da8"
    assert (rt / "matches" / "ytLocalOnly1.mp4").is_file()

    # Cloud mode: resumable init, signed-put fallback, GCS attach validation + success
    import rollmetrics.auth as auth_mod

    monkeypatch.setattr(
        auth_mod.google_id_token,
        "verify_oauth2_token",
        lambda *_a, **_kw: {"email": email, "name": "Coach", "email_verified": True},
    )
    cfg_cloud = Settings(
        environment="cloud",
        runtime_dir=rt,
        gcs_bucket="rm-test-bucket",
        google_client_id="test-client-id",
        allow_open_signup=True,
        allow_local_dev_bypass=False,
    )
    RuntimeStateStore(cfg_cloud).put_record(
        "matches",
        "ytCloudMatch1",
        {
            "id": "ytCloudMatch1",
            "title": "YouTube Match Cloud",
            "owner_email": email,
            "gcs_object": f"uploads/{user_hash}/old_clip.mp4",
            "video_url": "https://www.youtube.com/watch?v=7IAgX1R-Da8",
            "athlete_a": {"name": "Alex"},
            "athlete_b": {"name": "Rival"},
            "events": [{"id": "e1", "video_sec": 15.0, "actor": "A", "call": "+2 PTS"}],
        },
    )
    monkeypatch.setattr(
        main_mod,
        "_try_mint_gcs_resumable_session_url",
        lambda *_a, **_kw: "https://storage.googleapis.com/upload/resumable/abc",
    )
    app_cloud = create_app(cfg_cloud)
    client_cloud = TestClient(app_cloud)
    auth_hdrs = {"Authorization": "Bearer cloud-tok"}

    assert (
        client_cloud.post(
            "/api/matches/ytCloudMatch1/attach-video/init",
            json={"filename": "match.mp4", "content_type": "video/mp4", "size_bytes": 10240},
        ).status_code
        == 401
    )

    init_resumable = client_cloud.post(
        "/api/matches/ytCloudMatch1/attach-video/init",
        headers=auth_hdrs,
        json={"filename": "match.mp4", "content_type": "video/mp4", "size_bytes": 10240},
    )
    assert init_resumable.status_code == 200
    res_data = init_resumable.json()
    assert res_data["upload_strategy"] == "gcs_resumable"
    assert res_data["gcs_object"].startswith(f"uploads/{user_hash}/att_")

    monkeypatch.setattr(main_mod, "_try_mint_gcs_resumable_session_url", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        main_mod,
        "_try_mint_gcs_signed_put_url",
        lambda *_a, **_kw: "https://storage.googleapis.com/signed-put/abc",
    )
    init_signed = client_cloud.post(
        "/api/matches/ytCloudMatch1/attach-video/init",
        headers=auth_hdrs,
        json={"filename": "match.mov", "content_type": "video/quicktime", "size_bytes": 10240},
    )
    assert init_signed.status_code == 200
    assert init_signed.json()["upload_strategy"] == "gcs_signed_put"

    # Reject wrong user prefix or traversal
    assert (
        client_cloud.post(
            "/api/matches/ytCloudMatch1/attach-video",
            headers=auth_hdrs,
            json={"gcs_object": "uploads/otheruser123/stolen.mp4"},
        ).status_code
        == 400
    )
    assert (
        client_cloud.post(
            "/api/matches/ytCloudMatch1/attach-video",
            headers=auth_hdrs,
            json={"gcs_object": f"uploads/{user_hash}/../escape.mp4"},
        ).status_code
        == 400
    )

    # Reject when GCS HEAD fails or object is absent
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "fake-tok")

    def _head_err(*_a: object, **_kw: object) -> httpx.Response:
        raise httpx.ConnectError("head timeout")

    monkeypatch.setattr(httpx, "head", _head_err)
    assert main_mod._gcs_object_exists(res_data["gcs_object"], cfg_cloud) is False
    assert (
        client_cloud.post(
            "/api/matches/ytCloudMatch1/attach-video",
            headers=auth_hdrs,
            json={"gcs_object": res_data["gcs_object"]},
        ).status_code
        == 400
    )

    # Succeed when GCS object exists
    monkeypatch.setattr(httpx, "head", lambda *_a, **_kw: httpx.Response(200))
    main_mod._GCS_OBJECT_SIZE_CACHE[("rm-test-bucket", f"uploads/{user_hash}/old_clip.mp4")] = 999
    stale_mp4 = rt / "matches" / "ytCloudMatch1.mp4"
    stale_mp4.write_bytes(b"stale")
    attached = client_cloud.post(
        "/api/matches/ytCloudMatch1/attach-video",
        headers=auth_hdrs,
        json={"gcs_object": res_data["gcs_object"]},
    )
    assert attached.status_code == 200
    att_body = attached.json()
    assert att_body["video_source"] == "gcs"
    assert att_body["youtube_url"] == "https://www.youtube.com/watch?v=7IAgX1R-Da8"
    assert att_body["match"]["gcs_object"] == res_data["gcs_object"]
    assert att_body["match"]["video_url"] == "/api/matches/ytCloudMatch1/video"
    assert att_body["match"]["video_path"] == ""
    assert not stale_mp4.exists()
    assert ("rm-test-bucket", f"uploads/{user_hash}/old_clip.mp4") not in main_mod._GCS_OBJECT_SIZE_CACHE

    # Cloud multipart attach also clears cached GCS size and finalizes storage
    monkeypatch.setattr(
        main_mod,
        "_upload_match_mp4_to_gcs",
        lambda _p, mid, _s: f"matches/{mid}.mp4",
    )
    main_mod._GCS_OBJECT_SIZE_CACHE[("rm-test-bucket", res_data["gcs_object"])] = 1234
    resp_cloud_file = client_cloud.post(
        "/api/matches/ytCloudMatch1/attach-video-file",
        headers=auth_hdrs,
        files={"file": ("cloud_direct.mp4", sample_mp4.read_bytes(), "video/mp4")},
    )
    assert resp_cloud_file.status_code == 200
    assert resp_cloud_file.json()["video_source"] == "gcs"
    assert ("rm-test-bucket", res_data["gcs_object"]) not in main_mod._GCS_OBJECT_SIZE_CACHE


def test_attach_match_video_google_photos_and_drive_flows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import json
    from collections.abc import AsyncIterator

    import rollmetrics.auth as auth_mod
    import rollmetrics.main as main_mod
    import rollmetrics.video.google_photos as gp_mod
    from rollmetrics.storage import RuntimeStateStore

    rt = tmp_path / "runtime_cloud_attach"
    matches_dir = rt / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    email = "coach@example.com"
    user_hash = hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]
    yt_url = "https://www.youtube.com/watch?v=7IAgX1R-Da8"
    valid_gp_url = "https://lh3.googleusercontent.com/lr/sample-match-video-url"
    drive_file_id = "1AbCdEfGhIjKlMnOpQrStUvWxYz"
    drive_share_url = f"https://drive.google.com/file/d/{drive_file_id}/view?usp=sharing"

    # Attaching source videos must never touch daily analysis quota
    def _no_quota(*_a: object, **_kw: object) -> dict[str, Any]:
        raise AssertionError("Attach endpoints must not consume analysis quota")

    monkeypatch.setattr(main_mod, "check_and_record_daily_quota", _no_quota)

    cfg_local = Settings(
        environment="local",
        runtime_dir=rt,
        gcs_bucket="",
        allow_local_dev_bypass=True,
    )
    (matches_dir / "ytLocalGp1.json").write_text(
        json.dumps(
            {
                "id": "ytLocalGp1",
                "title": "YouTube Match Photos",
                "owner_email": email,
                "video_url": yt_url,
                "athlete_a": {"name": "Alex"},
                "athlete_b": {"name": "Rival"},
                "events": [{"id": "e1", "video_sec": 12.0, "actor": "A", "call": "+2 PTS"}],
            }
        ),
        encoding="utf-8",
    )
    (matches_dir / "plainLocal1.json").write_text(
        json.dumps(
            {
                "id": "plainLocal1",
                "title": "Plain Match Drive",
                "owner_email": email,
                "video_url": "/api/matches/plainLocal1/video",
                "athlete_a": {"name": "Alex"},
                "athlete_b": {"name": "Rival"},
                "events": [],
            }
        ),
        encoding="utf-8",
    )

    app_local = create_app(cfg_local)
    client_local = TestClient(app_local)

    # Demo user receives 403 on both attach endpoints
    demo_hdrs = {"Authorization": f"Bearer {auth_mod.DEMO_USER_TOKEN}"}
    assert (
        client_local.post(
            "/api/matches/ytLocalGp1/attach-video/google-photos",
            headers=demo_hdrs,
            json={"access_token": "tok-1234567890", "base_url": valid_gp_url},
        ).status_code
        == 403
    )
    assert (
        client_local.post(
            "/api/matches/ytLocalGp1/attach-video/google-drive",
            headers=demo_hdrs,
            json={"drive_url": drive_share_url},
        ).status_code
        == 403
    )

    # Google Photos: 400 invalid base_url
    bad_gp_url = client_local.post(
        "/api/matches/ytLocalGp1/attach-video/google-photos",
        json={"access_token": "tok-1234567890", "base_url": "https://evil.example.com/video.mp4"},
    )
    assert bad_gp_url.status_code == 400
    assert bad_gp_url.json()["detail"] == "Invalid Google Photos media URL."

    # Google Photos: 400 ValueError cleans up temp file
    async def _gp_value_err(_tok: str, _url: str, dest: Path, *, max_bytes: int = 0) -> int:
        assert max_bytes == main_mod.ATTACH_VIDEO_MAX_BYTES
        dest.write_bytes(b"partial")
        raise ValueError("Invalid Google Photos stream")

    monkeypatch.setattr(gp_mod, "download_google_photos_video", _gp_value_err)
    resp_gp_val = client_local.post(
        "/api/matches/ytLocalGp1/attach-video/google-photos",
        json={"access_token": "tok-1234567890", "base_url": valid_gp_url, "filename": "clip.avi"},
    )
    assert resp_gp_val.status_code == 400
    assert "Invalid Google Photos stream" in resp_gp_val.json()["detail"]
    assert list(matches_dir.glob("ytLocalGp1.*.gphotos*")) == []

    # Google Photos: streaming max_bytes ValueError maps to 413 and cleans up temp file
    async def _gp_stream_too_large(_tok: str, _url: str, dest: Path, *, max_bytes: int = 0) -> int:
        assert max_bytes == main_mod.ATTACH_VIDEO_MAX_BYTES
        dest.write_bytes(b"partial")
        raise ValueError("Google Photos video exceeds maximum supported size.")

    monkeypatch.setattr(gp_mod, "download_google_photos_video", _gp_stream_too_large)
    resp_gp_stream_413 = client_local.post(
        "/api/matches/ytLocalGp1/attach-video/google-photos",
        json={"access_token": "tok-1234567890", "base_url": valid_gp_url},
    )
    assert resp_gp_stream_413.status_code == 413
    assert resp_gp_stream_413.json()["detail"] == "Google Photos video exceeds 500 MiB limit."
    assert list(matches_dir.glob("ytLocalGp1.*.gphotos*")) == []

    # Google Photos: 502 httpx.HTTPError cleans up temp file
    async def _gp_http_err(_tok: str, _url: str, dest: Path, *, max_bytes: int = 0) -> int:
        assert max_bytes == main_mod.ATTACH_VIDEO_MAX_BYTES
        dest.write_bytes(b"partial")
        raise httpx.ConnectError("upstream down")

    monkeypatch.setattr(gp_mod, "download_google_photos_video", _gp_http_err)
    resp_gp_502 = client_local.post(
        "/api/matches/ytLocalGp1/attach-video/google-photos",
        json={"access_token": "tok-1234567890", "base_url": valid_gp_url},
    )
    assert resp_gp_502.status_code == 502
    assert (
        resp_gp_502.json()["detail"]
        == "Failed to download video from Google Photos. Please try again."
    )
    assert list(matches_dir.glob("ytLocalGp1.*.gphotos*")) == []

    # Google Photos: 400 empty downloaded file
    async def _gp_empty(_tok: str, _url: str, dest: Path, *, max_bytes: int = 0) -> int:
        assert max_bytes == main_mod.ATTACH_VIDEO_MAX_BYTES
        dest.write_bytes(b"")
        return 0

    monkeypatch.setattr(gp_mod, "download_google_photos_video", _gp_empty)
    resp_gp_empty = client_local.post(
        "/api/matches/ytLocalGp1/attach-video/google-photos",
        json={"access_token": "tok-1234567890", "base_url": valid_gp_url},
    )
    assert resp_gp_empty.status_code == 400
    assert list(matches_dir.glob("ytLocalGp1.*.gphotos*")) == []

    # Google Photos: 413 post-download oversized file check (defense in depth)
    async def _gp_big(_tok: str, _url: str, dest: Path, *, max_bytes: int = 0) -> int:
        assert max_bytes == 16
        dest.write_bytes(b"x" * 64)
        return 64

    monkeypatch.setattr(gp_mod, "download_google_photos_video", _gp_big)
    monkeypatch.setattr(main_mod, "ATTACH_VIDEO_MAX_BYTES", 16)
    resp_gp_413 = client_local.post(
        "/api/matches/ytLocalGp1/attach-video/google-photos",
        json={"access_token": "tok-1234567890", "base_url": valid_gp_url},
    )
    assert resp_gp_413.status_code == 413
    assert list(matches_dir.glob("ytLocalGp1.*.gphotos*")) == []
    monkeypatch.setattr(main_mod, "ATTACH_VIDEO_MAX_BYTES", 500 * 1024 * 1024)

    # Google Photos: happy path preserves youtube_url, updates video_source, handles valid .mov suffix
    gp_payload = b"G" * 2048
    seen_gp_calls: list[tuple[str, str, str, int]] = []

    async def _gp_ok(tok: str, url: str, dest: Path, *, max_bytes: int = 0) -> int:
        seen_gp_calls.append((tok, url, dest.suffix, max_bytes))
        dest.write_bytes(gp_payload)
        return len(gp_payload)

    monkeypatch.setattr(gp_mod, "download_google_photos_video", _gp_ok)
    stale_local = matches_dir / "ytLocalGp1.mp4"
    stale_local.write_bytes(b"old-stale-bytes")
    resp_gp_ok = client_local.post(
        "/api/matches/ytLocalGp1/attach-video/google-photos",
        json={
            "access_token": "gp-token-1234567890",
            "base_url": valid_gp_url,
            "filename": "match_clip.MOV",
        },
    )
    assert resp_gp_ok.status_code == 200
    gp_body = resp_gp_ok.json()
    assert seen_gp_calls == [
        ("gp-token-1234567890", valid_gp_url, ".mov", main_mod.ATTACH_VIDEO_MAX_BYTES)
    ]
    assert gp_body["video_source"] == "local"
    assert gp_body["youtube_url"] == yt_url
    assert gp_body["match"]["youtube_url"] == yt_url
    assert gp_body["match"]["video_url"] == "/api/matches/ytLocalGp1/video"
    assert (matches_dir / "ytLocalGp1.mp4").read_bytes() == gp_payload
    assert list(matches_dir.glob("ytLocalGp1.*.gphotos*")) == []

    # Google Drive: 400 invalid Drive URL (HTTP URL and hyphenated slug)
    for bad_drive_input in (
        "https://example.com/not-a-drive-link",
        "not-a-drive-url",
        "not-a-valid-drive-url",
    ):
        resp_gd_bad = client_local.post(
            "/api/matches/ytLocalGp1/attach-video/google-drive",
            json={"drive_url": bad_drive_input},
        )
        assert resp_gd_bad.status_code == 400
        assert (
            resp_gd_bad.json()["detail"]
            == "Provide a valid shared Google Drive video URL or file ID."
        )

    # Reusable fake streaming httpx.AsyncClient for Google Drive tests
    recorded_drive_reqs: list[dict[str, Any]] = []
    drive_behavior: dict[str, Any] = {
        "status_code": 200,
        "headers": {"content-type": "video/mp4"},
        "chunks": [b"D" * 2048],
        "error": None,
    }

    class _FakeDriveStreamResponse:
        def __init__(self, req_url: str) -> None:
            self.status_code = int(drive_behavior["status_code"])
            self.headers = dict(drive_behavior["headers"])
            self._req = httpx.Request("GET", req_url)

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                resp = httpx.Response(self.status_code, request=self._req)
                raise httpx.HTTPStatusError("drive error", request=self._req, response=resp)

        async def aiter_bytes(self, chunk_size: int = 1024 * 1024) -> AsyncIterator[bytes]:
            assert chunk_size == 1024 * 1024
            if drive_behavior["error"] is not None:
                raise drive_behavior["error"]
            for ch in drive_behavior["chunks"]:
                yield ch

    class _FakeDriveAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        def stream(
            self,
            method: str,
            url: str,
            headers: dict[str, str] | None = None,
        ) -> _FakeDriveStreamResponse:
            recorded_drive_reqs.append(
                {
                    "method": method,
                    "url": url,
                    "headers": dict(headers or {}),
                    "client_kwargs": dict(self.kwargs),
                }
            )
            return _FakeDriveStreamResponse(url)

    monkeypatch.setattr(main_mod.httpx, "AsyncClient", _FakeDriveAsyncClient)

    # Google Drive: 400 HTML interstitial / non-shared page
    drive_behavior.update(
        {
            "status_code": 200,
            "headers": {"content-type": "text/html; charset=utf-8"},
            "chunks": [b"<html>Sign in</html>"],
            "error": None,
        }
    )
    resp_gd_html = client_local.post(
        "/api/matches/plainLocal1/attach-video/google-drive",
        json={"drive_url": drive_share_url},
    )
    assert resp_gd_html.status_code == 400
    assert (
        resp_gd_html.json()["detail"]
        == "Could not download from Google Drive. Make sure link sharing is set to 'Anyone with the link'."
    )
    assert list(matches_dir.glob("plainLocal1.*.gdrive.mp4")) == []

    # Google Drive: 400 empty stream
    drive_behavior.update(
        {
            "status_code": 200,
            "headers": {"content-type": "video/mp4"},
            "chunks": [],
            "error": None,
        }
    )
    resp_gd_empty = client_local.post(
        "/api/matches/plainLocal1/attach-video/google-drive",
        json={"drive_url": drive_share_url},
    )
    assert resp_gd_empty.status_code == 400
    assert resp_gd_empty.json()["detail"] == "Google Drive file returned empty content."
    assert list(matches_dir.glob("plainLocal1.*.gdrive.mp4")) == []

    # Google Drive: 413 oversized stream
    drive_behavior.update(
        {
            "status_code": 200,
            "headers": {"content-type": "video/mp4"},
            "chunks": [b"1" * 10, b"2" * 10],
            "error": None,
        }
    )
    monkeypatch.setattr(main_mod, "ATTACH_VIDEO_MAX_BYTES", 15)
    resp_gd_413 = client_local.post(
        "/api/matches/plainLocal1/attach-video/google-drive",
        json={"drive_url": drive_share_url},
    )
    assert resp_gd_413.status_code == 413
    assert list(matches_dir.glob("plainLocal1.*.gdrive.mp4")) == []
    monkeypatch.setattr(main_mod, "ATTACH_VIDEO_MAX_BYTES", 500 * 1024 * 1024)

    # Google Drive: 502 httpx.HTTPStatusError (404 from Drive) and ConnectError during stream
    drive_behavior.update(
        {
            "status_code": 404,
            "headers": {"content-type": "application/json"},
            "chunks": [],
            "error": None,
        }
    )
    resp_gd_502_status = client_local.post(
        "/api/matches/plainLocal1/attach-video/google-drive",
        json={"drive_url": drive_share_url},
    )
    assert resp_gd_502_status.status_code == 502
    assert resp_gd_502_status.json()["detail"] == "Failed to download Google Drive video."

    drive_behavior.update(
        {
            "status_code": 200,
            "headers": {"content-type": "video/mp4"},
            "chunks": [],
            "error": httpx.ConnectError("stream interrupted"),
        }
    )
    resp_gd_502_net = client_local.post(
        "/api/matches/plainLocal1/attach-video/google-drive",
        json={"drive_url": drive_share_url},
    )
    assert resp_gd_502_net.status_code == 502
    assert resp_gd_502_net.json()["detail"] == "Failed to download Google Drive video."
    assert list(matches_dir.glob("plainLocal1.*.gdrive.mp4")) == []

    # Google Drive: shared link happy path (no access_token, non-YouTube match)
    drive_bytes = b"V" * 2048
    drive_behavior.update(
        {
            "status_code": 200,
            "headers": {"content-type": "video/mp4"},
            "chunks": [drive_bytes[:1024], drive_bytes[1024:]],
            "error": None,
        }
    )
    recorded_drive_reqs.clear()
    resp_gd_shared = client_local.post(
        "/api/matches/plainLocal1/attach-video/google-drive",
        json={"drive_url": drive_share_url},
    )
    assert resp_gd_shared.status_code == 200
    gd_shared_body = resp_gd_shared.json()
    assert gd_shared_body["video_source"] == "local"
    assert gd_shared_body["youtube_url"] == ""
    assert (matches_dir / "plainLocal1.mp4").read_bytes() == drive_bytes
    assert recorded_drive_reqs == [
        {
            "method": "GET",
            "url": (
                f"https://drive.usercontent.google.com/download"
                f"?id={drive_file_id}&export=download&confirm=t"
            ),
            "headers": {},
            "client_kwargs": {"timeout": 180.0, "follow_redirects": True},
        }
    ]

    # Cloud mode: 401 unauth + OAuth Bearer Drive happy path + Photos cloud GCS cache clearing
    monkeypatch.setattr(
        auth_mod.google_id_token,
        "verify_oauth2_token",
        lambda *_a, **_kw: {"email": email, "name": "Coach", "email_verified": True},
    )
    cfg_cloud = Settings(
        environment="cloud",
        runtime_dir=rt,
        gcs_bucket="rm-attach-bucket",
        google_client_id="test-client-id",
        allow_open_signup=True,
        allow_local_dev_bypass=False,
    )
    old_gcs_obj = f"uploads/{user_hash}/legacy.mp4"
    RuntimeStateStore(cfg_cloud).put_record(
        "matches",
        "ytCloudAttach1",
        {
            "id": "ytCloudAttach1",
            "title": "Cloud Match Attach",
            "owner_email": email,
            "gcs_object": old_gcs_obj,
            "video_url": yt_url,
            "athlete_a": {"name": "Alex"},
            "athlete_b": {"name": "Rival"},
            "events": [{"id": "e1", "video_sec": 8.0, "actor": "A", "call": "+2 PTS"}],
        },
    )
    app_cloud = create_app(cfg_cloud)
    client_cloud = TestClient(app_cloud)
    auth_hdrs = {"Authorization": "Bearer cloud-attach-tok"}

    # 401 unauthenticated in cloud mode for both routes
    assert (
        client_cloud.post(
            "/api/matches/ytCloudAttach1/attach-video/google-photos",
            json={"access_token": "tok-1234567890", "base_url": valid_gp_url},
        ).status_code
        == 401
    )
    assert (
        client_cloud.post(
            "/api/matches/ytCloudAttach1/attach-video/google-drive",
            json={"drive_url": drive_share_url},
        ).status_code
        == 401
    )

    monkeypatch.setattr(
        main_mod,
        "_upload_match_mp4_to_gcs",
        lambda _p, mid, _s: f"matches/{mid}.mp4",
    )

    # Drive OAuth Bearer happy path in cloud mode preserves youtube_url and clears GCS cache
    main_mod._GCS_OBJECT_SIZE_CACHE[("rm-attach-bucket", old_gcs_obj)] = 1111
    main_mod._GCS_OBJECT_SIZE_CACHE[("rm-attach-bucket", "matches/ytCloudAttach1.mp4")] = 2222
    stale_cloud_mp4 = matches_dir / "ytCloudAttach1.mp4"
    stale_cloud_mp4.write_bytes(b"stale-local-copy")
    recorded_drive_reqs.clear()

    resp_gd_oauth = client_cloud.post(
        "/api/matches/ytCloudAttach1/attach-video/google-drive",
        headers=auth_hdrs,
        json={"drive_url": drive_file_id, "access_token": "drive-oauth-secret-123"},
    )
    assert resp_gd_oauth.status_code == 200
    gd_oauth_body = resp_gd_oauth.json()
    assert gd_oauth_body["video_source"] == "gcs"
    assert gd_oauth_body["youtube_url"] == yt_url
    assert gd_oauth_body["match"]["youtube_url"] == yt_url
    assert gd_oauth_body["match"]["gcs_object"] == "matches/ytCloudAttach1.mp4"
    assert gd_oauth_body["match"]["video_url"] == "/api/matches/ytCloudAttach1/video"
    assert not stale_cloud_mp4.exists()
    assert ("rm-attach-bucket", old_gcs_obj) not in main_mod._GCS_OBJECT_SIZE_CACHE
    assert ("rm-attach-bucket", "matches/ytCloudAttach1.mp4") not in main_mod._GCS_OBJECT_SIZE_CACHE
    assert recorded_drive_reqs == [
        {
            "method": "GET",
            "url": f"https://www.googleapis.com/drive/v3/files/{drive_file_id}?alt=media",
            "headers": {"Authorization": "Bearer drive-oauth-secret-123"},
            "client_kwargs": {"timeout": 180.0, "follow_redirects": True},
        }
    ]

    # Photos happy path in cloud mode with fallback suffix (.unknown -> .mp4)
    seen_gp_calls.clear()
    main_mod._GCS_OBJECT_SIZE_CACHE[("rm-attach-bucket", "matches/ytCloudAttach1.mp4")] = 3333
    resp_gp_cloud = client_cloud.post(
        "/api/matches/ytCloudAttach1/attach-video/google-photos",
        headers=auth_hdrs,
        json={
            "access_token": "gp-cloud-token-1234",
            "base_url": valid_gp_url,
            "filename": "match_video.unknown",
        },
    )
    assert resp_gp_cloud.status_code == 200
    gp_cloud_body = resp_gp_cloud.json()
    assert seen_gp_calls == [
        ("gp-cloud-token-1234", valid_gp_url, ".mp4", main_mod.ATTACH_VIDEO_MAX_BYTES)
    ]
    assert gp_cloud_body["video_source"] == "gcs"
    assert gp_cloud_body["youtube_url"] == yt_url
    assert ("rm-attach-bucket", "matches/ytCloudAttach1.mp4") not in main_mod._GCS_OBJECT_SIZE_CACHE


def test_probe_video_fps_and_parser_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types as _types

    from rollmetrics.video import highlight_reel as hr

    vid_30 = _make_test_mp4(tmp_path / "src_30.mp4", duration=2.0, with_audio=False, fps=30)
    vid_60 = _make_test_mp4(tmp_path / "src_60.mp4", duration=2.0, with_audio=False, fps=60)
    assert abs(_probe_video_fps(vid_30) - 30.0) < 0.2
    assert abs(_probe_video_fps(vid_60) - 60.0) < 0.2
    assert _probe_video_fps(tmp_path / "missing.mp4") == 30.0

    # Parser edge cases: fractions, decimals, zero denominator, N/A, out of bounds, invalid text
    assert hr._parse_fps_ratio("30000/1001") == 29.97
    assert hr._parse_fps_ratio("59.94") == 59.94
    assert hr._parse_fps_ratio("0/0") is None
    assert hr._parse_fps_ratio("N/A") is None
    assert hr._parse_fps_ratio("30/0") is None
    assert hr._parse_fps_ratio("bad_fps") is None
    assert hr._parse_fps_ratio("1000/1") is None

    # Prefer avg_frame_rate, fall back to r_frame_rate when avg_frame_rate is 0/0
    monkeypatch.setattr(
        hr.subprocess,
        "run",
        lambda *_a, **_kw: _types.SimpleNamespace(
            returncode=0,
            stdout="garbage_line\nr_frame_rate=60/1\navg_frame_rate=0/0\n",
        ),
    )
    assert _probe_video_fps(vid_30) == 60.0

    # Non-zero ffprobe returncode -> fallback 30.0
    monkeypatch.setattr(
        hr.subprocess,
        "run",
        lambda *_a, **_kw: _types.SimpleNamespace(returncode=1, stdout=""),
    )
    assert _probe_video_fps(vid_30) == 30.0

    # Missing ffprobe binary -> fallback 30.0
    monkeypatch.setattr(
        hr,
        "resolve_binary",
        lambda _b: (_ for _ in ()).throw(FileNotFoundError("no ffprobe")),
    )
    assert _probe_video_fps(vid_30) == 30.0


def test_before_after_windows_full_height_crop_and_smooth_gimbal() -> None:
    from rollmetrics.video import highlight_reel as hr

    # 1. Exact before/after windows (lead_in=5.5/6.5, tail=4.0/5.5) and +1.5s merge threshold
    events = [
        {"id": "std", "video_sec": 20.0, "actor": "A", "call": "TAKEDOWN (+2)", "pts_a": 2, "pts_b": 0},
        {"id": "fin", "video_sec": 60.0, "actor": "A", "call": "SUBMISSION", "is_finish": True},
    ]
    clips = select_highlight_clips(events, video_duration_sec=100.0)
    assert len(clips) == 2
    assert clips[0].start_sec == 14.5 and clips[0].end_sec == 24.0
    assert clips[1].start_sec == 53.5 and clips[1].end_sec == 65.5

    # Two standard events separated by 11.0s have [14.5, 24.0] and [25.5, 35.0] -> gap 1.5s merges
    merged_boundary = select_highlight_clips(
        [
            {"id": "m1", "video_sec": 20.0, "actor": "A", "call": "TAKEDOWN (+2)"},
            {"id": "m2", "video_sec": 31.0, "actor": "A", "call": "GUARD PASS (+3)"},
        ],
        video_duration_sec=100.0,
    )
    assert len(merged_boundary) == 1
    assert merged_boundary[0].start_sec == 14.5 and merged_boundary[0].end_sec == 35.0

    # Separate standard events with gap 1.6s stay separate; also exercise max_clips break
    separate = select_highlight_clips(
        [
            {"id": "s1", "video_sec": 20.0, "actor": "A", "call": "TAKEDOWN (+2)"},
            {"id": "s2", "video_sec": 31.1, "actor": "A", "call": "GUARD PASS (+3)"},
            {"id": "s3", "video_sec": 70.0, "actor": "A", "call": "MOUNT (+4)"},
        ],
        video_duration_sec=120.0,
        max_clips=2,
    )
    assert len(separate) == 2
    assert [c.event_id for c in separate] == ["s2", "s3"]

    # 2. Full-height 9:16 crop on 1280x720 landscape video -> 404x720, y=0
    cw, ch, cx, cy = compute_crop_rect(1280, 720, 720, 1280, action_box=(0.25, 0.20, 0.55, 0.80))
    assert (cw, ch, cy) == (404, 720, 0)
    assert 0 <= cx <= 1280 - 404

    cw_n, ch_n, cx_n, cy_n = compute_crop_rect(1280, 720, 720, 1280, action_box=None)
    assert (cw_n, ch_n, cy_n) == (404, 720, 0)
    assert cx_n == 438

    # 3. Bidirectional Gaussian smoothing + symmetric velocity limiting
    assert hr._gaussian_smooth_1d([0.5], sigma=1.4) == [0.5]
    assert hr._gaussian_smooth_1d([0.2, 0.8], sigma=0.0) == [0.2, 0.8]
    assert hr._limit_velocity_1d([0.0], [0.5], max_pan_speed=0.2) == [0.5]

    step_kfs = [
        (0.0, 0.2, 0.5),
        (0.5, 0.2, 0.5),
        (1.0, 0.2, 0.5),
        (1.5, 0.8, 0.5),
        (2.0, 0.8, 0.5),
        (2.5, 0.8, 0.5),
    ]
    smooth_step = _smooth_trajectory(step_kfs, max_pan_speed=0.20, sigma=1.4)
    assert len(smooth_step) == len(step_kfs)
    # Velocity bound obeyed across every step
    for i in range(1, len(smooth_step)):
        dt = smooth_step[i][0] - smooth_step[i - 1][0]
        speed = abs(smooth_step[i][1] - smooth_step[i - 1][1]) / dt
        assert speed <= 0.20 + 1e-3
    # Symmetry around midpoint (zero phase lag)
    assert abs((smooth_step[0][1] + smooth_step[-1][1]) - 1.0) < 1e-3
    assert abs((smooth_step[2][1] + smooth_step[3][1]) - 1.0) < 1e-3

    # 4. Dense piecewise-linear expression (35 knots, >36 knot subsampling, close timestamps, flat hold)
    dense_35 = [(i * 0.25, 100.0 + 300.0 * np.sin(i / 6.0) ** 2) for i in range(35)]
    expr_35 = build_piecewise_linear_expr(dense_35, max_val=876)
    assert expr_35.startswith("clip(if(lt(t,") and expr_35.endswith(",0,876)")

    # >36 knots with close/duplicate timestamps and a flat segment
    dense_50 = [(0.0, 120.0), (0.005, 125.0)] + [
        (0.2 * i, 125.0 if i < 10 else 125.0 + 15.0 * (i - 10)) for i in range(1, 50)
    ]
    expr_50 = build_piecewise_linear_expr(dense_50, max_val=876)
    assert expr_50.startswith("clip(if(lt(t,") and expr_50.endswith(",0,876)")
    # Flat hold simplifies cleanly without redundant slope math
    assert ",125.0," in expr_50 or "(125.0)" not in expr_50

    # 5. Cache key includes RENDER_PIPELINE_VERSION
    assert RENDER_PIPELINE_VERSION == "v4"
    k_v4 = build_reel_cache_key(
        "m1",
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=True,
        show_overlays=False,
        clips=[{"start_sec": 1.0, "end_sec": 5.0}],
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hr, "RENDER_PIPELINE_VERSION", "v3")
        k_v3 = build_reel_cache_key(
            "m1",
            aspect_ratio="9:16",
            smart_crop=True,
            keep_audio=True,
            show_overlays=False,
            clips=[{"start_sec": 1.0, "end_sec": 5.0}],
        )
    assert k_v4 != k_v3


def test_zero_ghosting_30fps_realtime_and_60fps_crisp_slowmo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_30 = _make_test_mp4(tmp_path / "long_30fps.mp4", duration=7.0, with_audio=True, fps=30)
    src_60 = _make_test_mp4(tmp_path / "long_60fps.mp4", duration=7.0, with_audio=True, fps=60)

    captured_filters: list[str] = []
    orig_run = subprocess.run

    def _capture(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "-filter_complex" in cmd:
            idx = cmd.index("-filter_complex")
            if idx + 1 < len(cmd):
                captured_filters.append(str(cmd[idx + 1]))
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _capture)

    # 30fps clip >= 6.0s renders at crisp 1.0x with ZERO minterpolate and ZERO atempo warp
    out_30 = tmp_path / "reel_30.mp4"
    res_30 = render_highlight_reel(
        src_30,
        clips=[{"start_sec": 0.0, "end_sec": 6.5, "call": "TAKEDOWN (+2)", "detail": "Double Leg"}],
        output_path=out_30,
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=False,
        show_watermark=True,
    )
    assert out_30.is_file()
    assert res_30["renderer_version"] == RENDER_PIPELINE_VERSION
    assert abs(res_30["duration_sec"] - 6.5) < 0.1
    assert len(captured_filters) == 1
    assert "minterpolate" not in captured_filters[0]
    assert "atempo" not in captured_filters[0]

    # 60fps clip >= 6.0s applies crisp 0.50x slow-mo on final 1.5s using setpts=2.0*(PTS-STARTPTS),fps=30
    captured_filters.clear()
    out_60 = tmp_path / "reel_60.mp4"
    res_60 = render_highlight_reel(
        src_60,
        clips=[{"start_sec": 0.0, "end_sec": 6.5, "call": "SUBMISSION", "detail": "Armbar"}],
        output_path=out_60,
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=False,
        show_watermark=True,
    )
    assert out_60.is_file()
    assert abs(res_60["duration_sec"] - 8.0) < 0.1
    assert len(captured_filters) == 1
    fc_60 = captured_filters[0]
    assert "minterpolate" not in fc_60
    assert "setpts=2.0*(PTS-STARTPTS),fps=30" in fc_60
    assert "atempo=0.50" in fc_60


def test_onnx_tracker_integration_lazy_fallback_and_main_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import sys
    import types as _types

    import rollmetrics.video as _video_pkg
    from rollmetrics.storage import RuntimeStateStore
    from rollmetrics.video import highlight_reel as hr

    src = _make_test_mp4(tmp_path / "tracked_src.mp4", duration=5.0, with_audio=False, size="640x360")

    # 1. Mocked athlete_tracker primary path succeeds -> skips _build_match_background_model
    profile_calls: list[dict[str, Any]] = []
    track_calls: list[dict[str, Any]] = []
    bg_calls: list[int] = []

    fake_tracker_mod = _types.ModuleType("rollmetrics.video.athlete_tracker")

    def _is_avail() -> bool:
        return True

    def _build_profile(
        video_path: Path,
        *,
        duration_sec: float,
        ffmpeg_bin: str,
        tmp_dir: Path,
        athlete_gi_colors: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        profile_calls.append(
            {
                "video_path": video_path,
                "duration_sec": duration_sec,
                "athlete_gi_colors": athlete_gi_colors,
            }
        )
        return {"profile": "mock"}

    def _track_onnx(
        video_path: Path,
        *,
        start_sec: float,
        dur_sec: float,
        ffmpeg_bin: str,
        tmp_dir: Path,
        clip_idx: int,
        profile: Any,
        src_w: int,
        src_h: int,
        fg_w: int,
        fg_h: int,
    ) -> tuple[tuple[int, int, int, int], list[tuple[float, float, float]]] | None:
        track_calls.append({"clip_idx": clip_idx, "profile": profile, "src_w": src_w, "src_h": src_h})
        # Dense 35-knot smooth panning trajectory verified end-to-end in ffmpeg!
        dense_traj = [
            (round(dur_sec * i / 34.0, 3), round(0.35 + 0.30 * (i / 34.0), 4), 0.5)
            for i in range(35)
        ]
        return (202, 360, 120, 0), dense_traj

    fake_tracker_mod.is_onnx_tracker_available = _is_avail  # type: ignore[attr-defined]
    fake_tracker_mod.build_match_athlete_profile = _build_profile  # type: ignore[attr-defined]
    fake_tracker_mod.track_athletes_onnx = _track_onnx  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "rollmetrics.video.athlete_tracker", fake_tracker_mod)
    monkeypatch.setattr(_video_pkg, "athlete_tracker", fake_tracker_mod, raising=False)
    monkeypatch.setattr(
        hr,
        "_build_match_background_model",
        lambda *_a, **_kw: bg_calls.append(1) or None,
    )

    out_onnx = tmp_path / "out_onnx.mp4"
    res_onnx = render_highlight_reel(
        src,
        clips=[{"start_sec": 0.5, "end_sec": 3.5, "call": "SWEEP (+2)", "detail": "Half Guard"}],
        output_path=out_onnx,
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=False,
        show_overlays=False,
        show_watermark=False,
        athlete_gi_colors=("white", "blue"),
    )
    assert out_onnx.is_file() and res_onnx["size_bytes"] > 1000
    assert len(profile_calls) == 1
    assert profile_calls[0]["athlete_gi_colors"] == ("white", "blue")
    assert len(track_calls) == 1
    assert bg_calls == []

    # 1b. Close-up wide-span ONNX crop (>9:16 aspect) composites sharp foreground over blurred ambient bleed
    fake_tracker_mod.track_athletes_onnx = lambda *_a, **_kw: (  # type: ignore[attr-defined]
        (460, 360, 90, 0),
        [(0.0, 0.5, 0.5), (3.0, 0.5, 0.5)],
    )
    out_onnx_wide = tmp_path / "out_onnx_wide.mp4"
    res_onnx_wide = render_highlight_reel(
        src,
        clips=[{"start_sec": 0.5, "end_sec": 3.5, "call": "GUARD PASS (+3)", "detail": "Half Guard"}],
        output_path=out_onnx_wide,
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=False,
        show_overlays=False,
        show_watermark=False,
    )
    assert out_onnx_wide.is_file() and res_onnx_wide["width"] == 720 and res_onnx_wide["height"] == 1280

    # 2. When track_athletes_onnx returns None, lazily builds bg_model and falls back to static tracker
    fake_tracker_mod.track_athletes_onnx = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    static_calls: list[int] = []
    fake_bg = (np.zeros((180, 320, 3), dtype=np.float32), np.ones(64, dtype=np.float32) / 64.0)
    monkeypatch.setattr(
        hr,
        "_build_match_background_model",
        lambda *_a, **_kw: bg_calls.append(1) or fake_bg,
    )
    monkeypatch.setattr(
        hr,
        "_detect_static_camera_pair_track",
        lambda *_a, **_kw: static_calls.append(1)
        or ((202, 360, 100, 0), [(0.0, 0.45, 0.5), (2.0, 0.55, 0.5)]),
    )
    out_static_fb = tmp_path / "out_static_fb.mp4"
    render_highlight_reel(
        src,
        clips=[
            {"start_sec": 0.2, "end_sec": 1.8, "call": "PASS"},
            {"start_sec": 2.2, "end_sec": 3.8, "call": "MOUNT"},
        ],
        output_path=out_static_fb,
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=False,
        show_overlays=False,
        show_watermark=False,
    )
    assert out_static_fb.is_file()
    # bg_model built lazily only ONCE across multiple clips
    assert len(bg_calls) == 1
    assert len(static_calls) == 2

    # 3. Graceful fallback when athlete_tracker import raises ImportError
    monkeypatch.delitem(sys.modules, "rollmetrics.video.athlete_tracker", raising=False)
    monkeypatch.delattr(_video_pkg, "athlete_tracker", raising=False)
    orig_import = builtins.__import__

    def _block_tracker(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rollmetrics.video.athlete_tracker" or (
            name == "rollmetrics.video" and args and len(args) >= 3 and args[2] and "athlete_tracker" in args[2]
        ):
            raise ImportError("no onnx tracker")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_tracker)
    monkeypatch.setattr(hr, "_build_match_background_model", lambda *_a, **_kw: None)
    out_imp_fb = tmp_path / "out_imp_fb.mp4"
    render_highlight_reel(
        src,
        clips=[{"start_sec": 0.5, "end_sec": 2.5, "call": "SWEEP"}],
        output_path=out_imp_fb,
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=False,
        show_overlays=False,
        show_watermark=False,
    )
    assert out_imp_fb.is_file()
    monkeypatch.undo()

    # 4. main.py wiring: video_duration_sec fallback, athlete_gi_colors forwarding, renderer_version tag & sort
    rt = tmp_path / "rt_v4"
    (rt / "uploads").mkdir(parents=True, exist_ok=True)
    local_vid = _make_test_mp4(rt / "uploads" / "v4_match.mp4", duration=6.0, with_audio=False)
    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=True,
        runtime_dir=rt,
        gcs_bucket="",
    )
    store = RuntimeStateStore(cfg)
    store.put_record(
        "matches",
        "vidDurOnly1",
        {
            "id": "vidDurOnly1",
            "title": "Video Duration Fallback Match",
            "owner_email": "coach@example.com",
            "video_duration_sec": 20.0,
            "athlete_a": {"name": "Alex", "belt": "blue", "gi": "White"},
            "athlete_b": {"name": "Rival", "belt": "blue", "gi": "Black"},
            "events": [
                {"id": "e1", "video_sec": 19.0, "actor": "A", "call": "TAKEDOWN (+2)"},
            ],
        },
    )
    # Seed a legacy pre-v4 reel with a newer timestamp and a v4 reel with an older timestamp
    store.put_record(
        "highlight_reels",
        "legacy_key",
        {
            "job_id": "legacy_1",
            "match_id": "vidDurOnly1",
            "status": "completed",
            "url": "/api/media/reels/reel_vidDurOnly1_legacy.mp4",
            "created_at": 2000.0,
        },
    )
    store.put_record(
        "highlight_reels",
        "v4_key",
        {
            "job_id": "v4_1",
            "match_id": "vidDurOnly1",
            "status": "completed",
            "url": "/api/media/reels/reel_vidDurOnly1_v4.mp4",
            "renderer_version": RENDER_PIPELINE_VERSION,
            "created_at": 1000.0,
        },
    )

    app = create_app(cfg)
    client = TestClient(app)

    plan_r = client.get("/api/media/highlight-reel/plan/vidDurOnly1")
    assert plan_r.status_code == 200
    plan_body = plan_r.json()
    # Clip end_sec clamped to video_duration_sec=20.0 instead of 23.0
    assert plan_body["clips"][0]["end_sec"] == 20.0
    # v4 saved reel sorted BEFORE legacy reel despite older created_at
    assert [r["job_id"] for r in plan_body["saved_reels"]] == ["v4_1", "legacy_1"]

    seen_render_kw: list[dict[str, Any]] = []

    def _mock_render(**kw: Any) -> dict[str, Any]:
        seen_render_kw.append(kw)
        Path(kw["output_path"]).write_bytes(b"R" * 2048)
        return {"duration_sec": 6.5, "size_bytes": 2048, "renderer_version": RENDER_PIPELINE_VERSION}

    monkeypatch.setattr("rollmetrics.video.highlight_reel.render_highlight_reel", _mock_render)
    create_r = client.post(
        "/api/media/highlight-reel",
        json={"match_id": "vidDurOnly1", "video_path": str(local_vid)},
    )
    assert create_r.status_code == 200
    jid = create_r.json()["job_id"]
    final_st: dict[str, Any] = {}
    for _ in range(40):
        final_st = client.get(f"/api/media/highlight-reel/jobs/{jid}").json()
        if final_st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert final_st["status"] == "completed"
    assert final_st["renderer_version"] == RENDER_PIPELINE_VERSION
    assert seen_render_kw[0]["athlete_gi_colors"] == ("white", "black")
    assert seen_render_kw[0]["clips"][0]["end_sec"] == 20.0

    # Cache hit also returns renderer_version == v4
    cached_r = client.post(
        "/api/media/highlight-reel",
        json={"match_id": "vidDurOnly1", "video_path": str(local_vid)},
    )
    assert cached_r.status_code == 200
    assert cached_r.json()["cached"] is True
    assert cached_r.json()["renderer_version"] == RENDER_PIPELINE_VERSION


def test_highlight_reel_additional_tracker_and_error_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types as _types

    from PIL import Image
    from rollmetrics.video import highlight_reel as hr

    # 1. _extract_motion_cluster narrow frame (w < win_w) and low sub_peak
    narrow = np.zeros((32, 16), dtype=np.float32)
    narrow[10:24, 4:12] = 10.0
    assert hr._extract_motion_cluster(narrow) is not None

    # 2. _compute_pair_color_hist sparse mask (<10 pixels) returns uniform histogram
    tiny_rgb = np.zeros((10, 10, 3), dtype=np.float32)
    tiny_mask = np.zeros((10, 10), dtype=bool)
    tiny_mask[0, 0] = True
    hist = hr._compute_pair_color_hist(tiny_rgb, tiny_mask)
    assert abs(float(np.sum(hist)) - 1.0) < 1e-5

    # 3. _extract_foreground_pair_blobs merges adjacent foreground blobs while skipping edge giant
    bg = np.full((180, 320, 3), 205.0, dtype=np.float32)
    fr = bg.copy()
    fr[70:115, 110:150] = np.array([20.0, 50.0, 180.0], dtype=np.float32)
    fr[76:112, 154:182] = np.array([25.0, 25.0, 28.0], dtype=np.float32)
    fr[0:150, 0:24] = np.array([30.0, 30.0, 30.0], dtype=np.float32)
    blobs = hr._extract_foreground_pair_blobs(fr, bg)
    assert len([b for b in blobs if not b[5]]) == 1
    assert len([b for b in blobs if b[5]]) == 1

    # 4. _build_match_background_model when all frames are uniform static (empty match_hists -> uniform hist)
    vid = tmp_path / "empty_mat.mp4"
    vid.write_bytes(b"mp4")
    d_empty = tmp_path / "bg_empty"
    d_empty.mkdir()

    def _fake_bg_empty(cmd: list[str], **_kw: object) -> object:
        out_arg = cmd[-3]
        if "bg_sample_" in out_arg:
            arr = np.full((180, 320, 3), 205, dtype=np.uint8)
            # Only an edge giant exists so interior match_hists stays empty
            arr[0:150, 0:24] = (20, 20, 20)
            Image.fromarray(arr).save(out_arg)
        return _types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(hr.subprocess, "run", _fake_bg_empty)
    bg_res = hr._build_match_background_model(vid, duration_sec=60.0, ffmpeg_bin="ffmpeg", tmp_dir=d_empty)
    assert bg_res is not None
    assert abs(float(np.sum(bg_res[1])) - 1.0) < 1e-5

    # 5. _detect_static_camera_pair_track: <2 frames, empty prelim, dist jump & carry-forward, ch_norm > 0.90
    d_st = tmp_path / "st_edge"
    d_st.mkdir()
    monkeypatch.setattr(hr.subprocess, "run", lambda *_a, **_kw: _types.SimpleNamespace(returncode=0))
    Image.fromarray(np.full((180, 320, 3), 205, dtype=np.uint8)).save(d_st / "fgtrack_01_01.jpg")
    assert (
        hr._detect_static_camera_pair_track(
            vid,
            start_sec=0.0,
            dur_sec=4.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=d_st,
            clip_idx=1,
            bg_clean=bg,
            pair_hist=bg_res[1],
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )

    # Only edge giants -> prelim is empty -> None
    d_st2 = tmp_path / "st_edge2"
    d_st2.mkdir()
    for i in (1, 2):
        arr = np.full((180, 320, 3), 205, dtype=np.uint8)
        arr[0:150, 0:24] = (20, 20, 20)
        Image.fromarray(arr).save(d_st2 / f"fgtrack_02_{i:02d}.jpg")
    assert (
        hr._detect_static_camera_pair_track(
            vid,
            start_sec=0.0,
            dur_sec=4.0,
            ffmpeg_bin="ffmpeg",
            tmp_dir=d_st2,
            clip_idx=2,
            bg_clean=bg,
            pair_hist=bg_res[1],
            src_w=1280,
            src_h=720,
            fg_w=720,
            fg_h=1280,
        )
        is None
    )

    # Frame 1 empty (uses anchor fallback), Frame 2 normal pair, Frame 3 jumps far (>0.20 -> carry-forward),
    # plus edge giant skipped and tall 9:16 fg hits ch_norm > 0.90 clamp
    d_st3 = tmp_path / "st_edge3"
    d_st3.mkdir()
    arr1 = np.full((180, 320, 3), 205, dtype=np.uint8)
    arr1[0:150, 0:24] = (20, 20, 20)
    Image.fromarray(arr1).save(d_st3 / "fgtrack_03_01.jpg")
    arr2 = np.full((180, 320, 3), 205, dtype=np.uint8)
    arr2[0:150, 0:24] = (20, 20, 20)
    arr2[70:120, 120:175] = (25, 65, 175)
    Image.fromarray(arr2).save(d_st3 / "fgtrack_03_02.jpg")
    arr3 = np.full((180, 320, 3), 205, dtype=np.uint8)
    arr3[70:120, 240:280] = (25, 65, 175)
    Image.fromarray(arr3).save(d_st3 / "fgtrack_03_03.jpg")
    Image.fromarray(arr2).save(d_st3 / "fgtrack_03_04.jpg")
    st3 = hr._detect_static_camera_pair_track(
        vid,
        start_sec=0.0,
        dur_sec=4.0,
        ffmpeg_bin="ffmpeg",
        tmp_dir=d_st3,
        clip_idx=3,
        bg_clean=bg,
        pair_hist=bg_res[1],
        src_w=1280,
        src_h=720,
        fg_w=720,
        fg_h=1280,
    )
    assert st3 is not None
    monkeypatch.undo()

    # 6. Concat failure raises RuntimeError, and soundtrack mix failure copies stitched output cleanly
    real_src = _make_test_mp4(tmp_path / "err_src.mp4", duration=3.0, with_audio=False)
    orig_run = subprocess.run

    def _fail_concat(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "concat" in cmd:
            return _types.SimpleNamespace(returncode=1, stdout="", stderr="concat boom")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fail_concat)
    with pytest.raises(RuntimeError, match="concat failed"):
        render_highlight_reel(
            real_src,
            clips=[{"start_sec": 0.0, "end_sec": 1.5, "call": "Sweep"}],
            output_path=tmp_path / "concat_fail.mp4",
            aspect_ratio="16:9",
            smart_crop=False,
            keep_audio=False,
            show_overlays=False,
            show_watermark=False,
        )

    def _fail_music_mix(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "-stream_loop" in cmd:
            return _types.SimpleNamespace(returncode=1, stdout="", stderr="mix boom")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fail_music_mix)
    out_mix_fb = tmp_path / "mix_fallback.mp4"
    res_fb = render_highlight_reel(
        real_src,
        clips=[{"start_sec": 0.0, "end_sec": 1.5, "call": "Sweep"}],
        output_path=out_mix_fb,
        aspect_ratio="16:9",
        smart_crop=False,
        keep_audio=False,
        show_overlays=False,
        show_watermark=False,
        music_track="boom_bap",
    )
    assert out_mix_fb.is_file() and res_fb["size_bytes"] > 1000


def test_match_payload_and_share_link_expose_ready_highlight_reel_and_auto_prerender(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import time

    from fastapi.testclient import TestClient
    from rollmetrics import main as main_mod
    from rollmetrics.config import Settings
    from rollmetrics.main import create_app
    from rollmetrics.storage import RuntimeStateStore
    from rollmetrics.video.highlight_reel import RENDER_PIPELINE_VERSION

    rt = tmp_path / "runtime"
    matches_dir = rt / "matches"
    renders_dir = rt / "renders"
    matches_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    src_mp4 = matches_dir / "readyMatch1.mp4"
    src_mp4.write_bytes(b"M" * 4096)

    match_record = {
        "id": "readyMatch1",
        "title": "Athlete A vs Athlete B",
        "owner_email": "coach@example.com",
        "private_to_owner": True,
        "video_path": str(src_mp4),
        "video_url": "/api/matches/readyMatch1/video",
        "video_duration_sec": 120.0,
        "athlete_a": {"name": "Athlete A", "belt": "purple", "gi": "white"},
        "athlete_b": {"name": "Athlete B", "belt": "purple", "gi": "blue"},
        "events": [
            {
                "id": "ev1",
                "video_sec": 35.0,
                "actor": "A",
                "call": "+2 PTS",
                "detail": "Takedown",
                "pts_a": 2,
                "pts_b": 0,
            }
        ],
    }
    (matches_dir / "readyMatch1.json").write_text(json.dumps(match_record), encoding="utf-8")

    reel_file = renders_dir / "reel_readyMatch1_abc123.mp4"
    reel_file.write_bytes(b"0123456789ABCDEF" * 128)

    cfg = Settings(
        environment="test",
        runtime_dir=rt,
        gcs_bucket="",
        allowlist_emails="",
        allow_local_dev_bypass=True,
    )
    store = RuntimeStateStore(cfg)
    store.put_record("matches", "readyMatch1", match_record)
    store.put_record(
        "highlight_reels",
        "old_v3",
        {
            "job_id": "cached_old",
            "match_id": "readyMatch1",
            "owner_email": "secret@example.com",
            "status": "completed",
            "progress": 100,
            "stage": "Ready",
            "cached": True,
            "filename": "reel_readyMatch1_old.mp4",
            "url": "/api/media/reels/reel_readyMatch1_old.mp4",
            "download_url": "/api/media/reels/reel_readyMatch1_old.mp4?download=1",
            "aspect_ratio": "9:16",
            "clip_count": 1,
            "duration_sec": 10.0,
            "renderer_version": "v3",
            "created_at": 2000.0,
        },
    )
    store.put_record(
        "highlight_reels",
        "abc123",
        {
            "job_id": "cached_abc123",
            "match_id": "readyMatch1",
            "owner_email": "secret@example.com",
            "status": "completed",
            "progress": 100,
            "stage": "Ready",
            "cached": True,
            "filename": reel_file.name,
            "url": f"/api/media/reels/{reel_file.name}",
            "download_url": f"/api/media/reels/{reel_file.name}?download=1",
            "aspect_ratio": "9:16",
            "clip_count": 1,
            "duration_sec": 12.5,
            "renderer_version": RENDER_PIPELINE_VERSION,
            "created_at": 1500.0,
        },
    )

    app = create_app(cfg)
    client = TestClient(app)

    # 1. GET /api/matches attaches the latest v4 highlight reel directly onto the match payload
    matches_resp = client.get("/api/matches")
    assert matches_resp.status_code == 200
    loaded = next(m for m in matches_resp.json()["matches"] if m["id"] == "readyMatch1")
    assert loaded["highlight_reel"]["filename"] == reel_file.name
    assert loaded["highlight_reel"]["duration_sec"] == 12.5
    assert "owner_email" not in loaded["highlight_reel"]

    # 2. Public share link exposes token-scoped reel URL and Range-streams the MP4 cleanly
    share_created = client.post("/api/matches/readyMatch1/share")
    assert share_created.status_code == 200
    token = share_created.json()["token"]

    shared_resp = client.get(f"/api/share/{token}")
    assert shared_resp.status_code == 200
    shared_reel = shared_resp.json()["match"]["highlight_reel"]
    assert shared_reel["url"] == f"/api/share/{token}/reel"
    assert shared_reel["download_url"] == f"/api/share/{token}/reel?download=1"
    assert "owner_email" not in shared_reel

    range_resp = client.get(f"/api/share/{token}/reel", headers={"Range": "bytes=0-15"})
    assert range_resp.status_code == 206
    assert range_resp.content == b"0123456789ABCDEF"
    assert range_resp.headers["content-range"].startswith("bytes 0-15/")

    dl_resp = client.get(f"/api/share/{token}/reel?download=1")
    assert dl_resp.status_code == 200
    assert reel_file.name in dl_resp.headers.get("content-disposition", "")

    head_resp = client.head(f"/api/share/{token}/reel")
    assert head_resp.status_code == 200

    assert client.get("/api/share/does_not_exist/reel").status_code == 404

    # 2b. Dynamic share oEmbed JSON, 1200x630 OG card JPEG, and HTML meta tag injection
    from io import BytesIO

    from PIL import Image

    oembed_resp = client.get(f"/api/share/{token}/oembed.json?tab=reel")
    assert oembed_resp.status_code == 200
    oembed_data = oembed_resp.json()
    assert "Athlete A vs Athlete B" in oembed_data["title"]
    assert "Highlight Reel" in oembed_data["title"]
    assert f"/api/share/{token}/og-card.jpg" in oembed_data["thumbnail_url"]
    assert oembed_data["thumbnail_width"] == 1200
    assert oembed_data["thumbnail_height"] == 630

    root_oembed = client.get(f"/oembed.json?url=https://rollmetrics.ca/share/{token}?tab=reel")
    assert root_oembed.status_code == 200
    assert root_oembed.json()["thumbnail_url"] == oembed_data["thumbnail_url"]

    og_resp = client.get(f"/api/share/{token}/og-card.jpg?tab=reel")
    assert og_resp.status_code == 200
    assert og_resp.headers["content-type"].startswith("image/jpeg")
    og_img = Image.open(BytesIO(og_resp.content))
    assert og_img.size == (1200, 630)
    assert client.head(f"/api/share/{token}/og-card.jpg?tab=reel").status_code == 200
    assert client.get("/api/share/does_not_exist/og-card.jpg").status_code == 404

    html_resp = client.get(f"/share/{token}?tab=reel")
    if html_resp.status_code == 200:
        body = html_resp.text
        assert "Athlete A vs Athlete B | Highlight Reel" in body
        assert f"/api/share/{token}/og-card.jpg" in body
        assert f"/api/share/{token}/oembed.json?tab=reel" in body

    # 3. Background auto-pre-render renders default 9:16 reel for a newly persisted match
    auto_mp4 = matches_dir / "autoMatch2.mp4"
    auto_mp4.write_bytes(b"V" * 4096)
    auto_match = {
        **match_record,
        "id": "autoMatch2",
        "video_path": str(auto_mp4),
        "video_url": "/api/matches/autoMatch2/video",
    }

    rendered_calls: list[Path] = []

    def _fake_auto_render(video_path: Path, output_path: Path, **_kw: object) -> dict[str, object]:
        assert video_path.is_file()
        output_path.write_bytes(b"R" * 2048)
        rendered_calls.append(output_path)
        return {"duration_sec": 11.2, "size_bytes": 2048}

    monkeypatch.setattr("rollmetrics.video.highlight_reel.render_highlight_reel", _fake_auto_render)
    started = main_mod._schedule_default_highlight_reel(cfg, auto_match, force=True)
    assert started is True

    for _ in range(50):
        reels_map = main_mod._resolve_latest_highlight_reels_by_match(cfg)
        if "autoMatch2" in reels_map:
            break
        time.sleep(0.05)

    reels_map = main_mod._resolve_latest_highlight_reels_by_match(cfg)
    assert "autoMatch2" in reels_map
    assert reels_map["autoMatch2"]["duration_sec"] == 11.2
    assert len(rendered_calls) == 1

    # Calling again when already cached skips re-render cleanly
    assert main_mod._schedule_default_highlight_reel(cfg, auto_match, force=True) is False


def test_unique_soundtrack_generation_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import types

    from rollmetrics.video.soundtrack import (
        LYRIA_MODEL_ID,
        build_soundtrack_prompt,
        generate_unique_soundtrack,
    )

    p1 = build_soundtrack_prompt(
        "boom_bap",
        target_duration_sec=45.0,
        match_context={"belt_label": "Blue Belt · Gi", "win_label": "SUB"},
        variation_seed="match_a",
    )
    p2 = build_soundtrack_prompt(
        "boom_bap",
        target_duration_sec=45.0,
        match_context={"belt_label": "Purple Belt · No-Gi", "win_label": "PTS"},
        variation_seed="match_b",
    )
    assert "Strictly instrumental only" in p1
    assert "high-stakes championship" in p1
    assert "no-gi" in p2.lower()
    assert p1 != p2

    # Skips safely by default under pytest without explicit opt-in
    out_mp3 = tmp_path / "track.mp3"
    assert generate_unique_soundtrack(out_mp3, music_track="boom_bap", api_key="k") is None
    assert generate_unique_soundtrack(out_mp3, music_track="none", api_key="k", allow_in_test=True) is None

    # Mocked Lyria 3.5 Interactions API happy path (v1beta)
    captured: dict[str, Any] = {}
    fake_payload = b"ID3" + b"\x00" * 16384

    class _FakeInteractions:
        def create(self, *, model: str, input: str) -> Any:
            captured["model"] = model
            captured["input"] = input
            return types.SimpleNamespace(
                output_audio=types.SimpleNamespace(data=base64.b64encode(fake_payload).decode("ascii"))
            )

    class _FakeClient:
        def __init__(self, *, api_key: str, http_options: dict[str, Any]) -> None:
            captured["api_key"] = api_key
            captured["http_options"] = http_options
            self.interactions = _FakeInteractions()

    import google.genai as _genai_mod

    monkeypatch.setattr(_genai_mod, "Client", _FakeClient)
    generated = generate_unique_soundtrack(
        out_mp3,
        music_track="gritty_phonk",
        target_duration_sec=35.0,
        api_key="test-key",
        variation_seed="seed_1",
        allow_in_test=True,
    )
    assert generated == out_mp3
    assert out_mp3.read_bytes() == fake_payload
    assert captured["model"] == LYRIA_MODEL_ID
    assert captured["http_options"]["api_version"] == "v1beta"

    # Automatic 1-retry recovery when Lyria blocks initial prompt due to recitation
    retry_calls: list[str] = []

    class _RecitationThenOkInteractions:
        def create(self, *, model: str, input: str) -> Any:
            retry_calls.append(input)
            if len(retry_calls) == 1:
                raise RuntimeError("Error code: 400 - recitation copyright block")
            return types.SimpleNamespace(
                output_audio=types.SimpleNamespace(data=base64.b64encode(fake_payload).decode("ascii"))
            )

    class _RecitationThenOkClient:
        def __init__(self, **_kw: Any) -> None:
            self.interactions = _RecitationThenOkInteractions()

    monkeypatch.setattr(_genai_mod, "Client", _RecitationThenOkClient)
    retried_out = tmp_path / "retried.mp3"
    assert (
        generate_unique_soundtrack(
            retried_out,
            music_track="boom_bap",
            api_key="test-key",
            allow_in_test=True,
        )
        == retried_out
    )
    assert len(retry_calls) == 2

    # Graceful fallback on API exception
    class _FailInteractions:
        def create(self, **_kw: Any) -> Any:
            raise RuntimeError("transient outage")

    class _FailClient:
        def __init__(self, **_kw: Any) -> None:
            self.interactions = _FailInteractions()

    monkeypatch.setattr(_genai_mod, "Client", _FailClient)
    assert (
        generate_unique_soundtrack(
            tmp_path / "fail.mp3",
            music_track="boom_bap",
            api_key="test-key",
            allow_in_test=True,
        )
        is None
    )


def test_render_highlight_reel_uses_unique_soundtrack_and_force_remake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import shutil
    import time

    from fastapi.testclient import TestClient
    from rollmetrics import main as main_mod
    from rollmetrics.video.highlight_reel import (
        build_reel_cache_key,
        resolve_music_track_path,
    )

    src_mp4 = _make_test_mp4(tmp_path / "src.mp4", duration=4.0, with_audio=True)
    bundled = resolve_music_track_path("boom_bap")
    assert bundled is not None

    def _fake_generate(output_path: Path, **_kw: Any) -> Path:
        shutil.copy2(bundled, output_path)
        return output_path

    monkeypatch.setattr("rollmetrics.video.soundtrack.generate_unique_soundtrack", _fake_generate)
    res_unique = render_highlight_reel(
        src_mp4,
        clips=[{"start_sec": 0.2, "end_sec": 2.2, "actor_name": "A", "call": "PASS"}],
        output_path=tmp_path / "unique_reel.mp4",
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=False,
        show_watermark=False,
        music_track="boom_bap",
        gemini_api_key="fake-key",
        match_context={"match_id": "m1", "belt_label": "Blue Belt · Gi"},
    )
    assert res_unique["soundtrack_source"] == "lyria-3.5"
    assert Path(res_unique["output_path"]).is_file()

    # Fallback to bundled track when unique generator returns None
    monkeypatch.setattr("rollmetrics.video.soundtrack.generate_unique_soundtrack", lambda *_a, **_kw: None)
    res_fallback = render_highlight_reel(
        src_mp4,
        clips=[{"start_sec": 0.2, "end_sec": 2.2, "actor_name": "A", "call": "PASS"}],
        output_path=tmp_path / "fallback_reel.mp4",
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=False,
        show_watermark=False,
        music_track="boom_bap",
    )
    assert res_fallback["soundtrack_source"] == "bundled"

    # API force_remake bypasses cached MP4 and triggers a fresh render with a new soundtrack
    rt_dir = tmp_path / "rt"
    matches_dir = rt_dir / "matches"
    renders_dir = rt_dir / "renders"
    matches_dir.mkdir(parents=True)
    renders_dir.mkdir(parents=True)
    shutil.copy2(src_mp4, matches_dir / "remake1.mp4")
    (matches_dir / "remake1.json").write_text(
        json.dumps(
            {
                "id": "remake1",
                "title": "Remake Match",
                "owner_email": "owner@example.com",
                "video_path": str(matches_dir / "remake1.mp4"),
                "duration_sec": 4.0,
                "athlete_a": {"name": "Athlete A", "belt": "white", "gi": "white"},
                "athlete_b": {"name": "Athlete B", "belt": "white", "gi": "blue"},
                "events": [{"id": "e1", "t": 1.5, "actor": "A", "call": "TAKEDOWN (+2)"}],
            }
        ),
        encoding="utf-8",
    )
    clips_payload = [
        {
            "event_id": "e1",
            "start_sec": 0.2,
            "end_sec": 2.2,
            "actor": "A",
            "actor_name": "Athlete A",
            "call": "TAKEDOWN (+2)",
            "detail": "",
            "score_label": "2 - 0",
            "selected": True,
        }
    ]
    ck = build_reel_cache_key(
        "remake1",
        aspect_ratio="9:16",
        smart_crop=False,
        keep_audio=True,
        show_overlays=False,
        show_watermark=False,
        music_track="boom_bap",
        clips=clips_payload,
    )
    cached_file = renders_dir / f"reel_remake1_{ck}.mp4"
    cached_file.write_bytes(b"C" * 2048)

    render_invocations: list[dict[str, Any]] = []

    def _fake_render_job(video_path: Path, output_path: Path, **kw: Any) -> dict[str, Any]:
        render_invocations.append(kw)
        output_path.write_bytes(b"N" * 4096)
        return {"duration_sec": 2.0, "size_bytes": 4096, "soundtrack_source": "lyria-3.5"}

    monkeypatch.setattr("rollmetrics.video.highlight_reel.render_highlight_reel", _fake_render_job)

    cfg = Settings(
        environment="local",
        runtime_dir=rt_dir,
        gcs_bucket="",
        owner_email="owner@example.com",
        gemini_api_key="test-key",
    )
    app = main_mod.create_app(cfg)
    client = TestClient(app)

    req_body = {
        "match_id": "remake1",
        "aspect_ratio": "9:16",
        "smart_crop": False,
        "keep_audio": True,
        "show_overlays": False,
        "show_watermark": False,
        "music_track": "boom_bap",
        "clips": clips_payload,
    }
    resp_cached = client.post("/api/media/highlight-reel", json=req_body)
    assert resp_cached.status_code == 200
    assert resp_cached.json()["cached"] is True
    assert len(render_invocations) == 0

    resp_remake = client.post(
        "/api/media/highlight-reel", json={**req_body, "force_remake": True}
    )
    assert resp_remake.status_code == 200
    remake_job = resp_remake.json()
    assert remake_job["cached"] is False
    for _ in range(50):
        status_r = client.get(f"/api/media/highlight-reel/jobs/{remake_job['job_id']}").json()
        if status_r["status"] == "completed":
            break
        time.sleep(0.05)
    assert status_r["status"] == "completed"
    assert status_r["soundtrack_source"] == "lyria-3.5"
    assert len(render_invocations) == 1
    assert render_invocations[0]["gemini_api_key"] == "test-key"
