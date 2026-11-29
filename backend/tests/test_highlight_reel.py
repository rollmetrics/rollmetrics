"""Tests for Match Highlight Reel selector, ffmpeg renderer, and async API endpoints."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.main import create_app
from rollmetrics.video.highlight_reel import (
    build_piecewise_linear_expr,
    build_reel_cache_key,
    compute_crop_rect,
    render_highlight_reel,
    select_highlight_clips,
)


def _make_test_mp4(dest: Path, *, duration: float = 8.0, with_audio: bool = True) -> Path:
    env_path = f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}"
    ffmpeg = shutil.which("ffmpeg", path=env_path)
    assert ffmpeg is not None, "ffmpeg is required for highlight reel tests"
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration={duration}:size=640x360:rate=30",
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
    events: list[dict[str, Any]] = [
        {"id": "e1", "video_sec": 10.0, "actor": "A", "call": "PENALTY (STALLING)", "pts_a": 0, "pts_b": 0},
        {"id": "e2", "video_sec": 22.0, "actor": "A", "call": "TAKEDOWN (+2)", "pts_a": 2, "pts_b": 0},
        {"id": "e3", "video_sec": 24.5, "actor": "A", "call": "GUARD PASS (+3)", "pts_a": 5, "pts_b": 0},
        {"id": "e4", "video_sec": 50.0, "actor": "B", "call": "SWEEP (+2)", "pts_a": 5, "pts_b": 2},
        {"id": "e5", "video_sec": 85.0, "actor": "A", "call": "SUBMISSION (RNC)", "is_finish": True, "pts_a": 5, "pts_b": 2},
    ]

    clips = select_highlight_clips(
        events,
        video_duration_sec=100.0,
        athlete_filter="both",
        athlete_a_name="Alex",
        athlete_b_name="Opponent",
    )
    # Penalty skipped; e2 & e3 merged into one window keeping higher-priority GUARD PASS (+3)
    assert len(clips) == 3
    assert [c.event_id for c in clips] == ["e3", "e4", "e5"]
    assert clips[0].call == "GUARD PASS (+3)"
    assert clips[0].score_label == "5 - 2" or clips[0].score_label == "5 - 0"
    assert clips[-1].priority == 100
    assert clips[0].start_sec < clips[1].start_sec < clips[2].start_sec

    only_b = select_highlight_clips(events, video_duration_sec=100.0, athlete_filter="B", athlete_b_name="Opponent")
    assert len(only_b) == 1
    assert only_b[0].actor == "B"
    assert only_b[0].actor_name == "Opponent"

    all_clips = select_highlight_clips(events, video_duration_sec=100.0, include_all=True)
    assert len(all_clips) == 4  # includes penalty when include_all=True

    fallback = select_highlight_clips([], video_duration_sec=12.0, athlete_a_name="Alex")
    assert len(fallback) == 1
    assert fallback[0].start_sec == 0.0


def test_compute_crop_rect_and_cache_key() -> None:
    # 9:16 crop from 1920x1080 with off-center action box
    cw, ch, cx, cy = compute_crop_rect(1920, 1080, 720, 1280, action_box=(0.6, 0.2, 0.9, 0.85))
    assert cw % 2 == 0 and ch % 2 == 0
    assert 0 <= cx <= 1920 - cw
    assert 0 <= cy <= 1080 - ch
    assert cx > 400  # shifted toward right-side action

    # 16:9 zoomed crop
    cw2, ch2, cx2, cy2 = compute_crop_rect(1920, 1080, 1280, 720, action_box=(0.25, 0.25, 0.75, 0.75))
    assert cw2 % 2 == 0 and ch2 % 2 == 0
    assert cw2 <= 1920 and ch2 <= 1080
    assert cx2 >= 0 and cy2 >= 0

    k1 = build_reel_cache_key(
        "m1",
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=True,
        show_overlays=True,
        clips=[{"start_sec": 1.0, "end_sec": 5.0, "actor_name": "A", "call": "Pass", "score_label": "3 - 0"}],
    )
    k2 = build_reel_cache_key(
        "m1",
        aspect_ratio="16:9",
        smart_crop=True,
        keep_audio=True,
        show_overlays=True,
        clips=[{"start_sec": 1.0, "end_sec": 5.0, "actor_name": "A", "call": "Pass", "score_label": "3 - 0"}],
    )
    assert len(k1) == 16
    assert k1 != k2

    pan_expr = build_piecewise_linear_expr([(0.0, 120.0), (2.0, 360.0), (4.0, 500.0)], max_val=800)
    assert pan_expr.startswith("clip(if(lt(t,2.000),")
    assert pan_expr.endswith(",0,800)")
    assert build_piecewise_linear_expr([(0.0, 100.0), (2.0, 101.0)], max_val=800) == "100"


def test_render_highlight_reel_vertical_and_silent_source(tmp_path: Path) -> None:
    src_audio = _make_test_mp4(tmp_path / "with_audio.mp4", duration=7.0, with_audio=True)
    progress_events: list[tuple[int, str]] = []

    res_916 = render_highlight_reel(
        src_audio,
        clips=[
            {"start_sec": 0.5, "end_sec": 2.5, "actor_name": "Alex", "call": "SWEEP (+2)", "score_label": "2 - 0"},
            {"start_sec": 4.0, "end_sec": 6.0, "actor_name": "Alex", "call": "GUARD PASS (+3)", "score_label": "5 - 0"},
        ],
        output_path=tmp_path / "reel_916.mp4",
        aspect_ratio="9:16",
        smart_crop=True,
        keep_audio=True,
        show_overlays=True,
        progress_cb=lambda pct, stage: progress_events.append((pct, stage)),
    )
    assert Path(res_916["output_path"]).is_file()
    assert res_916["width"] == 720
    assert res_916["height"] == 1280
    assert res_916["clip_count"] == 2
    assert res_916["size_bytes"] > 1000
    assert len(progress_events) >= 3

    # Also verify silent source video does not crash when keep_audio=True
    src_silent = _make_test_mp4(tmp_path / "silent.mp4", duration=5.0, with_audio=False)
    res_169 = render_highlight_reel(
        src_silent,
        clips=[{"start_sec": 0.5, "end_sec": 2.5, "actor_name": "A", "call": "TAKEDOWN (+2)", "score_label": "2 - 0"}],
        output_path=tmp_path / "reel_169.mp4",
        aspect_ratio="16:9",
        smart_crop=False,
        keep_audio=True,
        show_overlays=False,
    )
    assert Path(res_169["output_path"]).is_file()
    assert res_169["width"] == 1280
    assert res_169["height"] == 720


def test_highlight_reel_api_plan_async_render_cache_and_range_stream(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    src_mp4 = _make_test_mp4(runtime_dir / "uploads" / "demo_match.mp4" if False else tmp_path / "demo_match.mp4", duration=6.0)
    (runtime_dir / "uploads").mkdir(parents=True, exist_ok=True)
    local_copy = runtime_dir / "uploads" / "demo_match.mp4"
    shutil.copy2(src_mp4, local_copy)

    cfg = Settings(
        environment="local",
        allow_local_dev_bypass=True,
        runtime_dir=runtime_dir,
        gcs_bucket="",
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    # 1. Plan endpoint for default showcase match
    plan_resp = client.get("/api/media/highlight-reel/plan/mc9_semifinal")
    assert plan_resp.status_code == 200
    plan = plan_resp.json()
    assert plan["match_id"] == "mc9_semifinal"
    assert len(plan["clips"]) >= 1

    # 404 on unknown match
    assert client.get("/api/media/highlight-reel/plan/does_not_exist").status_code == 404

    # 2. Create async highlight reel pointing at our local test video
    payload = {
        "match_id": "mc9_semifinal",
        "video_path": str(local_copy),
        "aspect_ratio": "9:16",
        "athlete_filter": "both",
        "smart_crop": True,
        "keep_audio": True,
        "show_overlays": True,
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

    # Poll until completed
    final_job = job
    deadline = time.time() + 25.0
    while final_job["status"] in ("queued", "rendering") and time.time() < deadline:
        time.sleep(0.25)
        poll_resp = client.get(f"/api/media/highlight-reel/jobs/{job_id}")
        assert poll_resp.status_code == 200
        final_job = poll_resp.json()

    assert final_job["status"] == "completed", final_job
    assert final_job["progress"] == 100
    reel_url = final_job["url"]

    # 3. Second identical request hits cache immediately
    cached_resp = client.post("/api/media/highlight-reel", json=payload)
    assert cached_resp.status_code == 200
    cached_job = cached_resp.json()
    assert cached_job["cached"] is True
    assert cached_job["status"] == "completed"
    assert cached_job["url"] == reel_url

    # 4. HEAD and Range GET on /api/media/reels/{filename}
    head_resp = client.head(reel_url)
    assert head_resp.status_code == 200
    assert head_resp.headers.get("accept-ranges") == "bytes"

    range_resp = client.get(reel_url, headers={"Range": "bytes=0-1023"})
    assert range_resp.status_code == 206
    assert range_resp.headers.get("content-range", "").startswith("bytes 0-1023/")
    assert len(range_resp.content) == 1024

    dl_resp = client.get(f"{reel_url}?download=1", headers={"Range": "bytes=0-1023"})
    assert dl_resp.status_code == 206
    assert "attachment" in (dl_resp.headers.get("content-disposition") or "")
