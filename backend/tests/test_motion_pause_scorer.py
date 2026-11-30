"""Unit tests for motion_pause_scorer, GeminiCloudProvider.analyze_video_motion_pause_me, and v2_runner strategies."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image
from rollmetrics.config import Settings
from rollmetrics.evals.scoreboard_bench import v2_runner
from rollmetrics.evals.scoreboard_bench.schema import (
    CompactScore,
    GroundTruthMatchLabel,
    MatchManifestEntry,
)
from rollmetrics.providers.gemini_cloud import GeminiCloudProvider
from rollmetrics.rules.schema import EventKind, MatchDivisionConfig
from rollmetrics.video import motion_pause_scorer as mps


def test_stitch_stateful_span_events_merges_boundary_holds_and_duplicates() -> None:
    chunk_outputs = [
        (
            0,
            0.0,
            34.0,
            [
                {
                    "timestamp_sec": 12.0,
                    "actor": "A",
                    "kind": "takedown",
                    "hold_duration_sec": 3.5,
                    "in_bounds": True,
                    "already_established_at_clip_start": False,
                    "confidence": 0.9,
                },
                {
                    "timestamp_sec": 30.0,
                    "actor": "A",
                    "kind": "mount",
                    "hold_duration_sec": 4.0,
                    "in_bounds": True,
                    "already_established_at_clip_start": False,
                    "confidence": 0.88,
                },
            ],
        ),
        (
            1,
            29.0,
            63.0,
            [
                # Carry-over mount from chunk 0 -> must stitch into prior hold rather than double-score
                {
                    "timestamp_sec": 1.0,
                    "actor": "A",
                    "kind": "mount",
                    "hold_duration_sec": 5.0,
                    "in_bounds": True,
                    "already_established_at_clip_start": True,
                    "confidence": 0.95,
                },
                # Rapid duplicate sweep within 10s -> deduplicated
                {
                    "timestamp_sec": 20.0,
                    "actor": "B",
                    "kind": "sweep",
                    "hold_duration_sec": 3.2,
                    "in_bounds": True,
                    "already_established_at_clip_start": False,
                    "confidence": 0.85,
                },
                {
                    "timestamp_sec": 24.0,
                    "actor": "B",
                    "kind": "sweep",
                    "hold_duration_sec": 3.6,
                    "in_bounds": True,
                    "already_established_at_clip_start": False,
                    "confidence": 0.92,
                },
            ],
        ),
    ]
    stitched = mps.stitch_stateful_span_events(chunk_outputs)
    assert [(e.actor.value, e.kind, e.timestamp_sec) for e in stitched] == [
        ("A", EventKind.TAKEDOWN, 12.0),
        ("A", EventKind.MOUNT, 30.0),
        ("B", EventKind.SWEEP, 49.0),
    ]
    assert stitched[2].hold_duration_sec == pytest.approx(3.6)


def test_compute_motion_pause_windows_and_crop_active_mat_frame(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Short bout returns single window
    vid = tmp_path / "bout.mp4"
    vid.write_bytes(b"mp4")
    assert mps.compute_motion_pause_windows(vid, total_dur=38.0) == [(0.0, 38.0)]

    # Fallback when ffmpeg is missing
    monkeypatch.setattr(mps, "find_media_binary", lambda _n: None)
    fb = mps.compute_motion_pause_windows(vid, total_dur=90.0, target_len=34.0, overlap=5.0)
    assert len(fb) >= 3
    assert fb[0][0] == 0.0
    assert fb[-1][1] == 90.0

    # Motion-pause snapping with synthetic 2fps grayscale frames
    monkeypatch.setattr(mps, "find_media_binary", lambda _n: "/usr/bin/ffmpeg")

    def _fake_ffmpeg(cmd: list[str], **_kw: Any) -> MagicMock:
        out_pattern = cmd[-1]
        out_dir = Path(out_pattern).parent
        for idx in range(1, 181):
            # Quiet pause right around t=32.0s (idx=64..66) and t=61.0s (idx=122..124)
            if idx in (64, 65, 66, 122, 123, 124):
                val = 80
            else:
                val = 40 if (idx % 2 == 0) else 160
            Image.new("L", (32, 18), val).save(out_dir / f"f_{idx:04d}.png")
        return MagicMock(returncode=0)

    monkeypatch.setattr(mps.subprocess, "run", _fake_ffmpeg)
    wins = mps.compute_motion_pause_windows(vid, total_dur=90.0, target_len=34.0, overlap=5.0)
    assert wins[0] == (0.0, 32.0)
    assert wins[-1][1] == 90.0

    # Active mat crop ignores black HUD mask at bottom
    frame_p = tmp_path / "masked.jpg"
    im = Image.new("RGB", (320, 180), (60, 70, 80))
    for x in range(100, 210):
        for y in range(55, 135):
            im.putpixel((x, y), (220, 210, 200))
    for x in range(320):
        for y in range(150, 180):
            im.putpixel((x, y), (0, 0, 0))
    im.save(frame_p)
    jpg_bytes = mps.crop_active_mat_frame(frame_p)
    assert jpg_bytes.startswith(b"\xff\xd8")


@pytest.mark.asyncio
async def test_score_video_motion_pause_me_and_provider_integration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    vid = tmp_path / "match.mp4"
    vid.write_bytes(b"mp4")

    monkeypatch.setattr(mps, "find_media_binary", lambda _n: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mps, "probe_video_duration", lambda _p: 70.0)
    monkeypatch.setattr(mps, "extract_identity_anchor_jpeg", lambda *_a, **_kw: b"anchor")
    monkeypatch.setattr(mps, "compute_motion_pause_windows", lambda *_a, **_kw: [(0.0, 35.0), (30.0, 70.0)])

    def _fake_subproc(cmd: list[str], **_kw: Any) -> MagicMock:
        target = Path(cmd[-1])
        if target.suffix == ".jpg":
            Image.new("RGB", (64, 64), (120, 100, 90)).save(target)
        else:
            target.write_bytes(b"chunk")
        return MagicMock(returncode=0)

    monkeypatch.setattr(mps.subprocess, "run", _fake_subproc)

    class _FakeFiles:
        def upload(self, *, file: str) -> Any:
            return types.SimpleNamespace(name=f"files/{Path(file).name}", uri="https://gen/f1", state="ACTIVE")

        def get(self, *, name: str) -> Any:
            return types.SimpleNamespace(name=name, uri="https://gen/f1", state="ACTIVE")

        def delete(self, *, name: str) -> None:
            return None

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            schema = kwargs["response_format"]["schema"]
            if "stabilized_full_3_seconds_in_bounds" in schema.get("properties", {}):
                # Stage-2 biomechanical & 3.0s hold verification: confirm back_control, downgrade trapped-foot mount
                prompt_txt = kwargs["input"][-1]["text"]
                if "`mount`" in prompt_txt:
                    body = {
                        "correct_dominant_actor": True,
                        "stabilized_full_3_seconds_in_bounds": True,
                        "valid_entry_and_position_mechanics": False,
                        "deserves_advantage_only": True,
                    }
                else:
                    body = {
                        "correct_dominant_actor": True,
                        "stabilized_full_3_seconds_in_bounds": True,
                        "valid_entry_and_position_mechanics": True,
                        "deserves_advantage_only": False,
                    }
            else:
                prompt_txt = kwargs["input"][-1]["text"]
                if "0.0s to 35.0s" in prompt_txt:
                    body = {
                        "events": [
                            {
                                "timestamp_sec": 10.0,
                                "actor": "A",
                                "kind": "mount",
                                "hold_duration_sec": 4.0,
                                "in_bounds": True,
                                "already_established_at_clip_start": False,
                                "confidence": 0.91,
                            }
                        ],
                        "coaching_notes": [{"timestamp_sec": 10.0, "position": "Mount", "headline": "Clear trapped foot"}],
                    }
                else:
                    body = {
                        "events": [
                            {
                                "timestamp_sec": 15.0,
                                "actor": "A",
                                "kind": "back_control",
                                "hold_duration_sec": 5.0,
                                "in_bounds": True,
                                "already_established_at_clip_start": False,
                                "confidence": 0.94,
                            }
                        ],
                        "observed_winner": "A",
                        "observed_win_method": "points",
                    }
            return types.SimpleNamespace(
                output_text=json.dumps(body),
                usage=types.SimpleNamespace(
                    total_input_tokens=200,
                    total_output_tokens=40,
                    total_thought_tokens=10,
                ),
            )

    fake_client = types.SimpleNamespace(files=_FakeFiles(), interactions=_FakeInteractions())
    cfg = Settings(gemini_api_key="test-key", runtime_dir=tmp_path)
    prov = GeminiCloudProvider(settings=cfg, client=fake_client)
    res = await prov.analyze_video_motion_pause_me(vid, division=MatchDivisionConfig(), strategy="motion_pause_hybrid")
    assert res.model_id == "gemini-4-hydrogen"
    assert res.adjudicator_model_used == "gemini-4-neon"
    # Trapped-foot mount downgraded to ADVANTAGE, valid body-triangle back_control kept as BACK_CONTROL
    assert [e.kind for e in res.events] == [EventKind.ADVANTAGE, EventKind.BACK_CONTROL]
    assert res.telemetry["verified_4pt_candidates"] == 2
    assert res.telemetry["observed_winner"] == "A"
    assert res.telemetry["estimated_cost_usd"] > 0.0

    # Also verify v2_runner.score_segmented_clip_motion_pause
    monkeypatch.setattr(
        mps,
        "score_video_motion_pause_me",
        lambda **_kw: mps.MotionPauseScoreOutput(
            events=res.events,
            observed_winner="A",
            observed_win_method="points",
            windows=[(0.0, 35.0), (30.0, 70.0)],
            verified_4pt_candidates=2,
            input_tokens=800,
            output_tokens=200,
            thought_tokens=40,
            latency_ms=120.0,
            cost_usd=0.042,
        ),
    )
    entry = MatchManifestEntry(
        match_id="m1",
        video_id="vid_m1_12345",
        url="https://example.com/m1",
        start_sec=0.0,
        end_sec=70.0,
        athlete_a="A",
        athlete_b="B",
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        division="Adult Black",
        belt="black",
        uniform="gi",
        age_division="adult",
        event_group="worlds_2025",
    )
    gt = GroundTruthMatchLabel(
        match_id="m1",
        video_id="vid_m1_12345",
        active_bout_start_sec=0.0,
        active_bout_end_sec=70.0,
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        events=[],
        final_score_a=CompactScore(points=4, advantages=1),
        final_score_b=CompactScore(points=0),
        winner="A",
        method="points",
    )
    pred = v2_runner.score_segmented_clip_motion_pause(
        entry,
        gt,
        vid,
        chunk_model="gemini-4-neon",
        verifier_model="gemini-4-neon",
        settings=cfg,
    )
    assert pred.final_score_a.points == 4
    assert pred.final_score_a.advantages == 1
    assert pred.winner == "A"
    assert pred.cost_usd == pytest.approx(0.042)


def test_motion_pause_media_helpers_and_retries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # find_media_binary
    fake_bin = tmp_path / "ffmpeg"
    fake_bin.write_bytes(b"bin")
    monkeypatch.setattr(mps.shutil, "which", lambda _n: str(fake_bin))
    assert mps.find_media_binary("ffmpeg") == str(fake_bin)
    monkeypatch.setattr(mps.shutil, "which", lambda _n: None)

    # _call_with_transient_retries retries 503 then succeeds, and raises non-retryable
    calls = {"n": 0}
    monkeypatch.setattr(mps.time, "sleep", lambda _s: None)

    def _flaky() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("503 UNAVAILABLE")
        return "ok"

    assert mps._call_with_transient_retries(_flaky, attempts=3, base_delay=0.01) == "ok"
    assert calls["n"] == 2

    with pytest.raises(ValueError, match="bad input"):
        mps._call_with_transient_retries(lambda: (_ for _ in ()).throw(ValueError("bad input")), attempts=2)

    # probe_video_duration & extract_identity_anchor_jpeg
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"mp4")
    monkeypatch.setattr(mps, "find_media_binary", lambda _n: None)
    assert mps.probe_video_duration(vid) is None
    assert mps.extract_identity_anchor_jpeg(vid) is None

    monkeypatch.setattr(mps, "find_media_binary", lambda _n: str(fake_bin))
    monkeypatch.setattr(
        mps.subprocess,
        "run",
        lambda *_a, **_kw: MagicMock(returncode=0, stdout="42.5\n"),
    )
    assert mps.probe_video_duration(vid) == pytest.approx(42.5)

    def _raise_os(*_a: Any, **_kw: Any) -> Any:
        raise OSError("boom")

    monkeypatch.setattr(mps.subprocess, "run", _raise_os)
    assert mps.probe_video_duration(vid) is None

    monkeypatch.setattr(
        mps.subprocess,
        "run",
        lambda *_a, **_kw: MagicMock(returncode=0, stdout=b"\xff\xd8anchor"),
    )
    assert mps.extract_identity_anchor_jpeg(vid) == b"\xff\xd8anchor"
    monkeypatch.setattr(
        mps.subprocess,
        "run",
        lambda *_a, **_kw: MagicMock(returncode=1, stdout=b""),
    )
    assert mps.extract_identity_anchor_jpeg(vid) is None

    # stitch_stateful_span_events terminal + advantage branches & grappling_only prompt
    st = mps.stitch_stateful_span_events(
        [
            (
                0,
                0.0,
                30.0,
                [
                    {"timestamp_sec": 1.0, "actor": "A", "kind": "unknown_kind_xyz"},
                    {
                        "timestamp_sec": 5.0,
                        "actor": "A",
                        "kind": "advantage",
                        "hold_duration_sec": 1.5,
                        "in_bounds": True,
                        "already_established_at_clip_start": False,
                        "confidence": 0.8,
                    },
                    {
                        "timestamp_sec": 22.0,
                        "actor": "B",
                        "kind": "submission",
                        "hold_duration_sec": 1.0,
                        "in_bounds": True,
                        "already_established_at_clip_start": False,
                        "confidence": 0.99,
                    },
                ],
            )
        ]
    )
    assert [e.kind for e in st] == [
        EventKind.POSITION_CHANGE,
        EventKind.ADVANTAGE,
        EventKind.SUBMISSION,
    ]
    p_grap = mps._build_chunk_prompt(
        MatchDivisionConfig(),
        0.0,
        30.0,
        prompt_variant="grappling_only",
        is_final_window=True,
    )
    assert "SUBMISSION CHECK" in p_grap

