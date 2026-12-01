"""Targeted unit tests for encyclopedia.segmenter, scoreboard_bench.ref_ablation, and knowledge.cta_sources."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from rollmetrics.encyclopedia import segmenter
from rollmetrics.encyclopedia.schema import (
    MatchAnnotationBundle,
    MatchRecord,
    RefereeSignalEvent,
    ScoringRuleEvent,
    TechniqueEvent,
    VisionCalibrationMetadata,
)
from rollmetrics.encyclopedia.store import EncyclopediaStore
from rollmetrics.evals.scoreboard_bench import ref_ablation
from rollmetrics.evals.scoreboard_bench.schema import (
    GroundTruthMatchLabel,
    MatchPredictionRecord,
    NormalizedBox,
    PredictedScoreEvent,
    ScoreDeltaEvent,
)
from rollmetrics.knowledge import cta_sources


def _make_match(**overrides: Any) -> MatchRecord:
    base: dict[str, Any] = {
        "match_id": "m-seg-001",
        "video_id": "vid001",
        "url": "https://www.youtube.com/watch?v=vid001",
        "start_sec": 0.0,
        "end_sec": 120.0,
        "duration_sec": 120.0,
        "footage_type": "matside_raw",
        "overlay_preset": "",
    }
    base.update(overrides)
    return MatchRecord(**base)


# ---------------------------------------------------------------------------
# encyclopedia/segmenter.py
# ---------------------------------------------------------------------------


def test_ffmpeg_bin_found_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmenter.shutil, "which", lambda _name, path=None: "/usr/local/bin/ffmpeg")
    assert segmenter._ffmpeg_bin() == "/usr/local/bin/ffmpeg"

    monkeypatch.setattr(segmenter.shutil, "which", lambda _name, path=None: None)
    with pytest.raises(FileNotFoundError, match="ffmpeg not found"):
        segmenter._ffmpeg_bin()


def test_detect_active_bout_window_branches() -> None:
    match = _make_match(start_sec=0.0, end_sec=120.0, duration_sec=120.0)

    # Valid OCR window
    ocr_ok = json.dumps({"active_bout_start_sec": 12.0, "active_bout_end_sec": 95.0})
    t0, t1, src = segmenter.detect_active_bout_window(match, ocr_label_json=ocr_ok)
    assert (t0, t1, src) == (10.0, 98.0, "ocr_scoreboard_clock")

    # Malformed OCR JSON falls through to referee signals
    ann_signals = MatchAnnotationBundle(
        match_id=match.match_id,
        vision_metadata=VisionCalibrationMetadata(
            referee_signals=[
                RefereeSignalEvent(video_sec=14.0, signal_type="start_combate"),
                RefereeSignalEvent(video_sec=100.0, signal_type="winner_raise"),
            ]
        ),
    )
    t0, t1, src = segmenter.detect_active_bout_window(match, ocr_label_json="{bad json", annotation=ann_signals)
    assert (t0, t1, src) == (10.0, 106.0, "annotation_referee_events")

    # Annotation with only scoring + technique events (no referee signals)
    ann_events = MatchAnnotationBundle(
        match_id=match.match_id,
        scoring_events=[ScoringRuleEvent(video_sec=20.0, event_type="takedown", points=2)],
        technique_events=[TechniqueEvent(video_sec=80.0, category="pass", technique_name="torreando")],
    )
    t0, t1, src = segmenter.detect_active_bout_window(match, annotation=ann_events)
    assert (t0, t1, src) == (16.0, 86.0, "annotation_referee_events")

    # Safe margin trim fallback for >= 60s clip
    t0, t1, src = segmenter.detect_active_bout_window(match)
    assert (t0, t1, src) == (3.0, 117.0, "safe_margin_trim")

    # Short clip (< 60s) full_clip fallback
    short_match = _make_match(start_sec=5.0, end_sec=45.0, duration_sec=40.0)
    t0, t1, src = segmenter.detect_active_bout_window(short_match)
    assert (t0, t1, src) == (5.0, 45.0, "full_clip")


def test_detect_mat_crop_box_fallbacks_and_motion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = tmp_path / "raw.mp4"
    video_path.write_bytes(b"fake")
    monkeypatch.setattr(segmenter, "_ffmpeg_bin", lambda: "/usr/bin/ffmpeg")

    # Case 1: < 2 frames extracted -> default fallback box
    def _run_none(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(segmenter.subprocess, "run", _run_none)
    box = segmenter.detect_mat_crop_box(video_path, start_sec=0.0, end_sec=60.0, sample_count=3)
    assert (box.x0, box.y0, box.x1, box.y1) == (0.05, 0.10, 0.95, 0.92)

    # Case 2: identical frames -> zero motion -> len(xs) < 25 fallback
    def _run_static(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        out_path = Path(cmd[-1])
        Image.fromarray(np.full((180, 320, 3), 120, dtype=np.uint8)).save(out_path)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(segmenter.subprocess, "run", _run_static)
    box_static = segmenter.detect_mat_crop_box(video_path, start_sec=0.0, end_sec=60.0, sample_count=4)
    assert (box_static.x0, box_static.y0, box_static.x1, box_static.y1) == (0.05, 0.10, 0.95, 0.92)

    # Case 3: compact centered motion -> triggers minimum 0.62w / 0.58h framing expansion
    call_idx = {"n": 0}

    def _run_compact_motion(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        out_path = Path(cmd[-1])
        arr = np.full((180, 320, 3), 100, dtype=np.uint8)
        val = 250 if call_idx["n"] % 2 == 0 else 10
        arr[70:105, 135:185, :] = val
        call_idx["n"] += 1
        Image.fromarray(arr).save(out_path)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(segmenter.subprocess, "run", _run_compact_motion)
    box_compact = segmenter.detect_mat_crop_box(video_path, start_sec=0.0, end_sec=60.0, sample_count=4)
    assert box_compact.x1 - box_compact.x0 >= 0.619
    assert box_compact.y1 - box_compact.y0 >= 0.579

    # Case 4: wide motion -> already exceeds minimum framing
    call_idx["n"] = 0

    def _run_wide_motion(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        out_path = Path(cmd[-1])
        arr = np.full((180, 320, 3), 100, dtype=np.uint8)
        val = 250 if call_idx["n"] % 2 == 0 else 10
        arr[20:145, 25:295, :] = val
        call_idx["n"] += 1
        Image.fromarray(arr).save(out_path)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(segmenter.subprocess, "run", _run_wide_motion)
    box_wide = segmenter.detect_mat_crop_box(video_path, start_sec=0.0, end_sec=60.0, sample_count=4)
    assert box_wide.x1 - box_wide.x0 > 0.65
    assert box_wide.y1 - box_wide.y0 > 0.60


def test_render_matside_segmented_clip_invokes_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(segmenter, "_ffmpeg_bin", lambda: "/usr/bin/ffmpeg")
    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(segmenter.subprocess, "run", _fake_run)
    dst = tmp_path / "nested" / "seg.mp4"
    segmenter.render_matside_segmented_clip(
        tmp_path / "src.mp4",
        start_sec=10.5,
        end_sec=75.5,
        dst_video=dst,
        crop_box=NormalizedBox(x0=0.1, y0=0.1, x1=0.9, y1=0.9),
        target_height=480,
    )
    assert dst.parent.exists()
    assert len(captured) == 1
    cmd = captured[0]
    assert cmd[0] == "/usr/bin/ffmpeg"
    assert "-vf" in cmd
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert "crop=" in vf_arg and "scale=-2:480" in vf_arg


def test_segment_match_from_gcs_broadcast_and_matside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    crop = NormalizedBox(x0=0.08, y0=0.1, x1=0.92, y1=0.9)
    monkeypatch.setattr(segmenter, "detect_mat_crop_box", lambda *_a, **_kw: crop)

    mask_calls: list[dict[str, Any]] = []
    matside_calls: list[dict[str, Any]] = []

    def _fake_masked(**kwargs: Any) -> dict[str, Any]:
        mask_calls.append(kwargs)
        Path(kwargs["dst_video"]).write_bytes(b"masked-mp4")
        return {"passed": True, "max_luma": 0.0}

    def _fake_matside(src_video: Path, **kwargs: Any) -> None:
        matside_calls.append({"src_video": src_video, **kwargs})
        Path(kwargs["dst_video"]).write_bytes(b"matside-mp4")

    monkeypatch.setattr(segmenter, "create_masked_video_clip", _fake_masked)
    monkeypatch.setattr(segmenter, "render_matside_segmented_clip", _fake_matside)

    vault = MagicMock()
    vault.download_file.side_effect = lambda _remote, local: Path(local).write_bytes(b"raw-mp4")
    vault.upload_file.side_effect = lambda _local, remote: (f"gs://bucket/{remote}", 1234, "abc123")

    store = MagicMock()
    store.get_ocr_label_json.return_value = None
    store.get_annotation.return_value = None

    # 1) Broadcast scoreboard match with db_lock
    bcast = _make_match(
        match_id="m-bcast",
        footage_type="broadcast_scoreboard",
        overlay_preset="flograppling_lower_bar",
    )
    res_b = segmenter.segment_match_from_gcs(
        bcast,
        store=store,
        vault=vault,
        scratch_root=tmp_path,
        db_lock=threading.Lock(),
    )
    assert res_b["status"] == "ok"
    assert res_b["leakage_audit"] == {"passed": True, "max_luma": 0.0}
    assert len(mask_calls) == 1
    assert not (tmp_path / "seg_m-bcast").exists()

    # 2) Matside match without db_lock
    mat = _make_match(match_id="m-mat", footage_type="matside_raw", overlay_preset="")
    res_m = segmenter.segment_match_from_gcs(
        mat,
        store=store,
        vault=vault,
        scratch_root=tmp_path,
        db_lock=None,
    )
    assert res_m["status"] == "ok"
    assert res_m["leakage_audit"] is None
    assert len(matside_calls) == 1
    assert store.record_gcs_asset.call_count == 2
    assert store.update_match_segmentation.call_count == 2


def test_segment_cohort_parallel_handles_errors_and_backups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "encyclopedia.db"
    with EncyclopediaStore(db_path):
        pass

    def _fake_segment(match: MatchRecord, **_kwargs: Any) -> dict[str, Any]:
        if match.match_id == "m-fail":
            raise RuntimeError("gcs download failed")
        return {"match_id": match.match_id, "status": "ok"}

    monkeypatch.setattr(segmenter, "segment_match_from_gcs", _fake_segment)

    backup_calls = {"n": 0}
    vault = MagicMock()

    def _backup(_p: Path) -> None:
        backup_calls["n"] += 1
        if backup_calls["n"] == 2:
            raise RuntimeError("transient backup failure")

    vault.backup_catalog.side_effect = _backup

    cohort = [_make_match(match_id="m-ok"), _make_match(match_id="m-fail")]
    results = segmenter.segment_cohort_parallel(
        cohort,
        db_path=db_path,
        vault=vault,
        scratch_root=tmp_path,
        workers=2,
        backup_every=1,
    )
    by_id = {r["match_id"]: r for r in results}
    assert by_id["m-ok"]["status"] == "ok"
    assert by_id["m-fail"]["status"] == "error"
    assert "gcs download failed" in by_id["m-fail"]["error"]
    assert backup_calls["n"] == 2


# ---------------------------------------------------------------------------
# evals/scoreboard_bench/ref_ablation.py
# ---------------------------------------------------------------------------


def test_evaluate_pre_signal_cutoff_fallback_and_empty_gt() -> None:
    # Fallback scoreboard lag (no nearby ref signal -> hits line 70)
    label = GroundTruthMatchLabel(
        match_id="m-ref-1",
        video_id="vid1",
        active_bout_start_sec=0.0,
        active_bout_end_sec=120.0,
        events=[
            ScoreDeltaEvent(match_elapsed_sec=30.0, video_sec=30.0, athlete="A", pts_delta=2),
        ],
        winner="A",
        method="points",
    )
    pred = MatchPredictionRecord(
        match_id="m-ref-1",
        model_id="test-model",
        events=[
            PredictedScoreEvent(match_elapsed_sec=26.0, athlete="A", pts_delta=2),
            PredictedScoreEvent(match_elapsed_sec=29.0, athlete="A", pts_delta=2),
        ],
    )
    rep = ref_ablation.evaluate_pre_signal_cutoff(
        pred,
        label,
        ref_signal_times=None,
        fallback_scoreboard_lag_sec=2.5,
    )
    assert rep.events_before_signal == 1
    assert rep.events_after_signal == 1

    # Empty GT events (hits lines 78-79)
    empty_label = GroundTruthMatchLabel(
        match_id="m-ref-empty",
        video_id="vid2",
        active_bout_start_sec=0.0,
        active_bout_end_sec=60.0,
        events=[],
        winner="draw",
        method="referee_decision",
    )
    rep_empty = ref_ablation.evaluate_pre_signal_cutoff(pred, empty_label)
    assert rep_empty.events_before_signal == 2
    assert rep_empty.events_after_signal == 0


def test_detect_standing_referee_box_none_and_detected() -> None:
    # Bright uniform mat -> no dark silhouette -> returns None (line 138)
    white_frame = Image.fromarray(np.full((90, 160, 3), 240, dtype=np.uint8))
    assert ref_ablation.detect_standing_referee_box(white_frame) is None

    # Dark vertical standing referee silhouette in mid-right band -> detected
    arr = np.full((90, 160, 3), 230, dtype=np.uint8)
    arr[15:68, 100:118, :] = 15
    box = ref_ablation.detect_standing_referee_box(Image.fromarray(arr))
    assert box is not None
    assert 0.55 <= box.x0 <= 0.65
    assert 0.70 <= box.x1 <= 0.80


def test_render_ref_ablated_clip_modes_and_missing_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref_box = NormalizedBox(x0=0.4, y0=0.1, x1=0.6, y1=0.8)
    src = tmp_path / "src.mp4"
    src.write_bytes(b"mp4")

    # Missing ffmpeg -> RuntimeError
    monkeypatch.setattr(ref_ablation, "_find_binary", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg binary is required"):
        ref_ablation.render_ref_ablated_clip(src, tmp_path / "out.mp4", ref_box)

    # Mock ffmpeg present
    monkeypatch.setattr(ref_ablation, "_find_binary", lambda _name: "/usr/bin/ffmpeg")
    cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(ref_ablation.subprocess, "run", _fake_run)

    dst_black = tmp_path / "sub" / "black.mp4"
    out_b = ref_ablation.render_ref_ablated_clip(src, dst_black, ref_box, mode="black")
    assert out_b == dst_black
    assert "-vf" in cmds[0] and "drawbox=" in cmds[0][cmds[0].index("-vf") + 1]

    dst_blur = tmp_path / "sub" / "blur.mp4"
    out_bl = ref_ablation.render_ref_ablated_clip(src, dst_blur, ref_box, mode="blur")
    assert out_bl == dst_blur
    assert "-filter_complex" in cmds[1]
    assert "gblur=sigma=22" in cmds[1][cmds[1].index("-filter_complex") + 1]


# ---------------------------------------------------------------------------
# knowledge/cta_sources.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Closed Guard Armbar", "closed_guard"),
        ("Close Guard Sweep", "closed_guard"),
        ("Half Guard Underhook Pass", "half_guard"),
        ("Side Control Escape", "side_control"),
        ("Knee on Belly Control", "side_control"),
        ("North South Kimura", "side_control"),
        ("Back Attack RNC", "back_control"),
        ("Back Escape Details", "back_control"),
        ("Collar Choke Escape", "back_control"),
        ("Turtle Breakdown", "turtle"),
        ("Darce Choke Finish", "turtle"),
        ("Single Leg Takedown", "takedowns"),
        ("DeLaRiva Berimbolo", "open_guard"),
        ("50/50 Heel Hook", "open_guard"),
        ("Omoplata Setup", "open_guard"),
        ("Mount Escape Trap and Roll", "mount"),
        ("General Grip Fighting Fundamentals", "closed_guard"),
    ],
)
def test_infer_sterling_position_all_branches(title: str, expected: str) -> None:
    assert cta_sources._infer_sterling_position(title) == expected


def test_parse_sterling_curriculum_videos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    txt = tmp_path / "sterling.txt"
    txt.write_text(
        "malformed_line_without_pipes\n"
        "vidDup | 3:00 | Half Guard Sweep\n"
        "vidSkip | 2:30 | TRX Exercises Workout\n"
        "vidGood | 5:15 | Half Guard ➡️ Mount Escape\n"
        "vidHeel | 4:40 | 50/50 Heel Hook Entry\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cta_sources, "SCRATCH_STERLING_TXT", txt)
    seen = {"vidDup"}
    docs = cta_sources._parse_sterling_curriculum_videos(seen)
    assert [d.doc_id for d in docs] == ["cta-sterling-vidgood", "cta-sterling-vidheel"]
    assert docs[0].position == "half_guard"
    assert docs[0].section_or_belt == "white"
    assert docs[1].position == "open_guard"
    assert docs[1].section_or_belt == "adult_nogi_brown_black"


def test_parse_json3_transcript_chapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    subs_dir = tmp_path / "subs"
    subs_dir.mkdir()
    pad = " ".join(["control the posture and isolate the elbow with clean leverage"] * 8)

    def _ev(start_ms: int, dur_ms: int, text: str) -> dict[str, Any]:
        return {"tStartMs": start_ms, "dDurationMs": dur_ms, "segs": [{"utf8": text}]}

    # Part 1: includes event without segs, bracketed cue, short chapter (<320 chars), and long chapter
    (subs_dir / "4-7AYrBCOvQ.en.json3").write_text(
        json.dumps(
            {
                "events": [
                    {"tStartMs": 0, "dDurationMs": 1000},
                    _ev(1000, 1000, "[Music]"),
                    _ev(2000, 2000, "short intro"),
                    _ev(20000, 5000, f"closed guard fundamentals {pad}"),
                ]
            }
        ),
        encoding="utf-8",
    )

    # Part 2: turtle, back_control, mount chapters
    (subs_dir / "xp6xTVThYAo.en.json3").write_text(
        json.dumps(
            {
                "events": [
                    _ev(5000, 3000, f"turtle attack breakdown {pad}"),
                    _ev(30000, 3000, f"back control hook and seat belt {pad}"),
                    _ev(60000, 3000, f"top pressure grapevine {pad}"),
                ]
            }
        ),
        encoding="utf-8",
    )

    # Part 3: butterfly_guard (<720s), standing_pass (720..1589s), takedowns (>=2200s)
    (subs_dir / "VWzT1iUMvEc.en.json3").write_text(
        json.dumps(
            {
                "events": [
                    _ev(10000, 3000, f"butterfly elevation sweep {pad}"),
                    _ev(800000, 3000, f"standing guard pass torreando {pad}"),
                    _ev(2300000, 3000, f"single leg takedown finish {pad}"),
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(cta_sources, "SCRATCH_SUBS_DIR", subs_dir)
    docs, files_parsed = cta_sources._parse_json3_transcript_chapters()
    assert files_parsed == 3
    assert len(docs) == 7
    positions = [d.position for d in docs]
    assert positions == [
        "closed_guard",
        "turtle",
        "back_control",
        "mount",
        "butterfly_guard",
        "standing_pass",
        "takedowns",
    ]


def test_parse_caio_study_reel_chapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "missing_reel.json"
    monkeypatch.setattr(cta_sources, "SCRATCH_CAIO_REEL_JSON", missing)
    assert cta_sources._parse_caio_study_reel_chapters() == []

    reel_path = tmp_path / "caio_reel_chapters.json"
    reel_path.write_text(
        json.dumps(
            {
                "chapters": [
                    {
                        "sec": 45,
                        "time": "00:45",
                        "ext": "Ch 1",
                        "label": "Cross Collar Choke",
                        "orig_label": "Modern JJ Part 1",
                        "orig_url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=45s",
                    },
                    {
                        "sec": 190,
                        "time": "03:10",
                        "ext": "Ch 2",
                        "label": "Hip Bump Sweep",
                        "orig_label": "Modern JJ Part 1",
                        "orig_url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=190s",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cta_sources, "SCRATCH_CAIO_REEL_JSON", reel_path)
    docs = cta_sources._parse_caio_study_reel_chapters()
    assert len(docs) == 2
    assert docs[0].doc_id == "cta-study-reel-ch1"
    assert docs[0].timestamp_sec == 45
    assert docs[1].doc_id == "cta-study-reel-ch2"
    assert "lcvIIh9-DxM&t=190s" in docs[1].source_url
