"""Unit tests for the tournament-disjoint 1080p train_v1 corpus harvester."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from rollmetrics.evals.scoreboard_bench import hud_masks as HM
from rollmetrics.evals.scoreboard_bench.masking import mask_frame_scoreboard
from rollmetrics.video.cv_batch_job import load_split_bouts

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json"
TEMPLATES: dict[str, Any] = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))["templates"]


def _load_harvester() -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("harvest_train_v1", REPO_ROOT / "scripts/harvest_train_v1.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_disjoint_filter_catches_venue_weekend_kids_and_zone_streams(tmp_path: Path) -> None:
    H = _load_harvester()
    bench_jsonl = tmp_path / "bench.jsonl"
    bench_rows = [
        {"video_id": "vid_cal_1", "event_id": "ev_1", "event_name": "Bras\u00edlia IO 2026"},
        {
            "video_id": "vid_cal_2",
            "event_id": "ev_2",
            "event_name": "S\u00e3o Paulo BJJ Pro / International Kids 2026",
        },
        {
            "video_id": "vid_held_1",
            "event_id": "ev_3",
            "event_name": "SUBMISSION ARTS UNITED: CHAMPIONNATS PROVINCIAUX DU QUEBEC, 4 OCTOBRE 2025",
        },
        {"video_id": "vid_held_2", "event_id": "ev_4", "event_name": "Lisbon International Open 2026"},
    ]
    bench_jsonl.write_text("\n".join(json.dumps(r) for r in bench_rows) + "\n", encoding="utf-8")

    banned_vids, banned_sigs = H.load_benchmark_exclusions(bench_jsonl)
    assert "vid_cal_1" in banned_vids and "ev_3" in banned_vids

    # 1. Exact video_id overlap
    ok, reason = H.is_stream_eligible(
        {
            "video_id": "vid_cal_1",
            "hud_family": "cbjj_hud",
            "title": "Balneario Camboriu IO 2026 | Mat 1",
            "event_hint": "Balneario Camboriu IO 2026",
            "mat_hint": "Mat 1",
            "duration_sec": 28000,
        },
        banned_vids,
        banned_sigs,
    )
    assert not ok and reason == "benchmark_video_overlap"

    # 2. Same weekend venue without "/ International Kids" suffix must be excluded
    ok, reason = H.is_stream_eligible(
        {
            "video_id": "yXCqN_qbwJk",
            "hud_family": "cbjj_hud",
            "title": "S\u00e3o Paulo BJJ Pro 2026 | Mat 10 (Day 1)",
            "event_hint": "S\u00e3o Paulo BJJ Pro 2026",
            "mat_hint": "Mat 10",
            "duration_sec": 33107,
        },
        banned_vids,
        banned_sigs,
    )
    assert not ok and reason == "benchmark_tournament_overlap"

    # 3. Day-before French Quebec Provincial Championship must be excluded
    ok, reason = H.is_stream_eligible(
        {
            "video_id": "cR6tedo5RJA",
            "hud_family": "smoothcomp_sauevents",
            "title": "[Mat 7] SUBMISSION ARTS UNITED: QUEBEC - CHAMPIONNAT PROVINCIAL DE JIU-JITSU, MONTREAL, 3 OCTOBR...",
            "event_hint": "SUBMISSION ARTS UNITED: QUEBEC - CHAMPIONNAT PROVINCIAL DE JIU-JITSU, MONTREAL, 3 OCTOBR...",
            "mat_hint": "Mat 7",
            "duration_sec": 28962,
        },
        banned_vids,
        banned_sigs,
    )
    assert not ok and reason == "benchmark_tournament_overlap"

    # 4. IO <-> International Open equivalence
    ok, reason = H.is_stream_eligible(
        {
            "video_id": "lisbon_other_mat",
            "hud_family": "ibjjf_hud",
            "title": "Lisbon IO 2026 | Mat 2",
            "event_hint": "Lisbon IO 2026",
            "mat_hint": "Mat 2",
            "duration_sec": 25000,
        },
        banned_vids,
        banned_sigs,
    )
    assert not ok and reason == "benchmark_tournament_overlap"

    # 5. Kids / Youth streams in English & Portuguese rejected
    for kids_title in (
        "[Mat 5] PBJJF World Youth Jiu-Jitsu Championship 2025",
        "Brasileiro Sem Kimono Crian\u00e7as 2026 | Mat 11",
    ):
        ok, reason = H.is_stream_eligible(
            {
                "video_id": "kids_vid",
                "hud_family": "smoothcomp_pbjjf",
                "title": kids_title,
                "event_hint": kids_title,
                "mat_hint": "Mat 5",
                "duration_sec": 23000,
            },
            banned_vids,
            banned_sigs,
        )
        assert not ok and reason == "kids_or_youth_stream"

    # 6. Multi-mat zone / superfight streams with unknown mat_hint rejected
    ok, reason = H.is_stream_eligible(
        {
            "video_id": "zone_vid",
            "hud_family": "smoothcomp_pbjjf",
            "title": "[PBJJF ZONE] PBJJF World Jiu-Jitsu Championship 2025",
            "event_hint": "PBJJF World Jiu-Jitsu Championship 2025",
            "mat_hint": "unknown",
            "duration_sec": 28000,
        },
        banned_vids,
        banned_sigs,
    )
    assert not ok and reason == "non_mat_or_zone_stream"

    # 7. Genuine unseen adult single-mat tournament stream passes
    ok, reason = H.is_stream_eligible(
        {
            "video_id": "KjdHx4PxR_I",
            "hud_family": "cbjj_hud",
            "title": "Balne\u00e1rio Cambori\u00fa IO 2026 | Mat 2 (Day 1)",
            "event_hint": "Balne\u00e1rio Cambori\u00fa IO 2026",
            "mat_hint": "Mat 2",
            "duration_sec": 34184,
        },
        banned_vids,
        banned_sigs,
    )
    assert ok and reason == "ok"


def test_real_wave5_plan_has_zero_v22_overlap() -> None:
    H = _load_harvester()
    banned_vids, banned_sigs = H.load_benchmark_exclusions(
        H.DEFAULT_BENCHMARK_DATASET,
        extra_dataset_paths=[H.DEFAULT_CANONICAL_DATASET],
    )
    queue_rows = [
        json.loads(x)
        for x in H.DEFAULT_QUEUE_PATH.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    ranked = H.rank_disjoint_candidates_by_family(queue_rows, banned_vids, banned_sigs)
    for fam in H.CORE_FAMILIES:
        assert len(ranked[fam]) >= 12, f"Expected >=12 disjoint backups for {fam}"
        for s in ranked[fam]:
            assert s["video_id"] not in banned_vids
            sigs = H.tournament_signatures(s.get("event_hint", "")) | H.tournament_signatures(s.get("title", ""))
            assert not (sigs & banned_sigs)


def test_cookie_isolation_and_bot_circuit_breaker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    H = _load_harvester()
    master = tmp_path / "youtube_cookies_master.txt"
    master.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tpristine\n", encoding="utf-8")
    master.chmod(0o444)
    sha_before = H.sha256_path(master)

    work = tmp_path / "dl_1"
    copied = H.copy_isolated_cookies(master, work)
    assert copied != master
    assert copied.is_file()
    copied.write_text("mutated by yt-dlp\n", encoding="utf-8")
    assert H.sha256_path(master) == sha_before

    def _fake_bot_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        idx = cmd.index("--cookies")
        cookie_arg = Path(cmd[idx + 1])
        assert cookie_arg.resolve() != master.resolve()
        cookie_arg.write_text("yt-dlp exit writeback", encoding="utf-8")
        return subprocess.CompletedProcess(
            cmd,
            returncode=1,
            stdout="",
            stderr="ERROR: [youtube] abc: Sign in to confirm you're not a bot",
        )

    monkeypatch.setattr(H.subprocess, "run", _fake_bot_run)
    with pytest.raises(H.BotGateStopError, match="Bot/auth gate"):
        H.download_stream_1080p_safe("yt-dlp", "abc", "https://youtube.com/watch?v=abc", tmp_path / "s/out.mp4", master)
    assert H.sha256_path(master) == sha_before
    assert not (tmp_path / "s/cookies_tmp.txt").exists()

    def _fake_720_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            returncode=1,
            stdout="",
            stderr="ERROR: [youtube] xyz: Requested format is not available.",
        )

    monkeypatch.setattr(H.subprocess, "run", _fake_720_run)
    res = H.download_stream_1080p_safe("yt-dlp", "xyz", "https://youtube.com/watch?v=xyz", tmp_path / "s2/out.mp4", master)
    assert res["ok"] is False and res["reason"] == "below_1080p_format"
    assert H.sha256_path(master) == sha_before


def test_clean_ocr_bout_gate_athlete_name_cleaning_and_metadata() -> None:
    H = _load_harvester()
    name = H.clean_ocr_athlete_name(
        [
            {"text": "BRA", "x": 0.02, "y": 0.65, "h": 0.18},
            {"text": "Lucas Pinheiro Silva", "x": 0.12, "y": 0.62, "h": 0.28},
            {"text": "Alliance Jiu-Jitsu", "x": 0.12, "y": 0.20, "h": 0.16},
            {"text": "4", "x": 0.88, "y": 0.50, "h": 0.35},
        ]
    )
    assert name == "Lucas Pinheiro Silva"

    seg = H.BoutSegment(
        start_sec=100.0,
        end_sec=400.0,
        hud_end_sec=396.0,
        start_clock_sec=360,
        end_clock_sec=64,
        end_reason="clock_frozen_stoppage",
    )

    mid_match_readings = [
        H.HudFrameReading(t_sec=100.0 + 2 * i, clock_str="1:17", clock_sec=77 - i, pts_a=0, pts_b=13, has_hud=True)
        for i in range(10)
    ]
    tl_bad = H.extract_score_timeline(mid_match_readings, 100.0, 400.0)
    ok, reason = H.validate_clean_ocr_bout(mid_match_readings, seg, tl_bad)
    assert not ok and reason in ("nonzero_opening_score", "instant_t0_score_jump")

    clean_readings: list[Any] = []
    for i in range(30):
        t = 100.0 + 4.0 * i
        pa = 0 if t < 140.0 else (2 if t < 220.0 else 5)
        clean_readings.append(
            H.HudFrameReading(
                t_sec=t,
                clock_str="4:00",
                clock_sec=max(0, 360 - 4 * i),
                pts_a=pa,
                adv_a=0,
                pen_a=0,
                pts_b=0,
                adv_b=0,
                pen_b=0,
                has_hud=True,
                raw_text="MASTER 1 | MALE | PURPLE | NO-GI | LIGHT",
            )
        )
    tl_good = H.extract_score_timeline(clean_readings, 100.0, 400.0)
    ok, reason = H.validate_clean_ocr_bout(clean_readings, seg, tl_good)
    assert ok and reason == "ok"

    meta = H.infer_bout_metadata_from_ocr(clean_readings, 100.0, 400.0, {"title": "Pan Pacific 2026"})
    assert meta["is_kids_bout"] is False
    assert meta["belt"] == "purple"
    assert meta["uniform"] == "nogi"
    assert meta["age_division"] == "master"

    winner, method = H.determine_winner_and_method(tl_good.final_score_a, tl_good.final_score_b, seg)
    assert winner == "A" and method == "submission"

    kids_readings = [
        H.HudFrameReading(t_sec=102.0, raw_text="MIGHTY MITE 3 / MALE / GREY / LIGHT", has_hud=True)
    ]
    kmeta = H.infer_bout_metadata_from_ocr(kids_readings, 100.0, 400.0, {"title": "Mixed Open"})
    assert kmeta["is_kids_bout"] is True


def test_1080p30_cap_12_frame_leakage_gate_and_train_split_integration(tmp_path: Path) -> None:
    H = _load_harvester()
    HM.register_presets(TEMPLATES, "v1")
    HM.register_presets(TEMPLATES, "v2", suffix_version=True)

    cfg = TEMPLATES["ibjjf_hud"]
    graphics = list(HM.graphic_regions(cfg).values())
    w, h = 1920, 1080
    base = Image.new("RGB", (w, h), (85, 110, 135))
    draw = ImageDraw.Draw(base)
    for b in graphics:
        x0, y0, x1, y1 = b.to_pixel_rect(w, h)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, 255, 255))

    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if Path(ffmpeg_bin).is_file():
        src_60fps = tmp_path / "raw_60fps.mp4"
        raw_bgr = cv2.cvtColor(np.asarray(base), cv2.COLOR_RGB2BGR)
        writer = cv2.VideoWriter(str(src_60fps), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (w, h))
        for _ in range(90):
            writer.write(raw_bgr)
        writer.release()

        mp4 = tmp_path / "masked_v2.mp4"
        H.render_masked_train_clip_1080p(
            ffmpeg_bin=ffmpeg_bin,
            src_video=src_60fps,
            start_sec=0.0,
            end_sec=1.4,
            dst_video=mp4,
            preset_name="ibjjf_hud@v2",
            source_fps=60.0,
            max_fps=30.0,
            target_height=1080,
        )
        ver = H.verify_rendered_clip_12frames(mp4, "ibjjf_hud@v2", graphics, n_frames=12)
        assert ver["frames_checked"] == 12
        assert ver["failures"] == []
        assert ver["width"] == 1920 and ver["height"] == 1080
        assert ver["fps"] <= 30.5
    else:
        masked_pil = mask_frame_scoreboard(base, preset_name="ibjjf_hud", mask_version="v2")
        masked_bgr = cv2.cvtColor(np.asarray(masked_pil), cv2.COLOR_RGB2BGR)
        mp4 = tmp_path / "masked_v2.mp4"
        writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
        for _ in range(30):
            writer.write(masked_bgr)
        writer.release()
        ver = H.verify_rendered_clip_12frames(mp4, "ibjjf_hud@v2", graphics, n_frames=12)
        assert ver["frames_checked"] == 12 and ver["failures"] == []

    state = H.TrainCorpusState(tmp_path / "train_v1")
    seg = H.BoutSegment(10.0, 210.0, 206.0, 300, 100, "clock_zero")
    tl = H.TimelineExtraction(
        events=[],
        final_score_a={"points": 2, "advantages": 0, "penalties": 0},
        final_score_b={"points": 0, "advantages": 0, "penalties": 0},
    )
    row = H.build_train_manifest_row(
        match_id="trn_ibjjf_hud_testvid_00010",
        stream={"video_id": "testvid", "event_hint": "Pan Pacific 2026"},
        hud_family="ibjjf_hud",
        seg=seg,
        timeline=tl,
        refined_events=[
            {
                "match_elapsed_sec": 45.25,
                "video_sec": 55.25,
                "match_clock_str": "4:15",
                "athlete": "A",
                "side": "A",
                "pts_delta": 2,
                "point_delta": 2,
                "adv_delta": 0,
                "pen_delta": 0,
                "score_after": {"pts_a": 2, "adv_a": 0, "pen_a": 0, "pts_b": 0, "adv_b": 0, "pen_b": 0},
            }
        ],
        bout_meta={"belt": "blue", "uniform": "gi", "age_division": "adult", "division": "adult blue gi"},
        athlete_a="Lucas Silva",
        athlete_b="Marco Costa",
        mask_version="v2",
        hd_height=1080,
        clip_fps=30.0,
        verify_frames=12,
        gcs_masked_uri="gs://rollmetrics-ibjjf-vault/train_clips_hd/trn_ibjjf_hud_testvid_00010/masked_v2.mp4",
        gcs_hud_card_uri=None,
    )
    assert state.record_bout(
        row,
        [{"match_id": row["match_id"], "kind": "points", "side": "A", "value": 2, "hud_t": 45.25, "merged": False}],
    )
    assert not state.record_bout(row, [])

    loaded = load_split_bouts(state.dataset_path, splits_path=state.splits_path, split_name="train")
    assert len(loaded) == 1
    assert loaded[0]["match_id"] == "trn_ibjjf_hud_testvid_00010"
    assert loaded[0]["athlete_a"] == "Lucas Silva"
    assert loaded[0]["split"] == "train"
