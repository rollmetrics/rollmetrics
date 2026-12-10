"""Unit tests for the tournament-disjoint 1080p train_v1 corpus harvester."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import threading
from collections import Counter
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
if not TEMPLATES_PATH.is_file():
    pytest.skip("Private scoreboard_v2 manifests not present in public checkout", allow_module_level=True)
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


def _make_queue_rows(per_family: int = 4) -> list[dict[str, Any]]:
    H = _load_harvester()
    rows: list[dict[str, Any]] = []
    for fam in H.CORE_FAMILIES:
        for i in range(per_family):
            vid = f"{fam[:4]}_vid_{i:02d}"
            rows.append(
                {
                    "video_id": vid,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "hud_family": fam,
                    "title": f"Open Championship {fam} Event {i} | Mat {i + 1}",
                    "event_hint": f"Open Championship {fam} Event {i}",
                    "mat_hint": f"Mat {i + 1}",
                    "duration_sec": 28800,
                    "estimated_bouts": 40 - i,
                }
            )
    return rows


def test_download_only_planning_balanced_families_and_idempotency(tmp_path: Path) -> None:
    H = _load_harvester()
    rows = _make_queue_rows(per_family=5)
    ranked = H.rank_disjoint_candidates_by_family(rows, set(), set())

    # Fresh state: 8 planned streams split evenly (2 per family across all 4 families).
    plan_fresh = H.plan_staged_downloads(
        ranked,
        families=H.CORE_FAMILIES,
        max_staged_streams=8,
        finished_streams={},
        staged_streams=[],
    )
    assert len(plan_fresh) == 8
    counts_fresh = Counter(c["hud_family"] for c in plan_fresh)
    assert all(counts_fresh[f] == 2 for f in H.CORE_FAMILIES)

    # Resume state: skip finished + already staged, rebalance under-represented families first.
    finished = {
        ranked["ibjjf_hud"][0]["video_id"]: {"video_id": ranked["ibjjf_hud"][0]["video_id"], "status": "completed"},
        ranked["cbjj_hud"][0]["video_id"]: {"video_id": ranked["cbjj_hud"][0]["video_id"], "status": "completed"},
    }
    already_staged = [
        {"video_id": ranked["ibjjf_hud"][1]["video_id"], "hud_family": "ibjjf_hud"},
        {"video_id": ranked["smoothcomp_pbjjf"][0]["video_id"], "hud_family": "smoothcomp_pbjjf"},
    ]
    plan_resumed = H.plan_staged_downloads(
        ranked,
        families=H.CORE_FAMILIES,
        max_staged_streams=6,
        finished_streams=finished,
        staged_streams=already_staged,
        productive_streams={"ibjjf_hud": 2, "cbjj_hud": 1, "smoothcomp_pbjjf": 0, "smoothcomp_sauevents": 0},
    )
    assert len(plan_resumed) == 4  # 6 target - 2 already staged
    picked_ids = {c["video_id"] for c in plan_resumed}
    assert not (picked_ids & set(finished.keys()))
    assert not (picked_ids & {s["video_id"] for s in already_staged})
    # smoothcomp_sauevents (0 productive, 0 staged) must be prioritized first.
    assert plan_resumed[0]["hud_family"] == "smoothcomp_sauevents"

    # Full idempotency once already_staged meets target.
    plan_full = H.plan_staged_downloads(
        ranked,
        families=H.CORE_FAMILIES,
        max_staged_streams=2,
        finished_streams=finished,
        staged_streams=already_staged,
    )
    assert plan_full == []

    # CLI --download-only-dir --plan-only works without cookies or yt-dlp.
    queue_path = tmp_path / "queue.jsonl"
    queue_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bench_path = tmp_path / "bench.jsonl"
    bench_path.write_text("", encoding="utf-8")
    rc = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--master-cookies",
            str(tmp_path / "nonexistent_cookies.txt"),
            "--download-only-dir",
            str(tmp_path / "staged"),
            "--max-staged-streams",
            "8",
            "--plan-only",
        ]
    )
    assert rc == 0


def test_download_only_dir_staging_meta_serialization_idempotency_and_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    H = _load_harvester()
    rows = _make_queue_rows(per_family=4)
    queue_path = tmp_path / "queue.jsonl"
    queue_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bench_path = tmp_path / "bench.jsonl"
    bench_path.write_text("", encoding="utf-8")
    master_cookies = tmp_path / "youtube_cookies_master.txt"
    master_cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    staged_dir = tmp_path / "staged"
    out_dir = tmp_path / "out"

    dl_calls: list[dict[str, Any]] = []
    sleep_calls: list[float] = []
    fail_once_vid = rows[0]["video_id"]

    def _fake_download(
        *,
        yt_dlp_bin: str,
        video_id: str,
        url: str,
        dst_mp4: Path,
        master_cookies_path: Path,
        concurrent_fragments: int = 4,
        section_spec: str = "",
        slice_offset_sec: int = 0,
    ) -> dict[str, Any]:
        dl_calls.append(
            {
                "video_id": video_id,
                "section_spec": section_spec,
                "slice_offset_sec": slice_offset_sec,
                "concurrent_fragments": concurrent_fragments,
                "dst_mp4": dst_mp4,
            }
        )
        if video_id == fail_once_vid:
            return {"ok": False, "reason": "below_1080p_format", "error": "Requested format is not available"}
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        dst_mp4.write_bytes(b"fake_mp4_payload_1080p")
        return {
            "ok": True,
            "width": 1920,
            "height": 1080,
            "raw_height": 1080,
            "native_fps": 30.0,
            "bytes": 22,
            "download_sec": 12.5,
            "slice_offset_sec": slice_offset_sec,
        }

    monkeypatch.setattr(H, "download_stream_1080p_safe", _fake_download)
    monkeypatch.setattr(H, "_find_tool", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(H.time, "sleep", lambda sec: sleep_calls.append(float(sec)))
    monkeypatch.setattr(
        H.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * 1024**3, 40 * 1024**3, 60 * 1024**3),
    )

    rc = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--master-cookies",
            str(master_cookies),
            "--out-dir",
            str(out_dir),
            "--download-only-dir",
            str(staged_dir),
            "--max-staged-streams",
            "4",
        ]
    )
    assert rc == 0
    # 1 skipped (<1080p) + 4 staged = 5 attempts, leaving exactly 4 balanced staged streams.
    assert len(dl_calls) == 5
    # Verify default 3000s afternoon slice, concurrent_fragments=4, and 4.0s inter-stream pause.
    assert all(c["concurrent_fragments"] == 4 for c in dl_calls)
    assert all(c["section_spec"].startswith("*") and c["slice_offset_sec"] > 0 for c in dl_calls)
    assert sleep_calls == [4.0, 4.0, 4.0, 4.0]

    # Skipped stream dir was cleaned up and recorded in stream_manifest_train_v1.jsonl.
    assert not (staged_dir / fail_once_vid).exists()
    state = H.TrainCorpusState(out_dir)
    assert fail_once_vid in state.finished_streams
    assert state.finished_streams[fail_once_vid]["status"] == "skipped"

    # Discover staged streams and verify meta.json schema and family balance (1 per family).
    discovered = H.discover_staged_streams(staged_dir)
    assert len(discovered) == 4
    assert Counter(d["hud_family"] for d in discovered) == {f: 1 for f in H.CORE_FAMILIES}
    for item in discovered:
        assert item["stream_mp4"].name == f"stream_{item['video_id']}.mp4"
        raw_meta = json.loads(item["meta_path"].read_text(encoding="utf-8"))
        assert {"cand", "dl_info", "slice_offset_sec", "hud_family"}.issubset(raw_meta.keys())
        assert raw_meta["cand"]["video_id"] == item["video_id"]
        assert raw_meta["dl_info"]["height"] == 1080
        assert raw_meta["slice_offset_sec"] == raw_meta["dl_info"]["slice_offset_sec"]
        # Staged streams are not yet marked completed in stream_manifest_train_v1.jsonl.
        assert item["video_id"] not in state.finished_streams

    # Re-running with same target is 100% idempotent (0 new downloads).
    dl_calls.clear()
    rc_rerun = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--master-cookies",
            str(master_cookies),
            "--out-dir",
            str(out_dir),
            "--download-only-dir",
            str(staged_dir),
            "--max-staged-streams",
            "4",
        ]
    )
    assert rc_rerun == 0
    assert dl_calls == []

    # Low free disk (< 25 GB default) halts safely before downloading more.
    monkeypatch.setattr(
        H.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * 1024**3, 80 * 1024**3, 20 * 1024**3),
    )
    rc_low_disk = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--master-cookies",
            str(master_cookies),
            "--out-dir",
            str(out_dir),
            "--download-only-dir",
            str(staged_dir),
            "--max-staged-streams",
            "8",
        ]
    )
    assert rc_low_disk == 0
    assert dl_calls == []
    assert len(H.discover_staged_streams(staged_dir)) == 4

    # Bot gate circuit breaker returns exit code 2 immediately and cleans up partial folder.
    monkeypatch.setattr(
        H.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * 1024**3, 40 * 1024**3, 60 * 1024**3),
    )

    def _raise_bot(**kwargs: Any) -> dict[str, Any]:
        raise H.BotGateStopError(f"Bot/auth gate detected on {kwargs['video_id']}")

    monkeypatch.setattr(H, "download_stream_1080p_safe", _raise_bot)
    rc_bot = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--master-cookies",
            str(master_cookies),
            "--out-dir",
            str(out_dir),
            "--download-only-dir",
            str(staged_dir),
            "--max-staged-streams",
            "8",
        ]
    )
    assert rc_bot == 2
    assert len(H.discover_staged_streams(staged_dir)) == 4


def test_process_staged_dir_offline_zero_cookies_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    H = _load_harvester()
    staged_dir = tmp_path / "staged"
    out_dir = tmp_path / "out"

    # Mutually exclusive CLI guard.
    with pytest.raises(SystemExit):
        H.main(["--download-only-dir", str(staged_dir), "--process-staged-dir", str(staged_dir)])

    # Populate 2 valid staged streams + 1 incomplete directory without meta.json.
    staged_specs = [
        ("vid_stage_a", "ibjjf_hud", 15840),
        ("vid_stage_b", "cbjj_hud", 16200),
    ]
    for vid, fam, offset in staged_specs:
        sdir = staged_dir / vid
        sdir.mkdir(parents=True, exist_ok=True)
        mp4 = sdir / f"stream_{vid}.mp4"
        mp4.write_bytes(b"staged_stream_bytes")
        payload = H.build_staged_meta_payload(
            cand={"video_id": vid, "hud_family": fam, "title": f"Test {vid}", "event_hint": f"Event {vid}"},
            dl_info={"ok": True, "width": 1920, "height": 1080, "raw_height": 1080, "native_fps": 30.0, "bytes": 19},
            slice_offset_sec=offset,
            slice_end_sec=offset + 3000,
            section_spec=f"*{offset}-{offset + 3000}",
            stream_filename=mp4.name,
        )
        H.write_staged_meta(sdir / H.STAGED_META_FILENAME, payload)

    incomplete_dir = staged_dir / "incomplete_partial"
    incomplete_dir.mkdir(parents=True, exist_ok=True)
    (incomplete_dir / "stream_incomplete_partial.mp4").write_bytes(b"partial")

    tools_requested: list[str] = []

    def _fake_find_tool(name: str) -> str:
        tools_requested.append(name)
        assert name != "yt-dlp", "Phase 2 offline mode must never look up yt-dlp"
        return f"/usr/bin/{name}"

    monkeypatch.setattr(H, "_find_tool", _fake_find_tool)

    upload_release = threading.Event()
    processed_calls: list[dict[str, Any]] = []
    stage_deleted_before_upload: dict[str, bool] = {}

    def _fake_process_downloaded_stream(**kwargs: Any) -> tuple[dict[str, Any], list[Any]]:
        stream = kwargs["stream"]
        vid = str(stream["video_id"])
        fam = str(stream["hud_family"])
        dl_info = kwargs["dl_info"]
        upload_pool = kwargs["upload_pool"]
        processed_calls.append(
            {
                "video_id": vid,
                "hud_family": fam,
                "slice_offset_sec": dl_info.get("slice_offset_sec"),
                "stream_mp4": kwargs["stream_mp4"],
                "work_dir": kwargs["work_dir"],
            }
        )
        # Ensure process_downloaded_stream uses scratch work_dir outside staged_dir.
        assert kwargs["work_dir"].resolve() != (staged_dir / vid).resolve()

        def _slow_upload() -> bool:
            upload_release.wait(timeout=5.0)
            stage_deleted_before_upload[vid] = not (staged_dir / vid).exists()
            return True

        fut = upload_pool.submit(_slow_upload)
        if len(processed_calls) == 2:
            # By the time the second stream runs, first stream's staged dir must already be deleted!
            assert not (staged_dir / "vid_stage_a").exists()
            upload_release.set()

        meta_summary = {
            "video_id": vid,
            "hud_family": fam,
            "event_hint": stream.get("event_hint"),
            "status": "completed",
            "height": 1080,
            "native_fps": 30.0,
            "stream_bytes": 19,
            "download_sec": 0.0,
            "encode_sec": 1.2,
            "candidate_segments": 1,
            "ocr_passed": 1,
            "bouts_encoded": 1,
            "bouts_uploaded": 0,
            "leak_failures": 0,
            "skip_reasons": {},
        }
        return meta_summary, [fut]

    monkeypatch.setattr(H, "process_downloaded_stream", _fake_process_downloaded_stream)

    rc = H.main(
        [
            "--templates",
            str(TEMPLATES_PATH),
            "--crossval-cache",
            str(tmp_path / "nonexistent_crossval.jsonl"),
            "--queue",
            str(tmp_path / "nonexistent_queue.jsonl"),
            "--master-cookies",
            str(tmp_path / "nonexistent_cookies.txt"),
            "--out-dir",
            str(out_dir),
            "--process-staged-dir",
            str(staged_dir),
            "--no-upload",
        ]
    )
    assert rc == 0
    assert "yt-dlp" not in tools_requested
    assert [c["video_id"] for c in processed_calls] == ["vid_stage_a", "vid_stage_b"]
    assert [c["slice_offset_sec"] for c in processed_calls] == [15840, 16200]

    # Both processed staged directories were automatically deleted immediately after queueing.
    assert not (staged_dir / "vid_stage_a").exists()
    assert not (staged_dir / "vid_stage_b").exists()
    assert stage_deleted_before_upload.get("vid_stage_a") is True
    # Incomplete directory without meta.json was safely skipped.
    assert incomplete_dir.exists()

    # Completed stream records were written to stream_manifest_train_v1.jsonl.
    state = H.TrainCorpusState(out_dir)
    assert state.finished_streams["vid_stage_a"]["status"] == "completed"
    assert state.finished_streams["vid_stage_a"]["bouts_uploaded"] == 1
    assert state.finished_streams["vid_stage_b"]["status"] == "completed"
    assert state.finished_streams["vid_stage_b"]["bouts_uploaded"] == 1

    # Re-running offline Phase 2 on empty staged dir exits cleanly.
    rc_empty = H.main(
        [
            "--templates",
            str(TEMPLATES_PATH),
            "--master-cookies",
            str(tmp_path / "nonexistent_cookies.txt"),
            "--out-dir",
            str(out_dir),
            "--process-staged-dir",
            str(staged_dir),
            "--no-upload",
        ]
    )
    assert rc_empty == 0
