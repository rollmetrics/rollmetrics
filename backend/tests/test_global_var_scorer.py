"""Unit tests for global_var_scorer, GeminiCloudProvider.analyze_video_global_var, MatchAnalyzer, and v2_runner."""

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
    NormalizedBox,
)
from rollmetrics.evals.scoreboard_bench.splits import build_deterministic_splits, write_splits_manifest
from rollmetrics.providers.gemini_cloud import GeminiCloudProvider
from rollmetrics.rules.schema import AthleteId, EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.video import global_var_scorer as gvs
from rollmetrics.video.analyzer import MatchAnalyzer


def test_identity_helpers_and_prompt_formatting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert gvs._detect_green_yellow_from_text("Blue Gi (Green/Yellow Belt)", "White Gi") == "A"
    assert gvs._detect_green_yellow_from_text("Black Rashguard", "Black Rashguard (Yellow Ankle Band)") == "B"
    assert gvs._detect_green_yellow_from_text("Green/Yellow", "Green/Yellow") == "none"
    assert gvs._is_near_standard_regulation(602.0) is True
    assert gvs._is_near_standard_regulation(140.0) is False

    card = gvs.IdentityAnchorCard(
        athlete_a_markers="Blue Gi (beard)",
        athlete_b_markers="White Gi",
        frame1_side_a="right",
        green_yellow_athlete="A",
    )
    blk_ref = card.format_prompt_block(allow_referee_signals=True)
    assert "Do NOT assume Athlete A starts on the left or right" in blk_ref
    assert "IBJJF Art. 1.3 Wristband Rule" in blk_ref
    blk_pure = card.format_prompt_block(allow_referee_signals=False)
    assert "Wristband Rule" not in blk_pure

    # _extract_cropped_frame missing binary / nonzero exit / crop fallback
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"mp4")
    monkeypatch.setattr(gvs, "find_media_binary", lambda _n: None)
    assert gvs._extract_cropped_frame(vid, 2.0, tmp_path, "t0") is None

    monkeypatch.setattr(gvs, "find_media_binary", lambda _n: "/usr/bin/ffmpeg")
    monkeypatch.setattr(gvs.subprocess, "run", lambda *_a, **_kw: MagicMock(returncode=1))
    assert gvs._extract_cropped_frame(vid, 2.0, tmp_path, "t1") is None

    def _ok_frame(cmd: list[str], **_kw: Any) -> MagicMock:
        Path(cmd[-1]).write_bytes(b"rawjpg")
        return MagicMock(returncode=0)

    monkeypatch.setattr(gvs.subprocess, "run", _ok_frame)
    monkeypatch.setattr(gvs, "crop_active_mat_frame", lambda _p: (_ for _ in ()).throw(RuntimeError("bad img")))
    assert gvs._extract_cropped_frame(vid, 2.0, tmp_path, "t2") == b"rawjpg"


def test_ground_athlete_identities_and_foreground_crop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"mp4")
    div_distinct = MatchDivisionConfig(
        athlete_a_appearance="Black Rashguard (Green/Yellow Ankle Band)",
        athlete_b_appearance="Blue Rashguard",
    )
    fast_card = gvs.ground_athlete_identities(vid, div_distinct, total_dur=120.0, model_id="gemini-4-neon", client=MagicMock(), tmp_dir=tmp_path)
    assert fast_card.green_yellow_athlete == "A"
    assert fast_card.anchor_jpeg == b""

    div = MatchDivisionConfig(
        athlete_a_appearance="Black Rashguard (Green/Yellow Ankle Band)",
        athlete_b_appearance="Black Rashguard",
    )
    # Fallback when _extract_cropped_frame returns None
    monkeypatch.setattr(gvs, "_extract_cropped_frame", lambda *_a, **_kw: None)
    fb_card = gvs.ground_athlete_identities(vid, div, total_dur=120.0, model_id="gemma-4-26b-a4b-it", client=MagicMock(), tmp_dir=tmp_path)
    assert fb_card.green_yellow_athlete == "A"

    # Success + exception fallback on same-color uniforms
    monkeypatch.setattr(gvs, "_extract_cropped_frame", lambda *_a, **_kw: b"jpg")
    ok_client = types.SimpleNamespace(
        interactions=types.SimpleNamespace(
            create=lambda **_kw: types.SimpleNamespace(
                output_text=json.dumps(
                    {
                        "athlete_a_frame1_side": "left",
                        "athlete_a_visual_markers": "Short sleeve, ankle band",
                        "athlete_b_visual_markers": "Long sleeve",
                        "green_yellow_athlete": "A",
                    }
                ),
                usage=types.SimpleNamespace(total_input_tokens=50, total_output_tokens=10, total_thought_tokens=5),
            )
        )
    )
    ok_card = gvs.ground_athlete_identities(vid, div, total_dur=120.0, model_id="gemini-4-neon", client=ok_client, tmp_dir=tmp_path)
    assert "Short sleeve" in ok_card.athlete_a_markers

    bad_client = types.SimpleNamespace(
        interactions=types.SimpleNamespace(create=lambda **_kw: (_ for _ in ()).throw(RuntimeError("api err")))
    )
    err_card = gvs.ground_athlete_identities(vid, div, total_dur=120.0, model_id="gemini-4-neon", client=bad_client, tmp_dir=tmp_path)
    assert err_card.green_yellow_athlete == "A"
    assert err_card.anchor_jpeg == b"jpg"

    # compute_foreground_mat_crop_box edge cases and valid crop
    monkeypatch.setattr(gvs, "find_media_binary", lambda _n: None)
    assert gvs.compute_foreground_mat_crop_box(vid, 0.0, 60.0, tmp_path, "m0") is None

    monkeypatch.setattr(gvs, "find_media_binary", lambda _n: "/usr/bin/ffmpeg")
    monkeypatch.setattr(gvs.subprocess, "run", lambda *_a, **_kw: MagicMock(returncode=1))
    assert gvs.compute_foreground_mat_crop_box(vid, 0.0, 60.0, tmp_path, "m1") is None

    def _tiny_frame(cmd: list[str], **_kw: Any) -> MagicMock:
        Image.new("RGB", (80, 60), (100, 100, 100)).save(cmd[-1])
        return MagicMock(returncode=0)

    monkeypatch.setattr(gvs.subprocess, "run", _tiny_frame)
    assert gvs.compute_foreground_mat_crop_box(vid, 0.0, 60.0, tmp_path, "m2") is None

    def _black_frame(cmd: list[str], **_kw: Any) -> MagicMock:
        Image.new("RGB", (320, 240), (2, 2, 2)).save(cmd[-1])
        return MagicMock(returncode=0)

    monkeypatch.setattr(gvs.subprocess, "run", _black_frame)
    assert gvs.compute_foreground_mat_crop_box(vid, 0.0, 60.0, tmp_path, "m3") is None

    def _mat_frame(cmd: list[str], **_kw: Any) -> MagicMock:
        im = Image.new("RGB", (640, 360), (90, 100, 110))
        for x in range(640):
            for y in range(310, 360):
                im.putpixel((x, y), (0, 0, 0))
        im.save(cmd[-1])
        return MagicMock(returncode=0)

    monkeypatch.setattr(gvs.subprocess, "run", _mat_frame)
    box = gvs.compute_foreground_mat_crop_box(vid, 0.0, 60.0, tmp_path, "m4")
    assert box is not None
    assert box[2] >= 400 and box[3] >= 250


def test_cluster_rescore_and_non_var_merge_rules() -> None:
    # cluster_candidate_windows with point clusters, mid-match submission ignored, and terminal probe
    proposals = [
        (
            "gemini-4-neon",
            [
                {"not_valid": None, "actor": "INVALID_XYZ"},
                {"entry_sec": 18.0, "timestamp_sec": 22.0, "actor": "A", "kind": "sweep", "hold_duration_sec": 3.5},
                {"timestamp_sec": 25.0, "actor": "A", "kind": "mount", "hold_duration_sec": 4.0},
                # Mid-match false submission with later grappling at t=90s -> skipped from terminal VAR
                {"timestamp_sec": 40.0, "actor": "B", "kind": "submission", "hold_duration_sec": 1.0},
                {"timestamp_sec": 90.0, "actor": "B", "kind": "guard_pass", "hold_duration_sec": 3.5},
            ],
        )
    ]
    clusters = gvs.cluster_candidate_windows(proposals, total_dur=150.0, force_terminal_check=True)
    assert len(clusters) == 3
    assert clusters[0].is_terminal_window is False
    assert clusters[-1].is_terminal_window is True

    # Explicit terminal submission proposal without force_terminal_check
    sub_clusters = gvs.cluster_candidate_windows(
        [("m1", [{"timestamp_sec": 110.0, "actor": "A", "kind": "submission", "hold_duration_sec": 1.0}])],
        total_dur=130.0,
        force_terminal_check=False,
    )
    assert len(sub_clusters) == 1 and sub_clusters[0].is_terminal_window is True
    assert gvs.cluster_candidate_windows([], total_dur=600.0, force_terminal_check=False) == []

    # enforce_ibjjf_rescore_rules: mid-match submission -> advantage, mid-match serious_foul dropped,
    # duplicate pass suppressed unless opponent sweeps in between, duplicate adv/pen suppressed
    raw_evs = [
        RawObservedEvent(timestamp_sec=15.0, actor=AthleteId.ATHLETE_A, kind=EventKind.SUBMISSION, hold_duration_sec=1.0),
        RawObservedEvent(timestamp_sec=18.0, actor=AthleteId.ATHLETE_B, kind=EventKind.SERIOUS_FOUL, hold_duration_sec=1.0),
        RawObservedEvent(timestamp_sec=40.0, actor=AthleteId.ATHLETE_A, kind=EventKind.GUARD_PASS, hold_duration_sec=4.0),
        RawObservedEvent(timestamp_sec=55.0, actor=AthleteId.ATHLETE_A, kind=EventKind.GUARD_PASS, hold_duration_sec=4.0),
        RawObservedEvent(timestamp_sec=62.0, actor=AthleteId.ATHLETE_B, kind=EventKind.SWEEP, hold_duration_sec=3.5),
        RawObservedEvent(timestamp_sec=70.0, actor=AthleteId.ATHLETE_A, kind=EventKind.GUARD_PASS, hold_duration_sec=4.0),
        RawObservedEvent(timestamp_sec=80.0, actor=AthleteId.ATHLETE_A, kind=EventKind.ADVANTAGE, hold_duration_sec=1.5),
        RawObservedEvent(timestamp_sec=85.0, actor=AthleteId.ATHLETE_A, kind=EventKind.ADVANTAGE, hold_duration_sec=1.5),
        RawObservedEvent(timestamp_sec=95.0, actor=AthleteId.ATHLETE_B, kind=EventKind.MINOR_FOUL, hold_duration_sec=1.0),
        RawObservedEvent(timestamp_sec=102.0, actor=AthleteId.ATHLETE_B, kind=EventKind.MINOR_FOUL, hold_duration_sec=1.0),
        RawObservedEvent(timestamp_sec=110.0, actor=AthleteId.ATHLETE_A, kind=EventKind.POSITION_CHANGE, hold_duration_sec=0.5),
    ]
    cleaned = gvs.enforce_ibjjf_rescore_rules(raw_evs, bout_duration_sec=180.0)
    assert [(e.actor.value, e.kind, e.timestamp_sec) for e in cleaned] == [
        ("A", EventKind.ADVANTAGE, 15.0),
        ("A", EventKind.GUARD_PASS, 40.0),
        ("B", EventKind.SWEEP, 62.0),
        ("A", EventKind.GUARD_PASS, 70.0),
        ("A", EventKind.ADVANTAGE, 80.0),
        ("B", EventKind.MINOR_FOUL, 95.0),
        ("A", EventKind.POSITION_CHANGE, 110.0),
    ]

    # merge_non_var_advantages_and_penalties: consensus adv + consensus foul + high-confidence solo adv
    hydro = [
        {"timestamp_sec": 50.0, "actor": "A", "kind": "advantage", "confidence": 0.80},
        {"timestamp_sec": 120.0, "actor": "B", "kind": "double_stalling", "confidence": 0.94},
    ]
    neon = [
        {"timestamp_sec": 54.0, "actor": "A", "kind": "advantage", "confidence": 0.82},
        {"timestamp_sec": 85.0, "actor": "B", "kind": "advantage", "confidence": 0.92},
        {"timestamp_sec": 122.0, "actor": "A", "kind": "minor_foul", "confidence": 0.88},
    ]
    merged_nv = gvs.merge_non_var_advantages_and_penalties(hydro, neon, clusters=[])
    assert len(merged_nv) == 3
    assert merged_nv[0].timestamp_sec == pytest.approx(52.0)
    assert merged_nv[2].kind == EventKind.DOUBLE_STALLING


@pytest.mark.asyncio
async def test_full_score_video_global_var_provider_analyzer_and_v2_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    vid = tmp_path / "bout.mp4"
    vid.write_bytes(b"mp4")

    cfg_no_key = Settings(gemini_api_key="", runtime_dir=tmp_path)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gvs.score_video_global_var(vid, MatchDivisionConfig(), settings=cfg_no_key)

    cfg = Settings(gemini_api_key="test-key", runtime_dir=tmp_path, full_video_strategy="global_var")
    monkeypatch.setattr(gvs, "find_media_binary", lambda _n: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        gvs.score_video_global_var(vid, MatchDivisionConfig(), genai_client=MagicMock(), settings=cfg)

    monkeypatch.setattr(gvs, "find_media_binary", lambda _n: "/usr/bin/ffmpeg")
    monkeypatch.setattr(gvs, "probe_video_duration", lambda _p: 120.0)
    monkeypatch.setattr(gvs.time, "sleep", lambda _s: None)

    def _fake_subproc(cmd: list[str], **_kw: Any) -> MagicMock:
        out_p = Path(cmd[-1])
        if out_p.suffix == ".jpg":
            Image.new("RGB", (320, 200), (110, 110, 110)).save(out_p)
        else:
            out_p.write_bytes(b"varmp4")
        return MagicMock(returncode=0)

    monkeypatch.setattr(gvs.subprocess, "run", _fake_subproc)

    upload_states: dict[str, int] = {}

    class _FakeFiles:
        def upload(self, *, file: str) -> Any:
            nm = f"files/{Path(file).name}"
            upload_states[nm] = 0
            return types.SimpleNamespace(name=nm, uri=f"https://gen/{Path(file).name}", state="PROCESSING")

        def get(self, *, name: str) -> Any:
            upload_states[name] = upload_states.get(name, 0) + 1
            return types.SimpleNamespace(name=name, uri=f"https://gen/{name}", state="ACTIVE")

        def delete(self, *, name: str) -> None:
            return None

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            schema = kwargs["response_format"]["schema"]
            props = schema.get("properties", {})
            if "athlete_a_frame1_side" in props:
                body: dict[str, Any] = {
                    "athlete_a_frame1_side": "left",
                    "athlete_a_visual_markers": "Blue Gi",
                    "athlete_b_visual_markers": "White Gi",
                    "green_yellow_athlete": "none",
                }
            elif "positional_dominance_leader" in props:
                body = {
                    "summary": "Pass and mount",
                    "events": [
                        {
                            "entry_sec": 30.0,
                            "timestamp_sec": 35.0,
                            "actor": "A",
                            "kind": "guard_pass",
                            "hold_duration_sec": 4.0,
                            "in_bounds": True,
                            "confidence": 0.92,
                            "summary": "Knee cut pass",
                        },
                        {
                            "entry_sec": 108.0,
                            "timestamp_sec": 115.0,
                            "actor": "A",
                            "kind": "submission",
                            "hold_duration_sec": 1.0,
                            "in_bounds": True,
                            "confidence": 0.85,
                            "summary": "Late choke attempt at horn",
                        },
                    ],
                    "positional_dominance_leader": "A",
                }
            else:
                prompt_txt = kwargs["input"][-1]["text"]
                if "TERMINAL FINISH CHECK" in prompt_txt:
                    # Reject false horn submission
                    body = {
                        "verified_events": [
                            {
                                "local_award_sec": 8.0,
                                "actor": "A",
                                "kind": "submission",
                                "hold_duration_sec": 1.0,
                                "in_bounds": True,
                                "confidence": 0.7,
                            }
                        ],
                        "confirmed_match_ending_tap_or_dq": False,
                        "ended_by_regulation_horn_without_tap": True,
                    }
                else:
                    body = {
                        "verified_events": [
                            {
                                "local_award_sec": 6.0,
                                "actor": "A",
                                "kind": "guard_pass",
                                "hold_duration_sec": 4.0,
                                "in_bounds": True,
                                "confidence": 0.95,
                                "reason": "Clear side control 4s",
                            },
                            {
                                "local_award_sec": 11.0,
                                "actor": "A",
                                "kind": "mount",
                                "hold_duration_sec": 3.8,
                                "in_bounds": True,
                                "confidence": 0.94,
                                "reason": "Clear mount 3.8s",
                            },
                        ],
                        "confirmed_match_ending_tap_or_dq": False,
                        "ended_by_regulation_horn_without_tap": False,
                    }
            return types.SimpleNamespace(
                output_text=json.dumps(body),
                usage=types.SimpleNamespace(total_input_tokens=150, total_output_tokens=30, total_thought_tokens=10),
            )

    fake_client = types.SimpleNamespace(files=_FakeFiles(), interactions=_FakeInteractions())
    prov = GeminiCloudProvider(settings=cfg, client=fake_client)
    vres = await prov.analyze_video_global_var(vid, MatchDivisionConfig())
    assert [e.kind for e in vres.events] == [EventKind.GUARD_PASS, EventKind.MOUNT]
    assert vres.telemetry["sliding_window_mode"] == "global_var"
    assert vres.telemetry["tiebreak_leader"] == "A"

    # MatchAnalyzer routing for full_video_strategy == "global_var"
    monkeypatch.setattr(
        "rollmetrics.video.analyzer.ingest_video_source",
        lambda *_a, **_kw: types.SimpleNamespace(
            path=vid,
            duration_sec=120.0,
            model_dump=lambda **_k: {"path": str(vid), "duration_sec": 120.0},
        ),
    )
    monkeypatch.setattr("rollmetrics.video.analyzer.get_vision_provider", lambda **_kw: prov)
    analyzer = MatchAnalyzer(settings=cfg)
    analyzed = await analyzer.analyze_video(vid, MatchDivisionConfig(), profile="cloud")
    assert analyzed["athlete_a"]["points"] == 7
    assert analyzed["winner"] == "A"

    # Also test v2_runner.run_scoreboard_v2_eval with strategy="global_var" + ref_masked clamping + tiebreak
    v2_dir = tmp_path / "sb_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)
    entry = MatchManifestEntry(
        match_id="m_gv",
        video_id="vid_gv_12345",
        url="https://example.com/gv",
        start_sec=0.0,
        end_sec=60.0,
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
        match_id="m_gv",
        video_id="vid_gv_12345",
        active_bout_start_sec=0.0,
        active_bout_end_sec=60.0,
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        events=[],
        final_score_a=CompactScore(points=0, advantages=0),
        final_score_b=CompactScore(points=0, advantages=0),
        winner="A",
        method="referee_decision",
    )
    import hashlib

    (v2_dir / "matches.jsonl").write_text(entry.model_dump_json() + "\n", encoding="utf-8")
    (v2_dir / "labels.jsonl").write_text(gt.model_dump_json() + "\n", encoding="utf-8")
    m_sha = hashlib.sha256((v2_dir / "matches.jsonl").read_bytes()).hexdigest()
    sp = build_deterministic_splits([entry], matches_sha256=m_sha)
    sp.calibration_match_ids = ["m_gv"]
    sp.heldout_match_ids = []
    sp.calibration_count = 1
    sp.heldout_count = 0
    sp.calibration_video_ids = [entry.video_id]
    sp.heldout_video_ids = []
    write_splits_manifest(v2_dir / "splits.json", sp)

    monkeypatch.setattr(
        v2_runner.GCSVault,
        "download_file",
        lambda _self, _rem, dst: dst.write_bytes(b"seg"),
    )
    monkeypatch.setattr(v2_runner, "_extract_mid_frame", lambda _p: Image.new("RGB", (64, 64), (10, 10, 10)))
    monkeypatch.setattr(
        v2_runner,
        "detect_standing_referee_box",
        lambda _im: NormalizedBox(x0=0.3, y0=0.1, x1=0.45, y1=0.82),
    )
    captured_boxes: list[NormalizedBox] = []

    def _fake_render_ablated(_src: Path, dst: Path, box: NormalizedBox, **_kw: Any) -> Path:
        captured_boxes.append(box)
        dst.write_bytes(b"abl")
        return dst

    monkeypatch.setattr(v2_runner, "render_ref_ablated_clip", _fake_render_ablated)
    monkeypatch.setattr(
        gvs,
        "score_video_global_var",
        lambda **_kw: gvs.GlobalVarScoreOutput(
            events=[],
            tiebreak_leader="A",
            var_clusters_inspected=0,
            input_tokens=100,
            output_tokens=20,
            thought_tokens=5,
            latency_ms=50.0,
            cost_usd=0.015,
        ),
    )
    eval_res = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split="calibration",
        model_id="gemini-4-neon",
        prompt_variant="grappling_only",
        strategy="global_var",
        ref_masked=True,
        tuning_mode=True,
        force_recompute=True,
        settings=cfg,
    )
    assert captured_boxes and captured_boxes[0].y1 == pytest.approx(0.48)
    assert eval_res["metrics"]["winner_accuracy"] == 1.0



def test_cli_and_v2_runner_global_var_branches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import argparse

    from rollmetrics import cli as cli_mod
    from rollmetrics.evals.scoreboard_bench import v2_runner

    cfg = Settings(runtime_dir=tmp_path / "rt")
    v2_tmp = tmp_path / "v2_mini"
    v2_tmp.mkdir(parents=True, exist_ok=True)
    (v2_tmp / "splits.json").write_text(
        (cfg.knowledge_dir / "evals" / "scoreboard_v2" / "splits.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (v2_tmp / "matches.jsonl").write_text("", encoding="utf-8")
    (v2_tmp / "labels.jsonl").write_text("", encoding="utf-8")
    out_rep = tmp_path / "v2_rep.json"

    r_zoom = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_tmp,
        split="calibration",
        model_id="gemini-4-neon",
        zoom_verifier_model="gemini-4-hydrogen",
        settings=cfg,
    )
    assert ":zoom_gemini-4-hydrogen" in json.dumps(r_zoom)

    monkeypatch.setattr(cli_mod, "get_settings", lambda: cfg)
    rc = cli_mod._cmd_encyclopedia_eval_v2(
        argparse.Namespace(
            v2_dir=str(v2_tmp),
            split="calibration",
            model="gemini-4-neon",
            prompt_variant="v1_direct",
            strategy="whole_video",
            ref_masked=False,
            dedupe_cooldown=18.0,
            zoom_verifier="",
            max_matches=None,
            workers=1,
            final_heldout=False,
            bucket="gs://test",
            force=False,
            output=str(out_rep),
        )
    )
    assert rc == 0 and out_rep.is_file()


def test_metrics_bootstrap_wilson_and_ocr_card_studio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient
    from rollmetrics.auth import create_session_token
    from rollmetrics.encyclopedia import annotation_studio as studio_mod
    from rollmetrics.evals.scoreboard_bench.metrics import (
        bootstrap_mae_ci95,
        paired_bootstrap_mae_test,
        wilson_ci95,
    )
    from rollmetrics.main import create_app

    # 1. Wilson & bootstrap CIs + paired significance test
    assert wilson_ci95(0, 0) == [0.0, 0.0]
    w_ci = wilson_ci95(18, 25)
    assert 0.50 < w_ci[0] < 0.72 < w_ci[1] < 0.90
    assert bootstrap_mae_ci95([]) == [0.0, 0.0]
    assert bootstrap_mae_ci95([1.5]) == [1.5, 1.5]
    b_ci = bootstrap_mae_ci95([0.0, 0.0, 1.0, 2.0, 3.0], n_resamples=500)
    assert b_ci[0] <= 1.2 <= b_ci[1]

    empty_p = paired_bootstrap_mae_test([], [])
    assert empty_p["n_paired"] == 0 and empty_p["dual_gate_pass"] is False

    base_evals = [{"match_id": f"m{i}", "pts_abs_errors": [2, 2], "winner_ok": i < 10} for i in range(15)]
    cand_evals = [{"match_id": f"m{i}", "pts_abs_errors": [0, 0], "winner_ok": i < 14} for i in range(15)]
    paired = paired_bootstrap_mae_test(base_evals, cand_evals, n_resamples=1000)
    assert paired["n_paired"] == 15
    assert paired["delta_mae"] == -2.0
    assert paired["significant_improvement"] is True
    assert paired["dual_gate_pass"] is True

    # 2. Scoreboard OCR queue + card endpoint (local cache, 404, 403, and GCS fallback)
    kb_dir = tmp_path / "kb"
    v2_dir = kb_dir / "evals" / "scoreboard_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)
    cfg_empty = Settings(environment="test", runtime_dir=tmp_path / "rt", knowledge_dir=kb_dir)
    assert studio_mod.list_annotation_queue("scoreboard_ocr", cfg_empty)["total"] == 0

    (v2_dir / "ocr_verify_queue.json").write_text(
        json.dumps(
            {
                "version": "v2_gold50",
                "count": 2,
                "items": [
                    {"match_id": ""},
                    {
                        "match_id": "flograppling-AbCdEfGhIjK",
                        "split": "calibration",
                        "belt": "black",
                        "uniform": "gi",
                        "active_bout_start_sec": 5.0,
                        "active_bout_end_sec": 300.0,
                        "athlete_a_appearance": "Blue Gi",
                        "athlete_b_appearance": "White Gi",
                        "draft_points_a": 4,
                        "draft_points_b": 2,
                        "draft_winner": "A",
                        "draft_method": "points",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    q_res = studio_mod.list_annotation_queue("scoreboard_ocr", cfg_empty)
    assert q_res["total"] == 1 and q_res["items"][0]["pts_a"] == 4

    assert studio_mod.resolve_annotation_card_bytes("bad..id", cfg_empty) is None
    assert studio_mod.resolve_annotation_card_bytes("flograppling-AbCdEfGhIjK", cfg_empty) is None

    # Cover Cloud Run httpx metadata token fetch + GCSVault fallback in resolve_annotation_card_bytes
    import httpx

    fake_jpg = b"\xff\xd8\xff" + (b"0" * 800)
    cfg_cloud_card = Settings(environment="cloud", runtime_dir=tmp_path / "rt_card_http", knowledge_dir=kb_dir, gcs_bucket="")

    class _FakeResp:
        def __init__(self, status_code: int, payload: Any = None, content: bytes = b"") -> None:
            self.status_code = status_code
            self._payload = payload
            self.content = content

        def json(self) -> Any:
            return self._payload

    def _fake_http_get(url: str, **_kw: Any) -> _FakeResp:
        if "metadata.google.internal" in url:
            return _FakeResp(200, payload={"access_token": "tok-123"})
        return _FakeResp(200, content=fake_jpg)

    monkeypatch.setattr(httpx, "get", _fake_http_get)
    assert studio_mod.resolve_annotation_card_bytes("flograppling-HttpCard01", cfg_cloud_card) == fake_jpg

    # Fallback to GCSVault when metadata server fails
    monkeypatch.setattr(httpx, "get", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("no metadata")))

    class _FakeVault:
        def __init__(self, bucket: str = "") -> None:
            self.bucket = bucket

        def download_file(self, obj: str, dst: Path) -> None:
            if "fail" in obj:
                raise RuntimeError("missing")
            dst.write_bytes(fake_jpg)

    monkeypatch.setattr(studio_mod, "GCSVault", _FakeVault)
    assert studio_mod.resolve_annotation_card_bytes("flograppling-VaultCard1", cfg_cloud_card) == fake_jpg
    assert studio_mod.resolve_annotation_card_bytes("flograppling-failCard1", cfg_cloud_card) is None

    card_dir = cfg_empty.runtime_dir / "encyclopedia" / "ocr_cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    (card_dir / "flograppling-AbCdEfGhIjK.jpg").write_bytes(fake_jpg)
    assert studio_mod.resolve_annotation_card_bytes("flograppling-AbCdEfGhIjK", cfg_empty) == fake_jpg

    # Cloud-mode 403 / 404 / 200 on /api/admin/annotations/card/{match_id}
    cloud_cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        owner_email="owner@example.com",
        allowlist_emails="owner@example.com",
        session_secret="card-endpoint-test-secret-12345678",
        runtime_dir=tmp_path / "rt",
        knowledge_dir=kb_dir,
        gcs_bucket="",
    )
    app = create_app(cloud_cfg)
    client = TestClient(app)
    owner_h = {"Authorization": f"Bearer {create_session_token('owner@example.com', 'Owner', cloud_cfg)}"}
    member_h = {"Authorization": f"Bearer {create_session_token('member@example.com', 'Member', cloud_cfg)}"}
    assert client.get("/api/admin/annotations/card/flograppling-AbCdEfGhIjK", headers=member_h).status_code == 403
    r_ok = client.get("/api/admin/annotations/card/flograppling-AbCdEfGhIjK", headers=owner_h)
    assert r_ok.status_code == 200 and r_ok.headers["content-type"] == "image/jpeg"
    monkeypatch.setattr(studio_mod, "resolve_annotation_card_bytes", lambda *_a, **_kw: None)
    assert client.get("/api/admin/annotations/card/missing_clip_123", headers=owner_h).status_code == 404

