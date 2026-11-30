"""Unit tests for the GCS-backed scoreboard-v2 benchmark runner."""

from __future__ import annotations

import json
import sys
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
    MatchPredictionRecord,
    PredictedScoreEvent,
    ScoreDeltaEvent,
)
from rollmetrics.evals.scoreboard_bench.splits import build_deterministic_splits, write_splits_manifest
from rollmetrics.rules.schema import AgeDivision, BeltRank, MatchDivisionConfig, UniformType


def _make_entry(match_id: str = "sbv2_001", event_group: str = "worlds_2025") -> MatchManifestEntry:
    return MatchManifestEntry(
        match_id=match_id,
        video_id=f"vid_{match_id}",
        url=f"https://example.com/{match_id}",
        start_sec=0.0,
        end_sec=120.0,
        athlete_a="Athlete Alpha",
        athlete_b="Athlete Beta",
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        division="Adult Black Belt Medium Heavy",
        belt="black",
        uniform="gi",
        age_division="adult",
        event_group=event_group,
    )


def _make_label(
    match_id: str = "sbv2_001",
    *,
    pts_a: int = 5,
    pts_b: int = 0,
    winner: str = "A",
    events: list[ScoreDeltaEvent] | None = None,
) -> GroundTruthMatchLabel:
    if events is None:
        events = [
            ScoreDeltaEvent(
                match_elapsed_sec=20.0,
                video_sec=30.0,
                athlete="A",
                pts_delta=2,
            ),
            ScoreDeltaEvent(
                match_elapsed_sec=60.0,
                video_sec=70.0,
                athlete="A",
                pts_delta=3,
            ),
        ]
    return GroundTruthMatchLabel(
        match_id=match_id,
        video_id=f"vid_{match_id}",
        active_bout_start_sec=10.0,
        active_bout_end_sec=130.0,
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        events=events,
        final_score_a=CompactScore(points=pts_a),
        final_score_b=CompactScore(points=pts_b),
        winner=winner,
        method="points",
    )


def _make_pred(
    match_id: str = "sbv2_001",
    *,
    model_id: str = "gemini-4-hydrogen:standard_ref_aware",
    pts_a: int = 5,
    pts_b: int = 0,
    winner: str = "A",
    events: list[PredictedScoreEvent] | None = None,
) -> MatchPredictionRecord:
    if events is None:
        events = [
            PredictedScoreEvent(
                match_elapsed_sec=20.0,
                athlete="A",
                event_type="takedown",
                pts_delta=2,
            ),
            PredictedScoreEvent(
                match_elapsed_sec=60.0,
                athlete="A",
                event_type="guard_pass",
                pts_delta=3,
            ),
        ]
    return MatchPredictionRecord(
        match_id=match_id,
        model_id=model_id,
        events=events,
        final_score_a=CompactScore(points=pts_a),
        final_score_b=CompactScore(points=pts_b),
        winner=winner,
        method="points",
        leakage_verified=True,
    )


def test_load_annotations_map_and_prompt_variants(tmp_path: Path) -> None:
    assert v2_runner._load_annotations_map(tmp_path) == {}

    ann_path = tmp_path / "annotations.jsonl"
    ann_path.write_text(
        "\n"
        + json.dumps({"match_id": "m1", "vision_metadata": {"referee_signals": [{"video_sec": 35.0}]}})
        + "\n"
        + json.dumps({"no_match_id": True})
        + "\n",
        encoding="utf-8",
    )
    loaded = v2_runner._load_annotations_map(tmp_path)
    assert list(loaded.keys()) == ["m1"]

    entry = _make_entry()
    div_cfg = MatchDivisionConfig(
        uniform=UniformType.GI,
        belt=BeltRank.BLACK,
        age_division=AgeDivision.ADULT,
        duration_sec=120,
        athlete_a_name="Athlete A",
        athlete_a_appearance="Blue Gi",
        athlete_b_name="Athlete B",
        athlete_b_appearance="White Gi",
    )
    p_grap = v2_runner._build_v2_scoring_prompt(entry, div_cfg, 120.0, prompt_variant="grappling_only")
    p_lock = v2_runner._build_v2_scoring_prompt(entry, div_cfg, 120.0, prompt_variant="id_locked_v2")
    p_std = v2_runner._build_v2_scoring_prompt(entry, div_cfg, 120.0, prompt_variant="standard_ref_aware")

    assert "NO referee assistance" in p_grap
    assert "THREE MANDATORY CHECKS" in p_lock
    assert "referee signals" in p_std


def test_extract_mid_frame_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake")

    monkeypatch.setattr(v2_runner, "_find_binary", lambda _name: None)
    assert v2_runner._extract_mid_frame(vid) is None

    monkeypatch.setattr(v2_runner, "_find_binary", lambda _name: "/usr/bin/ffmpeg")

    def _fake_run_ok(cmd: list[str], **_kwargs: Any) -> MagicMock:
        out_jpg = Path(cmd[-1])
        Image.new("RGB", (32, 32), (10, 20, 30)).save(out_jpg)
        return MagicMock(returncode=0)

    monkeypatch.setattr(v2_runner.subprocess, "run", _fake_run_ok)
    im = v2_runner._extract_mid_frame(vid)
    assert im is not None
    assert im.size == (32, 32)

    monkeypatch.setattr(v2_runner.subprocess, "run", lambda *_a, **_kw: MagicMock(returncode=1))
    assert v2_runner._extract_mid_frame(vid) is None


def test_score_segmented_clip_agentic_full_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    entry = _make_entry()
    gt = _make_label()
    clip = tmp_path / "seg.mp4"
    clip.write_bytes(b"mp4")

    # Missing API key raises RuntimeError
    cfg_no_key = Settings(gemini_api_key="", runtime_dir=tmp_path)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        v2_runner.score_segmented_clip_agentic(
            entry,
            gt,
            clip,
            model_id="gemini-4-hydrogen",
            settings=cfg_no_key,
        )

    # Build fake google.genai module
    class _FakeHttpOptions:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeFiles:
        def __init__(self, states: list[str], fail_delete: bool = False) -> None:
            self._states = list(states)
            self._fail_delete = fail_delete
            self.deleted: list[str] = []

        def upload(self, *, file: str) -> Any:
            return types.SimpleNamespace(name="files/1", uri="https://gen/files/1", state=self._states.pop(0))

        def get(self, *, name: str) -> Any:
            return types.SimpleNamespace(name=name, uri="https://gen/files/1", state=self._states.pop(0))

        def delete(self, *, name: str) -> None:
            if self._fail_delete:
                raise OSError("cleanup boom")
            self.deleted.append(name)

    class _FakeInteractions:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload
            self.last_input: list[dict[str, Any]] = []

        def create(self, **kwargs: Any) -> Any:
            self.last_input = kwargs["input"]
            return types.SimpleNamespace(
                output_text=json.dumps(self._payload),
                usage=types.SimpleNamespace(
                    total_input_tokens=100,
                    total_output_tokens=40,
                    total_thought_tokens=10,
                ),
            )

    payload = {
        "summary": "A scores takedown and guard pass",
        "events": [
            {"timestamp_sec": 20.0, "athlete": "A", "event_type": "takedown", "stabilization_sec": 3.5},
            {"timestamp_sec": 60.0, "athlete": "A", "event_type": "guard_pass", "stabilization_sec": 3.5},
        ],
        "observed_winner": "A",
        "observed_win_method": "points",
    }

    fake_files = _FakeFiles(["PROCESSING", "ACTIVE"])
    fake_interactions = _FakeInteractions(payload)

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.files = fake_files
            self.interactions = fake_interactions

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_types = types.ModuleType("google.genai.types")
    fake_types.HttpOptions = _FakeHttpOptions  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setattr(v2_runner.time, "sleep", lambda _s: None)
    monkeypatch.setattr(v2_runner, "_find_binary", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        v2_runner.subprocess,
        "run",
        lambda *_a, **_kw: MagicMock(returncode=0, stdout=b"jpeg-anchor"),
    )

    cfg = Settings(gemini_api_key="test-key", runtime_dir=tmp_path)
    rec = v2_runner.score_segmented_clip_agentic(
        entry,
        gt,
        clip,
        model_id="gemini-4-hydrogen",
        prompt_variant="id_locked_v2",
        thinking_level="low",
        settings=cfg,
    )
    assert rec.model_id == "gemini-4-hydrogen:id_locked_v2"
    assert rec.input_tokens == 100
    assert rec.output_tokens == 50
    assert fake_files.deleted == ["files/1"]
    assert fake_interactions.last_input[0]["type"] == "image"

    # FAILED file state raises RuntimeError and swallows delete cleanup errors
    fake_files_fail = _FakeFiles(["FAILED"], fail_delete=True)

    class _FakeClientFail:
        def __init__(self, **_kwargs: Any) -> None:
            self.files = fake_files_fail
            self.interactions = fake_interactions

    fake_genai.Client = _FakeClientFail  # type: ignore[attr-defined]
    monkeypatch.setattr(v2_runner, "_find_binary", lambda _name: None)
    with pytest.raises(RuntimeError, match="Gemini File API failed"):
        v2_runner.score_segmented_clip_agentic(
            entry,
            gt,
            clip,
            model_id="gemini-4-hydrogen",
            settings=cfg,
        )


def test_score_segmented_clip_storyboard_ollama_and_cloud(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    entry = _make_entry()
    gt = _make_label()
    clip = tmp_path / "seg.mp4"
    clip.write_bytes(b"mp4")

    monkeypatch.setattr(v2_runner, "build_storyboard_sheets", lambda *_a, **_kw: [b"sheet1", b"sheet2"])

    payload_json = json.dumps(
        {
            "summary": "A sweeps",
            "events": [{"timestamp_sec": 25.0, "athlete": "A", "event_type": "sweep", "stabilization_sec": 3.5}],
            "observed_winner": "A",
            "observed_win_method": "points",
        }
    )

    # 1. Ollama branch
    fake_resp = MagicMock()
    fake_resp.json.return_value = {
        "message": {"content": payload_json},
        "prompt_eval_count": 210,
        "eval_count": 55,
    }
    import httpx

    monkeypatch.setattr(httpx, "post", lambda *_a, **_kw: fake_resp)
    cfg = Settings(gemini_api_key="test-key", ollama_base_url="http://127.0.0.1:11434", runtime_dir=tmp_path)
    rec_ollama = v2_runner.score_segmented_clip_storyboard(
        entry,
        gt,
        clip,
        model_id="ollama/gemma4:26b",
        prompt_variant="grappling_only",
        settings=cfg,
    )
    assert rec_ollama.model_id == "ollama/gemma4:26b:grappling_only"
    assert rec_ollama.input_tokens == 210
    assert rec_ollama.output_tokens == 55

    # 2. Cloud Gemma 4 branch
    class _FakeCloudClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.interactions = MagicMock()
            self.interactions.create.return_value = types.SimpleNamespace(
                output_text=payload_json,
                usage=types.SimpleNamespace(total_input_tokens=300, total_output_tokens=60),
            )

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeCloudClient  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    rec_cloud = v2_runner.score_segmented_clip_storyboard(
        entry,
        gt,
        clip,
        model_id="gemma-4-26b-a4b-it",
        prompt_variant="standard_ref_aware",
        settings=cfg,
    )
    assert rec_cloud.model_id == "gemma-4-26b-a4b-it:standard_ref_aware"
    assert rec_cloud.input_tokens == 300
    assert rec_cloud.output_tokens == 60


def test_diagnose_failure_modes() -> None:
    gt_swap = _make_label("m_swap", pts_a=6, pts_b=0, winner="A")
    gt_zero = _make_label("m_zero", pts_a=5, pts_b=0, winner="A")
    labels = {"m_swap": gt_swap, "m_zero": gt_zero}

    pred_swap = _make_pred("m_swap", pts_a=0, pts_b=6, winner="B")
    pred_zero = _make_pred("m_zero", pts_a=0, pts_b=0, winner="draw", events=[])
    pred_missing = _make_pred("m_unknown", pts_a=2, pts_b=0, winner="A")

    annotations = {
        "m_swap": {"vision_metadata": {"referee_signals": [{"video_sec": 32.0}, {"video_sec": 72.0}]}},
    }

    diag = v2_runner.diagnose_failure_modes([pred_swap, pred_zero, pred_missing], labels, annotations)
    assert diag["evaluated_matches"] == 2
    assert diag["id_swap_count"] == 1
    assert diag["id_swap_match_ids"] == ["m_swap"]
    assert diag["zero_event_underpred_count"] == 1
    assert diag["winner_wrong_count"] == 2


def test_run_scoreboard_v2_eval_cache_refmask_storyboard_and_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()

    e1 = _make_entry("m1", event_group="grp1")
    e2 = _make_entry("m2", event_group="grp2")
    e3 = _make_entry("m3", event_group="grp3")
    e4 = _make_entry("m4", event_group="grp4")
    all_entries = [e1, e2, e3, e4]
    (v2_dir / "matches.jsonl").write_text(
        "\n".join(e.model_dump_json() for e in all_entries) + "\n",
        encoding="utf-8",
    )

    all_labels = [_make_label(e.match_id) for e in all_entries]
    (v2_dir / "labels.jsonl").write_text(
        "\n".join(lb.model_dump_json() for lb in all_labels) + "\n",
        encoding="utf-8",
    )

    splits = build_deterministic_splits(all_entries, calibration_ratio=0.75)
    write_splits_manifest(v2_dir / "splits.json", splits)
    assert len(splits.calibration_match_ids) >= 3
    cached_id, ok_id, err_id = splits.calibration_match_ids[:3]

    # Pre-seed cache for cached_id
    variant_key = "gemini-4-hydrogen:standard_ref_aware:ref_masked"
    cached_rec = _make_pred(cached_id, model_id=variant_key)
    (v2_dir / "predictions_cache.jsonl").write_text(cached_rec.model_dump_json() + "\n", encoding="utf-8")

    # Fake GCSVault: ok_id succeeds, err_id raises
    class _FakeVault:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def download_file(self, blob_path: str, local_path: Path) -> None:
            if err_id in blob_path:
                raise RuntimeError("missing clip in GCS")
            local_path.write_bytes(b"mp4-bytes")

    monkeypatch.setattr(v2_runner, "GCSVault", _FakeVault)
    monkeypatch.setattr(v2_runner, "_extract_mid_frame", lambda _p: Image.new("RGB", (64, 64), (0, 0, 0)))
    monkeypatch.setattr(v2_runner, "detect_standing_referee_box", lambda _im: (0.1, 0.1, 0.3, 0.5))

    ablated_called: list[bool] = []

    def _fake_render_ref(_src: Path, dst: Path, _box: Any, mode: str = "black") -> None:
        ablated_called.append(True)
        dst.write_bytes(b"ablated")

    monkeypatch.setattr(v2_runner, "render_ref_ablated_clip", _fake_render_ref)
    monkeypatch.setattr(
        v2_runner,
        "score_segmented_clip_agentic",
        lambda *, entry, **_kw: _make_pred(entry.match_id),
    )

    cfg = Settings(gemini_api_key="test-key", runtime_dir=tmp_path / "rt")
    res = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split="calibration",
        model_id="gemini-4-hydrogen",
        prompt_variant="standard_ref_aware",
        ref_masked=True,
        tuning_mode=True,
        settings=cfg,
    )
    assert res["ref_masked_applied"] == 1
    assert ablated_called == [True]
    assert len(res["errors"]) == 1
    assert res["errors"][0]["match_id"] == err_id
    assert res["diagnostics"]["evaluated_matches"] == 2
    assert ok_id in [row["match_id"] for row in res["diagnostics"]["per_match"]]

    # Also exercise ollama/gemma-4 storyboard routing + max_matches=1
    monkeypatch.setattr(
        v2_runner,
        "score_segmented_clip_storyboard",
        lambda *, entry, **_kw: _make_pred(entry.match_id),
    )
    res_ollama = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split="calibration",
        model_id="ollama/gemma4:26b",
        prompt_variant="grappling_only",
        ref_masked=False,
        max_matches=1,
        force_recompute=True,
        tuning_mode=True,
        settings=cfg,
    )
    assert res_ollama["variant_key"] == "ollama/gemma4:26b:grappling_only"
    assert res_ollama["diagnostics"]["evaluated_matches"] == 1

    # Also exercise motion_pause_hybrid + parallel_matches=2
    monkeypatch.setattr(
        v2_runner,
        "score_segmented_clip_motion_pause",
        lambda *, entry, **_kw: _make_pred(entry.match_id),
    )
    res_mp = v2_runner.run_scoreboard_v2_eval(
        v2_dir=v2_dir,
        split="calibration",
        model_id="gemini-4-hydrogen",
        prompt_variant="id_locked_v2",
        strategy="motion_pause_hybrid",
        parallel_matches=2,
        force_recompute=True,
        tuning_mode=True,
        settings=cfg,
    )
    assert res_mp["strategy"] == "motion_pause_hybrid"
    assert res_mp["diagnostics"]["evaluated_matches"] >= 1

