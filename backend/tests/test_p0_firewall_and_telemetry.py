"""P0 CI firewall and telemetry tests (EXP-04, EXP-05, EXP-14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.evals.scoreboard_bench.masking import (
    assert_frame_leakage_free,
    mask_frame_scoreboard,
)
from rollmetrics.evals.scoreboard_bench.runner import adjudicate_raw_events_to_prediction
from rollmetrics.evals.scoreboard_bench.schema import (
    HoldoutContaminationError,
    MatchManifestEntry,
    ScoreboardLeakageError,
)
from rollmetrics.evals.scoreboard_bench.splits import (
    assert_no_noncommercial_vicos_in_manifest,
    audit_cross_version_split_overlap,
    build_deterministic_splits,
    compute_splits_content_hash,
    enforce_split_discipline,
    load_and_verify_splits,
    write_splits_manifest,
)
from rollmetrics.providers.ollama_local import OllamaLocalProvider
from rollmetrics.rules.schema import MatchDivisionConfig


def _make_entry(match_id: str, video_id: str, source: str = "IBJJF YouTube") -> MatchManifestEntry:
    return MatchManifestEntry(
        match_id=match_id,
        video_id=video_id,
        url=f"https://youtu.be/{video_id}",
        source=source,
        event_name="IBJJF Worlds",
        event_group=f"grp-{video_id}",
        division="Adult Black",
        belt="black",
        age_division="adult",
        uniform="gi",
        athlete_a="Athlete A",
        athlete_b="Athlete B",
        overlay_preset="flograppling_lower_bar",
        start_sec=0.0,
        end_sec=300.0,
    )


def test_carbon_pricing_and_thought_token_telemetry() -> None:
    carbon = get_model_pricing("gemini-4-carbon")
    assert carbon.model_id == "gemini-4-carbon"
    assert carbon.tier == "frontier_heavy_reasoning"
    assert carbon.input_usd_per_1m_tokens == pytest.approx(1.50)
    assert carbon.output_usd_per_1m_tokens == pytest.approx(10.00)

    rec = adjudicate_raw_events_to_prediction(
        match_id="m-001",
        model_id="gemini-4-carbon",
        division=MatchDivisionConfig(),
        raw_events=[],
        leakage_verified=True,
        latency_ms=1200.0,
        input_tokens=2000,
        output_tokens=10000,
        bout_duration_sec=300.0,
        thought_tokens=9500,
        thinking_level="medium",
    )
    assert rec.thought_tokens == 9500
    assert rec.thinking_level == "medium"
    assert rec.cost_usd == pytest.approx(0.103, rel=1e-3)


@pytest.mark.asyncio
async def test_ollama_chat_json_disables_thinking_by_default() -> None:
    captured: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"message": {"content": '{"ok": true}'}, "prompt_eval_count": 10, "eval_count": 5},
        )

    provider = OllamaLocalProvider(
        transport=httpx.MockTransport(_handler),
        model_override="gemma4:e2b-it-q4_k_m",
    )
    parsed, _ = await provider.chat_json("Return JSON")
    assert parsed == {"ok": True}
    assert captured["body"]["think"] is False


def test_splits_parameterized_benchmark_id_and_cross_version_audit(tmp_path: Path) -> None:
    e1 = [_make_entry("v1-m1", "vid00000001"), _make_entry("v1-m2", "vid00000002"), _make_entry("v1-m3", "vid00000003")]
    e2 = [_make_entry("v2-m1", "vid00000002"), _make_entry("v2-m2", "vid00000003"), _make_entry("v2-m3", "vid00000004")]

    s1 = build_deterministic_splits(e1, benchmark_id="rollmetrics-scoreboard-v1")
    s2 = build_deterministic_splits(e2, benchmark_id="rollmetrics-scoreboard-v2")
    assert s1.benchmark_id == "rollmetrics-scoreboard-v1"
    assert s2.benchmark_id == "rollmetrics-scoreboard-v2"
    assert s1.splits_content_sha256 != compute_splits_content_hash(
        s1.calibration_match_ids, s1.heldout_match_ids, benchmark_id="rollmetrics-scoreboard-v2"
    )

    p1 = tmp_path / "v1_splits.json"
    p2 = tmp_path / "v2_splits.json"
    write_splits_manifest(p1, s1)
    write_splits_manifest(p2, s2)
    assert load_and_verify_splits(p1).benchmark_id == "rollmetrics-scoreboard-v1"
    assert load_and_verify_splits(p2).benchmark_id == "rollmetrics-scoreboard-v2"

    overlap = audit_cross_version_split_overlap(p1, p2)
    assert set(overlap.keys()) == {"v2_cal_in_v1_heldout", "v1_cal_in_v2_heldout", "shared_heldout"}

    with pytest.raises(HoldoutContaminationError):
        enforce_split_discipline(p2, requested_split="heldout", tuning_mode=True, run_id="taint-run")


def test_zero_leakage_blackout_and_vicos_license_firewall() -> None:
    img = Image.new("RGB", (640, 360), color=(40, 90, 160))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 290, 640, 360), fill=(240, 240, 240))
    with pytest.raises(ScoreboardLeakageError):
        assert_frame_leakage_free(img, preset_name="flograppling_lower_bar", allow_codec_luma_floor=20.0)

    masked = mask_frame_scoreboard(img, preset_name="flograppling_lower_bar")
    report = assert_frame_leakage_free(masked, preset_name="flograppling_lower_bar", allow_codec_luma_floor=0.0)
    assert report["leakage_free"] is True

    clean = [_make_entry("ibjjf-1", "abc12345678")]
    assert_no_noncommercial_vicos_in_manifest(clean)

    vicos_entry = _make_entry("vicos-2022-table5", "92RnyAlqJtQ", source="ViCoS 2022")
    with pytest.raises(HoldoutContaminationError):
        assert_no_noncommercial_vicos_in_manifest([vicos_entry])
