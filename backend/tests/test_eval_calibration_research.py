"""Unit tests for scripts/eval_calibration_research.py (annotation sync, dual-gate stats, Tufte Pareto)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from rollmetrics.evals.scoreboard_bench.runner import load_labels_jsonl, write_labels_jsonl
from rollmetrics.evals.scoreboard_bench.schema import (
    CompactScore,
    GroundTruthMatchLabel,
    HoldoutContaminationError,
    MatchManifestEntry,
    MatchPredictionRecord,
)
from rollmetrics.evals.scoreboard_bench.splits import build_deterministic_splits, write_splits_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_calibration_research.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("eval_calibration_research", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_calibration_research"] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_script_module()


def _make_label(
    match_id: str,
    pts_a: int,
    pts_b: int,
    winner: str,
    method: str = "points",
    *,
    human_spot_checked: bool = True,
) -> GroundTruthMatchLabel:
    return GroundTruthMatchLabel(
        match_id=match_id,
        video_id=match_id.split("-")[-1],
        active_bout_start_sec=5.0,
        active_bout_end_sec=305.0,
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        final_score_a=CompactScore(points=pts_a),
        final_score_b=CompactScore(points=pts_b),
        winner=winner,  # type: ignore[arg-type]
        method=method,  # type: ignore[arg-type]
        labeler_id="gold_human_verified_v2",
        human_spot_checked=human_spot_checked,
    )


def _make_pred(
    match_id: str,
    model_id: str,
    pts_a: int,
    pts_b: int,
    winner: str,
    cost_usd: float = 0.05,
) -> MatchPredictionRecord:
    return MatchPredictionRecord(
        match_id=match_id,
        model_id=model_id,
        final_score_a=CompactScore(points=pts_a),
        final_score_b=CompactScore(points=pts_b),
        winner=winner,  # type: ignore[arg-type]
        cost_usd=cost_usd,
        latency_ms=1200.0,
        leakage_verified=True,
    )


def test_validate_split_request_enforces_calibration_guard() -> None:
    assert MOD.validate_split_request("calibration") == "calibration"
    with pytest.raises(HoldoutContaminationError):
        MOD.validate_split_request("heldout", locked_final_heldout=False)
    assert MOD.validate_split_request("heldout", locked_final_heldout=True) == "heldout"
    with pytest.raises(ValueError):
        MOD.validate_split_request("pilot")


def test_sync_human_annotations_merges_creates_and_excludes(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    matches_path = tmp_path / "matches.jsonl"

    existing_labels = [
        _make_label("flograppling-AAA11111111", 2, 0, "A", human_spot_checked=False),
        _make_label("flograppling-EXC22222222", 4, 2, "A", human_spot_checked=False),
    ]
    write_labels_jsonl(labels_path, existing_labels)

    entries = [
        MatchManifestEntry(
            match_id="flograppling-NEW33333333",
            video_id="NEW33333333",
            url="https://youtube.com/watch?v=NEW33333333",
            start_sec=10.0,
            end_sec=210.0,
            athlete_a="Athlete One",
            athlete_b="Athlete Two",
            division="Adult Black",
            event_group="worlds-2025",
        )
    ]
    matches_path.write_text("\n".join(e.model_dump_json() for e in entries) + "\n", encoding="utf-8")

    annotations = [
        {
            "match_id": "flograppling-AAA11111111",
            "pts_a": 5,
            "adv_a": 1,
            "pen_a": 0,
            "pts_b": 2,
            "adv_b": 0,
            "pen_b": 1,
            "winner": "A",
            "method": "points",
            "start_sec": 5.0,
            "end_sec": 305.0,
            "stamped_events": [
                {"video_sec": 65.0, "athlete": "A", "pts_delta": 2, "adv_delta": 0, "pen_delta": 0},
                {"video_sec": 125.0, "athlete": "A", "pts_delta": 3, "adv_delta": 0, "pen_delta": 0},
            ],
            "notes": "Verified pass + sweep",
        },
        {
            "match_id": "flograppling-EXC22222222",
            "pts_a": 0,
            "pts_b": 0,
            "winner": "A",
            "method": "points",
            "notes": "EXCLUDED_NO_SCOREBOARD",
        },
        {
            "match_id": "flograppling-NEW33333333",
            "pts_a": 0,
            "pts_b": 0,
            "winner": "B",
            "method": "submission",
            "notes": "RNC tap at 1:40",
        },
        {"match_id": ""},  # invalid, skipped
    ]

    summary = MOD.sync_human_annotations_to_labels(
        annotations,
        labels_path=labels_path,
        matches_path=matches_path,
    )

    assert summary["merged_count"] == 1
    assert summary["created_count"] == 1
    assert summary["excluded_count"] == 1
    assert summary["excluded_match_ids"] == ["flograppling-EXC22222222"]
    assert summary["skipped_invalid"] == 1
    assert summary["total_labels"] == 2

    reloaded = load_labels_jsonl(labels_path)
    assert "flograppling-EXC22222222" not in reloaded
    updated = reloaded["flograppling-AAA11111111"]
    assert updated.labeler_id == "gold_human_verified_v2"
    assert updated.human_spot_checked is True
    assert updated.final_score_a.points == 5
    assert updated.final_score_b.points == 2
    assert len(updated.events) == 2
    assert updated.events[0].match_elapsed_sec == 60.0

    created = reloaded["flograppling-NEW33333333"]
    assert created.video_id == "NEW33333333"
    assert created.winner == "B"
    assert created.method == "submission"
    assert created.labeler_id == "gold_human_verified_v2"
    assert created.human_spot_checked is True


def test_fetch_annotations_from_url_uses_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"count": 1, "items": [{"match_id": "flograppling-ABC12345678", "pts_a": 2, "pts_b": 0}]}

    import httpx

    def _fake_get(url: str, *, headers: dict[str, str], timeout: float) -> _FakeResp:
        captured["url"] = url
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(httpx, "get", _fake_get)
    items = MOD.fetch_annotations_from_url(
        "https://rollmetrics.ca/api/admin/annotations/export",
        auth_token="secret-tok",
    )
    assert len(items) == 1
    assert captured["headers"]["Authorization"] == "Bearer secret-tok"


def test_dual_gate_pass_and_fail_and_markdown_table() -> None:
    # 12 calibration bouts including a submission and a 0-0 referee decision tiebreaker
    labels: dict[str, GroundTruthMatchLabel] = {}
    cache: dict[tuple[str, str], MatchPredictionRecord] = {}

    base_key = "gemini-4-neon:id_locked_v2:global_var"
    cand_pass_key = "gemini-4-neon:id_locked_v2:agentic_consensus"
    cand_fail_win_key = "gemini-4-neon:id_locked_v2:bad_winner_strat"

    for idx in range(12):
        mid = f"flograppling-CAL{idx:08d}"
        if idx == 10:
            gt = _make_label(mid, 0, 0, "A", method="submission")
        elif idx == 11:
            gt = _make_label(mid, 0, 0, "referee_decision", method="referee_decision")
        else:
            gt = _make_label(mid, 4, 2, "A", method="points")
        labels[mid] = gt

        # Baseline has 2-point error per athlete on every match (MAE = 2.0), gets 11/12 winners right
        base_win = "A" if idx < 11 else "draw"  # draw == referee_decision
        cache[(mid, base_key)] = _make_pred(mid, base_key, gt.final_score_a.points + 2, gt.final_score_b.points + 2, base_win, cost_usd=0.25)

        # Passing candidate has exact points (MAE = 0.0) and 12/12 winners right
        cache[(mid, cand_pass_key)] = _make_pred(mid, cand_pass_key, gt.final_score_a.points, gt.final_score_b.points, gt.winner, cost_usd=0.06)

        # Failing candidate has exact points (MAE = 0.0) but flips half the winners -> Dual Gate MUST FAIL
        bad_win = "B" if idx % 2 == 0 else gt.winner
        cache[(mid, cand_fail_win_key)] = _make_pred(mid, cand_fail_win_key, gt.final_score_a.points, gt.final_score_b.points, bad_win, cost_usd=0.04)

    target_ids = set(labels.keys())
    base_row = MOD.evaluate_variant_against_baseline(
        variant_key=base_key,
        label="Consensus Global-VAR",
        mode="Ref-Visible",
        split="calibration",
        target_match_ids=target_ids,
        labels=labels,
        cache=cache,
        baseline_variant_key=base_key,
        n_resamples=2000,
    )
    pass_row = MOD.evaluate_variant_against_baseline(
        variant_key=cand_pass_key,
        label="Agentic Consensus",
        mode="Ref-Visible",
        split="calibration",
        target_match_ids=target_ids,
        labels=labels,
        cache=cache,
        baseline_variant_key=base_key,
        n_resamples=2000,
    )
    fail_row = MOD.evaluate_variant_against_baseline(
        variant_key=cand_fail_win_key,
        label="Bad Winner Candidate",
        mode="Ref-Visible",
        split="calibration",
        target_match_ids=target_ids,
        labels=labels,
        cache=cache,
        baseline_variant_key=base_key,
        n_resamples=2000,
    )

    assert base_row["is_baseline"] is True
    assert pass_row["paired_test"]["delta_mae"] < 0.0
    assert pass_row["paired_test"]["p_value"] < 0.05
    assert pass_row["paired_test"]["dual_gate_pass"] is True
    assert fail_row["paired_test"]["significant_improvement"] is True
    assert fail_row["paired_test"]["dual_gate_pass"] is False

    md = MOD.format_markdown_summary_table([base_row, pass_row, fail_row], split="calibration")
    assert "\u2014" not in md
    assert "| Consensus Global-VAR | Ref-Visible | 12 |" in md
    assert "| PASS |" in md
    assert "| FAIL |" in md
    assert "| BASE |" in md


def test_render_tufte_error_bar_pareto_creates_valid_png(tmp_path: Path) -> None:
    rows = [
        {
            "label": "Local Gemma ($0)",
            "variant_key": "local",
            "mode": "Ref-Visible",
            "metrics": {
                "match_count": 15,
                "mae_points": 2.1,
                "mae_points_ci95": [1.4, 2.8],
                "winner_accuracy": 0.40,
                "mean_cost_per_match_usd": 0.0,
            },
            "paired_test": {"dual_gate_pass": False},
        },
        {
            "label": "Consensus Global-VAR",
            "variant_key": "base_vis",
            "mode": "Ref-Visible",
            "metrics": {
                "match_count": 15,
                "mae_points": 0.63,
                "mae_points_ci95": [0.25, 1.05],
                "winner_accuracy": 0.93,
                "mean_cost_per_match_usd": 0.25,
            },
            "paired_test": {"dual_gate_pass": False},
        },
        {
            "label": "Agentic Consensus",
            "variant_key": "cand_vis",
            "mode": "Ref-Visible",
            "metrics": {
                "match_count": 15,
                "mae_points": 0.31,
                "mae_points_ci95": [0.12, 0.54],
                "winner_accuracy": 0.93,
                "mean_cost_per_match_usd": 0.06,
            },
            "paired_test": {"dual_gate_pass": True},
        },
        {
            "label": "Agentic Consensus Ref-Masked",
            "variant_key": "cand_mask",
            "mode": "Ref-Masked",
            "metrics": {
                "match_count": 15,
                "mae_points": 0.58,
                "mae_points_ci95": [0.28, 0.92],
                "winner_accuracy": 0.87,
                "mean_cost_per_match_usd": 0.06,
            },
            "paired_test": {"dual_gate_pass": True},
        },
    ]

    out_png = tmp_path / "tufte_pareto.png"
    written = MOD.render_tufte_error_bar_pareto(rows, out_png)
    assert written == out_png
    assert out_png.is_file()
    assert out_png.stat().st_size > 5_000
    with Image.open(out_png) as im:
        assert im.size == (1400, 840)


def test_cli_end_to_end_cached_calibration_and_sync(tmp_path: Path) -> None:
    v2_dir = tmp_path / "scoreboard_v2"
    v2_dir.mkdir()

    entries = [
        MatchManifestEntry(
            match_id=f"flograppling-M{i:010d}",
            video_id=f"M{i:010d}",
            url=f"https://youtube.com/watch?v=M{i:010d}",
            start_sec=0.0,
            end_sec=300.0,
            athlete_a="A",
            athlete_b="B",
            division="Adult Black",
            event_group=f"evt-{i}",
        )
        for i in range(6)
    ]
    (v2_dir / "matches.jsonl").write_text("\n".join(e.model_dump_json() for e in entries) + "\n", encoding="utf-8")
    splits = build_deterministic_splits(entries, benchmark_id="rollmetrics-scoreboard-v2")
    write_splits_manifest(v2_dir / "splits.json", splits)

    labels = [_make_label(e.match_id, 2, 0, "A") for e in entries]
    write_labels_jsonl(v2_dir / "labels.jsonl", labels)

    base_vis = MOD.DEFAULT_BASELINE_VISIBLE_KEY
    base_mask = MOD.DEFAULT_BASELINE_MASKED_KEY
    preds = []
    for mid in splits.calibration_match_ids:
        preds.append(_make_pred(mid, base_vis, 2, 0, "A", cost_usd=0.25))
        preds.append(_make_pred(mid, base_mask, 4, 0, "A", cost_usd=0.22))
    (v2_dir / "predictions_cache.jsonl").write_text(
        "\n".join(p.model_dump_json() for p in preds) + "\n",
        encoding="utf-8",
    )

    # 1. Heldout without --locked-final-heldout MUST raise
    with pytest.raises(HoldoutContaminationError):
        MOD.main(["--v2-dir", str(v2_dir), "--split", "heldout", "--cached-only"])

    # 2. Calibration cached-only run writes MD, JSON, and PNG cleanly
    md_out = tmp_path / "summary.md"
    json_out = tmp_path / "summary.json"
    png_out = tmp_path / "pareto.png"
    rc = MOD.main(
        [
            "--v2-dir",
            str(v2_dir),
            "--split",
            "calibration",
            "--cached-only",
            "--md-out",
            str(md_out),
            "--json-out",
            str(json_out),
            "--pareto-out",
            str(png_out),
        ]
    )
    assert rc == 0
    assert md_out.is_file()
    assert json_out.is_file()
    assert png_out.is_file()
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["split"] == "calibration"
    assert len(report["rows"]) == 2

    # 3. Sync-only from JSON file
    annot_json = tmp_path / "exported_annotations.json"
    cal_mid = splits.calibration_match_ids[0]
    annot_json.write_text(
        json.dumps({"count": 1, "items": [{"match_id": cal_mid, "pts_a": 6, "pts_b": 2, "winner": "A", "method": "points"}]}),
        encoding="utf-8",
    )
    rc_sync = MOD.main(
        [
            "--v2-dir",
            str(v2_dir),
            "--sync-annotations-json",
            str(annot_json),
            "--sync-only",
        ]
    )
    assert rc_sync == 0
    reloaded = load_labels_jsonl(v2_dir / "labels.jsonl")
    assert reloaded[cal_mid].final_score_a.points == 6
    assert reloaded[cal_mid].labeler_id == "gold_human_verified_v2"
