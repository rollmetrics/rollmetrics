"""Offline unit tests for scripts/factory_audit_and_promote.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "factory_audit_and_promote.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("factory_audit_and_promote", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["factory_audit_and_promote"] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _make_clean_bout(
    idx: int,
    *,
    template: str = "ibjjf_hud",
    points_a: int = 4,
    points_b: int = 2,
    adv_a: int = 1,
    adv_b: int = 0,
    pen_a: int = 0,
    pen_b: int = 0,
    winner: str = "A",
    method: str = "points",
    leakage_check_passed: bool = True,
    video_id: str | None = None,
    event_id: str = "ev-ibjjf-2026",
    timeline: list[dict[str, Any]] | None = None,
    athlete_a: str = "Marcus Almeida",
    athlete_b: str = "Nicholas Meregali",
) -> dict[str, Any]:
    if timeline is None:
        timeline = []
        t = 30.0
        for side, total in (("A", points_a), ("B", points_b)):
            rem = total
            if rem >= 3 and rem % 2 == 1:
                timeline.append({"timestamp_sec": t, "side": side, "delta_points": 3, "event_type": "guard_pass"})
                rem -= 3
                t += 15.0
            while rem >= 4:
                timeline.append({"timestamp_sec": t, "side": side, "delta_points": 4, "event_type": "mount"})
                rem -= 4
                t += 15.0
            while rem >= 2:
                timeline.append({"timestamp_sec": t, "side": side, "delta_points": 2, "event_type": "sweep"})
                rem -= 2
                t += 15.0

    return {
        "match_id": f"{template}-bout-{idx:04d}",
        "video_id": video_id or f"vid_{template}_{idx // 5}",
        "event_id": event_id,
        "event_name": "IBJJF Pan Championship 2026",
        "hud_template": template,
        "athlete_a": athlete_a,
        "athlete_b": athlete_b,
        "belt": "black",
        "uniform": "gi",
        "duration_sec": 360.0,
        "start_sec": float(idx * 400),
        "end_sec": float(idx * 400 + 360),
        "gcs_raw_uri": f"gs://rollmetrics-ibjjf-vault/factory_clips/{template}-bout-{idx:04d}/raw.mp4",
        "gcs_masked_uri": f"gs://rollmetrics-ibjjf-vault/factory_clips/{template}-bout-{idx:04d}/masked.mp4",
        "gcs_hud_card_uri": f"gs://rollmetrics-ibjjf-vault/factory_clips/{template}-bout-{idx:04d}/hud_card.jpg",
        "leakage_check_passed": leakage_check_passed,
        "points_a": points_a,
        "points_b": points_b,
        "adv_a": adv_a,
        "adv_b": adv_b,
        "pen_a": pen_a,
        "pen_b": pen_b,
        "winner": winner,
        "method": method,
        "score_events": timeline,
    }


def _empty_heldout() -> dict[str, Any]:
    return {
        "heldout_match_ids": {"heldout-001"},
        "heldout_video_ids": {"locked_vid_999"},
        "heldout_event_ids": {"locked-event-2024"},
        "splits_sha256": "abc123deadbeef",
    }


def test_is_legal_ibjjf_score_rejects_one_point_and_negatives() -> None:
    assert MOD.is_legal_ibjjf_points(0) is True
    assert MOD.is_legal_ibjjf_points(2) is True
    assert MOD.is_legal_ibjjf_points(3) is True
    assert MOD.is_legal_ibjjf_points(4) is True
    assert MOD.is_legal_ibjjf_points(5) is True
    assert MOD.is_legal_ibjjf_points(1) is False
    assert MOD.is_legal_ibjjf_points(-2) is False
    assert MOD.is_legal_ibjjf_points(None) is False
    assert MOD.is_legal_ibjjf_points(True) is False

    ok, reason = MOD.is_legal_ibjjf_score(
        {"points_a": 1, "points_b": 0, "adv_a": 0, "adv_b": 0, "pen_a": 0, "pen_b": 0}
    )
    assert ok is False
    assert "illegal_points_a" in reason

    ok2, reason2 = MOD.is_legal_ibjjf_score(
        {"points_a": 2, "points_b": 0, "adv_a": -1, "adv_b": 0, "pen_a": 0, "pen_b": 0}
    )
    assert ok2 is False
    assert "illegal_adv_a" in reason2


def test_timeline_consistency_exact_and_mismatch() -> None:
    b_ok = MOD.normalize_bout_record(_make_clean_bout(1, points_a=5, points_b=2))
    ok, info = MOD.check_timeline_consistency(b_ok["ground_truth"])
    assert ok is True
    assert info["timeline_sum_a"] == 5
    assert info["timeline_sum_b"] == 2

    b_bad = MOD.normalize_bout_record(
        _make_clean_bout(
            2,
            points_a=6,
            points_b=0,
            timeline=[{"side": "A", "delta_points": 2, "event_type": "sweep"}],
        )
    )
    ok_bad, info_bad = MOD.check_timeline_consistency(b_bad["ground_truth"])
    assert ok_bad is False
    assert "timeline_sum_mismatch" in info_bad["reason"]

    # 0-0 submission with empty timeline is consistent
    b_sub = MOD.normalize_bout_record(
        _make_clean_bout(3, points_a=0, points_b=0, winner="B", method="submission", timeline=[])
    )
    ok_sub, _ = MOD.check_timeline_consistency(b_sub["ground_truth"])
    assert ok_sub is True


def test_circuit_breaker_gates_pass_and_fail_independently() -> None:
    heldout = _empty_heldout()

    # Template 1: 25 clean bouts -> PASS
    bouts = [MOD.normalize_bout_record(_make_clean_bout(i, template="ibjjf_hud")) for i in range(25)]

    # Template 2: 25 bouts with 1 leakage fail -> FAIL
    for i in range(25):
        bouts.append(
            MOD.normalize_bout_record(
                _make_clean_bout(i, template="cbjj_hud", leakage_check_passed=(i != 12))
            )
        )

    # Template 3: 25 bouts with 1 illegal 1-pt score -> FAIL
    for i in range(25):
        pts_a = 1 if i == 5 else 4
        tl = [{"side": "A", "delta_points": 1}] if i == 5 else None
        bouts.append(
            MOD.normalize_bout_record(
                _make_clean_bout(i, template="smoothcomp_pbjjf", points_a=pts_a, timeline=tl)
            )
        )

    # Template 4: 25 bouts with 1 heldout video_id overlap -> FAIL
    for i in range(25):
        vid = "locked_vid_999" if i == 0 else f"clean_vid_{i}"
        bouts.append(
            MOD.normalize_bout_record(
                _make_clean_bout(i, template="smoothcomp_sauevents", video_id=vid)
            )
        )

    # Template 5: only 10 bouts (<25) -> FAIL
    for i in range(10):
        bouts.append(MOD.normalize_bout_record(_make_clean_bout(i, template="too_small_tpl")))

    # Web results: 20/20 agree for ibjjf_hud -> 100% (>=95%)
    web_results = {
        f"ibjjf_hud-bout-{i:04d}": {
            "match_id": f"ibjjf_hud-bout-{i:04d}",
            "found_official_result": True,
            "official_winner_side": "A",
            "official_method": "points",
            "reference_urls": [{"title": "IBJJF DB", "url": "https://ibjjfdb.com/match/1"}],
        }
        for i in range(20)
    }

    report = MOD.evaluate_circuit_breaker(bouts, heldout, web_results, min_bouts_per_template=25)
    assert report["passing_templates"] == ["ibjjf_hud"]
    assert set(report["failing_templates"]) == {
        "cbjj_hud",
        "smoothcomp_pbjjf",
        "smoothcomp_sauevents",
        "too_small_tpl",
    }
    assert any("pixel_leakage" in g for g in report["templates"]["cbjj_hud"]["failed_gates"])
    assert any("illegal_scores" in g for g in report["templates"]["smoothcomp_pbjjf"]["failed_gates"])
    assert any("heldout_overlap" in g for g in report["templates"]["smoothcomp_sauevents"]["failed_gates"])
    assert any("min_bouts" in g for g in report["templates"]["too_small_tpl"]["failed_gates"])


def test_circuit_breaker_web_agreement_gate_fails_below_95_percent() -> None:
    heldout = _empty_heldout()
    bouts = [MOD.normalize_bout_record(_make_clean_bout(i, template="ibjjf_hud")) for i in range(25)]
    # 18/20 = 90% < 95% -> FAIL
    web_results = {
        f"ibjjf_hud-bout-{i:04d}": {
            "match_id": f"ibjjf_hud-bout-{i:04d}",
            "found_official_result": True,
            "official_winner_side": "B" if i < 2 else "A",
            "official_method": "points",
            "reference_urls": [{"title": "IBJJF DB", "url": "https://ibjjfdb.com/match/2"}],
        }
        for i in range(20)
    }
    report = MOD.evaluate_circuit_breaker(bouts, heldout, web_results, min_bouts_per_template=25)
    assert report["templates"]["ibjjf_hud"]["verdict"] == "FAIL"
    assert any("web_agreement" in g for g in report["templates"]["ibjjf_hud"]["failed_gates"])


def test_web_crossval_mock_extracts_grounding_refs_and_caches(tmp_path: Path) -> None:
    class _FakeResp:
        def __init__(self) -> None:
            self.output_text = json.dumps(
                {
                    "found_official_result": True,
                    "official_winner_name": "Marcus Almeida",
                    "official_winner_side": "A",
                    "official_method": "points",
                    "source_summary": "ibjjfdb.com Pan 2026: Almeida def. Meregali 4-2",
                }
            )

        def model_dump(self) -> dict[str, Any]:
            return {
                "output_text": self.output_text,
                "steps": [
                    {
                        "results": [
                            {"title": "IBJJF Results", "url": "https://ibjjfdb.com/results/pan-2026"},
                            {"title": "BJJ Heroes", "url": "https://www.bjjheroes.com/bjj-fighters/buchecha"},
                        ]
                    }
                ],
            }

    calls: list[str] = []

    class _FakeClient:
        class _Interactions:
            def create(self, **kwargs: Any) -> _FakeResp:
                calls.append(kwargs["model"])
                return _FakeResp()

        interactions = _Interactions()

    bouts = [MOD.normalize_bout_record(_make_clean_bout(i, template="ibjjf_hud")) for i in range(3)]
    cache_path = tmp_path / "web_crossval_cache.jsonl"

    res1 = MOD.run_web_cross_validation(
        bouts,
        cache_path=cache_path,
        sample_per_template=2,
        workers=2,
        client=_FakeClient(),
    )
    assert len(calls) == 2
    assert len(res1) == 2
    first = res1["ibjjf_hud-bout-0000"]
    assert first["found_official_result"] is True
    assert first["official_winner_side"] == "A"
    assert first["reference_urls"][0]["url"] == "https://ibjjfdb.com/results/pan-2026"

    # Second run hits cache -> 0 new API calls
    res2 = MOD.run_web_cross_validation(
        bouts,
        cache_path=cache_path,
        sample_per_template=2,
        workers=2,
        client=_FakeClient(),
    )
    assert len(calls) == 2
    assert len(res2) == 2


def test_render_visual_qa_sheet_and_immutable_snapshot_promotion(tmp_path: Path) -> None:
    # Create local sample HUD crop and masked frame images for first bout
    hud_jpg = tmp_path / "hud.jpg"
    masked_jpg = tmp_path / "masked.jpg"
    Image.new("RGB", (320, 120), (30, 60, 120)).save(hud_jpg)
    Image.new("RGB", (640, 360), (20, 20, 20)).save(masked_jpg)

    raw_bouts: list[dict[str, Any]] = []
    for i in range(25):
        b = _make_clean_bout(i, template="ibjjf_hud")
        if i == 0:
            b["local_hud_card_path"] = str(hud_jpg)
            b["local_masked_frame_path"] = str(masked_jpg)
        raw_bouts.append(b)

    bouts = [MOD.normalize_bout_record(r) for r in raw_bouts]
    heldout = _empty_heldout()
    report = MOD.evaluate_circuit_breaker(bouts, heldout, {}, min_bouts_per_template=25)
    assert report["passing_templates"] == ["ibjjf_hud"]

    # Visual QA sheet (20 bouts)
    sampled = MOD.select_qa_sample(bouts, report["bout_audits"], count=20)
    assert len(sampled) == 20
    qa_png = tmp_path / "factory_v22_qa_sheet.png"
    MOD.render_visual_qa_sheet(sampled, report["bout_audits"], report, qa_png, fetch_gcs=False)
    assert qa_png.is_file()
    with Image.open(qa_png) as im:
        assert im.format == "PNG"
        assert im.width >= 2000
        assert im.height >= 1500

    # Promote immutable SHA256 snapshot
    snap_dir = tmp_path / "snapshots" / "v2.2"
    manifest = MOD.promote_snapshot(
        bouts,
        report,
        heldout,
        {},
        snap_dir,
        version="v2.2",
        qa_sheet_path=qa_png,
    )
    assert manifest["immutable"] is True
    assert manifest["total_promoted_bouts"] == 25
    assert (snap_dir / "dataset.jsonl").is_file()
    assert (snap_dir / "splits.json").is_file()
    assert (snap_dir / "manifest.json").is_file()

    # Verify passes cleanly
    ok, errs = MOD.verify_snapshot(snap_dir)
    assert ok is True
    assert errs == []

    # Immutability guard refuses overwrite without force=True
    with pytest.raises(FileExistsError):
        MOD.promote_snapshot(bouts, report, heldout, {}, snap_dir, version="v2.2", force=False)

    # Tampering breaks SHA256 verification
    (snap_dir / "dataset.jsonl").write_text('{"tampered": true}\n', encoding="utf-8")
    ok_bad, errs_bad = MOD.verify_snapshot(snap_dir)
    assert ok_bad is False
    assert any("sha256_mismatch:dataset.jsonl" in e for e in errs_bad)


def test_cli_end_to_end_offline(tmp_path: Path) -> None:
    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    (v2_dir / "splits.json").write_text(
        json.dumps({"heldout_match_ids": ["heldout-1"], "heldout_video_ids": ["locked-v1"]}),
        encoding="utf-8",
    )
    (v2_dir / "matches.jsonl").write_text(
        json.dumps({"match_id": "heldout-1", "video_id": "locked-v1", "event_id": "ev-locked"}) + "\n",
        encoding="utf-8",
    )

    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    input_jsonl = staging_dir / "segmented_labeled_bouts.jsonl"
    rows = [_make_clean_bout(i, template="ibjjf_hud") for i in range(25)]
    input_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    qa_png = tmp_path / "qa.png"
    snapshots_dir = tmp_path / "snapshots"

    rc = MOD.main(
        [
            "--input",
            str(input_jsonl),
            "--v2-dir",
            str(v2_dir),
            "--staging-dir",
            str(staging_dir),
            "--snapshots-dir",
            str(snapshots_dir),
            "--snapshot-version",
            "v2.2",
            "--qa-sheet",
            str(qa_png),
            "--skip-web",
            "--no-gcs-fetch",
        ]
    )
    assert rc == 0
    assert (staging_dir / "circuit_breaker_report.json").is_file()
    assert (staging_dir / "circuit_breaker_report.md").is_file()
    assert qa_png.is_file()
    assert (snapshots_dir / "v2.2" / "manifest.json").is_file()

    # Verify CLI verify-snapshot mode
    rc_verify = MOD.main(["--verify-snapshot", str(snapshots_dir / "v2.2")])
    assert rc_verify == 0


def test_resolve_redirect_non_grounding_passthrough() -> None:
    with httpx.Client() as client:
        assert MOD.resolve_redirect_url("https://ibjjfdb.com/match/123.", client) == "https://ibjjfdb.com/match/123"


def test_extract_grounding_refs_from_step_content_annotations_and_rematch_exclusion() -> None:
    resp_dict = {
        "output_text": "{}",
        "steps": [
            {
                "content": [
                    {
                        "text": "Result found",
                        "annotations": [
                            {"title": "tournament.example.com", "type": "url_citation", "url": "https://tournament.example.com/en/event/123"}
                        ],
                    }
                ]
            }
        ],
    }
    with httpx.Client() as client:
        refs = MOD.extract_grounding_refs(resp_dict, client)
    assert refs == [{"title": "tournament.example.com", "url": "https://tournament.example.com/en/event/123"}]

    # Ambiguous best-of-3 rematch is excluded from web_compared denominator
    bouts = [MOD.normalize_bout_record(_make_clean_bout(i, template="ibjjf_hud")) for i in range(25)]
    web_results = {
        "ibjjf_hud-bout-0000": {
            "match_id": "ibjjf_hud-bout-0000",
            "found_official_result": True,
            "official_winner_side": "B",
            "multiple_matches_in_event": True,
            "reference_urls": refs,
        },
        "ibjjf_hud-bout-0001": {
            "match_id": "ibjjf_hud-bout-0001",
            "found_official_result": True,
            "official_winner_side": "A",
            "multiple_matches_in_event": False,
            "reference_urls": refs,
        },
    }
    report = MOD.evaluate_circuit_breaker(bouts, _empty_heldout(), web_results, min_bouts_per_template=25)
    tpl = report["templates"]["ibjjf_hud"]
    assert tpl["verdict"] == "PASS"
    assert tpl["web_ambiguous_rematches"] == 1
    assert tpl["web_compared_count"] == 1
    assert tpl["web_agreement_rate"] == 1.0

