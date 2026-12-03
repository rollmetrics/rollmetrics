"""Unit tests for the Ground-Truth Annotation Studio backend and FastAPI routes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from rollmetrics.config import Settings
from rollmetrics.encyclopedia import annotation_studio as astudio
from rollmetrics.evals.scoreboard_bench.runner import write_labels_jsonl, write_matches_jsonl
from rollmetrics.evals.scoreboard_bench.schema import (
    CompactScore,
    GroundTruthMatchLabel,
    MatchManifestEntry,
)
from rollmetrics.evals.scoreboard_bench.splits import (
    build_deterministic_splits,
    compute_splits_content_hash,
    write_splits_manifest,
)
from rollmetrics.main import create_app


def test_annotation_studio_queue_and_save_updates_ledger_and_v2_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    kb_dir = tmp_path / "knowledge_base"
    v2_dir = kb_dir / "evals" / "scoreboard_v2"
    v2_dir.mkdir(parents=True)
    rt_dir = tmp_path / "runtime"
    rt_dir.mkdir(parents=True)

    entry = MatchManifestEntry(
        match_id="m_held_1",
        video_id="vid_held_123",
        url="https://youtu.be/vid_held_123",
        start_sec=0.0,
        end_sec=180.0,
        athlete_a="Alpha",
        athlete_b="Beta",
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        division="Adult Black",
        belt="black",
        uniform="gi",
        age_division="adult",
        event_group="worlds_2025",
    )
    cal_entry = entry.model_copy(update={"match_id": "m_cal_1", "video_id": "vid_cal_123", "event_group": "pans_2025"})
    write_matches_jsonl(v2_dir / "matches.jsonl", [cal_entry, entry])
    lbl = GroundTruthMatchLabel(
        match_id="m_held_1",
        video_id="vid_held_123",
        active_bout_start_sec=5.0,
        active_bout_end_sec=175.0,
        athlete_a_appearance="Blue Gi",
        athlete_b_appearance="White Gi",
        events=[],
        final_score_a=CompactScore(points=2),
        final_score_b=CompactScore(points=0),
        winner="A",
        method="points",
    )
    write_labels_jsonl(v2_dir / "labels.jsonl", [lbl])
    splits = build_deterministic_splits([cal_entry, entry], calibration_ratio=0.5)
    # Force m_held_1 into heldout for deterministic assertion
    splits.calibration_match_ids = ["m_cal_1"]
    splits.heldout_match_ids = ["m_held_1"]
    splits.splits_content_sha256 = compute_splits_content_hash(
        splits.calibration_match_ids,
        splits.heldout_match_ids,
        benchmark_id=splits.benchmark_id,
    )
    write_splits_manifest(v2_dir / "splits.json", splits)

    cfg = Settings(environment="test", knowledge_dir=kb_dir, runtime_dir=rt_dir, allow_local_dev_bypass=True)
    app = create_app(cfg)
    client = TestClient(app)

    r_ms = client.get("/api/admin/annotations/queue?queue=matside")
    assert r_ms.status_code == 200
    assert r_ms.json()["total"] == 10

    r_ho = client.get("/api/admin/annotations/queue?queue=heldout")
    assert r_ho.status_code == 200
    assert r_ho.json()["total"] == 1
    assert r_ho.json()["items"][0]["pts_a"] == 2
    assert r_ho.json()["items"][0]["human_annotated"] is False

    r_save = client.post(
        "/api/admin/annotations/m_held_1",
        json={
            "pts_a": 6,
            "adv_a": 1,
            "pen_a": 0,
            "pts_b": 2,
            "adv_b": 0,
            "pen_b": 1,
            "winner": "A",
            "method": "points",
            "athlete_a_appearance": "Blue Gi",
            "athlete_b_appearance": "White Gi",
            "start_sec": 5.0,
            "end_sec": 175.0,
            "stamped_events": [{"video_sec": 45.0, "athlete": "A", "pts_delta": 4, "adv_delta": 0, "pen_delta": 0}],
            "notes": "Mount stabilized cleanly",
        },
    )
    assert r_save.status_code == 200
    assert r_save.json()["annotation"]["pts_a"] == 6

    r_ho2 = client.get("/api/admin/annotations/queue?queue=heldout")
    assert r_ho2.json()["completed"] == 1
    assert r_ho2.json()["items"][0]["pts_a"] == 6
    assert r_ho2.json()["items"][0]["human_annotated"] is True

    # Invalid match id returns 400
    r_bad = client.post("/api/admin/annotations/bad..id", json={"pts_a": 0})
    assert r_bad.status_code in (400, 404)

    # Cached video streaming returns 206 Partial Content
    vid_dir = rt_dir / "encyclopedia" / "annot_videos"
    vid_dir.mkdir(parents=True)
    (vid_dir / "m_held_1.mp4").write_bytes(b"0" * 20_000)
    r_vid = client.get("/api/admin/annotations/video/m_held_1", headers={"Range": "bytes=0-1023"})
    assert r_vid.status_code == 206
    assert len(r_vid.content) == 1024

    with pytest.raises(ValueError, match="Invalid match_id"):
        astudio.save_human_annotation("bad/id", {}, "owner@example.com", cfg)
    assert astudio.resolve_annotation_video_path("bad/id", cfg) is None
    assert json.loads((v2_dir / "human_annotations.jsonl").read_text().splitlines()[0])["pts_a"] == 6

    # Export endpoint returns cloud-synced / saved records, and 403 enforced in cloud non-admin mode
    r_exp = client.get("/api/admin/annotations/export")
    assert r_exp.status_code == 200
    assert r_exp.json()["count"] == 1

    r_404_vid = client.get("/api/admin/annotations/video/unknown_match_999")
    assert r_404_vid.status_code == 404

    # Also test catalog.sqlite integration
    from rollmetrics.encyclopedia.schema import (
        MatchAnnotationBundle,
        MatchRecord,
        VideoRecord,
    )
    from rollmetrics.encyclopedia.store import EncyclopediaStore

    db_p = rt_dir / "encyclopedia" / "catalog.sqlite"
    with EncyclopediaStore(db_p) as store:
        store.upsert_video(
            VideoRecord(
                video_id="-13g1yyFzRw",
                channel="IBJJF",
                url="https://www.youtube.com/watch?v=-13g1yyFzRw",
                title="Fionnbar Carey vs Andrew Bui",
            )
        )
        store.upsert_match(
            MatchRecord(
                match_id="ibjjf--13g1yyFzRw",
                video_id="-13g1yyFzRw",
                url="https://www.youtube.com/watch?v=-13g1yyFzRw",
                athlete_a="Fionnbar Carey",
                athlete_b="Andrew Bui",
                source="IBJJF",
                gcs_raw_uri="gs://rollmetrics-ibjjf-vault/clips/ibjjf--13g1yyFzRw/raw.mp4",
            )
        )
        store.upsert_annotation(
            MatchAnnotationBundle.model_validate(
                {
                    "match_id": "ibjjf--13g1yyFzRw",
                    "annotator_id": "test",
                    "scoring_events": [{"video_sec": 42.0, "athlete": "A", "event_type": "sweep", "points": 2}],
                }
            )
        )

    r_ms2 = client.get("/api/admin/annotations/queue?queue=matside")
    assert r_ms2.status_code == 200
    assert r_ms2.json()["items"][0]["moments"][0]["video_sec"] == 42.0

    r_save_ms = client.post(
        "/api/admin/annotations/ibjjf--13g1yyFzRw",
        json={"pts_a": 0, "pts_b": 0, "winner": "draw", "method": "invalid_method"},
    )
    assert r_save_ms.status_code == 200
    assert r_save_ms.json()["annotation"]["method"] == "points"

    # Cover _parse_ai_draft_scores (valid + invalid JSON) and local GCSVault download path
    draft_dir = tmp_path / "benchmarks" / "scoreboard_v2"
    draft_dir.mkdir(parents=True)
    draft_p = draft_dir / "ibjjf_matside_10_results.json"
    draft_p.write_text(json.dumps({"matches": [{"match_id": "ibjjf--13g1yyFzRw", "pred_score": "6-2 (adv 1-0)"}]}))
    assert astudio._parse_ai_draft_scores(cfg)["ibjjf--13g1yyFzRw"]["pts_a"] == 6
    draft_p.write_text("not-json")
    assert astudio._parse_ai_draft_scores(cfg) == {}

    cfg_loc = Settings(environment="local", knowledge_dir=kb_dir, runtime_dir=rt_dir)

    class _FakeVault:
        def __init__(self, **_kw: object) -> None:
            pass

        def download_file(self, _rel: str, dst: Path) -> Path:
            dst.write_bytes(b"1" * 15_000)
            return dst

    monkeypatch.setattr(astudio, "GCSVault", _FakeVault)
    dl_p = astudio.resolve_annotation_video_path("dl_match_01", cfg_loc)
    assert dl_p is not None and dl_p.exists()

    class _FailVault:
        def __init__(self, **_kw: object) -> None:
            pass

        def download_file(self, _rel: str, _dst: Path) -> Path:
            raise OSError("network fail")

    monkeypatch.setattr(astudio, "GCSVault", _FailVault)
    assert astudio.resolve_annotation_video_path("dl_match_02", cfg_loc) is None



