"""Unit tests for encyclopedia admin API endpoints, store helpers, and segment CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import rollmetrics.auth as auth_mod
from fastapi.testclient import TestClient
from rollmetrics import cli
from rollmetrics.config import Settings
from rollmetrics.encyclopedia.schema import MatchAnnotationBundle, MatchRecord, VideoRecord
from rollmetrics.encyclopedia.store import EncyclopediaStore
from rollmetrics.main import create_app


def _seed_store(db_path: Path) -> None:
    with EncyclopediaStore(db_path) as store:
        store.upsert_video(
            VideoRecord(
                video_id="vid_1",
                channel="IBJJF",
                url="https://youtube.com/watch?v=vid_1",
                title="IBJJF Worlds Finals",
                duration_sec=600.0,
            )
        )
        store.upsert_match(
            MatchRecord(
                match_id="m_raw_only",
                video_id="vid_1",
                url="https://youtube.com/watch?v=vid_1",
                athlete_a="Alice Silva",
                athlete_b="Bea Souza",
                event_name="Worlds 2025",
                belt="black",
                uniform="gi",
                source="ibjjf",
                footage_type="broadcast_scoreboard",
                gcs_raw_uri="gs://vault/raw/m_raw_only.mp4",
                title_raw="Alice Silva vs Bea Souza",
            )
        )
        store.upsert_match(
            MatchRecord(
                match_id="m_segmented",
                video_id="vid_1",
                url="https://youtube.com/watch?v=vid_1",
                athlete_a="Carlos Lima",
                athlete_b="Diego Costa",
                event_name="Pans 2025",
                belt="purple",
                uniform="nogi",
                source="flograppling",
                footage_type="matside_raw",
                gcs_raw_uri="gs://vault/raw/m_segmented.mp4",
                title_raw="Carlos Lima vs Diego Costa",
            )
        )
        store.update_match_segmentation(
            "m_segmented",
            active_bout_start_sec=12.5,
            active_bout_end_sec=310.0,
            crop_box_json='{"x":0,"y":0,"w":1280,"h":720}',
            gcs_segmented_uri="gs://vault/seg/m_segmented.mp4",
        )
        store.upsert_match(
            MatchRecord(
                match_id="m_no_gcs",
                video_id="vid_1",
                url="https://youtube.com/watch?v=vid_1",
                athlete_a="Eva Mendes",
                athlete_b="Fernanda Luz",
                event_name="Euros 2025",
                belt="blue",
                uniform="gi",
                source="ibjjf",
                footage_type="broadcast_scoreboard",
                gcs_raw_uri="",
                title_raw="Eva Mendes vs Fernanda Luz",
            )
        )
        store.upsert_ocr_label(
            "m_segmented",
            labeler_id="ocr_v1",
            winner="A",
            method="points",
            event_count=4,
            payload_json='{"events": 4}',
        )
        store.upsert_annotation(
            MatchAnnotationBundle(
                match_id="m_segmented",
                summary="Clean guard pass sequence into mount.",
                ocr_agreement_score=0.95,
            ),
            gcs_uri="gs://vault/ann/m_segmented.json",
        )


def test_encyclopedia_store_unsegmented_metadata_and_admin_list(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.sqlite"
    _seed_store(db_path)

    with EncyclopediaStore(db_path) as store:
        unsegmented = store.list_unsegmented_matches(limit=10)
        assert [m.match_id for m in unsegmented] == ["m_raw_only"]

        # Update all metadata fields on a match with an existing annotation
        updated = store.update_match_metadata(
            "m_segmented",
            belt="brown",
            uniform="gi",
            tags="berimbolo,lapel",
            notes="Verified start and crop",
            active_bout_start_sec=15.0,
            active_bout_end_sec=305.0,
            crop_box_json='{"x":10,"y":20,"w":1200,"h":700}',
        )
        assert updated is not None
        assert updated.belt == "brown"
        assert updated.uniform == "gi"
        assert updated.tags == "berimbolo,lapel"
        assert updated.notes == "Verified start and crop"
        assert updated.active_bout_start_sec == 15.0
        assert updated.active_bout_end_sec == 305.0
        assert updated.crop_box_json == '{"x":10,"y":20,"w":1200,"h":700}'

        # No-op metadata update returns current record; missing match returns None
        noop = store.update_match_metadata("m_raw_only")
        assert noop is not None and noop.match_id == "m_raw_only"
        assert store.update_match_metadata("missing_id", notes="x") is None

        # admin_list_matches filter combinations
        all_items = store.admin_list_matches(limit=10)
        assert len(all_items) == 3

        gcs_items = store.admin_list_matches(gcs_only=True, limit=10)
        assert {item["match_id"] for item in gcs_items} == {"m_raw_only", "m_segmented"}

        seg_items = store.admin_list_matches(segmented_only=True, limit=10)
        assert [item["match_id"] for item in seg_items] == ["m_segmented"]
        assert seg_items[0]["has_ocr"] is True
        assert seg_items[0]["ocr_winner"] == "A"
        assert seg_items[0]["ocr_method"] == "points"
        assert seg_items[0]["ocr_events"] == 4
        assert seg_items[0]["has_annotation"] is True
        assert seg_items[0]["annotation_summary"] == "Clean guard pass sequence into mount."

        ann_items = store.admin_list_matches(annotated_only=True, limit=10)
        assert [item["match_id"] for item in ann_items] == ["m_segmented"]

        # Limit break path
        limited = store.admin_list_matches(limit=1)
        assert len(limited) == 1

        # Corrupt annotation payload_json gracefully yields empty summary
        store._conn.execute(
            "UPDATE annotations SET payload_json = ? WHERE match_id = ?",
            ("{bad-json", "m_segmented"),
        )
        store.commit()
        corrupt_items = store.admin_list_matches(annotated_only=True, limit=5)
        assert corrupt_items[0]["annotation_summary"] == ""


def test_admin_encyclopedia_api_endpoints(tmp_path: Path) -> None:
    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        allowlist_emails="admin@example.com",
        session_secret="enc-api-test-secret",
        runtime_dir=tmp_path / "rt",
        gcs_bucket="",
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    admin_tok = auth_mod.create_session_token("admin@example.com", "Admin", cfg)
    member_tok = auth_mod.create_session_token("member@example.com", "Member", cfg)
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
    member_hdr = {"Authorization": f"Bearer {member_tok}"}

    # Non-admin receives 403 on all encyclopedia admin routes
    assert client.get("/api/admin/encyclopedia/stats", headers=member_hdr).status_code == 403
    assert client.get("/api/admin/encyclopedia/matches", headers=member_hdr).status_code == 403
    assert (
        client.patch(
            "/api/admin/encyclopedia/matches/m_raw_only",
            headers=member_hdr,
            json={"notes": "blocked"},
        ).status_code
        == 403
    )

    # Before catalog.sqlite exists
    stats_empty = client.get("/api/admin/encyclopedia/stats", headers=admin_hdr)
    assert stats_empty.status_code == 200
    assert stats_empty.json() == {"available": False, "total_videos": 0, "total_matches": 0}

    list_empty = client.get("/api/admin/encyclopedia/matches", headers=admin_hdr)
    assert list_empty.status_code == 200
    assert list_empty.json() == {"items": [], "count": 0}

    patch_no_db = client.patch(
        "/api/admin/encyclopedia/matches/m_raw_only",
        headers=admin_hdr,
        json={"notes": "no db"},
    )
    assert patch_no_db.status_code == 404

    # Seed catalog.sqlite inside runtime_dir/encyclopedia/catalog.sqlite
    db_path = cfg.runtime_dir / "encyclopedia" / "catalog.sqlite"
    _seed_store(db_path)

    stats_ok = client.get("/api/admin/encyclopedia/stats", headers=admin_hdr)
    assert stats_ok.status_code == 200
    stats_body = stats_ok.json()
    assert stats_body["available"] is True
    assert stats_body["total_matches"] == 3

    list_ok = client.get(
        "/api/admin/encyclopedia/matches",
        headers=admin_hdr,
        params={"segmented_only": "true", "annotated_only": "true", "limit": 20},
    )
    assert list_ok.status_code == 200
    assert list_ok.json()["count"] == 1
    assert list_ok.json()["items"][0]["match_id"] == "m_segmented"

    patch_ok = client.patch(
        "/api/admin/encyclopedia/matches/m_raw_only",
        headers=admin_hdr,
        json={
            "belt": "black",
            "uniform": "gi",
            "tags": "finals,guard_pull",
            "notes": "Admin curated",
            "active_bout_start_sec": 5.0,
            "active_bout_end_sec": 295.0,
            "crop_box_json": '{"x":0,"y":0,"w":1920,"h":1080}',
        },
    )
    assert patch_ok.status_code == 200
    patched = patch_ok.json()
    assert patched["match_id"] == "m_raw_only"
    assert patched["tags"] == "finals,guard_pull"
    assert patched["notes"] == "Admin curated"

    patch_missing = client.patch(
        "/api/admin/encyclopedia/matches/does_not_exist",
        headers=admin_hdr,
        json={"notes": "missing"},
    )
    assert patch_missing.status_code == 404


def test_cli_encyclopedia_segment_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "catalog.sqlite"
    out_path = tmp_path / "segment_report.json"
    _seed_store(db_path)

    monkeypatch.setenv("ROLLMETRICS_RUNTIME_DIR", str(tmp_path / "rt"))

    captured: dict[str, Any] = {}

    def _fake_segment_cohort_parallel(
        cohort: list[MatchRecord],
        *,
        db_path: Path,
        vault: Any,
        scratch_root: Path,
        workers: int,
        backup_every: int,
    ) -> list[dict[str, Any]]:
        captured["cohort_ids"] = [m.match_id for m in cohort]
        captured["workers"] = workers
        captured["backup_every"] = backup_every
        captured["bucket"] = vault.bucket
        return [
            {"match_id": "m_raw_only", "status": "ok"},
            {"match_id": "m_err", "status": "error"},
        ]

    backed_up: list[Path] = []

    def _fake_backup_catalog(self: Any, path: Path) -> str:
        backed_up.append(path)
        return "gs://test-vault/catalog.sqlite"

    monkeypatch.setattr(
        "rollmetrics.encyclopedia.segmenter.segment_cohort_parallel",
        _fake_segment_cohort_parallel,
    )
    monkeypatch.setattr(
        "rollmetrics.encyclopedia.gcs_vault.GCSVault.backup_catalog",
        _fake_backup_catalog,
    )

    rc = cli.main(
        [
            "encyclopedia",
            "segment",
            "--db",
            str(db_path),
            "--bucket",
            "gs://test-vault",
            "--limit",
            "5",
            "--workers",
            "2",
            "--backup-every",
            "10",
            "--backup-catalog",
            "--output",
            str(out_path),
        ]
    )
    assert rc == 0
    assert captured["cohort_ids"] == ["m_raw_only"]
    assert captured["workers"] == 2
    assert captured["backup_every"] == 10
    assert backed_up == [db_path]

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["requested"] == 5
    assert report["processed"] == 2
    assert report["ok_count"] == 1
    assert report["error_count"] == 1
    assert report["stats"]["total_matches"] == 3
