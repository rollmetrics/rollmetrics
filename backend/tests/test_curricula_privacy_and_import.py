"""Tests for bjj-curricula import and strict athlete-only CTA privacy enforcement."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from rollmetrics.auth import require_user
from rollmetrics.config import Settings
from rollmetrics.knowledge.academies import (
    DEFAULT_PUBLIC_ACADEMY_ID,
    can_access_academy,
    resolve_authorized_academy_id,
)
from rollmetrics.knowledge.curricula_importer import (
    import_caio_terra_private,
    import_ibjjf_adult_gi_global,
)
from rollmetrics.knowledge.retriever import KnowledgeRetriever
from rollmetrics.main import create_app


def _make_fake_curricula_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "bjj-curricula"
    # 1. Minimal IBJJF Adult Gi white belt file
    white = {
        "schema_version": "1.0.0",
        "belt": "white",
        "techniques": [
            {
                "technique_id": "sweeps.closed_guard_sweeps.scissor_sweep",
                "name": "Scissor Sweep from Closed Guard",
                "domain_id": "sweeps",
                "position_id": "sweeps.closed_guard_sweeps",
                "category": "sweep",
                "summary": "Classic 2-point scissor sweep breaking posture with collar and sleeve grips.",
                "execution": {
                    "key_grips": [
                        {"target": "cross_collar", "grip_type": "collar_grip", "purpose": "Break posture"}
                    ],
                    "steps": [{"action": "Hip escape and place shin across opponent torso."}],
                },
                "ibjjf_classification": {
                    "points": 2,
                    "scoring_conditions": "Stabilize top mount for 3.0s for 2 points.",
                    "adult_gi_belt_legality": {"white": "legal"},
                },
                "tags": ["closed_guard", "sweep"],
            }
        ],
    }
    white_path = repo / "curricula" / "ibjjf-adult-gi" / "data" / "belts" / "white.json"
    white_path.parent.mkdir(parents=True, exist_ok=True)
    white_path.write_text(json.dumps(white), encoding="utf-8")

    # 2. Minimal Caio Terra Online extracted video JSON
    cta_video = {
        "video_id": "50-50.intro_to_50_50_test",
        "section_slug": "50-50",
        "section_name": "50/50",
        "lesson_title": "50/50 GUARD",
        "video_title": "SECRET CTA 50/50 MICRO DETAIL",
        "page_url": "https://caioterra.com/lesson/50-50/",
        "drive_url": "https://drive.google.com/file/d/test123/view",
        "drive_path": "My Drive/bjj/cta/Curriculum/videos/50-50/intro.mp4",
        "duration_sec": 180.0,
        "summary": "Private CTA 50/50 guard overview for sweeping heavier opponents.",
        "technique_category": "sweep",
        "position_tags": ["fifty_fifty", "sweep"],
        "key_grips": [{"hand": "left_hand", "target": "heel", "grip_type": "c_grip", "detail": "Cup heel."}],
        "hip_and_body_mechanics": ["Rotate hips underneath to lock symmetrical leg entanglement."],
        "caio_micro_details": ["Exclusive CTA detail: bottom player controls the sweep tempo in 50/50."],
        "timestamped_segments": [{"start_sec": 12, "timestamp_label": "00:12-00:45", "title": "Entry"}],
    }
    cta_path = repo / "curricula" / "caio-terra-online" / "data" / "videos" / "50-50" / "intro.json"
    cta_path.parent.mkdir(parents=True, exist_ok=True)
    cta_path.write_text(json.dumps(cta_video), encoding="utf-8")
    return repo


def test_cta_access_strictly_limited_to_athlete(tmp_path: Path) -> None:
    cfg = Settings(
        runtime_dir=tmp_path / "runtime",
        knowledge_dir=tmp_path / "kb",
        owner_email="owner@example.com",
    )
    assert can_access_academy("owner@example.com", "cta", cfg) is True
    assert can_access_academy("other@example.com", "cta", cfg) is False
    assert can_access_academy("", "cta", cfg) is False
    assert can_access_academy("other@example.com", "osjj-roadmap", cfg) is True

    # Even if a spoofed user dict claims academy_id='cta', non-owners are downgraded
    assert resolve_authorized_academy_id({"email": "other@example.com", "academy_id": "cta"}, cfg) == DEFAULT_PUBLIC_ACADEMY_ID
    assert resolve_authorized_academy_id({"email": "owner@example.com", "academy_id": "cta"}, cfg) == "cta"


def test_curricula_import_and_api_isolation(tmp_path: Path) -> None:
    repo = _make_fake_curricula_repo(tmp_path)
    cfg = Settings(
        runtime_dir=tmp_path / "runtime",
        knowledge_dir=tmp_path / "kb",
        owner_email="owner@example.com",
        active_index_version="v-test",
    )

    ibjjf_res = import_ibjjf_adult_gi_global(repo, settings=cfg, version="v-test")
    assert ibjjf_res["imported_count"] == 1
    assert ibjjf_res["academy_id"] == "global"

    cta_res = import_caio_terra_private(repo, settings=cfg)
    assert cta_res["imported_count"] == 1
    assert cta_res["academy_id"] == "cta"

    retriever = KnowledgeRetriever(knowledge_dir=cfg.knowledge_dir, version="v-test", settings=cfg)

    # Non-owner gets global IBJJF curriculum, NEVER private CTA
    pub_recs = retriever.recommend_cta_for_position("closed_guard", "scissor sweep", belt="white", academy_id="osjj-roadmap")
    assert any("Scissor Sweep" in r["title"] for r in pub_recs)
    pub_50 = retriever.recommend_cta_for_position("fifty_fifty", "SECRET CTA", belt="white", academy_id="osjj-roadmap")
    assert not any("cta-online-" in r["doc_id"] for r in pub_50)

    # Owner (cta) gets private CTA video recommendation
    cta_recs = retriever.recommend_cta_for_position("fifty_fifty", "SECRET CTA 50/50", belt="white", academy_id="cta")
    assert any(r["doc_id"] == "cta-online-50-50.intro_to_50_50_test" for r in cta_recs)

    # API-level enforcement: non-owner cannot switch to 'cta' or read CTA curricula
    app = create_app(settings=cfg)
    app.dependency_overrides[require_user] = lambda: {
        "email": "other@example.com",
        "academy_id": "cta",  # even if stale/spoofed
    }
    client = TestClient(app)

    put_resp = client.put("/api/academies/me", json={"academy_id": "cta", "academy_name": "CTA"})
    assert put_resp.status_code == 403

    cur_resp = client.get("/api/knowledge/curricula")
    assert cur_resp.status_code == 200
    body = cur_resp.json()
    assert body["academy_id"] == DEFAULT_PUBLIC_ACADEMY_ID
    assert not any(e["academy_id"] == "cta" for e in body["curricula"])
    assert any("Scissor Sweep" in e["title"] for e in body["curricula"])

    refs_resp = client.get("/api/academies/me/references")
    assert refs_resp.status_code == 200
    assert refs_resp.json()["academy_id"] == DEFAULT_PUBLIC_ACADEMY_ID
    assert refs_resp.json()["count"] == 0

    # Owner (owner@example.com) sees CTA references and curricula
    app.dependency_overrides[require_user] = lambda: {
        "email": "owner@example.com",
        "academy_id": "cta",
    }
    owner_refs = client.get("/api/academies/me/references")
    assert owner_refs.status_code == 200
    assert owner_refs.json()["academy_id"] == "cta"
    assert owner_refs.json()["count"] == 1


def test_cloud_cold_start_hydrates_private_cta_from_gcs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from rollmetrics.knowledge import academies

    # Build a local source academy store first
    repo = _make_fake_curricula_repo(tmp_path)
    src_cfg = Settings(
        runtime_dir=tmp_path / "src_runtime",
        knowledge_dir=tmp_path / "kb",
        owner_email="owner@example.com",
    )
    import_caio_terra_private(repo, settings=src_cfg)
    src_jsonl = (tmp_path / "src_runtime" / "academy_references" / "cta.jsonl").read_bytes()
    src_db = (tmp_path / "src_runtime" / "academy_references" / "cta_index.sqlite").read_bytes()

    def _fake_download(bucket: str, object_name: str, dest: Path, timeout_sec: float = 30.0) -> bool:
        assert bucket == "rollmetrics-media-store"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if object_name.endswith("cta.jsonl"):
            dest.write_bytes(src_jsonl)
            return True
        if object_name.endswith("cta_index.sqlite"):
            dest.write_bytes(src_db)
            return True
        return False

    monkeypatch.setattr(academies, "_gcs_download_file", _fake_download)

    # Fresh empty Cloud Run container runtime_dir
    cloud_cfg = Settings(
        environment="cloud",
        gcs_bucket="rollmetrics-media-store",
        runtime_dir=tmp_path / "empty_cloud_runtime",
        knowledge_dir=tmp_path / "kb",
        owner_email="owner@example.com",
    )
    hits = academies.search_academy_references(cloud_cfg, "cta", "SECRET CTA 50/50", top_k=3)
    assert len(hits) == 1
    assert hits[0].doc_id == "cta-online-50-50.intro_to_50_50_test"
