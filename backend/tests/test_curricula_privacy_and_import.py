"""Tests for bjj-curricula import and strict owner-only CTA privacy enforcement."""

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

TEST_OWNER_EMAIL = "coach@example.com"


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

    # 2. Minimal Private Academy Curriculum extracted video JSON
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
        "key_grips": [
            {"hand": "left_hand", "target": "heel", "grip_type": "c_grip", "detail": "Cup heel."}
        ],
        "hip_and_body_mechanics": ["Rotate hips underneath to lock symmetrical leg entanglement."],
        "caio_micro_details": ["Exclusive CTA detail: bottom player controls the sweep tempo in 50/50."],
        "timestamped_segments": [{"start_sec": 12, "timestamp_label": "00:12-00:45", "title": "Entry"}],
    }
    cta_path = repo / "curricula" / "caio-terra-online" / "data" / "videos" / "50-50" / "intro.json"
    cta_path.parent.mkdir(parents=True, exist_ok=True)
    cta_path.write_text(json.dumps(cta_video), encoding="utf-8")
    return repo


def test_cta_access_strictly_limited_to_owner(tmp_path: Path) -> None:
    cfg = Settings(
        runtime_dir=tmp_path / "runtime",
        knowledge_dir=tmp_path / "kb",
        owner_email=TEST_OWNER_EMAIL,
    )
    assert can_access_academy(TEST_OWNER_EMAIL, "cta", cfg) is True
    assert can_access_academy("other@example.com", "cta", cfg) is False
    assert can_access_academy("", "cta", cfg) is False
    assert can_access_academy("other@example.com", "osjj-roadmap", cfg) is True

    # Even if a spoofed user dict claims academy_id='cta', non-owners are downgraded
    assert (
        resolve_authorized_academy_id({"email": "other@example.com", "academy_id": "cta"}, cfg)
        == DEFAULT_PUBLIC_ACADEMY_ID
    )
    assert resolve_authorized_academy_id({"email": TEST_OWNER_EMAIL, "academy_id": "cta"}, cfg) == "cta"


def test_curricula_import_and_api_isolation(tmp_path: Path) -> None:
    repo = _make_fake_curricula_repo(tmp_path)
    cfg = Settings(
        runtime_dir=tmp_path / "runtime",
        knowledge_dir=tmp_path / "kb",
        owner_email=TEST_OWNER_EMAIL,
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
    pub_recs = retriever.recommend_cta_for_position(
        "closed_guard", "scissor sweep", belt="white", academy_id="osjj-roadmap"
    )
    assert any("Scissor Sweep" in r["title"] for r in pub_recs)
    pub_50 = retriever.recommend_cta_for_position(
        "fifty_fifty", "SECRET CTA", belt="white", academy_id="osjj-roadmap"
    )
    assert not any("cta-online-" in r["doc_id"] for r in pub_50)

    # Owner (cta) gets private CTA video recommendation
    cta_recs = retriever.recommend_cta_for_position(
        "fifty_fifty", "SECRET CTA 50/50", belt="white", academy_id="cta"
    )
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

    prof_resp = client.put("/api/me/profile", json={"academy_id": "cta"})
    assert prof_resp.status_code == 403

    assert isinstance(retriever.cite_ibjjf_rule("mount", top_k=1, fast_local=True), list)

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

    # Owner sees CTA references and curricula
    app.dependency_overrides[require_user] = lambda: {
        "email": TEST_OWNER_EMAIL,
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
        owner_email=TEST_OWNER_EMAIL,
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
        owner_email=TEST_OWNER_EMAIL,
    )
    hits = academies.search_academy_references(cloud_cfg, "cta", "SECRET CTA 50/50", top_k=3)
    assert len(hits) == 1
    assert hits[0].doc_id == "cta-online-50-50.intro_to_50_50_test"


def test_gcs_helpers_cloud_embeddings_and_belt_floors(tmp_path: Path, monkeypatch) -> None:
    import httpx
    import numpy as np
    from rollmetrics.knowledge import academies

    # 1. Empty build_academy_sqlite_index + stale db unlink
    cfg = Settings(
        environment="cloud",
        gcs_bucket="rollmetrics-media-store",
        gemini_api_key="test-key",
        runtime_dir=tmp_path / "rt_gcs",
        knowledge_dir=tmp_path / "kb_gcs",
        owner_email="",
        allowlist_emails=f"{TEST_OWNER_EMAIL},second@example.com",
    )
    assert can_access_academy(TEST_OWNER_EMAIL, "cta", cfg) is True
    academies._HYDRATED_KEYS.add(f"{cfg.runtime_dir}:empty-acad")
    stale_db = academies._academy_index_db_path(cfg, "empty-acad")
    stale_db.parent.mkdir(parents=True, exist_ok=True)
    stale_db.write_bytes(b"stale")
    res_empty = academies.build_academy_sqlite_index(cfg, "empty-acad")
    assert res_empty["doc_count"] == 0 and not stale_db.exists()

    # 2. _gcs_download_file and push_academy_to_gcs HTTP paths
    monkeypatch.setattr(academies, "_get_gcs_bearer_token", lambda: None)
    assert academies._gcs_download_file("b", "o", tmp_path / "x") is False
    assert academies.push_academy_to_gcs(cfg, "cta") == {"jsonl": False, "sqlite": False}

    monkeypatch.setattr(academies, "_get_gcs_bearer_token", lambda: "tok-123")

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes = b"payload") -> None:
            self.status_code = status_code
            self.content = content

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResp(200, b"downloaded-bytes"))
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp(200, b"ok"))
    dl_dest = tmp_path / "dl" / "file.bin"
    assert academies._gcs_download_file("rollmetrics-media-store", "obj.bin", dl_dest) is True
    assert dl_dest.read_bytes() == b"downloaded-bytes"
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResp(404, b""))
    assert academies._gcs_download_file("rollmetrics-media-store", "missing.bin", dl_dest) is False

    # 3. Cloud add_academy_reference triggers push_academy_to_gcs + cloud embedding search
    academies._HYDRATED_KEYS.add(f"{cfg.runtime_dir}:cta")
    academies.add_academy_reference(
        cfg,
        "cta",
        title="Cloud Synced Note",
        text="Collar drag to single leg finish.",
        position="takedowns",
    )
    unit_vec = np.zeros(768, dtype=np.float32)
    unit_vec[0] = 1.0
    monkeypatch.setattr(
        academies, "compute_cloud_embeddings", lambda texts, **kw: [unit_vec for _ in texts]
    )
    idx_res = academies.build_academy_sqlite_index(cfg, "cta", embed_cloud=True)
    assert idx_res["embedding_backend"] == "gemini-embedding-2"
    push_res = academies.push_academy_to_gcs(cfg, "cta")
    assert push_res == {"jsonl": True, "sqlite": True}

    hits = academies.search_academy_references(cfg, "cta", "collar drag", top_k=3, position="takedowns")
    assert len(hits) == 1
    assert academies.search_academy_references(cfg, "cta", "collar drag", top_k=3, position="mount") == []

    # Cloud embedding error fallback in build_academy_sqlite_index
    def _boom(*a, **kw):
        raise RuntimeError("embed error")

    monkeypatch.setattr(academies, "compute_cloud_embeddings", _boom)
    fb_res = academies.build_academy_sqlite_index(cfg, "cta", embed_cloud=True)
    assert fb_res["embedding_backend"] == "local-ngram-768"

    # 4. Importer missing-dir errors + wristlock/kneebar belt floor mapping
    import pytest as _pytest

    with _pytest.raises(FileNotFoundError):
        import_ibjjf_adult_gi_global(tmp_path / "missing_repo", settings=cfg)
    with _pytest.raises(FileNotFoundError):
        import_caio_terra_private(tmp_path / "missing_repo", settings=cfg)

    repo2 = _make_fake_curricula_repo(tmp_path / "r2")
    vid_dir = repo2 / "curricula" / "caio-terra-online" / "data" / "videos" / "50-50"
    (vid_dir / "wrist.json").write_text(
        json.dumps(
            {
                "video_id": "50-50.wristlock_trap",
                "section_name": "CustomPos",
                "video_title": "Wristlock",
                "summary": "Wrist compression",
            }
        ),
        encoding="utf-8",
    )
    (vid_dir / "knee.json").write_text(
        json.dumps(
            {
                "video_id": "50-50.kneebar_entry",
                "section_name": "50/50",
                "video_title": "Kneebar",
                "summary": "Straight kneebar",
                "verbatim_transcript": [{"timestamp_label": "00:05", "text": "Pin the hip."}],
            }
        ),
        encoding="utf-8",
    )
    imp2 = import_caio_terra_private(repo2, settings=cfg, embed_cloud=False, push_gcs=True)
    assert imp2["imported_count"] == 3
    refs2 = {d.doc_id: d for d in academies.list_academy_references(cfg, "cta")}
    assert refs2["cta-online-50-50.wristlock_trap"].metadata["min_belt"] == "blue"
    assert refs2["cta-online-50-50.kneebar_entry"].metadata["min_belt"] == "brown"


def test_stabilization_verifier_coverage(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    from google import genai
    from PIL import Image
    from rollmetrics.evals.scoreboard_bench import stabilization_verifier as sv
    from rollmetrics.rules.schema import (
        AgeDivision,
        AthleteId,
        BeltRank,
        EventKind,
        MatchDivisionConfig,
        RawObservedEvent,
        UniformType,
    )

    div = MatchDivisionConfig(uniform=UniformType.GI, belt=BeltRank.BLUE, age_division=AgeDivision.ADULT)
    fake_mp4 = tmp_path / "bout.mp4"
    fake_mp4.write_bytes(b"fake")

    # 1. Missing ffmpeg returns None -> verify_event_6s_zoom fallback
    monkeypatch.setattr(sv, "_find_binary", lambda name: None)
    assert sv.extract_6s_zoom_sheet(fake_mp4, center_sec=5.0) is None
    ev_mount = RawObservedEvent(
        timestamp_sec=10.0, actor=AthleteId.ATHLETE_A, kind=EventKind.MOUNT, hold_duration_sec=3.5
    )
    fb = sv.verify_event_6s_zoom(ev_mount, video_path=fake_mp4, division=div)
    assert fb.reason == "sheet_unavailable_fallback"

    # 2. extract_6s_zoom_sheet with <4 frames vs >=4 frames
    monkeypatch.setattr(sv, "_find_binary", lambda name: "/usr/bin/true")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: None)
    assert sv.extract_6s_zoom_sheet(fake_mp4, center_sec=5.0) is None

    def _fake_ffmpeg_frames(cmd, **kw):
        out_pattern = Path(cmd[-1])
        for idx in range(1, 7):
            im = Image.new("RGB", (64, 36), (20 * idx, 30, 40))
            im.save(out_pattern.parent / f"z_{idx:02d}.jpg", format="JPEG")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg_frames)
    sheet = sv.extract_6s_zoom_sheet(fake_mp4, center_sec=5.0)
    assert sheet is not None and len(sheet) > 500

    # 3. verify_event_6s_zoom + apply_6s_zoom_verification across confirm, downgrade+swap, reject, and error
    responses = iter(
        [
            '{"verdict": "confirm_points", "consecutive_controlled_frames": 3, "actor_matches_proposal": false, "reason": "brief"}',
            '{"verdict": "reject_scramble", "consecutive_controlled_frames": 0, "actor_matches_proposal": true, "reason": "scramble"}',
            '{"verdict": "unknown_val", "consecutive_controlled_frames": 8, "actor_matches_proposal": true, "reason": "solid"}',
        ]
    )

    class _FakeUsage:
        total_input_tokens = 100
        total_output_tokens = 25

    class _FakeResp:
        def __init__(self, txt: str) -> None:
            self.output_text = txt
            self.usage = _FakeUsage()

    class _FakeInteractions:
        def create(self, **kw):
            nxt = next(responses)
            if nxt == "BOOM":
                raise RuntimeError("verifier boom")
            return _FakeResp(nxt)

    class _FakeClient:
        def __init__(self, **kw) -> None:
            self.interactions = _FakeInteractions()

    monkeypatch.setattr(genai, "Client", _FakeClient)
    cfg = Settings(gemini_api_key="test-key", runtime_dir=tmp_path / "rt_sv")
    events = [
        RawObservedEvent(timestamp_sec=2.0, actor=AthleteId.ATHLETE_A, kind=EventKind.ADVANTAGE),
        RawObservedEvent(
            timestamp_sec=10.0, actor=AthleteId.ATHLETE_A, kind=EventKind.MOUNT, hold_duration_sec=3.5
        ),
        RawObservedEvent(
            timestamp_sec=12.0, actor=AthleteId.ATHLETE_A, kind=EventKind.MOUNT, hold_duration_sec=3.5
        ),  # deduped
        RawObservedEvent(
            timestamp_sec=25.0, actor=AthleteId.ATHLETE_B, kind=EventKind.SWEEP, hold_duration_sec=3.5
        ),
        RawObservedEvent(
            timestamp_sec=40.0,
            actor=AthleteId.ATHLETE_A,
            kind=EventKind.BACK_CONTROL,
            hold_duration_sec=3.5,
        ),
        RawObservedEvent(
            timestamp_sec=55.0, actor=AthleteId.ATHLETE_A, kind=EventKind.GUARD_PASS, hold_duration_sec=3.5
        ),
    ]
    responses = iter(
        [
            '{"verdict": "confirm_points", "consecutive_controlled_frames": 3, "actor_matches_proposal": false, "reason": "brief"}',
            '{"verdict": "reject_scramble", "consecutive_controlled_frames": 0, "actor_matches_proposal": true, "reason": "scramble"}',
            '{"verdict": "unknown_val", "consecutive_controlled_frames": 8, "actor_matches_proposal": true, "reason": "solid"}',
            "BOOM",
        ]
    )
    verified, stats = sv.apply_6s_zoom_verification(events, video_path=fake_mp4, division=div, settings=cfg)
    assert stats["after_dedupe"] == 5
    assert stats["downgraded_to_advantage"] == 1
    assert stats["swapped_actor"] == 1
    assert stats["rejected_scrambles"] == 1
    assert stats["confirmed_points"] == 1
    assert len(verified) == 4

    # 4. Structured IBJJF 4-point geometry downgrades (3/4 mount ankle pinch & Rule 2.5 single-hook/over-shoulder back)
    responses = iter(
        [
            (
                '{"verdict": "confirm_points", "consecutive_controlled_frames": 8, "actor_matches_proposal": true, '
                '"straddles_both_sides_of_torso": true, "ankle_trapped_in_half_guard": true, "reason": "3/4 mount"}'
            ),
            (
                '{"verdict": "confirm_points", "consecutive_controlled_frames": 8, "actor_matches_proposal": true, '
                '"both_hooks_inside_inner_thighs": false, "body_triangle_or_over_shoulder": true, "reason": "over-shoulder"}'
            ),
        ]
    )
    res_3q_mount = sv.verify_event_6s_zoom(
        RawObservedEvent(
            timestamp_sec=10.0, actor=AthleteId.ATHLETE_A, kind=EventKind.MOUNT, hold_duration_sec=4.0
        ),
        video_path=fake_mp4,
        division=div,
        settings=cfg,
    )
    assert res_3q_mount.verdict == "downgrade_advantage"
    assert res_3q_mount.stabilized_full_3s is False
    assert res_3q_mount.ankle_trapped_in_half_guard is True

    res_single_hook = sv.verify_event_6s_zoom(
        RawObservedEvent(
            timestamp_sec=40.0,
            actor=AthleteId.ATHLETE_A,
            kind=EventKind.BACK_CONTROL,
            hold_duration_sec=4.0,
        ),
        video_path=fake_mp4,
        division=div,
        settings=cfg,
    )
    assert res_single_hook.verdict == "downgrade_advantage"
    assert res_single_hook.stabilized_full_3s is False
    assert res_single_hook.both_hooks_inside_inner_thighs is False
    assert res_single_hook.body_triangle_or_over_shoulder is True


def test_cta_video_signing_and_private_range_proxy(tmp_path: Path, monkeypatch) -> None:
    import httpx
    import pytest as _pytest
    from rollmetrics import main as main_mod
    from rollmetrics.auth import create_session_token
    from rollmetrics.knowledge.academies import sign_cta_video_path, verify_cta_video_signature

    with _pytest.raises(ValueError):
        sign_cta_video_path("50-50", "intro.mp4", "")

    sig = sign_cta_video_path("50-50", "intro_to_50_50_f5baccf8.mp4", "top-secret-hmac")
    assert len(sig) == 64
    assert (
        verify_cta_video_signature("50-50", "intro_to_50_50_f5baccf8.mp4", sig, "top-secret-hmac") is True
    )
    assert (
        verify_cta_video_signature("50-50", "intro_to_50_50_f5baccf8.mp4", "bad", "top-secret-hmac")
        is False
    )
    assert verify_cta_video_signature("50-50", "intro_to_50_50_f5baccf8.mp4", sig, "") is False

    local_dir = tmp_path / "local_cta"
    (local_dir / "videos" / "50-50").mkdir(parents=True)
    (local_dir / "videos" / "50-50" / "local_clip.mp4").write_bytes(b"0123456789ABCDEF" * 64)

    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        owner_email=TEST_OWNER_EMAIL,
        session_secret="top-secret-hmac",
        cta_gcs_bucket="private-curriculum-bucket",
        local_video_dir=str(local_dir),
        runtime_dir=tmp_path / "rt_vid",
        knowledge_dir=tmp_path / "kb_vid",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Invalid filenames rejected (400)
    assert client.get("/api/academies/cta/videos/50-50/not_mp4.txt").status_code == 400
    assert client.get("/api/academies/cta/videos/50..50/clip.mp4").status_code == 400

    # 2. Unauthenticated without sig rejected (401)
    assert client.get("/api/academies/cta/videos/50-50/intro_to_50_50_f5baccf8.mp4").status_code == 401

    # 3. Non-owner authenticated session without sig rejected (403)
    other_tok = create_session_token("other@example.com", "Other", cfg)
    r_other = client.get(
        "/api/academies/cta/videos/50-50/intro_to_50_50_f5baccf8.mp4",
        headers={"Authorization": f"Bearer {other_tok}"},
    )
    assert r_other.status_code == 403

    # 4. Local file range stream with valid HMAC sig (no Bearer token needed)
    local_sig = sign_cta_video_path("50-50", "local_clip.mp4", "top-secret-hmac")
    r_local = client.get(
        f"/api/academies/cta/videos/50-50/local_clip.mp4?sig={local_sig}",
        headers={"Range": "bytes=0-31"},
    )
    assert r_local.status_code == 206
    assert len(r_local.content) == 32
    assert r_local.headers.get("cross-origin-resource-policy") == "cross-origin"

    # 5. GCS proxy HEAD and GET 206 for owner session and HMAC sig
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "gcs-tok")

    class _FakeResp:
        def __init__(self, status_code: int, headers: dict[str, str], content: bytes = b"") -> None:
            self.status_code = status_code
            self.headers = headers
            self.content = content

    class _FakeAsyncClient:
        def __init__(self, *a, **kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a) -> None:
            return None

        async def head(self, url: str, headers=None):
            assert (
                "storage.googleapis.com/private-curriculum-bucket/curriculum/videos/50-50/intro_to_50_50_f5baccf8.mp4"
                in url
            )
            return _FakeResp(200, {"content-length": "1048576"})

        async def get(self, url: str, headers=None):
            assert (
                "storage.googleapis.com/private-curriculum-bucket/curriculum/videos/50-50/intro_to_50_50_f5baccf8.mp4"
                in url
            )
            return _FakeResp(206, {"content-range": "bytes 0-69/1048576"}, b"MP4DATA" * 10)

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    r_head = client.head(f"/api/academies/cta/videos/50-50/intro_to_50_50_f5baccf8.mp4?sig={sig}")
    assert r_head.status_code == 200
    assert r_head.headers.get("accept-ranges") == "bytes"
    assert r_head.headers.get("cross-origin-resource-policy") == "cross-origin"

    owner_tok = create_session_token(TEST_OWNER_EMAIL, "Owner", cfg)
    r_owner = client.get(
        "/api/academies/cta/videos/50-50/intro_to_50_50_f5baccf8.mp4",
        headers={"Authorization": f"Bearer {owner_tok}", "Range": "bytes=0-69"},
    )
    assert r_owner.status_code == 206
    assert r_owner.headers.get("content-range") == "bytes 0-69/1048576"
    assert r_owner.headers.get("cross-origin-resource-policy") == "cross-origin"


def test_cta_library_video_stream_proxy_security_and_gcs_range(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import httpx
    from fastapi.testclient import TestClient
    from rollmetrics import main as main_mod
    from rollmetrics.auth import create_session_token
    from rollmetrics.config import Settings
    from rollmetrics.knowledge.academies import sign_cta_library_path, verify_cta_library_signature
    from rollmetrics.main import create_app

    sig = sign_cta_library_path("aoki-lock", "aoki_lock_1c24e4ba.mp4", "top-secret-hmac")
    assert verify_cta_library_signature("aoki-lock", "aoki_lock_1c24e4ba.mp4", sig, "top-secret-hmac")
    assert not verify_cta_library_signature("aoki-lock", "aoki_lock_1c24e4ba.mp4", "bad", "top-secret-hmac")

    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        owner_email=TEST_OWNER_EMAIL,
        session_secret="top-secret-hmac",
        cta_gcs_bucket="private-curriculum-bucket",
        runtime_dir=tmp_path / "rt_lib",
        knowledge_dir=tmp_path / "kb_lib",
    )
    client = TestClient(create_app(cfg))

    assert client.get("/api/academies/cta/library/aoki-lock/not_mp4.txt").status_code == 400
    assert client.get("/api/academies/cta/library/aoki..lock/clip.mp4").status_code == 400
    assert client.get("/api/academies/cta/library/aoki-lock/aoki_lock_1c24e4ba.mp4").status_code == 401

    other_tok = create_session_token("other@example.com", "Other", cfg)
    assert (
        client.get(
            "/api/academies/cta/library/aoki-lock/aoki_lock_1c24e4ba.mp4",
            headers={"Authorization": f"Bearer {other_tok}"},
        ).status_code
        == 403
    )

    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "gcs-tok")

    class _FakeResp:
        def __init__(self, status_code: int, headers: dict[str, str], content: bytes = b"") -> None:
            self.status_code = status_code
            self.headers = headers
            self.content = content

    class _FakeAsyncClient:
        def __init__(self, *a, **kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a) -> None:
            return None

        async def head(self, url: str, headers=None):
            assert (
                "storage.googleapis.com/private-curriculum-bucket/library/videos/aoki-lock/aoki_lock_1c24e4ba.mp4"
                in url
            )
            return _FakeResp(200, {"content-length": "2048000"})

        async def get(self, url: str, headers=None):
            assert (
                "storage.googleapis.com/private-curriculum-bucket/library/videos/aoki-lock/aoki_lock_1c24e4ba.mp4"
                in url
            )
            return _FakeResp(206, {"content-range": "bytes 0-69/2048000"}, b"MP4DATA" * 10)

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    r_head = client.head(f"/api/academies/cta/library/aoki-lock/aoki_lock_1c24e4ba.mp4?sig={sig}")
    assert r_head.status_code == 200
    assert r_head.headers.get("cross-origin-resource-policy") == "cross-origin"

    owner_tok = create_session_token(TEST_OWNER_EMAIL, "Owner", cfg)
    r_owner = client.get(
        "/api/academies/cta/library/aoki-lock/aoki_lock_1c24e4ba.mp4",
        headers={"Authorization": f"Bearer {owner_tok}", "Range": "bytes=0-69"},
    )
    assert r_owner.status_code == 206
    assert r_owner.headers.get("content-range") == "bytes 0-69/2048000"


def test_academy_ram_cache_invalidation_and_single_query_embedding(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import numpy as np
    from rollmetrics.knowledge import academies, indexer
    from rollmetrics.knowledge import retriever as retriever_mod

    # Local dev bypass coverage when owner_email is unset
    bypass_cfg = Settings(
        environment="test",
        allow_local_dev_bypass=True,
        owner_email="",
        allowlist_emails="",
        runtime_dir=tmp_path / "rt_bypass",
        knowledge_dir=tmp_path / "kb_bypass",
    )
    assert can_access_academy("", "cta", bypass_cfg) is True
    assert resolve_authorized_academy_id({"auth_mode": "local_bypass"}, bypass_cfg) == "cta"

    repo = _make_fake_curricula_repo(tmp_path / "repo_perf")
    cfg = Settings(
        environment="test",
        gemini_api_key="test-embed-key",
        embedding_model="gemini-embedding-2-preview",
        owner_email=TEST_OWNER_EMAIL,
        runtime_dir=tmp_path / "rt_perf",
        knowledge_dir=tmp_path / "kb_perf",
        active_index_version="v-perf",
    )

    def _build_deterministic_vecs(texts: list[str], **_kw):
        out = []
        for idx, txt in enumerate(texts):
            v = np.zeros(768, dtype=np.float32)
            v[idx % 768] = 1.0
            if "50/50" in txt or "fifty" in txt.lower():
                v[0] = 1.0
            norm = float(np.linalg.norm(v)) or 1.0
            out.append(v / norm)
        return out

    monkeypatch.setenv("GEMINI_API_KEY", "test-embed-key")
    monkeypatch.setattr(indexer, "compute_cloud_embeddings", _build_deterministic_vecs)
    monkeypatch.setattr(academies, "compute_cloud_embeddings", _build_deterministic_vecs)
    monkeypatch.setattr(retriever_mod, "compute_cloud_embeddings", _build_deterministic_vecs)

    import_ibjjf_adult_gi_global(repo, settings=cfg, version="v-perf", embed_cloud=True)
    import_caio_terra_private(repo, settings=cfg, embed_cloud=True)

    db_path = academies._academy_index_db_path(cfg, "cta")
    db_stat = db_path.stat()
    expected_key = f"{db_path}:cta:{db_stat.st_mtime_ns}:{db_stat.st_size}"
    assert not any(k.startswith(f"{db_path}:") for k in academies._ACADEMY_SQL_CACHE)

    # 1. Single-embedding pass-through + RAM matrix cache load
    embed_calls: list[list[str]] = []

    def _spy_embed(texts: list[str], **_kw):
        embed_calls.append(list(texts))
        return _build_deterministic_vecs(texts)

    monkeypatch.setattr(academies, "compute_cloud_embeddings", _spy_embed)
    monkeypatch.setattr(retriever_mod, "compute_cloud_embeddings", _spy_embed)
    academies._CLOUD_QUERY_EMBED_CACHE.clear()
    academies._CLOUD_QUERY_EMBED_FN_TAGS.clear()

    retriever = KnowledgeRetriever(knowledge_dir=cfg.knowledge_dir, version="v-perf", settings=cfg)
    hits_first = retriever.search("SECRET CTA 50/50", corpus="all", top_k=5, academy_id="cta")
    assert any(h.doc_id == "cta-online-50-50.intro_to_50_50_test" for h in hits_first)
    # Must call cloud embedding ONCE across both global retriever and private CTA search
    assert len(embed_calls) == 1
    assert (cfg.embedding_model, "SECRET CTA 50/50") in academies._CLOUD_QUERY_EMBED_CACHE

    # Verify RAM matrix cache entry structure and contiguous float32 matrices
    assert expected_key in academies._ACADEMY_SQL_CACHE
    cached_entry = academies._ACADEMY_SQL_CACHE[expected_key]
    assert cached_entry["backend"] == "gemini-embedding-2"
    assert len(cached_entry["rows"]) == 1
    row0 = cached_entry["rows"][0]
    assert row0["title_low"] == row0["title"].lower()
    assert isinstance(row0["metadata"], dict)
    assert len(row0["text"]) <= 2400
    assert cached_entry["primary_matrix"].shape == (1, 768)
    assert cached_entry["primary_matrix"].dtype == np.float32
    assert cached_entry["primary_matrix"].flags["C_CONTIGUOUS"]
    assert cached_entry["local_matrix"].shape == (1, 768)
    assert cached_entry["local_matrix"].dtype == np.float32
    assert cached_entry["local_matrix"].flags["C_CONTIGUOUS"]

    # 2. Warm repeat query hits both _CLOUD_QUERY_EMBED_CACHE and _ACADEMY_SQL_CACHE (0 cloud calls, 0 json.loads)
    orig_json_loads = academies.json.loads
    monkeypatch.setattr(
        academies.json,
        "loads",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("json.loads must not run on RAM cache hit")
        ),
    )
    hits_warm = retriever.search("SECRET CTA 50/50", corpus="all", top_k=5, academy_id="cta")
    assert [h.doc_id for h in hits_warm] == [h.doc_id for h in hits_first]
    assert len(embed_calls) == 1

    # Direct search_academy_references also hits shared _CLOUD_QUERY_EMBED_CACHE without extra cloud calls
    direct_warm = academies.search_academy_references(cfg, "cta", "SECRET CTA 50/50", top_k=3)
    assert len(direct_warm) == 1
    assert len(embed_calls) == 1

    # Direct search_academy_references on a fresh query computes once and caches it
    direct_new = academies.search_academy_references(cfg, "cta", "symmetrical leg entanglement", top_k=3)
    assert len(direct_new) == 1
    assert len(embed_calls) == 2
    academies.search_academy_references(cfg, "cta", "symmetrical leg entanglement", top_k=3)
    assert len(embed_calls) == 2

    # fast_local=True forwarded from recommend_cta_for_position skips cloud embeddings entirely
    local_recs = retriever.recommend_cta_for_position(
        "fifty_fifty",
        "brand new offline situation cue",
        belt="white",
        academy_id="cta",
        fast_local=True,
    )
    assert len(local_recs) >= 1
    assert len(embed_calls) == 2

    # Cross-academy isolation check while CTA RAM cache is warm
    other_hits = retriever.search("SECRET CTA 50/50", corpus="all", top_k=5, academy_id="osjj-roadmap")
    assert all(h.academy_id != "cta" for h in other_hits)

    monkeypatch.setattr(academies.json, "loads", orig_json_loads)

    # 3. Cache invalidation on add_academy_reference and build_academy_sqlite_index
    added_doc = academies.add_academy_reference(
        cfg,
        "cta",
        title="CTA Collar Sleeve Tripod Sweep",
        text="Step on hip, hook far ankle, pull sleeve overhead to finish tripod sweep.",
        position="open_guard",
    )
    assert not any(k.startswith(f"{db_path}:cta:") for k in academies._ACADEMY_SQL_CACHE)

    academies.build_academy_sqlite_index(cfg, "cta", embed_cloud=True)
    assert not any(k.startswith(f"{db_path}:cta:") for k in academies._ACADEMY_SQL_CACHE)

    rebuilt_hits = academies.search_academy_references(cfg, "cta", "Tripod Sweep", top_k=5, fast_local=True)
    assert any(h.doc_id == added_doc.doc_id for h in rebuilt_hits)
    new_stat = db_path.stat()
    new_key = f"{db_path}:cta:{new_stat.st_mtime_ns}:{new_stat.st_size}"
    assert new_key in academies._ACADEMY_SQL_CACHE
    assert len(academies._ACADEMY_SQL_CACHE[new_key]["rows"]) == 2

    # 4. Bounded LRU eviction at max 256 entries + function-tag fallback safety
    for idx in range(262):
        retriever._embed_query(f"lru-query-{idx}")
    assert len(academies._CLOUD_QUERY_EMBED_CACHE) == 256
    assert (cfg.embedding_model, "lru-query-0") not in academies._CLOUD_QUERY_EMBED_CACHE
    assert (cfg.embedding_model, "lru-query-261") in academies._CLOUD_QUERY_EMBED_CACHE

    monkeypatch.setattr(
        retriever_mod,
        "compute_cloud_embeddings",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cloud unavailable")),
    )
    fb_vec, fb_used = retriever._embed_query("lru-query-261")
    assert fb_used is False and fb_vec.shape == (768,)


def test_matches_curriculum_linking_ibjjf_text_vs_private_cta_video(tmp_path: Path) -> None:
    """Regression test: open-source users get text IBJJF Gi curriculum (no 2:02 CTA links), owner on CTA gets private CTA video."""
    from rollmetrics.knowledge.academies import add_academy_reference, default_academy_for_email

    repo = _make_fake_curricula_repo(tmp_path)
    # Add filename to fake CTA video so video_stream_path (/api/academies/cta/videos/...) is populated
    cta_json = repo / "curricula" / "caio-terra-online" / "data" / "videos" / "50-50" / "intro.json"
    cta_payload = json.loads(cta_json.read_text(encoding="utf-8"))
    cta_payload["filename"] = "intro.mp4"
    cta_json.write_text(json.dumps(cta_payload), encoding="utf-8")

    cfg = Settings(
        runtime_dir=tmp_path / "rt_link",
        knowledge_dir=tmp_path / "kb_link",
        owner_email=TEST_OWNER_EMAIL,
        default_academy_id="osjj-roadmap",
        session_secret="test-hmac-secret-key",
        active_index_version="v-link",
    )
    # Owner defaults to CTA even when default_academy_id is osjj-roadmap for public signups
    assert default_academy_for_email(TEST_OWNER_EMAIL, settings=cfg) == (
        "cta",
        "Private Academy Curriculum",
    )

    import_ibjjf_adult_gi_global(repo, settings=cfg, version="v-link")
    import_caio_terra_private(repo, settings=cfg)

    app = create_app(settings=cfg)
    client = TestClient(app)

    # 1. Public / Open-Source user: starts empty (zero owner showcase matches), and their own private match gets strictly text IBJJF Gi curriculum
    from rollmetrics.storage import RuntimeStateStore

    app.dependency_overrides[require_user] = lambda: {
        "email": "athlete@example.com",
        "academy_id": "osjj-roadmap",
        "academy_name": "Open Source Jiu-Jitsu & Roadmap",
    }
    assert client.get("/api/matches").json()["matches"] == []

    RuntimeStateStore(cfg).put_record(
        "matches",
        "athlete_own_1",
        {
            "id": "athlete_own_1",
            "title": "Open User Private Match",
            "belt": "white",
            "bucket": "my_matches",
            "owner_email": "athlete@example.com",
            "private_to_owner": True,
            "events": [
                {
                    "id": "e1",
                    "video_sec": 30.0,
                    "detail": "Scissor Sweep from Closed Guard",
                    "rule": "IBJJF Art. 4.1",
                    "cta_url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=122s",
                }
            ],
            "coach_summary": {
                "athlete_a": {
                    "cta_links": [
                        {
                            "label": "Scissor Sweep",
                            "url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=122s",
                        }
                    ]
                },
                "athlete_b": {
                    "cta_links": [
                        {
                            "label": "Closed Guard Defense",
                            "url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=122s",
                        }
                    ]
                },
            },
        },
    )
    r_open = client.get("/api/matches")
    assert r_open.status_code == 200
    open_matches = r_open.json()["matches"]
    assert [m["id"] for m in open_matches] == ["athlete_own_1"]
    sf = open_matches[0]
    for ev in sf["events"]:
        assert ev["cta_info"]["source_kind"] == "text"
        assert ev["cta_info"]["video_url"] == ""
        assert ev["cta_info"]["start_sec"] == 0
        assert ev["cta_url"].startswith("local://bjj-curricula/")
        assert "4-7AYrBCOvQ" not in ev["cta_url"]
        assert "/api/academies/cta/videos/" not in ev["cta_url"]
    for side in ("athlete_a", "athlete_b"):
        for link in sf["coach_summary"][side]["cta_links"]:
            assert link["source_kind"] == "text"
            assert link["url"].startswith("local://bjj-curricula/")
            assert "4-7AYrBCOvQ" not in link["url"]

    r_gp_open = client.get("/api/me/coaching-summary")
    assert r_gp_open.status_code == 200
    r_fs_open = client.get("/api/film-study/summary?athlete=Caio")
    assert r_fs_open.status_code == 200
    assert all("4-7AYrBCOvQ" not in item["url"] for item in r_fs_open.json()["cta_links"])

    # 2. Owner with CTA active: gets signed private CTA video stream URLs (/api/academies/cta/videos/...)
    RuntimeStateStore(cfg).put_record(
        "matches",
        "owner_cta_1",
        {
            "id": "owner_cta_1",
            "title": "Owner CTA Match",
            "owner_email": TEST_OWNER_EMAIL,
            "bucket": "my_matches",
            "athlete_a": {"name": "Owner", "belt": "blue", "gi": "white"},
            "athlete_b": {"name": "Opponent", "belt": "blue", "gi": "blue"},
            "events": [
                {
                    "id": "e1",
                    "video_sec": 30.0,
                    "detail": "50/50 Guard Inside Control",
                    "rule": "IBJJF Art. 4.1",
                    "cta_url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=122s",
                }
            ],
            "coach_summary": {
                "athlete_a": {
                    "cta_links": [
                        {
                            "label": "50/50 Guard Inside Control",
                            "url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=122s",
                        }
                    ]
                },
                "athlete_b": {"cta_links": []},
            },
        },
    )
    app.dependency_overrides[require_user] = lambda: {
        "email": TEST_OWNER_EMAIL,
        "academy_id": "cta",
        "academy_name": "Private Academy Curriculum",
    }
    r_cta = client.get("/api/matches")
    assert r_cta.status_code == 200
    sf_cta = next(m for m in r_cta.json()["matches"] if m["id"] == "owner_cta_1")
    ev0 = sf_cta["events"][0]
    assert ev0["cta_info"]["source_kind"] == "hosted_mp4"
    assert ev0["cta_info"]["video_url"].startswith("/api/academies/cta/videos/50-50/intro.mp4?sig=")
    assert sf_cta["coach_summary"]["athlete_a"]["cta_links"][0]["url"].startswith(
        "/api/academies/cta/videos/50-50/intro.mp4?sig="
    )

    # 3. Owner toggling ?curriculum=open (View as User) or switching academy_id to osjj-roadmap gets IBJJF text curriculum
    r_preview = client.get("/api/matches?curriculum=open")
    assert r_preview.status_code == 200
    sf_prev = next(m for m in r_preview.json()["matches"] if m["id"] == "owner_cta_1")
    assert sf_prev["events"][-1]["cta_info"]["source_kind"] == "text"
    assert sf_prev["events"][-1]["cta_info"]["start_sec"] == 0

    app.dependency_overrides[require_user] = lambda: {
        "email": TEST_OWNER_EMAIL,
        "academy_id": "osjj-roadmap",
        "academy_name": "IBJJF Gi Curriculum",
    }
    r_owner_open = client.get("/api/matches")
    sf_owner_open = next(m for m in r_owner_open.json()["matches"] if m["id"] == "owner_cta_1")
    assert sf_owner_open["events"][-1]["cta_info"]["source_kind"] == "text"
    assert sf_owner_open["events"][-1]["cta_info"]["video_url"] == ""

    # 4. Custom school academy note branch
    add_academy_reference(
        cfg,
        "northstar-bjj",
        title="Northstar Armbar Clamp",
        text="Pin far shoulder and pinch knees.",
        position="closed_guard",
        reference_type="note",
    )
    RuntimeStateStore(cfg).put_record(
        "matches",
        "northstar_own_1",
        {
            "id": "northstar_own_1",
            "title": "Northstar Private Match",
            "belt": "white",
            "bucket": "my_matches",
            "owner_email": "coach@northstar.com",
            "private_to_owner": True,
            "events": [
                {
                    "id": "n1",
                    "video_sec": 40.0,
                    "detail": "Northstar Armbar Clamp from Closed Guard",
                    "rule": "IBJJF Art. 4.1",
                    "cta_url": "https://www.youtube.com/watch?v=4-7AYrBCOvQ&t=122s",
                }
            ],
        },
    )
    app.dependency_overrides[require_user] = lambda: {
        "email": "coach@northstar.com",
        "academy_id": "northstar-bjj",
        "academy_name": "Northstar BJJ",
    }
    r_school = client.get("/api/matches")
    assert [m["id"] for m in r_school.json()["matches"]] == ["northstar_own_1"]
    sf_school = r_school.json()["matches"][0]
    assert sf_school["events"][-1]["cta_info"]["source_kind"] == "text"
    assert "Northstar Armbar Clamp" in sf_school["events"][-1]["cta_info"]["title"]


def test_genai_client_singleton_cache_and_background_cta_prewarm(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import threading
    import types

    import pytest as _pytest
    from google import genai
    from rollmetrics.knowledge import academies, embedder
    from rollmetrics.knowledge import retriever as retriever_mod

    # 1. Persistent _GENAI_CLIENT_CACHE reuse keyed by (api_key, id(genai.Client))
    init_calls: list[str] = []

    class _MockGenaiClientA:
        def __init__(self, *, api_key: str) -> None:
            init_calls.append(f"A:{api_key}")
            self.api_key = api_key
            self.models = self

        def embed_content(self, *, model: str, contents, config) -> types.SimpleNamespace:
            del model, config
            if isinstance(contents, list):
                return types.SimpleNamespace(
                    embeddings=[types.SimpleNamespace(values=[3.0, 4.0] + [0.0] * 766) for _ in contents]
                )
            return types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=[1.0] * 12)])

    embedder._GENAI_CLIENT_CACHE.clear()
    monkeypatch.setattr(genai, "Client", _MockGenaiClientA)

    v1 = embedder.compute_cloud_embeddings(["scissor sweep"], api_key="key-one")
    v2 = embedder.compute_cloud_embeddings(["armbar finish"], api_key="key-one")
    assert len(v1) == 1 and v1[0].shape == (768,)
    assert len(v2) == 1 and v2[0].shape == (768,)
    assert init_calls == ["A:key-one"]
    assert ("key-one", id(_MockGenaiClientA)) in embedder._GENAI_CLIENT_CACHE

    # Distinct api_key gets its own singleton
    embedder.compute_cloud_embeddings(["collar drag"], api_key="key-two")
    assert init_calls == ["A:key-one", "A:key-two"]

    # Monkeypatching genai.Client to a new class invalidates via id(genai.Client)
    class _MockGenaiClientB:
        def __init__(self, *, api_key: str) -> None:
            init_calls.append(f"B:{api_key}")
            self.models = self
            self.collapse_batch = True

        def embed_content(self, *, model: str, contents, config) -> types.SimpleNamespace:
            del model, config
            if isinstance(contents, list) and self.collapse_batch:
                return types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=[0.0] * 10)])
            if contents == "FAIL_EMPTY":
                return types.SimpleNamespace(embeddings=[])
            return types.SimpleNamespace(embeddings=[types.SimpleNamespace(values=[0.0] * 10)])

    monkeypatch.setattr(genai, "Client", _MockGenaiClientB)
    v_fb = embedder.compute_cloud_embeddings(["doc-a", "doc-b"], api_key="key-one", dim=768)
    assert len(v_fb) == 2 and v_fb[0].shape == (768,)
    assert init_calls == ["A:key-one", "A:key-two", "B:key-one"]

    with _pytest.raises(RuntimeError):
        embedder.compute_cloud_embeddings(["doc-a", "FAIL_EMPTY"], api_key="key-one", dim=768)

    # 2. warm_academy_index returns False when missing and True when hydrated into _ACADEMY_SQL_CACHE
    repo = _make_fake_curricula_repo(tmp_path / "repo_warm")
    src_cfg = Settings(
        runtime_dir=tmp_path / "src_rt",
        knowledge_dir=tmp_path / "kb_warm",
        owner_email=TEST_OWNER_EMAIL,
        active_index_version="v-warm",
    )
    import_ibjjf_adult_gi_global(repo, settings=src_cfg, version="v-warm", embed_cloud=False)
    import_caio_terra_private(repo, settings=src_cfg, embed_cloud=False)

    empty_cfg = Settings(runtime_dir=tmp_path / "empty_local_rt", knowledge_dir=src_cfg.knowledge_dir)
    assert academies.warm_academy_index(empty_cfg, "cta") is False

    src_jsonl = (src_cfg.runtime_dir / "academy_references" / "cta.jsonl").read_bytes()
    src_db = (src_cfg.runtime_dir / "academy_references" / "cta_index.sqlite").read_bytes()

    def _fake_download(bucket: str, object_name: str, dest: Path, timeout_sec: float = 30.0) -> bool:
        del bucket, timeout_sec
        dest.parent.mkdir(parents=True, exist_ok=True)
        if object_name.endswith("cta.jsonl"):
            dest.write_bytes(src_jsonl)
            return True
        if object_name.endswith("cta_index.sqlite"):
            dest.write_bytes(src_db)
            return True
        return False

    monkeypatch.setattr(academies, "_gcs_download_file", _fake_download)

    direct_cloud_cfg = Settings(
        environment="cloud",
        gcs_bucket="rollmetrics-media-store",
        gemini_api_key="warm-key",
        runtime_dir=tmp_path / "cloud_rt_direct",
        knowledge_dir=src_cfg.knowledge_dir,
        owner_email=TEST_OWNER_EMAIL,
    )
    assert academies.warm_academy_index(direct_cloud_cfg, "cta") is True
    assert ("warm-key", id(_MockGenaiClientB)) in embedder._GENAI_CLIENT_CACHE
    direct_db = academies._academy_index_db_path(direct_cloud_cfg, "cta")
    assert any(k.startswith(f"{direct_db}:cta:") for k in academies._ACADEMY_SQL_CACHE)

    # 3. KnowledgeRetriever._ensure_loaded() kicks off daemon background thread once per runtime_dir in cloud mode
    warmed_event = threading.Event()
    warm_calls: list[str] = []
    real_warm = academies.warm_academy_index

    def _tracked_warm(settings_arg: Settings, academy_id: str = "cta") -> bool:
        res = real_warm(settings_arg, academy_id)
        warm_calls.append(f"{settings_arg.runtime_dir}:{academy_id}:{res}")
        warmed_event.set()
        return res

    monkeypatch.setattr(retriever_mod, "warm_academy_index", _tracked_warm)

    bg_cloud_cfg = Settings(
        environment="cloud",
        gcs_bucket="rollmetrics-media-store",
        gemini_api_key="bg-warm-key",
        runtime_dir=tmp_path / "cloud_rt_bg",
        knowledge_dir=src_cfg.knowledge_dir,
        active_index_version="v-warm",
        owner_email=TEST_OWNER_EMAIL,
    )
    r_cloud_1 = KnowledgeRetriever(
        knowledge_dir=src_cfg.knowledge_dir, version="v-warm", settings=bg_cloud_cfg
    )
    r_cloud_1._ensure_loaded()
    assert warmed_event.wait(timeout=5.0) is True
    assert len(warm_calls) == 1 and warm_calls[0].endswith(":cta:True")

    bg_db = academies._academy_index_db_path(bg_cloud_cfg, "cta")
    assert any(k.startswith(f"{bg_db}:cta:") for k in academies._ACADEMY_SQL_CACHE)

    # Second retriever on same runtime_dir does not spawn a duplicate background prewarm thread
    r_cloud_2 = KnowledgeRetriever(
        knowledge_dir=src_cfg.knowledge_dir, version="v-warm", settings=bg_cloud_cfg
    )
    r_cloud_2._ensure_loaded()
    assert len(warm_calls) == 1


def test_admin_curricula_endpoint_covers_private_cta_fallback_and_ibjjf_filters(
    tmp_path: Path,
) -> None:
    from fastapi.testclient import TestClient
    from rollmetrics import auth as auth_mod
    from rollmetrics import main as main_mod
    from rollmetrics.knowledge import academies
    from rollmetrics.knowledge.curricula_importer import _load_cta_manifest_order
    from rollmetrics.main import create_app

    # Helper edge cases
    assert main_mod._humanize_curriculum_slug("") == "General"
    assert main_mod._humanize_curriculum_slug("50-50") == "50/50"
    assert main_mod._humanize_curriculum_slug("standing_takedowns") == "Standing Takedowns"
    assert main_mod._parse_timestamp_label_sec("01:02:03") == 3723.0
    assert main_mod._parse_timestamp_label_sec("bad") == 0.0

    # Manifest order loader coverage
    fake_repo = tmp_path / "repo_manifest"
    man_file = fake_repo / "curricula" / "caio-terra-online" / "data" / "manifest.json"
    man_file.parent.mkdir(parents=True, exist_ok=True)
    man_file.write_text(
        json.dumps(
            {
                "sections": [
                    {
                        "section_slug": "50-50",
                        "section_name": "50/50",
                        "order_index": 2,
                        "lessons": [
                            {
                                "lesson_id": "50-50.guard",
                                "lesson_title": "50/50 GUARD",
                                "order_index": 1,
                                "videos": [{"video_id": "50-50.v1"}],
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    order_map = _load_cta_manifest_order(fake_repo)
    assert order_map["50-50.v1"]["section_order"] == 2
    assert order_map["50-50.v1"]["video_order"] == 1

    kb_dir = tmp_path / "kb"
    ver_dir = kb_dir / "versions" / "v-curr"
    ver_dir.mkdir(parents=True, exist_ok=True)
    (ver_dir / "cta_curriculum.jsonl").write_text(
        "\n".join(
            [
                "",
                json.dumps(
                    {
                        "doc_id": "cta-fb-1",
                        "title": "CTA (Closed Guard): Closed Guard Armbar",
                        "position": "closed_guard",
                        "section_or_belt": "white",
                        "text": (
                            "Clamp shoulder and pivot hips. Caio details: Keep knees pinched. "
                            "Transcript: [00:21] Frame the hip. [00:40] Pivot 45 degrees."
                        ),
                        "source_url": "/api/academies/cta/videos/closed-guard/armbar.mp4",
                        "timestamp_sec": 30,
                    }
                ),
                json.dumps({"doc_id": "cta-fb-1", "title": "Duplicate"}),
            ]
        ),
        encoding="utf-8",
    )
    (ver_dir / "osjj_roadmap_curriculum.jsonl").write_text(
        "\n".join(
            [
                "",
                json.dumps(
                    {
                        "doc_id": "ibjjf-1",
                        "title": "Scissor Sweep",
                        "position": "closed_guard",
                        "section_or_belt": "white",
                        "text": "Control cross sleeve and collar.",
                        "source_url": "local://bjj-curricula/ibjjf-adult-gi/white/scissor-sweep",
                        "metadata": {
                            "domain_id": "sweeps",
                            "position_id": "sweeps.closed_guard_sweeps",
                            "points": 2,
                            "legality_v61": {"white": "legal", "blue": "legal"},
                            "coaching_cue": "Load shin across torso.",
                        },
                    }
                ),
                json.dumps({"doc_id": "ibjjf-1", "title": "Duplicate IBJJF"}),
            ]
        ),
        encoding="utf-8",
    )

    cfg = Settings(
        runtime_dir=tmp_path / "rt",
        knowledge_dir=kb_dir,
        active_index_version="v-curr",
        environment="cloud",
        gcs_bucket="",
        allow_open_signup=True,
        owner_email=TEST_OWNER_EMAIL,
        allowlist_emails=TEST_OWNER_EMAIL,
        session_secret="curr-admin-secret-0123456789abcdef",
        google_client_id="client-curr",
    )
    app = create_app(settings=cfg)
    client = TestClient(app)

    owner_tok = auth_mod.create_session_token(TEST_OWNER_EMAIL, "Owner", cfg)
    member_tok = auth_mod.create_session_token("member@example.com", "Member", cfg)
    owner_h = {"Authorization": f"Bearer {owner_tok}"}
    member_h = {"Authorization": f"Bearer {member_tok}"}

    # 1. Non-admin gets 403 on list and detail
    assert client.get("/api/admin/curricula", headers=member_h).status_code == 403
    assert client.get("/api/admin/curricula/cta-fb-1", headers=member_h).status_code == 403

    # 2. CTA JSONL fallback + IBJJF JSONL + filter/search branches + detail endpoint
    res_all = client.get("/api/admin/curricula?curriculum=all", headers=owner_h)
    assert res_all.status_code == 200
    body_all = res_all.json()
    assert body_all["total_cta"] == 1
    assert body_all["total_ibjjf"] == 1
    assert {it["doc_id"] for it in body_all["items"]} == {"cta-fb-1", "ibjjf-1"}

    det_cta_fb = client.get("/api/admin/curricula/cta-fb-1", headers=owner_h)
    assert det_cta_fb.status_code == 200
    assert det_cta_fb.json()["description"] == "Clamp shoulder and pivot hips."
    assert len(det_cta_fb.json()["transcript"]) == 2
    assert det_cta_fb.json()["transcript"][0]["timestamp_sec"] == 21.0

    det_ibjjf = client.get("/api/admin/curricula/ibjjf-1", headers=owner_h)
    assert det_ibjjf.status_code == 200
    assert det_ibjjf.json()["points"] == 2
    assert det_ibjjf.json()["section_name"] == "Sweeps"

    assert client.get("/api/admin/curricula/missing-doc", headers=owner_h).status_code == 404

    res_only_ibjjf = client.get("/api/admin/curricula?curriculum=ibjjf-adult-gi&q=scissor", headers=owner_h)
    assert res_only_ibjjf.status_code == 200
    assert [it["doc_id"] for it in res_only_ibjjf.json()["items"]] == ["ibjjf-1"]

    res_cta_miss = client.get("/api/admin/curricula?curriculum=cta&q=nomatch", headers=owner_h)
    assert res_cta_miss.status_code == 200
    assert res_cta_miss.json()["items"] == []

    # 3. Private academy references path with structured verbatim_transcript
    academies.add_academy_reference(
        cfg,
        "cta",
        title="CTA (Half Guard): Half Guard Underhook",
        text="Fight for far knee and come up to dogfight.",
        position="half_guard",
        source_url="/api/academies/cta/videos/half-guard/underhook.mp4",
        timestamp_sec=15,
    )
    ref_list = academies.list_academy_references(cfg, "cta")
    assert len(ref_list) == 1
    ref_id = ref_list[0].doc_id
    # Inject structured transcript metadata to cover structured branch
    refs_file = academies._academy_refs_path(cfg, "cta")
    loaded_ref = json.loads(refs_file.read_text(encoding="utf-8").splitlines()[0])
    loaded_ref["metadata"]["summary"] = "Structured summary for half guard underhook."
    loaded_ref["metadata"]["verbatim_transcript"] = [
        "skip-non-dict",
        {"text": ""},
        {
            "timestamp_sec": 12.0,
            "timestamp_label": "00:12",
            "speaker": "Caio Terra",
            "text": "Pummel underhook.",
        },
    ]
    refs_file.write_text(json.dumps(loaded_ref) + "\n", encoding="utf-8")

    res_refs_all = client.get("/api/admin/curricula?curriculum=cta", headers=owner_h)
    assert res_refs_all.status_code == 200
    assert res_refs_all.json()["total_cta"] == 1
    assert any(it["title"] == "Half Guard Underhook" for it in res_refs_all.json()["items"])

    det_ref = client.get(f"/api/admin/curricula/{ref_id}", headers=owner_h)
    assert det_ref.status_code == 200
    assert det_ref.json()["description"] == "Structured summary for half guard underhook."
    assert len(det_ref.json()["transcript"]) == 1

    res_refs_filter_ibjjf = client.get(
        "/api/admin/curricula?curriculum=ibjjf-adult-gi&q=nomatch", headers=owner_h
    )
    assert res_refs_filter_ibjjf.status_code == 200
    assert res_refs_filter_ibjjf.json()["items"] == []

    res_refs_q_miss = client.get("/api/admin/curricula?curriculum=cta&q=nomatch", headers=owner_h)
    assert res_refs_q_miss.status_code == 200
    assert res_refs_q_miss.json()["items"] == []


def test_cta_hybrid_semantic_search_security_and_ranking(tmp_path: Path, monkeypatch) -> None:
    import sqlite3

    import numpy as np
    from rollmetrics.auth import create_session_token
    from rollmetrics.knowledge import academy_search as cta_search
    from rollmetrics.knowledge.academies import sign_cta_search_token, verify_cta_search_signature

    sig = sign_cta_search_token("search-secret-123")
    assert len(sig) == 64
    assert verify_cta_search_signature(sig, "search-secret-123") is True
    assert verify_cta_search_signature("bad", "search-secret-123") is False

    # Build tiny synthetic hybrid_search.sqlite with 3 docs + 768-dim vectors + authority_score
    db_path = tmp_path / "hybrid_search.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE docs ("
        "doc_id TEXT PRIMARY KEY, curriculum TEXT, group_label TEXT, title TEXT, "
        "url TEXT, tags TEXT, summary TEXT, body TEXT, gem_vec BLOB, ng_vec BLOB, authority_score REAL);"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE docs_fts USING fts5("
        "doc_id UNINDEXED, curriculum, title, group_label, tags, body, tokenize='porter unicode61');"
    )

    def _unit(seed_idx: int) -> np.ndarray:
        v = np.zeros(cta_search.EMBED_DIM, dtype=np.float32)
        v[seed_idx] = 1.0
        return v

    docs = [
        (
            "cta-lib:lib.triangle_stack_defense",
            "caio-terra-library",
            "Caio Terra · technique · defense",
            "Stopping the Stack from Triangle",
            "",
            "triangle guard defense",
            "Shoulder walk back and cut the angle when opponent drives hips up.",
            "Shoulder walk back and underhook the far leg to kill the stack pressure.",
            _unit(0),
            0.90,
        ),
        (
            "cta-lib:lib.random_qa_mention",
            "caio-terra-library",
            "Caio Terra · qa · other",
            "Random Q&A Session",
            "",
            "qa",
            "General competition mindset discussion.",
            "Someone asked about triangle stacking briefly at the end.",
            _unit(1),
            0.40,
        ),
        (
            "cta:cta.closed_guard_triangle",
            "caio-terra-online",
            "Closed Guard · Triangle",
            "Closed Guard Triangle Mechanics",
            "",
            "closed_guard triangle",
            "Hip angle and shin lock control.",
            "Lock the ankle and cut 90 degrees for the triangle choke.",
            _unit(0),
            0.95,
        ),
    ]
    for did, cur, grp, title, url, tags, summ, body, gv, auth in docs:
        nv = cta_search.compute_ngram_vec(f"{title} {tags} {body}")
        conn.execute(
            "INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (did, cur, grp, title, url, tags, summ, body, gv.tobytes(), nv.tobytes(), auth),
        )
        conn.execute(
            "INSERT INTO docs_fts VALUES (?, ?, ?, ?, ?, ?);",
            (did, cur, title, grp, tags, body),
        )
    conn.commit()
    conn.close()

    test_engine = cta_search.CtaHybridSearchEngine(
        local_db_path=db_path,
        embed_fn=lambda q, _k: _unit(0),
    )
    monkeypatch.setattr(
        cta_search, "get_academy_search_engine", lambda gcs_bucket="private-curriculum-bucket": test_engine
    )

    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        owner_email=TEST_OWNER_EMAIL,
        session_secret="search-secret-123",
        gemini_api_key="fake-gemini-key",
        runtime_dir=tmp_path / "rt_search",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # Unauthenticated -> 401
    assert client.get("/api/academies/cta/search?q=triangle").status_code == 401

    # Signed-in non-owner -> 403
    non_owner_tok = create_session_token("u-student", "student@example.com", cfg)
    assert (
        client.get(
            "/api/academies/cta/search?q=triangle",
            headers={"Authorization": f"Bearer {non_owner_tok}"},
        ).status_code
        == 403
    )

    # Valid HMAC sig + study.rollmetrics.ca Origin -> 200 with CORS header and semantic ranking
    res = client.get(
        f"/api/academies/cta/search?q=opponent+putting+weight+on+my+neck&scope=library&sig={sig}",
        headers={"Origin": "https://study.rollmetrics.ca"},
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "https://study.rollmetrics.ca"
    body = res.json()
    assert body["mode"] == "hybrid_embedding"
    assert len(body["results"]) >= 1
    # Semantic match + higher authority ranks lib.triangle_stack_defense #1 despite zero exact keyword overlap
    assert body["results"][0]["id"] == "lib.triangle_stack_defense"
    assert all(r["tab"] == "library" for r in body["results"])

    # Scope=all returns both cta and library hits + allows study.rollmetrics.ca CORS origin
    res_all = client.get(
        f"/api/academies/cta/search?q=triangle&scope=all&sig={sig}",
        headers={"Origin": "https://study.rollmetrics.ca"},
    )
    assert res_all.status_code == 200
    assert res_all.headers.get("access-control-allow-origin") == "https://study.rollmetrics.ca"
    tabs = {r["tab"] for r in res_all.json()["results"]}
    assert {"cta", "library"}.issubset(tabs)


def test_cta_thumbnail_proxy_security_and_webp(tmp_path: Path, monkeypatch) -> None:
    import httpx
    import pytest as _pytest
    from rollmetrics import main as main_mod
    from rollmetrics.auth import create_session_token
    from rollmetrics.knowledge.academies import sign_cta_thumb_path, verify_cta_thumb_signature

    with _pytest.raises(ValueError):
        sign_cta_thumb_path("library", "dir", "clip.webp", "")

    sig = sign_cta_thumb_path("library", "arm-drag", "clip_1234.webp", "thumb-secret-xyz")
    assert len(sig) == 64
    assert (
        verify_cta_thumb_signature("library", "arm-drag", "clip_1234.webp", sig, "thumb-secret-xyz") is True
    )
    assert (
        verify_cta_thumb_signature("library", "arm-drag", "clip_1234.webp", "bad", "thumb-secret-xyz")
        is False
    )
    assert verify_cta_thumb_signature("library", "arm-drag", "clip_1234.webp", sig, "") is False

    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        owner_email=TEST_OWNER_EMAIL,
        session_secret="thumb-secret-xyz",
        cta_gcs_bucket="private-curriculum-bucket",
        runtime_dir=tmp_path / "rt_thumbs",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 400 on invalid kind or non-webp filename
    assert client.get("/api/academies/cta/thumbs/other/arm-drag/clip.webp").status_code == 400
    assert client.get("/api/academies/cta/thumbs/library/arm-drag/clip.png").status_code == 400

    # 401 unauthenticated
    assert client.get("/api/academies/cta/thumbs/library/arm-drag/clip_1234.webp").status_code == 401

    # 403 non-owner session
    non_owner_tok = create_session_token("student@example.com", "Student", cfg)
    assert (
        client.get(
            "/api/academies/cta/thumbs/library/arm-drag/clip_1234.webp",
            headers={"Authorization": f"Bearer {non_owner_tok}"},
        ).status_code
        == 403
    )

    # 404 when GCS token unavailable
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "")
    assert (
        client.get(f"/api/academies/cta/thumbs/library/arm-drag/clip_1234.webp?sig={sig}").status_code
        == 404
    )

    # Mock httpx.AsyncClient for GCS 404, HEAD 200, GET 200
    fake_webp = b"RIFF\x10\x00\x00\x00WEBPfakebytes"
    status_box = {"code": 200}

    class _FakeResp:
        def __init__(self, code: int, content: bytes = b"") -> None:
            self.status_code = code
            self.content = content
            self.headers = {"content-length": str(len(content))} if content else {}

    class _FakeAsyncClient:
        def __init__(self, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def head(self, url: str, headers: dict[str, str] | None = None):
            assert "/thumbnails/library/arm-drag/clip_1234.webp" in url
            return _FakeResp(status_box["code"], fake_webp if status_box["code"] == 200 else b"")

        async def get(self, url: str, headers: dict[str, str] | None = None):
            assert "/thumbnails/library/arm-drag/clip_1234.webp" in url
            return _FakeResp(status_box["code"], fake_webp if status_box["code"] == 200 else b"")

    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "fake-gcs-tok")
    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    # GCS 404
    status_box["code"] = 404
    assert (
        client.get(f"/api/academies/cta/thumbs/library/arm-drag/clip_1234.webp?sig={sig}").status_code
        == 404
    )

    # GCS HEAD 200
    status_box["code"] = 200
    r_head = client.head(f"/api/academies/cta/thumbs/library/arm-drag/clip_1234.webp?sig={sig}")
    assert r_head.status_code == 200
    assert r_head.headers.get("cross-origin-resource-policy") == "cross-origin"
    assert r_head.headers.get("content-length") == str(len(fake_webp))

    # GCS GET 200 with owner session (no sig)
    owner_tok = create_session_token(TEST_OWNER_EMAIL, "Owner", cfg)
    r_get = client.get(
        "/api/academies/cta/thumbs/library/arm-drag/clip_1234.webp",
        headers={"Authorization": f"Bearer {owner_tok}"},
    )
    assert r_get.status_code == 200
    assert r_get.content == fake_webp
    assert r_get.headers.get("content-type") == "image/webp"
    assert "immutable" in (r_get.headers.get("cache-control") or "")


def test_resend_inbound_email_webhook_and_forwarding(tmp_path: Path, monkeypatch) -> None:
    import base64
    import hashlib
    import hmac

    import httpx
    import pytest as _pytest
    from rollmetrics.auth import (
        forward_resend_inbound_email,
        sign_resend_inbound_token,
        verify_resend_inbound_signature,
        verify_svix_webhook_signature,
    )

    with _pytest.raises(ValueError):
        sign_resend_inbound_token("")

    sig = sign_resend_inbound_token("webhook-session-secret")
    assert len(sig) == 64
    assert verify_resend_inbound_signature(sig, "webhook-session-secret") is True
    assert verify_resend_inbound_signature("bad", "webhook-session-secret") is False
    assert verify_resend_inbound_signature(sig, "") is False

    raw_key = b"svix-raw-secret-key-32-bytes-ok!"
    whsec = "whsec_" + base64.b64encode(raw_key).decode("ascii")
    body = b'{"type":"email.sent","data":{}}'
    svix_id = "msg_123"
    svix_ts = "1700000000"
    svix_sig_b64 = base64.b64encode(
        hmac.new(raw_key, f"{svix_id}.{svix_ts}.".encode() + body, hashlib.sha256).digest()
    ).decode("ascii")

    assert (
        verify_svix_webhook_signature(
            body,
            svix_id=svix_id,
            svix_timestamp=svix_ts,
            svix_signature=f"malformed v1,{svix_sig_b64}",
            webhook_secret=whsec,
        )
        is True
    )
    assert (
        verify_svix_webhook_signature(
            body,
            svix_id="",
            svix_timestamp=svix_ts,
            svix_signature=f"v1,{svix_sig_b64}",
            webhook_secret=whsec,
        )
        is False
    )
    assert (
        verify_svix_webhook_signature(
            body,
            svix_id=svix_id,
            svix_timestamp=svix_ts,
            svix_signature=f"v1,{svix_sig_b64}",
            webhook_secret="whsec_!!!not-base64!!!",
        )
        is False
    )
    assert (
        verify_svix_webhook_signature(
            body,
            svix_id=svix_id,
            svix_timestamp=svix_ts,
            svix_signature="v1,wrongsig",
            webhook_secret=whsec,
        )
        is False
    )

    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        allow_open_signup=True,
        owner_email=TEST_OWNER_EMAIL,
        session_secret="webhook-session-secret",
        resend_api_key="re_test_key",
        resend_webhook_secret=whsec,
        runtime_dir=tmp_path / "rt_resend_wh",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 401 unauthorized (no sig, bad svix)
    assert client.post("/api/webhooks/resend-inbound", content=body).status_code == 401

    # 200 via valid Svix headers (ignored non-received event)
    r_svix = client.post(
        "/api/webhooks/resend-inbound",
        content=body,
        headers={
            "svix-id": svix_id,
            "svix-timestamp": svix_ts,
            "svix-signature": f"v1,{svix_sig_b64}",
        },
    )
    assert r_svix.status_code == 200
    assert r_svix.json() == {"ok": True, "action": "ignored_event"}

    # 400 on invalid JSON and non-object JSON
    assert client.post(f"/api/webhooks/resend-inbound?sig={sig}", content=b"{not-json").status_code == 400
    assert client.post(f"/api/webhooks/resend-inbound?sig={sig}", content=b"[1,2,3]").status_code == 400

    # Unconfigured owner_email or resend_api_key
    unconf_cfg = cfg.model_copy(update={"resend_api_key": ""})
    assert (
        forward_resend_inbound_email(
            unconf_cfg,
            {"type": "email.received", "data": {"from": "a@example.com", "to": ["hi@rollmetrics.ca"]}},
        )["action"]
        == "unconfigured"
    )

    # Loop prevention
    r_loop = client.post(
        f"/api/webhooks/resend-inbound?sig={sig}",
        json={
            "type": "email.received",
            "data": {
                "from": "RollMetrics <noreply@rollmetrics.ca>",
                "to": ["hi@rollmetrics.ca"],
                "subject": "Hi",
            },
        },
    )
    assert r_loop.status_code == 200
    assert r_loop.json()["action"] == "ignored_loop"

    sent_payloads: list[dict[str, object]] = []
    get_mode = {"mode": "ok"}
    post_mode = {"mode": "ok"}

    class _FakeResp:
        def __init__(self, status_code: int, data: object = None) -> None:
            self.status_code = status_code
            self._data = data

        def json(self) -> object:
            return self._data

    def _fake_get(url: str, **kwargs):
        assert "/emails/receiving/" in url
        if get_mode["mode"] == "ok":
            return _FakeResp(200, {"text": "Hello coach!", "html": "<p>Hello <b>coach</b>!</p>"})
        if get_mode["mode"] == "non_dict":
            return _FakeResp(200, ["not", "a", "dict"])
        return _FakeResp(403, {"message": "restricted"})

    def _fake_post(url: str, **kwargs):
        assert url == "https://api.resend.com/emails"
        sent_payloads.append(dict(kwargs.get("json") or {}))
        if post_mode["mode"] == "err":
            raise httpx.ConnectError("network down")
        if post_mode["mode"] == "500":
            return _FakeResp(500, {"error": "boom"})
        return _FakeResp(200, {"id": "fwd_1"})

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(httpx, "post", _fake_post)

    # 1. Full body fetched (HTML + text + reply_to)
    r_fwd = client.post(
        f"/api/webhooks/resend-inbound?sig={sig}",
        json={
            "type": "email.received",
            "data": {
                "email_id": "em_123",
                "from": "coach@academy.com",
                "to": ["support@rollmetrics.ca"],
                "subject": "Question about IBJJF rules",
            },
        },
    )
    assert r_fwd.status_code == 200
    assert r_fwd.json() == {"ok": True, "action": "forwarded", "email_id": "em_123", "body_fetched": True}
    assert sent_payloads[-1]["to"] == [TEST_OWNER_EMAIL]
    assert sent_payloads[-1]["reply_to"] == "coach@academy.com"
    assert sent_payloads[-1]["subject"] == "[RollMetrics Inbox] Question about IBJJF rules"
    assert "Hello coach!" in str(sent_payloads[-1]["text"])
    assert "<p>Hello <b>coach</b>!</p>" in str(sent_payloads[-1]["html"])

    # 2. 403 on Receiving API -> metadata-only fallback + string `to` + no sender/email_id branch
    get_mode["mode"] = "403"
    r_fb = client.post(
        f"/api/webhooks/resend-inbound?sig={sig}",
        json={
            "type": "email.received",
            "data": {"email_id": "em_403", "from": "fan@example.com", "to": "hi@rollmetrics.ca"},
        },
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["body_fetched"] is False
    assert "Full body unavailable via API" in str(sent_payloads[-1]["text"])
    assert "html" not in sent_payloads[-1]

    # 3. Non-dict Receiving API response + missing email_id/sender branches
    get_mode["mode"] = "non_dict"
    r_nd = client.post(
        f"/api/webhooks/resend-inbound?sig={sig}",
        json={"type": "email.received", "data": {"email_id": "em_nd"}},
    )
    assert r_nd.status_code == 200
    assert r_nd.json()["body_fetched"] is False
    assert "reply_to" not in sent_payloads[-1]

    r_noid = client.post(
        f"/api/webhooks/resend-inbound?sig={sig}",
        json={"type": "email.received", "data": {}},
    )
    assert r_noid.status_code == 200
    assert r_noid.json()["body_fetched"] is False

    # 4. 502 on Resend send HTTP error and 500 response
    post_mode["mode"] = "err"
    assert (
        client.post(
            f"/api/webhooks/resend-inbound?sig={sig}",
            json={"type": "email.received", "data": {"from": "a@example.com"}},
        ).status_code
        == 502
    )
    post_mode["mode"] = "500"
    assert (
        client.post(
            f"/api/webhooks/resend-inbound?sig={sig}",
            json={"type": "email.received", "data": {"from": "a@example.com"}},
        ).status_code
        == 502
    )

    # Also cover webhook route when resend_webhook_secret is empty (falls straight to ?sig=)
    cfg_no_whsec = cfg.model_copy(update={"resend_webhook_secret": ""})
    post_mode["mode"] = "ok"
    client2 = TestClient(create_app(cfg_no_whsec))
    assert (
        client2.post(
            f"/api/webhooks/resend-inbound?sig={sig}",
            json={"type": "email.sent", "data": {}},
        ).status_code
        == 200
    )


def test_private_academy_routes_and_bucket_resolution(tmp_path: Path) -> None:
    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=False,
        owner_email=TEST_OWNER_EMAIL,
        session_secret="priv-route-secret",
        private_curriculum_bucket="my-private-academy-bkt",
        cta_gcs_bucket="legacy-bkt",
        runtime_dir=tmp_path / "rt_priv_routes",
    )
    assert cfg.resolved_private_curriculum_bucket == "my-private-academy-bkt"
    cfg_fallback = cfg.model_copy(update={"private_curriculum_bucket": ""})
    assert cfg_fallback.resolved_private_curriculum_bucket == "legacy-bkt"

    client = TestClient(create_app(cfg))
    # Verify all 4 generic /api/academies/private/* routes are mounted and enforce auth (401/400)
    assert client.get("/api/academies/private/videos/50-50/intro.mp4").status_code == 401
    assert client.get("/api/academies/private/library/arm-drag/clip.mp4").status_code == 401
    assert client.get("/api/academies/private/thumbs/library/arm-drag/clip.webp").status_code == 401
    assert client.get("/api/academies/private/search?q=armbar").status_code == 401
    assert client.get("/api/academies/private/videos/bad..sec/intro.mp4").status_code == 400
