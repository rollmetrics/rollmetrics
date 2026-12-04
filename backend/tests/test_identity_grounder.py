"""Tests for Athlete Identity Discovery, Composite Reference Cards, and Swap/Repick APIs."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, ClassVar, Self

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from rollmetrics.config import Settings
from rollmetrics.main import create_app
from rollmetrics.rules.schema import MatchDivisionConfig
from rollmetrics.video import identity_grounder as ig
from rollmetrics.video.analyzer import MatchAnalyzer
from rollmetrics.video.global_var_scorer import IdentityAnchorCard


def _make_sample_jpeg(
    color: tuple[int, int, int] = (30, 60, 120), size: tuple[int, int] = (640, 360)
) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_identity_grounder_primitives_and_composite_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = ig.AthleteVisualPassport(
        label="person_1",
        uniform_color="White Gi",
        belt_color="blue",
        green_yellow_band=True,
        distinctive_markers=["beard", "white wrist tape", "White Gi"],
    )
    summary = p.summary_text()
    assert "White Gi" in summary
    assert "blue belt" in summary
    assert "green/yellow band" in summary
    assert "beard" in summary

    assert ig.AthleteVisualPassport(label="person_2", belt_color="unknown").summary_text() == "athlete"

    ts_list = ig.compute_candidate_timestamps(300.0)
    assert len(ts_list) >= 4
    assert ig.compute_candidate_timestamps(300.0, explicit_sec=42.5) == [42.5]

    tap_box = ig.bbox_around_tap_point((0.3, 0.5))
    assert tap_box[1] < tap_box[3] and tap_box[0] < tap_box[2]

    frame_jpg = _make_sample_jpeg()
    crop_a = ig.crop_athlete_portrait(frame_jpg, (0.1, 0.1, 0.9, 0.45))
    crop_b = ig.crop_athlete_portrait(frame_jpg, (120.0, 520.0, 880.0, 910.0))
    assert Image.open(io.BytesIO(crop_a)).size == (256, 256)
    assert Image.open(io.BytesIO(crop_b)).size == (256, 256)

    annotated = ig.render_annotated_keyframe(frame_jpg, (150, 80, 850, 450), (150, 520, 850, 920))
    assert len(annotated) > 500

    composite = ig.build_composite_identity_card(
        crop_a,
        crop_b,
        name_a="Jordan Silva",
        name_b="Radu",
        markers_a="White Gi, white belt, short dark hair, wrist tape on right hand",
        markers_b="Blue Gi, blue belt, beard",
    )
    assert Image.open(io.BytesIO(composite)).size == (640, 380)

    # Anchor card prompt formatting with composite card
    card = IdentityAnchorCard(
        athlete_a_markers="White Gi, beard",
        athlete_b_markers="Blue Gi",
        green_yellow_athlete="A",
        composite_card_jpeg=composite,
        user_confirmed=True,
    )
    assert card.pinned_image_bytes() == composite
    prompt_block = card.format_prompt_block(allow_referee_signals=True)
    assert "IMAGE 1 is the labeled ATHLETE IDENTITY CARD" in prompt_block
    assert "Green/Yellow competition belt" in prompt_block

    # Asset persistence local + mocked cloud sync
    cfg = Settings(environment="local", runtime_dir=tmp_path)
    key = ig.save_identity_asset(cfg, "job1_p1", crop_a)
    assert ig.load_identity_asset(cfg, key) == crop_a
    assert ig.delete_identity_asset(cfg, key) is True
    assert ig.load_identity_asset(cfg, key) is None

    with pytest.raises(ValueError, match="Invalid identity asset key"):
        ig.save_identity_asset(cfg, "../bad", crop_a)

    # Cloud sync mock
    cloud_cfg = Settings(environment="cloud", gcs_bucket="test-bucket", runtime_dir=tmp_path / "cloud")
    gcs_store: dict[str, bytes] = {}
    monkeypatch.setattr(ig, "_get_gcs_bearer_token", lambda: "fake-tok")

    class _Resp:
        def __init__(self, status_code: int = 200, content: bytes = b"") -> None:
            self.status_code = status_code
            self.content = content

    def _fake_post(url: str, content: bytes = b"", **_kw: Any) -> _Resp:
        gcs_store[url.split("name=")[-1]] = content
        return _Resp(200)

    def _fake_get(url: str, **_kw: Any) -> _Resp:
        for k, v in gcs_store.items():
            if k in url:
                return _Resp(200, v)
        return _Resp(404)

    def _fake_delete(_url: str, **_kw: Any) -> _Resp:
        gcs_store.clear()
        return _Resp(204)

    monkeypatch.setattr(ig.httpx, "post", _fake_post)
    monkeypatch.setattr(ig.httpx, "get", _fake_get)
    monkeypatch.setattr(ig.httpx, "delete", _fake_delete)

    ig.save_identity_asset(cloud_cfg, "cloud_p1", crop_a)
    # Remove local file to force GCS hydration
    (cloud_cfg.runtime_dir / "identity_assets" / "cloud_p1.jpg").unlink()
    assert ig.load_identity_asset(cloud_cfg, "cloud_p1") == crop_a
    assert ig.delete_identity_asset(cloud_cfg, "cloud_p1") is True


def test_discover_match_identities_with_mock_gemini_and_tap_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "roll.mp4"
    fake_mp4.write_bytes(b"fake-mp4")
    sample_jpg = _make_sample_jpeg()

    monkeypatch.setattr(ig, "probe_video_duration", lambda _p: 420.0)
    monkeypatch.setattr(ig, "extract_frame_jpeg", lambda _p, _t: sample_jpg)

    class _FakeInteractions:
        def create(self, **_kw: Any) -> dict[str, Any]:
            return {
                "text": json.dumps(
                    {
                        "best_frame_index": 1,
                        "detected_uniform": "nogi",
                        "detected_belt": "purple",
                        "is_official_match": False,
                        "num_pairs_visible": 3,
                        "person_1": {
                            "bbox_ymin": 120,
                            "bbox_xmin": 100,
                            "bbox_ymax": 860,
                            "bbox_xmax": 460,
                            "uniform_color": "Black rashguard",
                            "belt_color": "purple",
                            "green_yellow_band": False,
                            "distinctive_markers": ["beard", "grey spats"],
                        },
                        "person_2": {
                            "bbox_ymin": 140,
                            "bbox_xmin": 520,
                            "bbox_ymax": 870,
                            "bbox_xmax": 900,
                            "uniform_color": "Blue rashguard",
                            "belt_color": "blue",
                            "green_yellow_band": True,
                            "distinctive_markers": ["knee sleeve"],
                        },
                    }
                )
            }

    class _FakeClient:
        interactions = _FakeInteractions()

    cfg = Settings(environment="local", runtime_dir=tmp_path)
    disc = ig.discover_match_identities(fake_mp4, cfg, "job_disc", client=_FakeClient())
    assert disc.detected_uniform == "nogi"
    assert disc.detected_belt == "purple"
    assert disc.multi_pair_detected is True
    assert disc.num_pairs_visible == 3
    assert disc.person_1.uniform_color == "Black rashguard"
    assert disc.person_2.green_yellow_band is True
    assert ig.load_identity_asset(cfg, disc.keyframe_asset_key) is not None

    # Tap-point override re-discovery
    disc_tap = ig.discover_match_identities(
        fake_mp4,
        cfg,
        "job_tap",
        explicit_sec=10.0,
        tap_points=((0.25, 0.5), (0.75, 0.5)),
        client=_FakeClient(),
    )
    assert disc_tap.person_1.uniform_color == "Black rashguard"
    assert disc_tap.person_1.bbox_norm[1] < disc_tap.person_2.bbox_norm[1]

    # Offline fallback without client and when ffmpeg returns None
    offline_cfg = Settings(environment="local", gemini_api_key="", runtime_dir=tmp_path)
    monkeypatch.setattr(ig, "extract_frame_jpeg", lambda _p, _t: None)
    disc_offline = ig.discover_match_identities(fake_mp4, offline_cfg, "job_off", client=None)
    assert disc_offline.detected_uniform == "gi"
    assert disc_offline.multi_pair_detected is False


def test_recalculate_match_after_swap_modes() -> None:
    base_match = {
        "id": "m_swap_1",
        "ruleset": "ibjjf_v6",
        "identity_needs_confirm": True,
        "athlete_a": {"name": "Jordan", "belt": "white", "gi": "white", "crop_asset_key": "k_a"},
        "athlete_b": {"name": "Radu", "belt": "white", "gi": "blue", "crop_asset_key": "k_b"},
        "winner": "A",
        "coach_summary": {
            "overview": "summary",
            "athlete_a": {"name": "Jordan", "gi": "white", "cues": ["a cue"], "cta_links": []},
            "athlete_b": {"name": "Radu", "gi": "blue", "cues": ["b cue"], "cta_links": []},
        },
        "events": [
            {"id": "e1", "video_sec": 30.0, "actor": "A", "call": "+2 PTS", "identity_confidence": "low"},
            {"id": "e2", "video_sec": 90.0, "actor": "B", "call": "+3 PTS", "identity_confidence": "high"},
            {"id": "e3", "video_sec": 150.0, "actor": "A", "call": "+4 PTS", "is_finish": True},
        ],
    }

    # Whole-match swap flips portraits, names, coach summaries, AND event actors
    swapped = ig.recalculate_match_after_swap(base_match, mode="whole_match", confirm_identity=True)
    assert swapped["identity_needs_confirm"] is False
    assert swapped["athlete_a"]["name"] == "Radu"
    assert swapped["athlete_b"]["name"] == "Jordan"
    assert swapped["athlete_a"]["avatar_url"] == "/api/matches/m_swap_1/athlete-crop/a"
    assert swapped["events"][0]["actor"] == "B"
    assert swapped["events"][1]["actor"] == "A"
    assert swapped["winner"] == "B"
    assert swapped["coach_summary"]["athlete_a"]["cues"] == ["b cue"]

    # Mid-match swap from t=80s keeps athletes fixed and flips only e2 & e3
    mid = ig.recalculate_match_after_swap(
        base_match,
        mode="from_timestamp",
        from_timestamp_sec=80.0,
        athlete_a_name="Jordan S",
        athlete_b_name="Radu D",
    )
    assert mid["athlete_a"]["name"] == "Jordan S"
    assert mid["events"][0]["actor"] == "A"
    assert mid["events"][1]["actor"] == "A"
    assert mid["events"][2]["actor"] == "B"
    assert mid["events"][1]["pts_a"] == 5
    assert mid["events"][2]["pts_b"] == 4
    assert mid["winner"] == "B"

    # Confirm-only clears identity_needs_confirm without flipping anything
    confirmed = ig.recalculate_match_after_swap(base_match, mode="confirm_only", confirm_identity=True)
    assert confirmed["identity_needs_confirm"] is False
    assert confirmed["events"][0]["actor"] == "A"

    # ADCC penalty deduction & non-finish winner calculation
    adcc_match = {
        **base_match,
        "ruleset": "adcc",
        "events": [
            {"id": "e1", "video_sec": 30.0, "actor": "A", "call": "+1 PEN"},
            {"id": "e2", "video_sec": 60.0, "actor": "B", "call": "+2 PTS"},
        ],
    }
    adcc_swapped = ig.recalculate_match_after_swap(adcc_match, mode="whole_match")
    assert adcc_swapped["winner"] == "A"
    assert adcc_swapped["events"][0]["pts_b"] == -1
    assert adcc_swapped["events"][1]["pts_a"] == 2


def test_identity_confirm_rediscover_crop_swap_repick_api_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(environment="local", gemini_api_key="", runtime_dir=tmp_path)
    app = create_app(cfg)
    client = TestClient(app)

    sample_jpg = _make_sample_jpeg()
    monkeypatch.setattr(ig, "probe_video_duration", lambda _p: 180.0)
    monkeypatch.setattr(ig, "extract_frame_jpeg", lambda _p, _t: sample_jpg)
    monkeypatch.setattr("rollmetrics.main._normalize_uploaded_video_720p", lambda p, *_a, **_kw: p)

    async def _fake_analyze(self: Any, *_a: Any, **kw: Any) -> dict[str, Any]:
        assert kw.get("identity_anchor") is not None
        return {
            "snapshot": {
                "division": MatchDivisionConfig().model_dump(mode="json"),
                "winner": "A",
                "timeline": [
                    {
                        "event_id": "ev-1",
                        "timestamp_sec": 45.0,
                        "actor": "A",
                        "raw_kind": "sweep",
                        "awarded_points": 2,
                        "identity_evidence": "white gi with beard",
                        "identity_confidence": "low",
                    }
                ],
            },
            "source_meta": {},
        }

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze)

    # 1. Init upload + place fake local video
    init_r = client.post(
        "/api/uploads/init",
        json={"filename": "openmat.mp4", "content_type": "video/mp4", "size_bytes": 128},
    )
    assert init_r.status_code == 200
    upload_id = init_r.json()["upload_id"]
    vid = tmp_path / "uploads" / f"{upload_id}.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"fake-mp4-video-content")

    # 2. Complete with pause_for_identity=True -> polls to awaiting_identity
    comp = client.post(
        "/api/uploads/complete",
        json={"upload_id": upload_id, "profile": "local", "async_mode": True, "pause_for_identity": True},
    )
    assert comp.status_code == 200
    job_id = comp.json()["job_id"]

    job_state: dict[str, Any] = {}
    for _ in range(40):
        job_state = client.get(f"/api/uploads/jobs/{job_id}").json()
        if job_state["status"] in {"awaiting_identity", "failed", "completed"}:
            break
        time.sleep(0.05)
    assert job_state["status"] == "awaiting_identity"
    assert job_state["discovery"]["keyframe_url"].startswith(f"/api/uploads/jobs/{job_id}/asset/keyframe")

    # 3. Fetch keyframe & crop assets
    for slot in ("keyframe", "raw", "p1", "p2"):
        ar = client.get(f"/api/uploads/jobs/{job_id}/asset/{slot}")
        assert ar.status_code == 200
        assert ar.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/uploads/jobs/{job_id}/asset/bad").status_code == 400

    # 4. Rediscover at new frame + tap points
    rd1 = client.post(f"/api/uploads/jobs/{job_id}/rediscover", json={"frame_sec": 22.0})
    assert rd1.status_code == 200
    rd2 = client.post(
        f"/api/uploads/jobs/{job_id}/rediscover",
        json={"point_a": [0.25, 0.5], "point_b": [0.75, 0.5]},
    )
    assert rd2.status_code == 200

    # 5. Confirm identity (picking person_2 as Athlete A!) -> polls to completed
    conf = client.post(
        f"/api/uploads/jobs/{job_id}/confirm-identity",
        json={
            "athlete_a_person": "person_2",
            "athlete_a_name": "Jordan Silva",
            "athlete_b_name": "Radu",
            "uniform": "gi",
            "belt": "white",
            "ruleset": "ibjjf_v6",
            "auto_proceeded": True,
        },
    )
    assert conf.status_code == 200

    for _ in range(40):
        job_state = client.get(f"/api/uploads/jobs/{job_id}").json()
        if job_state["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert job_state["status"] == "completed"
    match = job_state["match"]
    match_id = match["id"]
    assert match["athlete_a"]["name"] == "Jordan Silva"
    assert match["identity_needs_confirm"] is True
    assert match["events"][0]["identity_confidence"] == "low"

    # 6. Fetch athlete crops via match endpoint AND public share endpoint
    assert client.get(f"/api/matches/{match_id}/athlete-crop/a").status_code == 200
    assert client.get(f"/api/matches/{match_id}/athlete-crop/b").status_code == 200
    assert client.get(f"/api/matches/{match_id}/athlete-crop/z").status_code == 400

    sh = client.post(f"/api/matches/{match_id}/share")
    assert sh.status_code == 200
    share_tok = sh.json()["token"]
    pub = client.get(f"/api/share/{share_tok}").json()["match"]
    assert pub["athlete_a"]["avatar_url"] == f"/api/share/{share_tok}/athlete-crop/a"
    assert client.get(f"/api/share/{share_tok}/athlete-crop/a").status_code == 200
    assert client.get(f"/api/share/{share_tok}/athlete-crop/z").status_code == 400

    # 7. Swap athletes (whole match + mid-match)
    sw = client.post(
        f"/api/matches/{match_id}/swap-athletes",
        json={"mode": "whole_match", "confirm_identity": True},
    )
    assert sw.status_code == 200
    assert sw.json()["match"]["athlete_a"]["name"] == "Radu"
    assert sw.json()["match"]["identity_needs_confirm"] is False

    # 8. Repick identity opens a new awaiting_identity job referencing existing_match_id
    rp = client.post(f"/api/matches/{match_id}/repick-identity")
    assert rp.status_code == 200
    assert rp.json()["status"] == "awaiting_identity"
    assert rp.json()["existing_match_id"] == match_id

    # 9. Delete match cleans up crop assets
    crop_key_a = match["athlete_a"]["crop_asset_key"]
    assert client.delete(f"/api/matches/{match_id}").status_code == 200
    assert ig.load_identity_asset(cfg, crop_key_a) is None


def test_extract_frame_jpeg_and_windowed_reanchor_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rollmetrics.video import global_var_scorer as gv

    fake_mp4 = tmp_path / "long_roll.mp4"
    fake_mp4.write_bytes(b"0" * 4096)
    sample_jpg = _make_sample_jpeg()

    # Cover extract_frame_jpeg via mocked ffmpeg subprocess
    def _fake_subproc_run(cmd: list[str], **_kw: Any) -> Any:
        out_path = Path(cmd[-1])
        if out_path.suffix == ".jpg":
            out_path.write_bytes(sample_jpg)
        else:
            out_path.write_bytes(b"0" * 4096)
        return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(ig, "find_media_binary", lambda _b: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ig.subprocess, "run", _fake_subproc_run)
    jpg_bytes = ig.extract_frame_jpeg(fake_mp4, 5.0)
    assert jpg_bytes == sample_jpg

    # Cover score_video_global_var windowed re-anchoring (>360s) with precomputed_anchor
    monkeypatch.setattr(gv, "find_media_binary", lambda _b: "/usr/bin/ffmpeg")
    monkeypatch.setattr(gv.subprocess, "run", _fake_subproc_run)
    monkeypatch.setattr(gv, "compute_foreground_mat_crop_box", lambda *_a, **_kw: None)

    class _FakeFile:
        name = "files/seg_1"
        uri = "https://generativelanguage.googleapis.com/v1beta/files/seg_1"
        state = "ACTIVE"

    class _FakeFiles:
        def upload(self, **_kw: Any) -> _FakeFile:
            return _FakeFile()

        def get(self, **_kw: Any) -> _FakeFile:
            return _FakeFile()

        def delete(self, **_kw: Any) -> None:
            return None

    class _FakeInter:
        def create(self, **kw: Any) -> dict[str, Any]:
            schema = (kw.get("response_format") or {}).get("schema") or {}
            if "verified_events" in (schema.get("properties") or {}):
                return {
                    "text": json.dumps(
                        {
                            "verified_events": [
                                {
                                    "local_award_sec": 4.0,
                                    "actor": "A",
                                    "kind": "sweep",
                                    "hold_duration_sec": 3.5,
                                    "in_bounds": True,
                                    "confidence": 0.94,
                                    "reason": "clean sweep",
                                    "identity_evidence": "white gi with beard (left panel)",
                                    "identity_confidence": "high",
                                }
                            ],
                            "confirmed_match_ending_tap_or_dq": False,
                            "ended_by_regulation_horn_without_tap": False,
                        }
                    )
                }
            return {
                "text": json.dumps(
                    {
                        "summary": "window events",
                        "positional_dominance_leader": "A",
                        "events": [
                            {
                                "entry_sec": 12.0,
                                "timestamp_sec": 16.0,
                                "actor": "A",
                                "kind": "sweep",
                                "hold_duration_sec": 3.5,
                                "confidence": 0.95,
                                "summary": "sweep",
                            }
                        ],
                    }
                )
            }

    class _FakeClient:
        files = _FakeFiles()
        interactions = _FakeInter()

    anchor = IdentityAnchorCard(
        athlete_a_markers="White Gi, beard",
        athlete_b_markers="Blue Gi",
        composite_card_jpeg=sample_jpg,
        user_confirmed=True,
    )
    out = gv.score_video_global_var(
        fake_mp4,
        MatchDivisionConfig(),
        total_dur_override=500.0,
        genai_client=_FakeClient(),
        precomputed_anchor=anchor,
        settings=Settings(environment="local", gemini_api_key="k", runtime_dir=tmp_path),
    )
    assert len(out.events) >= 1
    assert out.events[0].identity_evidence == "white gi with beard (left panel)"
    assert out.events[0].identity_confidence == "high"

def test_identity_endpoints_gcs_helper_and_watch_history_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from rollmetrics import auth as auth_mod
    from rollmetrics import main as main_mod
    from rollmetrics.storage import RuntimeStateStore

    # 1. Watch-history edge cases in auth.py
    cfg_auth = Settings(environment="test", allow_local_dev_bypass=True, runtime_dir=tmp_path / "rt_auth")
    assert auth_mod.get_user_watched_videos(cfg_auth, "") == []
    assert auth_mod.get_user_watched_videos(cfg_auth, "nobody@example.com") == []
    assert auth_mod.record_user_watched_video(cfg_auth, "", "https://youtu.be/x") == []
    (cfg_auth.runtime_dir / "users.json").parent.mkdir(parents=True, exist_ok=True)
    (cfg_auth.runtime_dir / "users.json").write_text(
        json.dumps({"bad@example.com": {"watched_videos": "not-a-list"}}),
        encoding="utf-8",
    )
    assert auth_mod.get_user_watched_videos(cfg_auth, "bad@example.com") == []

    # 2. Remaining small helpers in identity_grounder.py + google_photos URL validation
    from rollmetrics.video.google_photos import is_valid_google_photos_base_url

    assert is_valid_google_photos_base_url("") is False
    assert is_valid_google_photos_base_url("http://lh3.googleusercontent.com/x") is False
    assert is_valid_google_photos_base_url("https://evil.example.com/x") is False
    assert is_valid_google_photos_base_url("https://lh3.googleusercontent.com/abc") is True
    assert ig.extract_frame_jpeg(tmp_path / "missing.mp4", 1.0) is None
    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not-a-real-mp4")
    assert ig.extract_frame_jpeg(bad_mp4, 1.0) is None
    with monkeypatch.context() as mp:
        mp.setattr(ig, "find_media_binary", lambda _name: None)
        assert ig.extract_frame_jpeg(bad_mp4, 1.0) is None
    with monkeypatch.context() as mp:
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kw: Any) -> Any:
            seen_cmds.append(cmd)
            out_path = Path(cmd[-1])
            out_path.write_bytes(_make_sample_jpeg())

            class _Proc:
                returncode = 0

            return _Proc()

        mp.setattr(ig.subprocess, "run", _fake_run)
        remote_jpg = ig.extract_frame_jpeg(
            "https://storage.googleapis.com/storage/v1/b/bkt/o/v.mp4?alt=media",
            12.0,
            http_headers="Authorization: Bearer tok\r\n",
        )
        assert remote_jpg is not None and len(remote_jpg) > 200
        assert "-headers" in seen_cmds[0]
        disc_remote = ig.discover_match_identities(
            tmp_path / "absent.mp4",
            Settings(environment="test", gemini_api_key="", runtime_dir=tmp_path / "rt_remote"),
            "rem_pref",
            remote_video_url="https://storage.googleapis.com/storage/v1/b/bkt/o/v.mp4?alt=media",
            remote_headers="Authorization: Bearer tok\r\n",
            known_duration_sec=500.0,
        )
        assert disc_remote.video_duration_sec == 500.0
    fallback_p = ig._parse_person_dict("invalid", (10.0, 20.0, 30.0, 40.0), "person_1")
    assert fallback_p.bbox_norm == (10.0, 20.0, 30.0, 40.0)

    # 3. Full FastAPI integration tests for all identity + share-crop + Google Photos pause endpoints
    cfg = Settings(
        environment="test",
        allow_local_dev_bypass=True,
        gemini_api_key="",
        gcs_bucket="test-bucket",
        owner_email="coach@example.com",
        runtime_dir=tmp_path / "rt_api",
    )
    app = main_mod.create_app(cfg)
    client = TestClient(app)
    store = RuntimeStateStore(cfg)

    sample_jpg = _make_sample_jpeg()
    k_kf = ig.save_identity_asset(cfg, "job1_keyframe", sample_jpg)
    k_raw = ig.save_identity_asset(cfg, "job1_raw", sample_jpg)
    k_p1 = ig.save_identity_asset(cfg, "job1_p1", sample_jpg)
    k_p2 = ig.save_identity_asset(cfg, "job1_p2", sample_jpg)

    local_mp4 = tmp_path / "clip.mp4"
    local_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    store.put_record(
        "upload_jobs",
        "job1",
        {
            "job_id": "job1",
            "owner_email": "coach@example.com",
            "status": "awaiting_identity",
            "progress": 38,
            "stage": "Confirm athletes",
            "normalized_local_path": str(local_mp4),
            "normalized_gcs_object": "uploads/job1.mp4",
            "raw_gcs_object": "uploads/job1_raw.mp4",
            "reserved_cost_usd": 0.05,
            "chosen_profile": "local",
            "sample_fps": 0.5,
            "meta": {"title": "Test Roll", "bucket": "my_matches"},
            "discovery": {
                "keyframe_sec": 12.0,
                "keyframe_asset_key": k_kf,
                "raw_keyframe_asset_key": k_raw,
                "person_1": {"label": "person_1", "crop_asset_key": k_p1, "uniform_color": "white gi"},
                "person_2": {"label": "person_2", "crop_asset_key": k_p2, "uniform_color": "blue gi"},
            },
        },
    )
    store.put_record(
        "upload_jobs",
        "otherjob",
        {"job_id": "otherjob", "owner_email": "other@example.com", "status": "awaiting_identity"},
    )

    # Asset endpoint validation + success + 404/403
    assert client.get("/api/uploads/jobs/bad..id/asset/p1").status_code == 400
    assert client.get("/api/uploads/jobs/job1/asset/badslot").status_code == 400
    assert client.get("/api/uploads/jobs/missingjob/asset/p1").status_code == 404
    r_asset = client.get("/api/uploads/jobs/job1/asset/p1")
    assert r_asset.status_code == 200
    assert r_asset.headers["content-type"] == "image/jpeg"

    # Non-admin check for 403 on asset / rediscover / confirm-identity
    monkeypatch.setattr(main_mod, "is_admin_user", lambda _u, _c: False)
    assert client.get("/api/uploads/jobs/otherjob/asset/p1").status_code == 403
    assert client.post("/api/uploads/jobs/otherjob/rediscover", json={}).status_code == 403
    assert client.post("/api/uploads/jobs/otherjob/confirm-identity", json={}).status_code == 403
    monkeypatch.setattr(main_mod, "is_admin_user", lambda _u, _c: True)

    # Missing asset 404
    store.put_record(
        "upload_jobs",
        "job_no_asset",
        {"job_id": "job_no_asset", "owner_email": "coach@example.com", "discovery": {}},
    )
    assert client.get("/api/uploads/jobs/job_no_asset/asset/p1").status_code == 404

    # Rediscover error + success + GCS download streaming path
    assert client.post("/api/uploads/jobs/bad..id/rediscover", json={}).status_code == 400
    assert client.post("/api/uploads/jobs/missingjob/rediscover", json={}).status_code == 404

    class _FakeStreamResp:
        def __init__(self, status_code: int, chunks: list[bytes]) -> None:
            self.status_code = status_code
            self._chunks = chunks

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        async def aiter_bytes(self, chunk_size: int = 1024):
            for c in self._chunks:
                yield c

    class _FakeAsyncClient:
        next_chunks: ClassVar[list[bytes]] = [b"0123456789"]

        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        def stream(self, _method: str, _url: str, **_kw: Any) -> _FakeStreamResp:
            return _FakeStreamResp(200, list(self.next_chunks))

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "fake-gcs-tok")

    # Force rediscover to pull from GCS when local file is absent
    store.put_record(
        "upload_jobs",
        "job_gcs",
        {
            "job_id": "job_gcs",
            "owner_email": "coach@example.com",
            "status": "awaiting_identity",
            "normalized_local_path": str(tmp_path / "not_on_disk.mp4"),
            "normalized_gcs_object": "uploads/job_gcs.mp4",
            "discovery": {"keyframe_sec": 10.0},
        },
    )
    r_redisc = client.post(
        "/api/uploads/jobs/job_gcs/rediscover",
        json={"point_a": [0.3, 0.5], "point_b": [0.7, 0.5]},
    )
    assert r_redisc.status_code == 200
    assert r_redisc.json()["job_id"] == "job_gcs"

    # Also exercise 0-byte GCS download cleanup branch
    _FakeAsyncClient.next_chunks = []
    store.put_record(
        "upload_jobs",
        "job_gcs_empty",
        {
            "job_id": "job_gcs_empty",
            "owner_email": "coach@example.com",
            "status": "awaiting_identity",
            "normalized_local_path": str(tmp_path / "empty_not_on_disk.mp4"),
            "normalized_gcs_object": "uploads/job_gcs_empty.mp4",
            "discovery": {},
        },
    )
    assert client.post("/api/uploads/jobs/job_gcs_empty/rediscover", json={"frame_sec": 5.0}).status_code == 200
    _FakeAsyncClient.next_chunks = [b"0123456789"]

    # Confirm-identity validation + happy path (with trim + GCS delete) + failure path
    assert client.post("/api/uploads/jobs/bad..id/confirm-identity", json={}).status_code == 400
    assert client.post("/api/uploads/jobs/missingjob/confirm-identity", json={}).status_code == 404

    monkeypatch.setattr(main_mod, "_normalize_uploaded_video_720p", lambda p, *_a, **_kw: p)
    monkeypatch.setattr(main_mod, "_delete_gcs_object", lambda *_a, **_kw: True)
    monkeypatch.setattr(main_mod, "_finalize_match_video_storage", lambda _p, entry, *_a, **_kw: entry)

    async def _fake_analyze_video(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "snapshot": {"division": {"athlete_a_name": "Alex", "athlete_b_name": "Jordan"}, "timeline": []},
            "events": [],
        }

    from rollmetrics.video.analyzer import MatchAnalyzer

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze_video)
    r_conf = client.post(
        "/api/uploads/jobs/job1/confirm-identity",
        json={
            "athlete_a_person": "person_2",
            "athlete_a_name": "Alex",
            "athlete_b_name": "Jordan",
            "trim_start_sec": 0.0,
            "trim_end_sec": 60.0,
        },
    )
    assert r_conf.status_code == 200
    for _ in range(40):
        rec = store.get_record("upload_jobs", "job1") or {}
        if rec.get("status") in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert (store.get_record("upload_jobs", "job1") or {}).get("status") == "completed"
    created_match = (store.get_record("upload_jobs", "job1") or {})["match"]
    mid = created_match["id"]

    # Confirm-identity background failure + spend reconciliation path
    async def _boom_analyze(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError("synthetic analysis failure")

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _boom_analyze)
    r_conf_fail = client.post("/api/uploads/jobs/job1/confirm-identity", json={"athlete_a_person": "person_1"})
    assert r_conf_fail.status_code == 200
    for _ in range(40):
        rec = store.get_record("upload_jobs", "job1") or {}
        if rec.get("status") == "failed":
            break
        time.sleep(0.05)
    assert (store.get_record("upload_jobs", "job1") or {}).get("status") == "failed"

    # Match athlete crop + share athlete crop endpoints
    assert client.get("/api/matches/bad..id/athlete-crop/a").status_code == 400
    assert client.get(f"/api/matches/{mid}/athlete-crop/z").status_code == 400
    r_crop = client.get(f"/api/matches/{mid}/athlete-crop/a")
    assert r_crop.status_code == 200
    assert r_crop.headers["content-type"] == "image/jpeg"

    r_share = client.post(f"/api/matches/{mid}/share")
    assert r_share.status_code == 200
    tok = r_share.json()["token"]
    assert client.get(f"/api/share/{tok}/athlete-crop/z").status_code == 400
    assert client.get("/api/share/nonexistent_tok/athlete-crop/a").status_code == 404
    assert client.get(f"/api/share/{tok}/athlete-crop/a").status_code == 200

    # Swap athletes (whole_match, from_timestamp_sec, confirm_only, local JSON fallback, 400/404/403)
    assert client.post("/api/matches/bad..id/swap-athletes", json={"mode": "whole_match"}).status_code == 400
    assert client.post("/api/matches/no_such_match/swap-athletes", json={"mode": "whole_match"}).status_code == 404
    r_sw = client.post(f"/api/matches/{mid}/swap-athletes", json={"mode": "whole_match"})
    assert r_sw.status_code == 200
    assert r_sw.json()["ok"] is True
    r_sw2 = client.post(
        f"/api/matches/{mid}/swap-athletes",
        json={"mode": "from_timestamp", "from_timestamp_sec": 30.0},
    )
    assert r_sw2.status_code == 200

    # Local JSON fallback when store record is removed
    store.delete_record("matches", mid)
    assert client.post(f"/api/matches/{mid}/swap-athletes", json={"mode": "confirm_only"}).status_code == 200

    # Repick identity (400/404/403/missing-video/success)
    assert client.post("/api/matches/bad..id/repick-identity").status_code == 400
    assert client.post("/api/matches/no_such_match/repick-identity").status_code == 404
    r_repick = client.post(f"/api/matches/{mid}/repick-identity")
    assert r_repick.status_code == 200
    assert r_repick.json()["status"] == "awaiting_identity"

    # Match with no video file returns 400 on repick
    store.put_record(
        "matches",
        "match_novid",
        {"id": "match_novid", "owner_email": "coach@example.com", "video_path": str(tmp_path / "gone.mp4")},
    )
    assert client.post("/api/matches/match_novid/repick-identity").status_code == 400

    # Missing crop asset returns 404 on both match and share crop endpoints
    r_share_nv = client.post("/api/matches/match_novid/share")
    assert r_share_nv.status_code == 200
    assert client.get("/api/matches/match_novid/athlete-crop/a").status_code == 404
    assert client.get(f"/api/share/{r_share_nv.json()['token']}/athlete-crop/a").status_code == 404

    # Google Photos async pause_for_identity=True path
    async def _fake_dl_gp(_tok: str, _url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return dest

    monkeypatch.setattr("rollmetrics.video.google_photos.download_google_photos_video", _fake_dl_gp)
    monkeypatch.setattr(main_mod, "_upload_match_mp4_to_gcs", lambda *_a, **_kw: "matches/gp.mp4")
    r_gp = client.post(
        "/api/uploads/google-photos/import",
        json={
            "access_token": "ya29.fake-google-photos-token",
            "base_url": "https://lh3.googleusercontent.com/demo",
            "filename": "roll.mp4",
            "async_mode": True,
            "pause_for_identity": True,
        },
    )
    assert r_gp.status_code == 200
    gp_jid = r_gp.json()["job_id"]
    for _ in range(40):
        grec = store.get_record("upload_jobs", gp_jid) or {}
        if grec.get("status") in {"awaiting_identity", "failed"}:
            break
        time.sleep(0.05)
    assert (store.get_record("upload_jobs", gp_jid) or {}).get("status") == "awaiting_identity"

    # Also exercise Google Photos background exception -> status="failed"
    async def _boom_dl_gp(_tok: str, _url: str, _dest: Path) -> Path:
        raise RuntimeError("photos download failed")

    monkeypatch.setattr("rollmetrics.video.google_photos.download_google_photos_video", _boom_dl_gp)
    r_gp_fail = client.post(
        "/api/uploads/google-photos/import",
        json={
            "access_token": "ya29.fake-google-photos-token",
            "base_url": "https://lh3.googleusercontent.com/demo",
            "filename": "roll.mp4",
            "async_mode": True,
            "pause_for_identity": True,
        },
    )
    assert r_gp_fail.status_code == 200
    gp_fjid = r_gp_fail.json()["job_id"]
    for _ in range(40):
        grec = store.get_record("upload_jobs", gp_fjid) or {}
        if grec.get("status") == "failed":
            break
        time.sleep(0.05)
    assert (store.get_record("upload_jobs", gp_fjid) or {}).get("status") == "failed"


def test_cloud_identity_cleanup_and_guard_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from rollmetrics import main as main_mod
    from rollmetrics.storage import RuntimeStateStore

    cfg = Settings(
        environment="cloud",
        allow_local_dev_bypass=True,
        gemini_api_key="fake-cloud-key",
        gcs_bucket="test-cloud-bucket",
        owner_email="coach@example.com",
        runtime_dir=tmp_path / "rt_cloud",
    )
    app = main_mod.create_app(cfg)
    monkeypatch.setattr(RuntimeStateStore, "cloud_sync_enabled", property(lambda _self: False))
    monkeypatch.setattr("rollmetrics.gcs_client.get_gcs_bearer_token", lambda: "")
    monkeypatch.setattr("rollmetrics.storage._shared_get_gcs_bearer_token", lambda: "")
    monkeypatch.setattr("rollmetrics.storage._get_gcs_bearer_token", lambda: "")
    monkeypatch.setattr(ig, "_get_gcs_bearer_token", lambda: "")
    store = RuntimeStateStore(cfg)

    fake_user: dict[str, Any] = {
        "email": "coach@example.com",
        "name": "Coach",
        "is_demo": False,
        "academy_id": "cta",
    }
    app.dependency_overrides[main_mod.require_user] = lambda: dict(fake_user)
    monkeypatch.setattr(main_mod, "is_admin_user", lambda _u, _c: False)

    client = TestClient(app)

    # 1. Non-admin 403 checks on annotation admin routes + swap/repick non-owner 403
    assert client.get("/api/admin/annotations/queue").status_code == 403
    assert client.get("/api/admin/annotations/video/m1").status_code == 403
    assert client.post("/api/admin/annotations/m1", json={}).status_code == 403
    assert client.get("/api/admin/annotations/export").status_code == 403

    store.put_record("matches", "other_m", {"id": "other_m", "owner_email": "someone@example.com"})
    assert client.post("/api/matches/other_m/swap-athletes", json={"mode": "whole_match"}).status_code == 403
    assert client.post("/api/matches/other_m/repick-identity").status_code == 403

    # 2. Demo watch-history branch + DEC record summary
    fake_user["is_demo"] = True
    r_demo_wh = client.post(
        "/api/me/watch-history",
        json={"url": "https://youtu.be/demo123", "title": "Demo Drill"},
    )
    assert r_demo_wh.status_code == 200
    fake_user["is_demo"] = False

    dec_summary = main_mod._build_personal_coaching_summary(
        [
            {
                "id": "m_dec",
                "owner_email": "coach@example.com",
                "bucket": "my_matches",
                "winner": "A",
                "win_label": "DEC",
                "athlete_a": {"name": "Coach"},
                "athlete_b": {"name": "Opp"},
                "events": [],
            }
        ],
        "coach@example.com",
    )
    assert "DEC" in str(dec_summary)

    # 3. Missing crop file on disk (crop_asset_key present, asset missing -> 404) + share GCS video proxy
    store.put_record(
        "matches",
        "m_cloud",
        {
            "id": "m_cloud",
            "owner_email": "coach@example.com",
            "bucket": "my_matches",
            "gcs_object": "matches/m_cloud.mp4",
            "athlete_a": {"name": "Coach", "crop_asset_key": "missing_crop_key_a"},
            "athlete_b": {"name": "Opp", "crop_asset_key": "missing_crop_key_b"},
            "events": [],
        },
    )
    assert client.get("/api/matches/m_cloud/athlete-crop/a").status_code == 404
    r_sh = client.post("/api/matches/m_cloud/share")
    assert r_sh.status_code == 200
    sh_tok = r_sh.json()["token"]
    assert client.get(f"/api/share/{sh_tok}/athlete-crop/a").status_code == 404

    async def _fake_proxy_range(**_kw: Any):
        from fastapi.responses import Response

        return Response(content=b"mp4bytes", status_code=206, media_type="video/mp4")

    monkeypatch.setattr(main_mod, "_proxy_gcs_object_range", _fake_proxy_range)
    assert client.get(f"/api/share/{sh_tok}/video").status_code == 206

    # 4. GCS download helper branches: empty token, then streaming download + cloud unlink on rediscover/repick/confirm
    class _FakeStreamResp:
        def __init__(self, chunks: list[bytes]) -> None:
            self.status_code = 200
            self._chunks = chunks

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        async def aiter_bytes(self, chunk_size: int = 1024):
            for c in self._chunks:
                yield c

    class _FakeAsyncClient:
        chunks: ClassVar[list[bytes]] = [b"\x00\x00\x00\x18ftypmp42"]

        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        def stream(self, _method: str, _url: str, **_kw: Any) -> _FakeStreamResp:
            return _FakeStreamResp(list(self.chunks))

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "")
    # No token -> repick cannot download from GCS -> 400
    assert client.post("/api/matches/m_cloud/repick-identity").status_code == 400

    # With token -> repick downloads from GCS and unlinks temp file in cloud mode
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "valid-cloud-tok")
    r_rp = client.post("/api/matches/m_cloud/repick-identity")
    assert r_rp.status_code == 200
    rp_jid = r_rp.json()["job_id"]

    # Cloud rediscover unlinks temp file
    assert client.post(f"/api/uploads/jobs/{rp_jid}/rediscover", json={"frame_sec": 3.0}).status_code == 200

    # Cloud confirm-identity: pulls from GCS, trims into distinct file, finalizes new gcs_object, deletes old, unlinks both
    trimmed_file = tmp_path / "trimmed_out.mp4"

    def _fake_norm_trim(_p: Path, *_a: Any, **_kw: Any) -> Path:
        trimmed_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return trimmed_file

    monkeypatch.setattr(main_mod, "_normalize_uploaded_video_720p", _fake_norm_trim)
    monkeypatch.setattr(main_mod, "_delete_gcs_object", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        main_mod,
        "_finalize_match_video_storage",
        lambda _p, entry, *_a, **_kw: {**entry, "gcs_object": "matches/final_new.mp4"},
    )

    async def _fake_analyze_ok(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"snapshot": {"division": {}, "timeline": []}, "events": []}

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze_ok)
    r_cc = client.post(
        f"/api/uploads/jobs/{rp_jid}/confirm-identity",
        json={"athlete_a_person": "person_1", "trim_start_sec": 1.0, "trim_end_sec": 20.0},
    )
    assert r_cc.status_code == 200
    for _ in range(40):
        rec = store.get_record("upload_jobs", rp_jid) or {}
        if rec.get("status") in {"completed", "failed"}:
            break
        time.sleep(0.05)
    assert (store.get_record("upload_jobs", rp_jid) or {}).get("status") == "completed"

    # 5. Google Photos session errors + cloud pause unlink + sync failure/spend reconciliation
    async def _raise_val(*_a: Any, **_kw: Any) -> Any:
        raise ValueError("bad google photos token")

    monkeypatch.setattr("rollmetrics.video.google_photos.create_picker_session", _raise_val)
    monkeypatch.setattr("rollmetrics.video.google_photos.poll_picker_session", _raise_val)
    assert (
        client.post("/api/uploads/google-photos/session", json={"access_token": "ya29.fake-google-photos-token"}).status_code
        == 400
    )
    assert (
        client.get(
            "/api/uploads/google-photos/session/sess123",
            headers={"X-Google-Photos-Token": "ya29.fake-google-photos-token"},
        ).status_code
        == 400
    )

    async def _fake_dl_gp(_tok: str, _url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return dest

    monkeypatch.setattr("rollmetrics.video.google_photos.download_google_photos_video", _fake_dl_gp)
    monkeypatch.setattr(main_mod, "_upload_match_mp4_to_gcs", lambda *_a, **_kw: "matches/gp_cloud.mp4")

    # Cloud pause_for_identity unlinks both saved_path and work_path
    r_gp_cloud = client.post(
        "/api/uploads/google-photos/import",
        json={
            "access_token": "ya29.fake-google-photos-token",
            "base_url": "https://lh3.googleusercontent.com/demo",
            "filename": "cloud_roll.mp4",
            "async_mode": True,
            "pause_for_identity": True,
        },
    )
    assert r_gp_cloud.status_code == 200
    gp_cjid = r_gp_cloud.json()["job_id"]
    for _ in range(40):
        grec = store.get_record("upload_jobs", gp_cjid) or {}
        if grec.get("status") in {"awaiting_identity", "failed"}:
            break
        time.sleep(0.05)
    assert (store.get_record("upload_jobs", gp_cjid) or {}).get("status") == "awaiting_identity"

    # Sync Google Photos import failing inside MatchAnalyzer reconciles cloud spend + unlinks files
    async def _boom_cloud_analyze(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError("cloud analyze boom")

    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _boom_cloud_analyze)
    with pytest.raises(RuntimeError, match="cloud analyze boom"):
        client.post(
            "/api/uploads/google-photos/import",
            json={
                "access_token": "ya29.fake-google-photos-token",
                "base_url": "https://lh3.googleusercontent.com/demo",
                "filename": "fail_roll.mp4",
                "profile": "cloud",
                "async_mode": False,
                "pause_for_identity": False,
            },
        )

    # 6. Cloud /api/uploads/complete with pause_for_identity=True (unlinks local + work) & sync failure (reconciles spend)
    r_init1 = client.post(
        "/api/uploads/init",
        json={"filename": "cloud_pause.mp4", "content_type": "video/mp4", "size_bytes": 128},
    )
    assert r_init1.status_code == 200
    uid1 = r_init1.json()["upload_id"]
    up_gcs1 = r_init1.json().get("gcs_object") or f"uploads/{uid1}.mp4"
    store.put_record(
        "upload_sessions",
        uid1,
        {"upload_id": uid1, "owner_email": "coach@example.com", "filename": "cloud_pause.mp4", "gcs_object": up_gcs1},
    )
    r_comp_pause = client.post(
        "/api/uploads/complete",
        json={"upload_id": uid1, "async_mode": True, "pause_for_identity": True},
    )
    assert r_comp_pause.status_code == 200
    cp_jid = r_comp_pause.json()["job_id"]
    for _ in range(40):
        rec = store.get_record("upload_jobs", cp_jid) or {}
        if rec.get("status") in {"awaiting_identity", "failed"}:
            break
        time.sleep(0.05)
    assert (store.get_record("upload_jobs", cp_jid) or {}).get("status") == "awaiting_identity"

    # Sync /api/uploads/complete in cloud mode exercises GCS download + cloud temp file cleanup
    r_init2 = client.post(
        "/api/uploads/init",
        json={"filename": "cloud_fail.mp4", "content_type": "video/mp4", "size_bytes": 128},
    )
    assert r_init2.status_code == 200
    uid2 = r_init2.json()["upload_id"]
    store.put_record(
        "upload_sessions",
        uid2,
        {"upload_id": uid2, "owner_email": "coach@example.com", "filename": "cloud_fail.mp4", "gcs_object": f"uploads/{uid2}.mp4"},
    )
    r_sync_cloud = client.post(
        "/api/uploads/complete",
        json={"upload_id": uid2, "async_mode": False, "pause_for_identity": False, "profile": "cloud"},
    )
    assert r_sync_cloud.status_code == 200

    # Highlight-reels saved_reels exception fallback
    orig_list_records = RuntimeStateStore.list_records

    def _boom_only_reels(self: RuntimeStateStore, collection: str, *a: Any, **kw: Any) -> Any:
        if collection == "highlight_reels":
            raise OSError("boom")
        return orig_list_records(self, collection, *a, **kw)

    monkeypatch.setattr(RuntimeStateStore, "list_records", _boom_only_reels)
    r_hr = client.get("/api/media/highlight-reel/plan/m_cloud")
    assert r_hr.status_code == 200
    assert r_hr.json()["saved_reels"] == []

    # Exercise _build_gcs_media_source empty bucket (5281) and _ensure_local_video_from_gcs empty token & 0-byte cleanup
    monkeypatch.setattr(RuntimeStateStore, "list_records", orig_list_records)
    cfg_nobkt = Settings(
        environment="test",
        allow_local_dev_bypass=True,
        gemini_api_key="",
        gcs_bucket="",
        owner_email="coach@example.com",
        runtime_dir=tmp_path / "rt_nobkt",
    )
    app_nb = main_mod.create_app(cfg_nobkt)
    RuntimeStateStore(cfg_nobkt).put_record(
        "matches",
        "m_nb",
        {"id": "m_nb", "owner_email": "coach@example.com", "gcs_object": "uploads/x.mp4"},
    )
    assert TestClient(app_nb).post("/api/matches/m_nb/repick-identity").status_code == 400

    # Confirm-identity with missing local file + empty GCS token and 0-byte GCS download
    monkeypatch.setattr(MatchAnalyzer, "analyze_video", _fake_analyze_ok)
    store.put_record(
        "upload_jobs",
        "job_empty_dl",
        {
            "job_id": "job_empty_dl",
            "owner_email": "coach@example.com",
            "status": "awaiting_identity",
            "normalized_local_path": str(tmp_path / "missing_dl.mp4"),
            "normalized_gcs_object": "uploads/empty.mp4",
            "discovery": {},
        },
    )
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "")
    assert client.post("/api/uploads/jobs/job_empty_dl/confirm-identity", json={"athlete_a_person": "person_1"}).status_code == 200
    for _ in range(30):
        if (store.get_record("upload_jobs", "job_empty_dl") or {}).get("status") in {"completed", "failed"}:
            break
        time.sleep(0.05)

    _FakeAsyncClient.chunks = []
    monkeypatch.setattr(main_mod, "_get_gcs_bearer_token", lambda: "valid-cloud-tok")
    assert client.post("/api/uploads/jobs/job_empty_dl/confirm-identity", json={"athlete_a_person": "person_1"}).status_code == 200
    for _ in range(30):
        if (store.get_record("upload_jobs", "job_empty_dl") or {}).get("status") in {"completed", "failed"}:
            break
        time.sleep(0.05)
    _FakeAsyncClient.chunks = [b"\x00\x00\x00\x18ftypmp42"]
