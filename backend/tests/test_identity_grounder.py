"""Tests for Athlete Identity Discovery, Composite Reference Cards, and Swap/Repick APIs."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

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
