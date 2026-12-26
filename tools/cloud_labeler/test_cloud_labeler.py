"""Unit tests for the standalone Cloud Run Hand-Burst Multi-Annotator app and sync script."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent.parent
sys.path.insert(0, str(TOOL_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import app as labeler_app
import sync_cloud_hand_labels as sync_mod


class MockGcsStore:
    """In-memory mock mimicking GcsLabelStore persistence across app restarts."""

    def __init__(self, fail_writes: bool = False) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail_writes = fail_writes

    def list_annotators(self) -> list[str]:
        return sorted(self.objects.keys())

    def load_user_records(self, email: str) -> list[dict[str, Any]]:
        key = labeler_app.sanitize_email_filename(email)
        raw = self.objects.get(key)
        if not raw:
            return []
        return labeler_app.parse_jsonl_records(raw.decode("utf-8"))

    def save_user_records(self, email: str, records: list[dict[str, Any]]) -> None:
        if self.fail_writes:
            raise RuntimeError("Simulated GCS write failure")
        key = labeler_app.sanitize_email_filename(email)
        self.objects[key] = labeler_app.serialize_jsonl_records(records)


def _make_fixture_assets(tmp_path: Path, n_bursts: int = 4) -> tuple[Path, list[str]]:
    """Create a minimal realistic active-queue directory with crops_meta, priority, GIFs, and raw JPEGs."""
    assets_dir = tmp_path / "active_queue"
    gifs_dir = assets_dir / "gifs"
    raw_dir = assets_dir / "raw"
    gifs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    meta_lines: list[str] = []
    burst_ids: list[str] = []

    for idx in range(n_bursts):
        mid = f"match_{idx:02d}"
        match_raw = raw_dir / mid
        match_raw.mkdir(parents=True, exist_ok=True)
        arm = "right" if idx % 2 == 0 else "left"
        t_start = 10.0 + idx * 5.0
        bid = f"{mid}@0@{arm}@{t_start:.2f}"
        burst_ids.append(bid)

        for f_idx in range(4):
            fname = f"{mid}_f{f_idx:02d}.jpg"
            (match_raw / fname).write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
            meta_lines.append(
                json.dumps(
                    {
                        "kind": "crop",
                        "match_id": mid,
                        "event_id": f"Open {idx}",
                        "file": fname,
                        "t": round(t_start + f_idx * 0.1, 3),
                        "win_idx": 0,
                        "win_type": "p1a_hv_tight_uncertain",
                        "win_value": 2,
                        "rel_t": -1.0 + f_idx * 0.1,
                        "arm": arm,
                        "wr_up": 0.45,
                        "crop_px": 36,
                        "sharp": 150.0 + f_idx * 10.0,
                        "black_frac": 0.0,
                    }
                )
            )
        gif_name = f"{labeler_app.safe_burst_filename(bid)}.gif"
        (gifs_dir / gif_name).write_bytes(b"GIF89a\x01\x00\x01\x00\x00\x00\x00;")

    # Reverse priority order to verify exact priority.json ordering
    priority_order = list(reversed(burst_ids))
    (assets_dir / "crops_meta.jsonl").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    (assets_dir / "priority.json").write_text(json.dumps(priority_order), encoding="utf-8")
    return assets_dir, priority_order


def _fake_verifier(token: str, _request: Any, _audience: str | None) -> dict[str, Any]:
    tokens = {
        "tok-annotator1": {
            "email": "annotator1@example.com",
            "email_verified": True,
            "name": "Annotator One",
        },
        "tok-annotator2": {
            "email": "annotator2@example.com",
            "email_verified": True,
            "name": "Annotator Two",
        },
        "tok-outsider": {
            "email": "stranger@example.com",
            "email_verified": True,
            "name": "Stranger",
        },
        "tok-unverified": {
            "email": "annotator1@example.com",
            "email_verified": False,
            "name": "Unverified",
        },
    }
    if token not in tokens:
        raise ValueError("Invalid token")
    return tokens[token]


def _build_test_client(
    assets_dir: Path,
    store: MockGcsStore,
    *,
    env: str = "cloud",
    local_dev_email: str = "",
) -> TestClient:
    settings = labeler_app.LabelerSettings(
        env=env,
        google_client_id="test-client-id.apps.googleusercontent.com",
        allowlist_emails=("annotator1@example.com", "annotator2@example.com"),
        local_dev_email=local_dev_email,
        assets_dir=assets_dir,
        gcs_bucket="rollmetrics-media-store",
        gcs_prefix="hand_labels/active_queue_v1",
        local_state_dir=None,
    )
    fastapi_app = labeler_app.create_app(
        settings=settings,
        store=store,
        token_verifier=_fake_verifier,
    )
    return TestClient(fastapi_app)


def test_google_auth_and_allowlist_enforcement(tmp_path: Path) -> None:
    assets_dir, priority_order = _make_fixture_assets(tmp_path, n_bursts=3)
    store = MockGcsStore()

    with _build_test_client(assets_dir, store, env="cloud", local_dev_email="annotator1@example.com") as client:
        # Public routes work without auth
        hz = client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json()["n_bursts"] == 3
        assert client.get("/api/health").status_code == 200

        cfg = client.get("/api/auth/config")
        assert cfg.status_code == 200
        assert cfg.json()["google_client_id"] == "test-client-id.apps.googleusercontent.com"
        assert cfg.json()["local_dev_bypass"] is False  # strictly forbidden in cloud env

        assert client.get("/").status_code == 200

        # Missing token -> 401 across data and media routes
        assert client.get("/api/next").status_code == 401
        assert client.get("/api/bursts").status_code == 401
        assert client.get("/api/agreement").status_code == 401
        gif_name = f"{labeler_app.safe_burst_filename(priority_order[0])}.gif"
        assert client.get(f"/media/gif/{gif_name}").status_code == 401

        # Invalid token -> 401
        assert client.get("/api/next", headers={"Authorization": "Bearer bogus"}).status_code == 401

        # Unverified email -> 401
        assert (
            client.get("/api/next", headers={"Authorization": "Bearer tok-unverified"}).status_code
            == 401
        )

        # Valid Google account outside allowlist -> 403
        resp_403 = client.get("/api/next", headers={"Authorization": "Bearer tok-outsider"})
        assert resp_403.status_code == 403

        # Allowlisted Google account -> 200 and exact priority order
        resp_200 = client.get("/api/next", headers={"Authorization": "Bearer tok-annotator1"})
        assert resp_200.status_code == 200
        payload = resp_200.json()
        assert payload["burst_id"] == priority_order[0]
        assert "hud_value" not in payload  # blind labeling invariant

        # Media accessible via ?token= query param for <img> tags
        gif_ok = client.get(f"{payload['gif_url']}?token=tok-annotator1")
        assert gif_ok.status_code == 200
        assert gif_ok.headers["content-type"].startswith("image/gif")

        frame_ok = client.get(f"{payload['frame_urls'][0]}?token=tok-annotator1")
        assert frame_ok.status_code == 200
        assert frame_ok.headers["content-type"].startswith("image/jpeg")


def test_per_user_isolated_save_undo_and_reload_persistence(tmp_path: Path) -> None:
    assets_dir, priority_order = _make_fixture_assets(tmp_path, n_bursts=3)
    store = MockGcsStore()

    with _build_test_client(assets_dir, store) as client:
        ann1_h = {"Authorization": "Bearer tok-annotator1"}
        ann2_h = {"Authorization": "Bearer tok-annotator2"}

        # Annotator 1 labels burst 0 and burst 1
        r0 = client.post(
            "/api/label",
            headers=ann1_h,
            json={"burst_id": priority_order[0], "label": "two", "hand": "armband", "comment": "clear"},
        )
        assert r0.status_code == 200
        assert r0.json()["n_done"] == 1

        r1 = client.post(
            "/api/label",
            headers=ann1_h,
            json={"burst_id": priority_order[1], "label": "advantage", "hand": "no_armband"},
        )
        assert r1.status_code == 200
        assert r1.json()["n_done"] == 2

        # Annotator 2 is completely blind and still starts at priority_order[0]
        ann2_next = client.get("/api/next", headers=ann2_h)
        assert ann2_next.status_code == 200
        assert ann2_next.json()["burst_id"] == priority_order[0]
        assert ann2_next.json()["n_done"] == 0

        # Annotator 2 labels burst 0 differently
        t0 = client.post(
            "/api/label",
            headers=ann2_h,
            json={"burst_id": priority_order[0], "label": "three", "hand": "armband"},
        )
        assert t0.status_code == 200
        assert t0.json()["n_done"] == 1

        # Annotator 1 undoes burst 1 -> next returns burst 1 again; Annotator 2's label untouched
        undo = client.post("/api/undo", headers=ann1_h)
        assert undo.status_code == 200
        assert undo.json()["undone_burst_id"] == priority_order[1]
        assert undo.json()["n_done"] == 1

        ann1_next = client.get("/api/next", headers=ann1_h)
        assert ann1_next.json()["burst_id"] == priority_order[1]

    # Simulate Cloud Run cold restart hydrating from the same mock GCS store
    with _build_test_client(assets_dir, store) as reloaded_client:
        me_ann1 = reloaded_client.get("/api/me", headers={"Authorization": "Bearer tok-annotator1"}).json()
        me_ann2 = reloaded_client.get("/api/me", headers={"Authorization": "Bearer tok-annotator2"}).json()
        assert me_ann1["n_done"] == 1
        assert me_ann2["n_done"] == 1

        # Confirm next burst after reload is burst 1 for both
        assert (
            reloaded_client.get("/api/next", headers={"Authorization": "Bearer tok-annotator1"}).json()[
                "burst_id"
            ]
            == priority_order[1]
        )
        assert (
            reloaded_client.get("/api/next", headers={"Authorization": "Bearer tok-annotator2"}).json()[
                "burst_id"
            ]
            == priority_order[1]
        )


def test_storage_write_failure_does_not_corrupt_in_memory_state(tmp_path: Path) -> None:
    assets_dir, priority_order = _make_fixture_assets(tmp_path, n_bursts=2)
    store = MockGcsStore(fail_writes=True)
    with _build_test_client(assets_dir, store) as client:
        h = {"Authorization": "Bearer tok-annotator1"}
        resp = client.post(
            "/api/label",
            headers=h,
            json={"burst_id": priority_order[0], "label": "two", "hand": "armband"},
        )
        assert resp.status_code == 503
        # In-memory state must remain at 0 done
        assert client.get("/api/me", headers=h).json()["n_done"] == 0


def test_cohens_kappa_and_multi_annotator_agreement(tmp_path: Path) -> None:
    # Pure kappa unit checks
    assert labeler_app.compute_cohens_kappa(["two", "three", "four"], ["two", "three", "four"]) == 1.0
    assert labeler_app.compute_cohens_kappa(["two", "two"], ["two", "two"]) == 1.0
    partial_k = labeler_app.compute_cohens_kappa(
        ["two", "two", "three", "advantage"],
        ["two", "three", "three", "advantage"],
    )
    assert partial_k is not None
    assert 0.5 < partial_k < 0.8

    # End-to-end API agreement + disagreements check
    assets_dir, priority_order = _make_fixture_assets(tmp_path, n_bursts=4)
    store = MockGcsStore()

    with _build_test_client(assets_dir, store) as client:
        ann1_hdr = {"Authorization": "Bearer tok-annotator1"}
        ann2_hdr = {"Authorization": "Bearer tok-annotator2"}

        # Burst 0: exact + hand match ("two", "armband")
        # Burst 1: core match only ("penalty" vs "deduction" -> both core "penalty"), hand match
        # Burst 2: full label disagreement ("three" vs "four"), hand differs
        # Burst 3: only Annotator 1 labeled (not overlapping)
        ann1_votes = [
            (priority_order[0], "two", "armband"),
            (priority_order[1], "penalty", "no_armband"),
            (priority_order[2], "three", "armband"),
            (priority_order[3], "advantage", "unknown"),
        ]
        ann2_votes = [
            (priority_order[0], "two", "armband"),
            (priority_order[1], "deduction", "no_armband"),
            (priority_order[2], "four", "no_armband"),
        ]
        for bid, lbl, hnd in ann1_votes:
            assert client.post("/api/label", headers=ann1_hdr, json={"burst_id": bid, "label": lbl, "hand": hnd}).status_code == 200
        for bid, lbl, hnd in ann2_votes:
            assert client.post("/api/label", headers=ann2_hdr, json={"burst_id": bid, "label": lbl, "hand": hnd}).status_code == 200

        ag = client.get("/api/agreement", headers=ann1_hdr)
        assert ag.status_code == 200
        data = ag.json()

        assert data["n_overlap"] == 3
        assert data["exact_agree_count"] == 1
        assert data["exact_agreement_pct"] == pytest.approx(33.3, abs=0.1)
        assert data["core_agree_count"] == 2
        assert data["core_agreement_pct"] == pytest.approx(66.7, abs=0.1)
        assert data["hand_agree_count"] == 2
        assert data["hand_agreement_pct"] == pytest.approx(66.7, abs=0.1)
        assert data["n_label_disagreements"] == 2
        assert data["n_core_disagreements"] == 1
        assert len(data["disagreements"]) == 2
        assert data["core_cohens_kappa"] == pytest.approx(4 / 7, abs=1e-4)

        # Verify sync script consensus export (unanimous + adjudicated override)
        local_dir = tmp_path / "synced_labels"
        local_store = labeler_app.LocalDirLabelStore(local_dir)
        local_store.save_user_records("annotator1@example.com", store.load_user_records("annotator1@example.com"))
        local_store.save_user_records(
            "annotator2@example.com", store.load_user_records("annotator2@example.com")
        )

        adj_path = tmp_path / "adjudications.jsonl"
        adj_path.write_text(
            json.dumps({"burst_id": priority_order[2], "label": "four", "hand": "no_armband"}) + "\n",
            encoding="utf-8",
        )
        consensus_out = tmp_path / "consensus.jsonl"
        rc = sync_mod.main(
            [
                "--assets-dir",
                str(assets_dir),
                "--from-local-dir",
                str(local_dir),
                "--adjudications",
                str(adj_path),
                "--consensus-out",
                str(consensus_out),
            ]
        )
        assert rc == 0
        exported = labeler_app.parse_jsonl_records(consensus_out.read_text(encoding="utf-8"))
        by_bid = {r["burst_id"]: r for r in exported}
        # Burst 0 unanimous + Burst 2 adjudicated; Burst 1 disagreed on exact label; Burst 3 single-annotator
        assert set(by_bid.keys()) == {priority_order[0], priority_order[2]}
        assert by_bid[priority_order[0]]["consensus_source"] == "unanimous"
        assert by_bid[priority_order[0]]["label"] == "two"
        assert by_bid[priority_order[2]]["consensus_source"] == "adjudicated"
        assert by_bid[priority_order[2]]["label"] == "four"


def test_local_dev_bypass_and_media_path_traversal_guard(tmp_path: Path) -> None:
    assets_dir, _ = _make_fixture_assets(tmp_path, n_bursts=2)
    store = MockGcsStore()

    with _build_test_client(
        assets_dir, store, env="local", local_dev_email="annotator1@example.com"
    ) as client:
        assert client.get("/api/auth/config").json()["local_dev_bypass"] is True
        me = client.get("/api/me")
        assert me.status_code == 200
        assert me.json()["email"] == "annotator1@example.com"
        assert me.json()["auth_mode"] == "local_dev_bypass"

        # Path traversal attempts must be rejected
        assert client.get("/media/gif/..%2Fpriority.json").status_code == 404
        assert client.get("/media/frame/..%2Fpriority.json").status_code == 404


def test_match_context_page_api_and_bounded_range_streaming(tmp_path: Path) -> None:
    assets_dir, priority_order = _make_fixture_assets(tmp_path, n_bursts=2)
    fake_mp4 = tmp_path / "masked_v2.mp4"
    payload_bytes = b"0123456789ABCDEF" * 64  # 1024 bytes
    fake_mp4.write_bytes(payload_bytes)

    ctx_map = {
        "match_01": {
            "local_masked_path": str(fake_mp4),
            "video_id": "dQw4w9WgXcQ",
            "start_sec": 120.0,
            "duration_sec": 300.0,
            "tournament_name": "Test Open",
        }
    }
    (assets_dir / "match_context.json").write_text(json.dumps(ctx_map), encoding="utf-8")
    store = MockGcsStore()
    headers = {"Authorization": "Bearer tok-annotator1"}

    with _build_test_client(assets_dir, store, env="cloud") as client:
        # Context HTML page is reachable; API & video require verified allowlisted auth
        page = client.get("/match-context")
        assert page.status_code == 200
        assert "RollMetrics Match Context" in page.text

        bid = priority_order[0]  # match_01@0@left@15.00
        assert client.get(f"/api/match-context?burst_id={bid}").status_code == 401
        assert client.get("/media/match-video/match_01").status_code == 401

        nxt = client.get("/api/next", headers=headers)
        assert nxt.status_code == 200
        nxt_json = nxt.json()
        assert nxt_json["has_match_context"] is True
        assert nxt_json["match_context_url"].startswith("/match-context?burst_id=")

        ctx = client.get(f"/api/match-context?burst_id={bid}", headers=headers)
        assert ctx.status_code == 200
        cj = ctx.json()
        assert cj["match_id"] == "match_01"
        assert cj["lead_in_sec"] == 10.0  # t0=15.0 - 5.0
        assert cj["youtube_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=130s"
        assert cj["video_url"] == "/media/match-video/match_01"
        assert "hud_value" not in cj and "gt_pts" not in cj

        # HEAD + GET Range streaming via ?token= query auth (for <video src="...">)
        head_resp = client.head("/media/match-video/match_01?token=tok-annotator1", headers={"Range": "bytes=0-15"})
        assert head_resp.status_code == 206
        assert head_resp.headers["accept-ranges"] == "bytes"
        assert head_resp.headers["content-range"] == "bytes 0-15/1024"
        assert head_resp.headers["content-length"] == "16"

        get_resp = client.get("/media/match-video/match_01?token=tok-annotator1", headers={"Range": "bytes=16-31"})
        assert get_resp.status_code == 206
        assert get_resp.content == payload_bytes[16:32]
        assert get_resp.headers["content-range"] == "bytes 16-31/1024"

        # Verify bounded 4 MiB clamping helper directly for Cloud Run 32 MiB limit
        s, e = labeler_app.parse_bounded_byte_range("bytes=0-", 50 * 1024 * 1024)
        assert (s, e) == (0, labeler_app.MAX_RANGE_CHUNK_BYTES - 1)
        assert client.get("/media/match-video/unknown_match?token=tok-annotator1").status_code == 404


