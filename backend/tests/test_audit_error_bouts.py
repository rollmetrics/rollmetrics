"""Unit and integration tests for the 1080p State-Graph vs OCR Mismatch Auditor."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/audit_error_bouts.py"
PAGE_PATH = REPO_ROOT / "scripts/audit_error_bouts_page.html"

_SPEC = importlib.util.spec_from_file_location("audit_error_bouts", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
audit_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit_mod)


def _write_synthetic_npz(path: Path, *, n_frames: int = 120, fps: float = 6.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(n_frames, dtype=np.float64) / fps
    ath_box = np.zeros((n_frames, 2, 4), dtype=np.float32)
    ath_box[:, 0] = [400, 450, 900, 900]
    ath_box[:, 1] = [420, 520, 920, 940]
    ath_kp = np.zeros((n_frames, 2, 17, 2), dtype=np.float32)
    ath_sc = np.full((n_frames, 2, 17), 0.8, dtype=np.float32)
    ath_has_pose = np.ones((n_frames, 2), dtype=bool)
    sam_used = np.ones(n_frames, dtype=bool)
    ref_kp = np.zeros((n_frames, 133, 2), dtype=np.float32)
    ref_kp[:, 5] = [100, 100]
    ref_kp[:, 6] = [180, 100]
    ref_kp[:, 9] = [95, 160]
    ref_kp[:, 10] = [185, 40]
    ref_kp[:, 11] = [110, 220]
    ref_kp[:, 12] = [170, 220]
    ref_crop = np.tile(np.array([100, 50, 400, 450], dtype=np.int32), (n_frames, 1))
    ref_has_kp = np.ones(n_frames, dtype=bool)

    fake_jpg_r = b"\xff\xd8\xff\xe0" + b"A" * 128 + b"\xff\xd9"
    fake_jpg_dr = b"\xff\xd8\xff\xe0" + b"B" * 128 + b"\xff\xd9"
    meta_bytes = json.dumps({"frame_hw": [1080, 1920], "fps": fps, "match_id": path.parent.name}).encode("utf-8")

    np.savez(
        path,
        t=t,
        ath_box=ath_box,
        ath_kp=ath_kp,
        ath_sc=ath_sc,
        ath_has_pose=ath_has_pose,
        sam_used=sam_used,
        ref_kp=ref_kp,
        ref_crop=ref_crop,
        ref_has_kp=ref_has_kp,
        r_frame=np.array([24, 60], dtype=np.int32),  # t=4.0s and t=10.0s
        r_arm=np.array([1, 0], dtype=np.int8),
        r_strict=np.array([True, False], dtype=bool),
        r_tile_ok=np.array([True, True], dtype=bool),
        r_ps=np.array([[0.88, 0.05, 0.02, 0.03, 0.02], [0.22, 0.65, 0.05, 0.04, 0.04]], dtype=np.float32),
        r_pv=np.array([[0.15, 0.75, 0.10], [0.70, 0.20, 0.10]], dtype=np.float32),
        r_crop_off=np.array([0, len(fake_jpg_r), 2 * len(fake_jpg_r)], dtype=np.int64),
        r_crop_jpeg=np.frombuffer(fake_jpg_r + fake_jpg_r, dtype=np.uint8),
        dr_t=np.array([4.1], dtype=np.float64),
        dr_arm=np.array([1], dtype=np.int8),
        dr_tile_ok=np.array([True], dtype=bool),
        dr_ps=np.array([[0.91, 0.02, 0.02, 0.02, 0.03]], dtype=np.float32),
        dr_pv=np.array([[0.10, 0.80, 0.10]], dtype=np.float32),
        dr_crop_off=np.array([0, len(fake_jpg_dr)], dtype=np.int64),
        dr_crop_jpeg=np.frombuffer(fake_jpg_dr, dtype=np.uint8),
        meta_json=np.frombuffer(meta_bytes, dtype=np.uint8),
    )


def _build_fixture_store(tmp_path: Path) -> Any:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    cal_jsonl = tmp_path / "dataset_hd_cal.jsonl"
    feat_root = tmp_path / "feature_cache"
    clip_cache = tmp_path / "clips"
    audit_out = tmp_path / "error_audit_v1.jsonl"

    cal_rows = [
        {
            "match_id": "fac_smoothcomp_test_001",
            "split": "calibration",
            "hud_template": "smoothcomp_sauevents",
            "event_name": "Test Open",
            "athlete_a": "Alice",
            "athlete_b": "Bob",
            "belt": "black",
            "uniform": "gi",
            "start_sec": 100.0,
            "duration_sec": 20.0,
            "mask_version": "v1",
            "gcs_masked_uri": "gs://fake-bucket/fac_smoothcomp_test_001/masked.mp4",
            "ground_truth": {
                "points_a": 7,
                "points_b": 0,
                "timeline_events": [
                    {"match_elapsed_sec": 7.0, "video_sec": 107.0, "pts_delta": 3, "athlete": "A", "match_clock_str": "4:53"},
                    {"match_elapsed_sec": 17.0, "video_sec": 117.0, "pts_delta": 4, "athlete": "A", "match_clock_str": "4:43"},
                ],
            },
        },
        {
            "match_id": "fac_ibjjf_hud_test_002",
            "split": "calibration",
            "hud_template": "ibjjf_hud",
            "event_name": "IBJJF Test",
            "athlete_a": "Carol",
            "athlete_b": "Dan",
            "belt": "purple",
            "uniform": "nogi",
            "start_sec": 0.0,
            "duration_sec": 20.0,
            "mask_version": "v2",
            "gcs_masked_uri": "gs://fake-bucket/fac_ibjjf_hud_test_002/masked_v2.mp4",
            "ground_truth": {
                "points_a": 0,
                "points_b": 0,
                "timeline_events": [],
            },
        },
        {
            "match_id": "fac_should_never_load_heldout",
            "split": "heldout",
            "hud_template": "cbjj_hud",
            "duration_sec": 20.0,
            "ground_truth": {"points_a": 20, "points_b": 0, "timeline_events": []},
        },
    ]
    cal_jsonl.write_text("\n".join(json.dumps(r) for r in cal_rows) + "\n", encoding="utf-8")

    shards = [
        {
            "match_id": "fac_smoothcomp_test_001",
            "video_id": "vid1",
            "hud_template": "smoothcomp_sauevents",
            "uniform": "gi",
            "duration_sec": 20.0,
            "gt_pts": [7, 0],
            "cv_pts": [3, 0],
            "cv_adv": [0, 0],
            "cv_pen": [0, 0],
            "pts_mae_best_side": 2.0,
            "ref_visible_pct": 95.0,
            "events": [
                {"t_start": 4.0, "t_end": 5.0, "duration_sec": 1.0, "kind": "three_fingers_vertical", "arm": "right", "confidence": 0.92},
            ],
            "state_transitions": [
                {"t_sec": 4.0, "from_state": "GUARD", "to_state": "SIDE_CONTROL", "event": "GUARD_PASS", "pts": 3, "stabilization_sec": 3.0},
            ],
        },
        {
            "match_id": "fac_ibjjf_hud_test_002",
            "video_id": "vid2",
            "hud_template": "ibjjf_hud",
            "uniform": "nogi",
            "duration_sec": 20.0,
            "gt_pts": [0, 0],
            "cv_pts": [2, 0],
            "cv_adv": [0, 0],
            "cv_pen": [0, 0],
            "pts_mae_best_side": 1.0,
            "ref_visible_pct": 88.0,
            "events": [
                {"t_start": 10.0, "t_end": 11.0, "duration_sec": 1.0, "kind": "two_fingers_vertical", "arm": "left", "confidence": 0.71},
            ],
            "state_transitions": [],
        },
        {
            "match_id": "fac_should_never_load_heldout",
            "video_id": "vid3",
            "hud_template": "cbjj_hud",
            "uniform": "gi",
            "duration_sec": 20.0,
            "gt_pts": [20, 0],
            "cv_pts": [0, 0],
            "pts_mae_best_side": 10.0,
            "events": [],
        },
    ]
    for s in shards:
        (shards_dir / f"{s['match_id']}.json").write_text(json.dumps(s), encoding="utf-8")

    _write_synthetic_npz(feat_root / "hudmask_v1" / "fac_smoothcomp_test_001" / "features.npz")
    _write_synthetic_npz(feat_root / "hudmask_v2" / "fac_ibjjf_hud_test_002" / "features.npz")

    def fake_downloader(gcs_uri: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # 5 MiB synthetic MP4 payload to verify 4 MiB chunk capping
        dest.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"X" * (5 * 1024 * 1024))

    return audit_mod.ErrorAuditStore(
        shards_dir=shards_dir,
        cal_jsonl=cal_jsonl,
        feature_cache_root=feat_root,
        clip_cache_dir=clip_cache,
        audit_out=audit_out,
        top_k=50,
        gcs_downloader=fake_downloader,
    )


def test_refuses_heldout_dataset_and_filters_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="heldout"):
        audit_mod.ErrorAuditStore(
            shards_dir=tmp_path,
            cal_jsonl=tmp_path / "dataset_hd_heldout.jsonl",
            feature_cache_root=tmp_path,
            clip_cache_dir=tmp_path,
            audit_out=tmp_path / "out.jsonl",
        )

    store = _build_fixture_store(tmp_path)
    ids = [b["match_id"] for b in store.bouts]
    assert ids == ["fac_smoothcomp_test_001", "fac_ibjjf_hud_test_002"]
    assert "fac_should_never_load_heldout" not in store.by_id


def test_event_matching_window_and_diagnostics(tmp_path: Path) -> None:
    store = _build_fixture_store(tmp_path)
    d1 = store.get_bout_detail("fac_smoothcomp_test_001")
    assert d1 is not None
    tl = d1["timeline"]
    assert len(tl) == 2
    assert tl[0]["status"] == "matched"
    assert tl[0]["pts_gt"] == 3 and tl[0]["pts_cv"] == 3 and not tl[0]["pts_mismatch"]
    assert tl[0]["lag_sec"] == 3.0
    assert tl[0]["diag"]["r_hits"] >= 1
    assert tl[0]["diag"]["r_strict_hits"] == 1
    assert tl[0]["diag"]["p_points_max"] == pytest.approx(0.91, abs=0.01)
    assert tl[0]["diag"]["sg_state"] in audit_mod.SoftIBJJFStateGraph.__doc__ or isinstance(tl[0]["diag"]["sg_state"], str)
    assert len(tl[0]["diag"]["crops"]) >= 1

    assert tl[1]["status"] == "missed_gt"
    assert tl[1]["pts_gt"] == 4 and tl[1]["pts_cv"] == 0

    d2 = store.get_bout_detail("fac_ibjjf_hud_test_002")
    assert d2 is not None
    assert len(d2["timeline"]) == 1
    assert d2["timeline"][0]["status"] == "phantom_cv"
    assert d2["error_type"] == "zero_gt_fp"


def test_parse_byte_range_contract() -> None:
    size = 10 * 1024 * 1024
    assert audit_mod.parse_byte_range("bytes=0-", size) == (0, 4 * 1024 * 1024 - 1)
    assert audit_mod.parse_byte_range("bytes=0-1", size) == (0, 1)
    assert audit_mod.parse_byte_range("bytes=-512", size) == (size - 512, size - 1)
    assert audit_mod.parse_byte_range(f"bytes={size}-", size) is None


def test_http_endpoints_votes_summary_and_206_video(tmp_path: Path) -> None:
    store = _build_fixture_store(tmp_path)
    server = audit_mod.create_server(store, host="127.0.0.1", port=0, page_path=PAGE_PATH)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. HTML pages
        for route in ("/", "/summary"):
            with urllib.request.urlopen(f"{base}{route}") as resp:
                assert resp.status == 200
                body = resp.read().decode("utf-8")
                assert "RollMetrics" in body

        # 2. Queue filter tabs
        with urllib.request.urlopen(f"{base}/api/queue?tab=all") as resp:
            q_all = json.loads(resp.read())
            assert q_all["total_top_k"] == 2
            assert q_all["tab_counts"]["deficit"] == 1
            assert q_all["tab_counts"]["over_count"] == 1
            assert q_all["tab_counts"]["smoothcomp"] == 1
            assert q_all["tab_counts"]["ibjjf_cbjj"] == 1

        with urllib.request.urlopen(f"{base}/api/queue?tab=over_count") as resp:
            q_over = json.loads(resp.read())
            assert [i["match_id"] for i in q_over["items"]] == ["fac_ibjjf_hud_test_002"]

        # 3. Native JPEG crop endpoint
        with urllib.request.urlopen(f"{base}/api/crop/fac_smoothcomp_test_001/r/0") as resp:
            assert resp.status == 200
            assert resp.headers["Content-Type"] == "image/jpeg"
            jpg = resp.read()
            assert jpg.startswith(b"\xff\xd8")

        # 4. Vote + append-only persistence + summary aggregation + undo
        vote_req = urllib.request.Request(
            f"{base}/api/vote",
            data=json.dumps(
                {
                    "match_id": "fac_smoothcomp_test_001",
                    "event_id": "missed_gt1",
                    "root_cause": "raise_missed_by_cv",
                    "note": "ref clearly raised 4 fingers",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(vote_req) as resp:
            vres = json.loads(resp.read())
            assert vres["ok"] is True
            assert vres["summary"]["total_votes"] == 1
            assert vres["summary"]["counts_by_cause"]["raise_missed_by_cv"] == 1
            assert vres["summary"]["by_family"]["smoothcomp"]["raise_missed_by_cv"] == 1

        with urllib.request.urlopen(f"{base}/api/summary") as resp:
            sdata = json.loads(resp.read())
            assert sdata["audited_bouts"] == 1
            assert sdata["mae_impact_by_cause"]["raise_missed_by_cv"] == 2.0

        undo_req = urllib.request.Request(
            f"{base}/api/vote",
            data=json.dumps({"action": "undo", "match_id": "fac_smoothcomp_test_001"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(undo_req) as resp:
            ures = json.loads(resp.read())
            assert ures["ok"] is True
            assert ures["summary"]["total_votes"] == 0
        # Append-only log preserves both vote and undo lines
        assert len(store.audit_out.read_text(encoding="utf-8").splitlines()) == 2

        # 5. Video 206 Partial Content bounded to <= 4 MiB
        req_206 = urllib.request.Request(
            f"{base}/video/fac_smoothcomp_test_001",
            headers={"Range": "bytes=0-"},
        )
        with urllib.request.urlopen(req_206) as resp:
            assert resp.status == 206
            assert resp.headers["Accept-Ranges"] == "bytes"
            assert resp.headers["Content-Range"].startswith("bytes 0-4194303/")
            chunk = resp.read()
            assert len(chunk) == 4 * 1024 * 1024
            assert chunk.startswith(b"\x00\x00\x00\x18ftypmp42")

        # 6. Video 416 on out-of-range
        req_416 = urllib.request.Request(
            f"{base}/video/fac_smoothcomp_test_001",
            headers={"Range": "bytes=999999999-"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_416)
        assert exc_info.value.code == 416
    finally:
        server.shutdown()
        server.server_close()


def test_real_v23_calibration_manifest_smoke(tmp_path: Path) -> None:
    if not audit_mod.DEFAULT_SHARDS_DIR.is_dir() or not audit_mod.DEFAULT_CAL_JSONL.is_file():
        pytest.skip("Local v2.3 calibration shards not present")
    store = audit_mod.ErrorAuditStore(
        audit_out=tmp_path / "audit.jsonl",
        clip_cache_dir=tmp_path / "clips",
        top_k=50,
    )
    assert len(store.bouts) == 50
    assert store.bouts[0]["mae"] >= store.bouts[-1]["mae"] >= 2.0
    top_detail = store.get_bout_detail(store.bouts[0]["match_id"])
    assert top_detail is not None
    assert len(top_detail["timeline"]) >= 1
    assert all(ev["diag"]["has_features"] for ev in top_detail["timeline"])


def test_event_queue_loop_window_and_plain_english_questions(tmp_path: Path) -> None:
    store = _build_fixture_store(tmp_path)
    eq = store.get_event_queue()
    assert eq["total_events"] == 2
    assert eq["audited_events"] == 0
    assert eq["next_index"] == 0

    first = eq["items"][0]
    assert first["match_id"] == "fac_smoothcomp_test_001"
    assert first["status"] == "missed_gt"
    assert first["loop_start"] == 11.0
    assert first["loop_end"] == 19.0
    assert "OCR scoreboard jumped +4 pts here, and CV missed it." in first["question"]

    second = eq["items"][1]
    assert second["match_id"] == "fac_ibjjf_hud_test_002"
    assert second["status"] == "phantom_cv"
    assert second["loop_start"] == 4.0
    assert second["loop_end"] == 12.0
    assert "CV called +2 pts here, and the scoreboard did not change." in second["question"]

    q_mismatch = audit_mod.build_event_question(
        {"status": "matched", "pts_gt": 4, "pts_cv": 2, "pts_mismatch": True}
    )
    assert "OCR says +4 pts here, CV called +2 pts." in q_mismatch

    detail = store.get_event_detail(first["match_id"], first["event_id"])
    assert detail is not None
    assert detail["loop_start"] == 11.0 and detail["loop_end"] == 19.0

    # Verify new combined button code saves cleanly
    res = store.record_vote(
        {
            "match_id": second["match_id"],
            "event_id": second["event_id"],
            "root_cause": "procedural_or_other_mat_fp",
        }
    )
    assert res["ok"] is True
    assert res["summary"]["counts_by_cause"]["procedural_or_other_mat_fp"] == 1


def test_zero_em_dashes_in_auditor_files() -> None:
    for path in (SCRIPT_PATH, PAGE_PATH):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found forbidden em-dash in {path}"
