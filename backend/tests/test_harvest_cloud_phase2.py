"""Unit tests for Cloud Run Phase 2 sharded harvesting, GCS streaming Phase 1, and shard merging."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_PATH = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json"


def _load_harvester() -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("harvest_train_v1", REPO_ROOT / "scripts/harvest_train_v1.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_sample_row(match_id: str, video_id: str, fam: str = "ibjjf_hud") -> dict[str, Any]:
    return {
        "match_id": match_id,
        "split": "train",
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "event_id": video_id,
        "event_name": f"Open {video_id}",
        "source": "IBJJF TV",
        "footage_type": "broadcast_masked",
        "hud_template": fam,
        "hud_family": fam,
        "mask_version": "v2",
        "hd_height": 1080,
        "clip_fps": 30.0,
        "start_sec": 10.0,
        "end_sec": 210.0,
        "duration_sec": 200.0,
        "end_reason": "clock_zero",
        "clock_at_end": "0:00",
        "athlete_a": "Lucas Silva",
        "athlete_b": "Marco Costa",
        "belt": "black",
        "uniform": "gi",
        "age_division": "adult",
        "division": "adult black gi",
        "ground_truth": {
            "points_a": 2,
            "adv_a": 0,
            "pen_a": 0,
            "points_b": 0,
            "adv_b": 0,
            "pen_b": 0,
            "winner": "A",
            "method": "points",
            "timeline_events": [],
        },
        "ground_truth_source": "rapidocr_onnx_8fps_v1",
        "web_crossval": None,
        "vlm_cost_usd": 0.0,
        "leakage_check_passed": True,
        "verify_frames_checked": 12,
        "gcs_masked_uri": f"gs://rollmetrics-ibjjf-vault/train_clips_hd/{match_id}/masked_v2.mp4",
        "gcs_hud_card_uri": f"gs://rollmetrics-ibjjf-vault/train_clips_hd/{match_id}/hud_card.jpg",
        "created_at_utc": "2026-12-09T12:00:00+00:00",
    }


def test_deterministic_sharding_partitions_25_streams_zero_dups_full_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    H = _load_harvester()
    prefix = "gs://rollmetrics-ibjjf-vault/harvest_staged/wave6"
    raw_uris = [f"{prefix}/vid_{i:02d}/stage_meta.json" for i in reversed(range(25))]
    raw_uris.extend(
        [
            f"{prefix}/_shards/stage_meta.json",
            f"{prefix}/_tmp/stage_meta.json",
        ]
    )
    monkeypatch.setattr(H, "_gcs_ls", lambda _gcloud, _pat, **_kw: sorted(raw_uris))

    discovered = H.discover_gcs_staged_streams("gcloud", prefix)
    assert len(discovered) == 25
    assert [d["video_id"] for d in discovered] == [f"vid_{i:02d}" for i in range(25)]

    for task_count in (1, 12, 25):
        seen: list[str] = []
        per_task_sizes: list[int] = []
        for task_idx in range(task_count):
            assigned = H.shard_items_for_task(discovered, task_index=task_idx, task_count=task_count)
            per_task_sizes.append(len(assigned))
            seen.extend(item["video_id"] for item in assigned)
        assert len(seen) == 25
        assert len(set(seen)) == 25
        assert set(seen) == {f"vid_{i:02d}" for i in range(25)}
        assert max(per_task_sizes) - min(per_task_sizes) <= 1

    with pytest.raises(ValueError, match="task_count"):
        H.shard_items_for_task(discovered, task_index=0, task_count=0)
    with pytest.raises(ValueError, match="task_index"):
        H.shard_items_for_task(discovered, task_index=12, task_count=12)


def test_idempotent_shard_merge_deduplicates_all_four_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    H = _load_harvester()
    out_dir = tmp_path / "train_v1"
    state = H.TrainCorpusState(out_dir)

    existing_row = _make_sample_row("trn_ibjjf_hud_vidA_00100", "vidA", "ibjjf_hud")
    assert state.record_bout(
        existing_row,
        [{"match_id": "trn_ibjjf_hud_vidA_00100", "kind": "points", "side": "A", "value": 2, "hud_t": 40.0}],
    )
    state.record_stream({"video_id": "vidA", "hud_family": "ibjjf_hud", "status": "completed", "bouts_uploaded": 1})

    shard_1 = {
        "schema_version": "harvest_shard_v1",
        "video_id": "vidA",
        "hud_family": "ibjjf_hud",
        "completed_at_utc": "2026-12-09T12:10:00+00:00",
        "stream_record": {"video_id": "vidA", "hud_family": "ibjjf_hud", "status": "completed", "bouts_uploaded": 2},
        "dataset_rows": [
            existing_row,  # duplicate match_id must be skipped
            _make_sample_row("trn_ibjjf_hud_vidA_00500", "vidA", "ibjjf_hud"),
        ],
        "event_labels": [
            {"match_id": "trn_ibjjf_hud_vidA_00100", "kind": "points", "side": "A", "value": 2, "hud_t": 40.0},
            {"match_id": "trn_ibjjf_hud_vidA_00500", "kind": "points", "side": "A", "value": 3, "hud_t": 85.0},
        ],
    }
    shard_2 = {
        "schema_version": "harvest_shard_v1",
        "video_id": "vidB",
        "hud_family": "cbjj_hud",
        "completed_at_utc": "2026-12-09T12:11:00+00:00",
        "stream_record": {"video_id": "vidB", "hud_family": "cbjj_hud", "status": "completed", "bouts_uploaded": 2},
        "dataset_rows": [
            _make_sample_row("trn_cbjj_hud_vidB_00200", "vidB", "cbjj_hud"),
            _make_sample_row("trn_cbjj_hud_vidB_00600", "vidB", "cbjj_hud"),
        ],
        "event_labels": [
            {"match_id": "trn_cbjj_hud_vidB_00200", "kind": "points", "side": "B", "value": 2, "hud_t": 55.0},
            {"match_id": "trn_cbjj_hud_vidB_00600", "kind": "points", "side": "A", "value": 4, "hud_t": 120.0},
        ],
    }

    summary = H.merge_shard_payloads_into_state([shard_2, shard_1], state)
    assert summary["shards_processed"] == 2
    assert summary["new_bouts"] == 3
    assert summary["duplicate_bouts_skipped"] == 1
    assert summary["new_events"] == 3
    assert summary["new_streams"] == 1
    assert summary["duplicate_streams_skipped"] == 1
    assert summary["total_bouts"] == 4
    assert summary["total_streams"] == 2
    assert summary["by_family"] == {"cbjj_hud": 2, "ibjjf_hud": 2}

    snap_dataset = state.dataset_path.read_text(encoding="utf-8")
    snap_events = state.events_path.read_text(encoding="utf-8")
    snap_streams = state.streams_path.read_text(encoding="utf-8")
    snap_splits = state.splits_path.read_text(encoding="utf-8")
    assert len(snap_dataset.splitlines()) == 4
    assert len(snap_events.splitlines()) == 4
    assert len(snap_streams.splitlines()) == 2
    assert json.loads(snap_splits)["counts"]["total_bouts"] == 4

    # Re-running merge via CLI --merge-gcs-shards is 100% idempotent (0 new rows, identical files).
    shards_prefix = "gs://rollmetrics-ibjjf-vault/harvest_staged/wave6/_shards"
    payload_by_uri = {
        f"{shards_prefix}/vidA.json": shard_1,
        f"{shards_prefix}/vidB.json": shard_2,
    }
    monkeypatch.setattr(H, "_find_tool", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(H, "_gcs_ls", lambda _g, _p, **_kw: sorted(payload_by_uri.keys()))

    def _fake_dl(_g: str, uri: str, dst: Path, **_kw: Any) -> bool:
        dst.write_text(json.dumps(payload_by_uri[uri]), encoding="utf-8")
        return True

    monkeypatch.setattr(H, "_gcs_download_file", _fake_dl)
    if not TEMPLATES_PATH.is_file():
        pytest.skip("Private scoreboard_v2 manifests not present in public checkout")
    rc = H.main(["--merge-gcs-shards", shards_prefix, "--out-dir", str(out_dir)])
    assert rc == 0
    assert state.dataset_path.read_text(encoding="utf-8") == snap_dataset
    assert state.events_path.read_text(encoding="utf-8") == snap_events
    assert state.streams_path.read_text(encoding="utf-8") == snap_streams
    assert state.splits_path.read_text(encoding="utf-8") == snap_splits


def test_stage_gcs_prefix_deletes_local_on_success_and_retains_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    H = _load_harvester()
    rows = [
        {
            "video_id": f"{fam[:4]}_stream_{i}",
            "url": f"https://www.youtube.com/watch?v={fam[:4]}_stream_{i}",
            "hud_family": fam,
            "title": f"Tournament {fam} {i} | Mat {i + 1}",
            "event_hint": f"Tournament {fam} {i}",
            "mat_hint": f"Mat {i + 1}",
            "duration_sec": 28800,
            "estimated_bouts": 40 - i,
        }
        for fam in H.CORE_FAMILIES
        for i in range(2)
    ]
    queue_path = tmp_path / "queue.jsonl"
    queue_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bench_path = tmp_path / "bench.jsonl"
    bench_path.write_text("", encoding="utf-8")
    cookies = tmp_path / "youtube_cookies_master.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    staged_dir = tmp_path / "local_stage"
    out_dir = tmp_path / "out"
    stage_gcs = "gs://rollmetrics-ibjjf-vault/harvest_staged/wave6"

    uploaded_objects: dict[str, bytes] = {}
    upload_order: list[str] = []

    def _fake_download(**kwargs: Any) -> dict[str, Any]:
        dst_mp4: Path = kwargs["dst_mp4"]
        dst_mp4.parent.mkdir(parents=True, exist_ok=True)
        dst_mp4.write_bytes(b"slice_video_bytes_1080p")
        return {
            "ok": True,
            "width": 1920,
            "height": 1080,
            "raw_height": 1080,
            "native_fps": 30.0,
            "bytes": 23,
            "download_sec": 5.0,
            "slice_offset_sec": int(kwargs["slice_offset_sec"]),
        }

    def _fake_gcs_cp(_gcloud: str, local_path: Path, gcs_uri: str, **_kw: Any) -> bool:
        upload_order.append(gcs_uri)
        uploaded_objects[gcs_uri] = local_path.read_bytes()
        return True

    def _fake_gcs_ls(_gcloud: str, pattern: str, **_kw: Any) -> list[str]:
        if pattern.endswith("/*/stage_meta.json"):
            return sorted(u for u in uploaded_objects if u.endswith("/stage_meta.json"))
        return []

    def _fake_gcs_dl(_gcloud: str, uri: str, dst: Path, **_kw: Any) -> bool:
        if uri not in uploaded_objects:
            return False
        dst.write_bytes(uploaded_objects[uri])
        return True

    monkeypatch.setattr(H, "download_stream_1080p_safe", _fake_download)
    monkeypatch.setattr(H, "_gcs_cp", _fake_gcs_cp)
    monkeypatch.setattr(H, "_gcs_ls", _fake_gcs_ls)
    monkeypatch.setattr(H, "_gcs_download_file", _fake_gcs_dl)
    monkeypatch.setattr(H, "_find_tool", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(H.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        H.shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * 1024**3, 30 * 1024**3, 70 * 1024**3),
    )

    if not TEMPLATES_PATH.is_file():
        pytest.skip("Private scoreboard_v2 manifests not present in public checkout")
    rc = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--master-cookies",
            str(cookies),
            "--out-dir",
            str(out_dir),
            "--download-only-dir",
            str(staged_dir),
            "--stage-gcs-prefix",
            stage_gcs,
            "--max-staged-streams",
            "2",
        ]
    )
    assert rc == 0
    # 2 streams -> 4 uploads (slice.mp4 before stage_meta.json for each stream).
    assert len(upload_order) == 4
    assert upload_order[0].endswith("/slice.mp4") and upload_order[1].endswith("/stage_meta.json")
    assert upload_order[2].endswith("/slice.mp4") and upload_order[3].endswith("/stage_meta.json")
    # Local staged slices were deleted immediately after successful upload.
    assert list(staged_dir.iterdir()) == []

    # Verify uploaded stage_meta.json fields.
    meta_uris = [u for u in upload_order if u.endswith("/stage_meta.json")]
    meta_doc = json.loads(uploaded_objects[meta_uris[0]].decode("utf-8"))
    assert {"cand", "dl_info", "slice_offset_sec", "hud_family", "gcs_slice_uri", "gcs_meta_uri"}.issubset(
        meta_doc.keys()
    )

    # Re-run with same target=2 is idempotent via GCS listing (0 new uploads).
    upload_order.clear()
    rc_idem = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--master-cookies",
            str(cookies),
            "--out-dir",
            str(out_dir),
            "--download-only-dir",
            str(staged_dir),
            "--stage-gcs-prefix",
            stage_gcs,
            "--max-staged-streams",
            "2",
        ]
    )
    assert rc_idem == 0
    assert upload_order == []

    # Upload failure case: local slice + meta.json MUST be retained on disk!
    monkeypatch.setattr(H, "_gcs_cp", lambda *_a, **_kw: False)
    rc_fail = H.main(
        [
            "--queue",
            str(queue_path),
            "--benchmark-dataset",
            str(bench_path),
            "--canonical-dataset",
            str(bench_path),
            "--master-cookies",
            str(cookies),
            "--out-dir",
            str(out_dir),
            "--download-only-dir",
            str(staged_dir),
            "--stage-gcs-prefix",
            stage_gcs,
            "--max-staged-streams",
            "3",
        ]
    )
    assert rc_fail == 1
    retained = H.discover_staged_streams(staged_dir)
    assert len(retained) >= 1
    assert retained[0]["stream_mp4"].is_file()


def test_cloud_sharded_phase2_idempotent_resume_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    H = _load_harvester()
    staged_prefix = "gs://rollmetrics-ibjjf-vault/harvest_staged/wave6"
    shards_prefix = f"{staged_prefix}/_shards"

    gcs_store: dict[str, bytes] = {}
    for vid, fam in (
        ("vid_00", "ibjjf_hud"),
        ("vid_01", "cbjj_hud"),
        ("vid_02", "smoothcomp_pbjjf"),
        ("vid_03", "smoothcomp_sauevents"),
    ):
        gcs_store[f"{staged_prefix}/{vid}/slice.mp4"] = b"fake_raw_slice"
        gcs_store[f"{staged_prefix}/{vid}/stage_meta.json"] = json.dumps(
            {
                "video_id": vid,
                "hud_family": fam,
                "slice_offset_sec": 15000,
                "gcs_slice_uri": f"{staged_prefix}/{vid}/slice.mp4",
                "gcs_meta_uri": f"{staged_prefix}/{vid}/stage_meta.json",
                "cand": {"video_id": vid, "hud_family": fam, "title": f"Test {vid}"},
                "dl_info": {"height": 1080, "native_fps": 30.0, "bytes": 14, "slice_offset_sec": 15000},
            }
        ).encode("utf-8")

    # Pre-seed shard for vid_01 so task_index=1 skips vid_01 and processes ONLY vid_03.
    gcs_store[f"{shards_prefix}/vid_01.json"] = json.dumps({"video_id": "vid_01"}).encode("utf-8")
    removed_uris: list[str] = []
    processed_vids: list[str] = []

    def _fake_find_tool(name: str) -> str:
        assert name != "yt-dlp", "Cloud Phase 2 must never invoke yt-dlp"
        return f"/usr/bin/{name}"

    def _fake_gcs_ls(_g: str, pat: str, **_kw: Any) -> list[str]:
        if pat.endswith("/*/stage_meta.json"):
            return sorted(u for u in gcs_store if u.endswith("/stage_meta.json"))
        if pat.endswith("/*.json"):
            return sorted(u for u in gcs_store if u.startswith(f"{shards_prefix}/") and u.endswith(".json"))
        return []

    def _fake_gcs_exists(_g: str, uri: str, **_kw: Any) -> bool:
        return uri in gcs_store

    def _fake_gcs_dl(_g: str, uri: str, dst: Path, **_kw: Any) -> bool:
        if uri not in gcs_store:
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(gcs_store[uri])
        return True

    def _fake_gcs_cp(_g: str, local_path: Path, uri: str, **_kw: Any) -> bool:
        gcs_store[uri] = local_path.read_bytes()
        return True

    def _fake_gcs_rm(_g: str, uris: list[str], **_kw: Any) -> bool:
        removed_uris.extend(uris)
        for u in uris:
            gcs_store.pop(u, None)
        return True

    def _fake_process(**kwargs: Any) -> tuple[dict[str, Any], list[Any]]:
        vid = str(kwargs["stream"]["video_id"])
        fam = str(kwargs["stream"]["hud_family"])
        processed_vids.append(vid)
        state = kwargs["state"]
        row = _make_sample_row(f"trn_{fam[:8]}_{vid}_15100", vid, fam)
        state.record_bout(
            row,
            [{"match_id": row["match_id"], "kind": "points", "side": "A", "value": 2, "hud_t": 30.0}],
        )
        fut = kwargs["upload_pool"].submit(lambda: True)
        return (
            {
                "video_id": vid,
                "hud_family": fam,
                "status": "completed",
                "bouts_encoded": 1,
                "bouts_uploaded": 0,
            },
            [fut],
        )

    monkeypatch.setenv("CLOUD_RUN_TASK_INDEX", "1")
    monkeypatch.setenv("CLOUD_RUN_TASK_COUNT", "2")
    monkeypatch.setattr(H, "_find_tool", _fake_find_tool)
    monkeypatch.setattr(H, "_gcs_ls", _fake_gcs_ls)
    monkeypatch.setattr(H, "_gcs_exists", _fake_gcs_exists)
    monkeypatch.setattr(H, "_gcs_download_file", _fake_gcs_dl)
    monkeypatch.setattr(H, "_gcs_cp", _fake_gcs_cp)
    monkeypatch.setattr(H, "_gcs_rm", _fake_gcs_rm)
    monkeypatch.setattr(H, "process_downloaded_stream", _fake_process)

    if not TEMPLATES_PATH.is_file():
        pytest.skip("Private scoreboard_v2 manifests not present in public checkout")
    rc = H.main(
        [
            "--templates",
            str(TEMPLATES_PATH),
            "--master-cookies",
            str(tmp_path / "does_not_exist.txt"),
            "--process-gcs-staged-prefix",
            staged_prefix,
            "--delete-staged-after-shard",
            "--no-upload",
        ]
    )
    assert rc == 0
    assert processed_vids == ["vid_03"]
    assert f"{shards_prefix}/vid_03.json" in gcs_store
    shard_doc = json.loads(gcs_store[f"{shards_prefix}/vid_03.json"].decode("utf-8"))
    assert shard_doc["video_id"] == "vid_03"
    assert shard_doc["task_index"] == 1 and shard_doc["task_count"] == 2
    assert len(shard_doc["dataset_rows"]) == 1
    assert len(shard_doc["event_labels"]) == 1
    assert f"{staged_prefix}/vid_03/slice.mp4" in removed_uris
    assert f"{staged_prefix}/vid_03/stage_meta.json" in removed_uris


def test_rapidocr_result_to_vision_tokens_coords_and_splitting() -> None:
    H = _load_harvester()
    # 1000x200 synthetic HUD crop: top row (y_px=20..70) = Athlete A "2 1 0", bottom row (y_px=120..170) = Athlete B "0 0 0"
    rapid_out = [
        ([[[40, 20], [320, 20], [320, 70], [40, 70]][0], [320, 20], [320, 70], [40, 70]], "2 1 0", 0.99),
        ([[40, 120], [320, 120], [320, 170], [40, 170]], "0 0 0", 0.98),
        ([[600, 30], [920, 30], [920, 80], [600, 80]], "ADULT BLACK 4:35", 0.97),
    ]
    tokens = H.rapidocr_result_to_vision_tokens(rapid_out, img_width=1000, img_height=200)
    texts = [t["text"] for t in tokens]
    assert "4:35" in texts
    assert "ADULT BLACK 4:35" in texts
    reading = H.parse_hud_ocr_tokens(tokens, t_sec=12.0, template_cfg={"layout": "top_split_ibjjf"})
    assert reading.clock_str == "4:35"
    assert (reading.pts_a, reading.adv_a, reading.pen_a) == (2, 1, 0)
    assert (reading.pts_b, reading.adv_b, reading.pen_b) == (0, 0, 0)
