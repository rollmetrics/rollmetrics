"""Unit and invariant tests for the HUD-less matside self-training manifest builder."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from rollmetrics.video.cv_batch_job import load_split_bouts

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_builder() -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(
        "build_matside_selftrain_manifest",
        REPO_ROOT / "scripts/build_matside_selftrain_manifest.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_disjointness_venue_recovery_and_gcs_fallback(tmp_path: Path) -> None:
    M = _load_builder()
    bench_path = tmp_path / "bench.jsonl"
    bench_rows = [
        {
            "match_id": "fac_ibjjf_hud_bench_001",
            "video_id": "bench_vid_1",
            "event_id": "bench_vid_1",
            "event_name": "Lisbon International Open 2026",
            "athlete_a": "Lucas Pinheiro",
            "athlete_b": "Marco Costa",
        },
        {
            "match_id": "fac_ibjjf_hud_bench_002",
            "video_id": "bench_vid_2",
            "event_id": "bench_vid_2",
            "event_name": "Sao Paulo BJJ Pro 2026",
            "athlete_a": "Alpha One",
            "athlete_b": "Beta Two",
        },
    ]
    bench_path.write_text("\n".join(json.dumps(r) for r in bench_rows) + "\n", encoding="utf-8")
    exclusions = M.load_v22_benchmark_exclusions(bench_path)

    canonical_rows = [
        # 1. Clean matside_no_scoreboard with raw.mp4 fallback + recovered venue from title_raw
        {
            "match_id": "ibjjf-clean-raw",
            "video_id": "vid_clean_1",
            "footage_type": "matside_no_scoreboard",
            "event_name": "IBJJF Tournament",
            "athlete_a": "Athlete X",
            "athlete_b": "Athlete Y",
            "belt": "black",
            "uniform": "gi",
            "ground_truth": {"winner": "A", "summary": "Athlete X def. Athlete Y at Rome Open 2026"},
        },
        # 2. Clean matside with masked.mp4 preferred when present
        {
            "match_id": "ibjjf-clean-masked",
            "video_id": "vid_clean_2",
            "footage_type": "matside",
            "event_name": "Fighter C vs Fighter D / Denver Open 2026",
            "athlete_a": "Fighter C",
            "athlete_b": "Fighter D",
            "belt": "black",
            "uniform": "nogi",
            "ground_truth": {"winner": "B"},
        },
        # 3. Broadcast row must be ignored
        {
            "match_id": "flo-broadcast-skip",
            "video_id": "vid_bc",
            "footage_type": "broadcast_masked",
            "event_name": "2025 Pan",
            "athlete_a": "E",
            "athlete_b": "F",
            "ground_truth": {"points_a": 2, "points_b": 0},
        },
        # 4. Already in train_gcs_v1 rejected
        {
            "match_id": "ibjjf-in-train",
            "video_id": "vid_in_train",
            "footage_type": "matside_no_scoreboard",
            "event_name": "IBJJF Tournament",
            "athlete_a": "G",
            "athlete_b": "H",
            "ground_truth": {},
        },
        # 5. Hidden benchmark venue via title_raw rejected (Lisbon Open No-Gi 2026)
        {
            "match_id": "ibjjf-lisbon-title",
            "video_id": "vid_lisbon_1",
            "footage_type": "matside_no_scoreboard",
            "event_name": "IBJJF Tournament",
            "athlete_a": "I",
            "athlete_b": "J",
            "ground_truth": {},
        },
        # 6. Hidden benchmark venue via summary rejected (Sao Paulo BJJ Pro 2026)
        {
            "match_id": "ibjjf-sp-pro-summary",
            "video_id": "vid_sp_pro",
            "footage_type": "matside",
            "event_name": "IBJJF Tournament",
            "athlete_a": "K",
            "athlete_b": "L",
            "ground_truth": {"summary": "K def. L at IBJJF Sao Paulo BJJ Pro 2026 Final"},
        },
        # 7. Non-bout ceremony rejected
        {
            "match_id": "ibjjf-ceremony",
            "video_id": "vid_ceremony",
            "footage_type": "matside",
            "event_name": "2026 Jiu-Jitsu Con - Graduation Ceremony & Ranking Ceremony",
            "athlete_a": "Unknown",
            "athlete_b": "Unknown",
            "ground_truth": {},
        },
        # 8. Missing GCS MP4 rejected
        {
            "match_id": "ibjjf-missing-gcs",
            "video_id": "vid_missing",
            "footage_type": "matside_no_scoreboard",
            "event_name": "Milan Open 2026",
            "athlete_a": "M",
            "athlete_b": "N",
            "ground_truth": {},
        },
    ]

    web_catalog = {
        "ibjjf-clean-raw": {"match_id": "ibjjf-clean-raw", "title_raw": "Athlete X vs Athlete Y / Rome Open 2026"},
        "ibjjf-lisbon-title": {"match_id": "ibjjf-lisbon-title", "title_raw": "I vs J / Lisbon Open No-Gi 2026"},
    }
    live_uris = {
        "gs://rollmetrics-ibjjf-vault/clips/ibjjf-clean-raw/raw.mp4",
        "gs://rollmetrics-ibjjf-vault/clips/ibjjf-clean-masked/masked.mp4",
        "gs://rollmetrics-ibjjf-vault/clips/ibjjf-clean-masked/raw.mp4",
    }
    local_meta = {
        "ibjjf-clean-raw": {"duration_sec": 312.5},
        "ibjjf-clean-masked": {"start_sec": 0.0, "end_sec": 240.0},
    }

    rows, splits_doc, rejections = M.build_matside_selftrain_manifest(
        canonical_rows,
        exclusions,
        excluded_train_mids={"ibjjf-in-train"},
        local_meta=local_meta,
        web_catalog=web_catalog,
        live_gcs_uris=live_uris,
    )

    assert [r["match_id"] for r in rows] == ["ibjjf-clean-masked", "ibjjf-clean-raw"]
    assert rejections == {
        "already_in_train_gcs_v1": 1,
        "benchmark_tournament_overlap_summary": 1,
        "benchmark_tournament_overlap_venue": 1,
        "missing_gcs_mp4": 1,
        "non_bout_or_kids": 1,
    }

    by_mid = {r["match_id"]: r for r in rows}
    assert by_mid["ibjjf-clean-raw"]["event_name"] == "Rome Open 2026"
    assert by_mid["ibjjf-clean-raw"]["gcs_masked_uri"] == "gs://rollmetrics-ibjjf-vault/clips/ibjjf-clean-raw/raw.mp4"
    assert by_mid["ibjjf-clean-raw"]["duration_sec"] == 312.5
    assert by_mid["ibjjf-clean-masked"]["event_name"] == "Denver Open 2026"
    assert by_mid["ibjjf-clean-masked"]["gcs_masked_uri"] == "gs://rollmetrics-ibjjf-vault/clips/ibjjf-clean-masked/masked.mp4"
    assert by_mid["ibjjf-clean-masked"]["duration_sec"] == 240.0

    for r in rows:
        assert r["split"] == "train_unlabeled"
        assert r["hud_template"] == "matside_no_scoreboard"
        assert r["mask_version"] == "hudmask_v1"

    ds_path, sp_path = M.write_matside_manifest_files(rows, splits_doc, tmp_path / "train_v1")
    loaded = load_split_bouts(ds_path, splits_path=sp_path, split_name="train_unlabeled")
    assert [r["match_id"] for r in loaded] == splits_doc["train_unlabeled_match_ids"]


def test_real_canonical_corpus_matside_manifest_is_100pct_disjoint() -> None:
    M = _load_builder()
    if not M.DEFAULT_CANONICAL_DATASET.is_file():
        pytest.skip("Private scoreboard_v2 manifest not tracked in public checkout")
    canonical_rows = [
        json.loads(line)
        for line in M.DEFAULT_CANONICAL_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exclusions = M.load_v22_benchmark_exclusions(
        M.DEFAULT_V22_DATASET,
        splits_paths=[M.DEFAULT_V23_SPLITS],
    )
    train_mids = M.load_excluded_match_ids(M.DEFAULT_TRAIN_GCS_V1)
    local_meta = M.load_local_bout_metadata(M.DEFAULT_CANONICAL_DATASET.parent)
    web_catalog = M.load_web_catalog_map()

    rows, splits_doc, rejections = M.build_matside_selftrain_manifest(
        canonical_rows,
        exclusions,
        excluded_train_mids=train_mids,
        local_meta=local_meta,
        web_catalog=web_catalog,
        live_gcs_uris=None,
    )

    assert len(rows) == 952
    assert splits_doc["counts"]["total_bouts"] == 952
    assert splits_doc["counts"]["total_streams"] == 952
    assert splits_doc["counts"]["total_venues"] >= 100
    assert rejections["already_in_train_gcs_v1"] == 32
    assert rejections["non_bout_or_kids"] == 1
    assert rejections["benchmark_tournament_overlap_venue"] + rejections["benchmark_tournament_overlap_summary"] == 90

    ex_sigs = M.expand_exclusion_signatures(exclusions["tournament_sigs"])
    for r in rows:
        assert r["split"] == "train_unlabeled"
        assert r["match_id"] not in train_mids
        assert r["match_id"] not in exclusions["match_ids"]
        assert r["video_id"] not in exclusions["video_ids"]
        assert not (M.expanded_venue_signatures(r["event_name"]) & ex_sigs)
        assert r["gcs_masked_uri"].startswith("gs://rollmetrics-ibjjf-vault/")
        assert r["gcs_masked_uri"].endswith(".mp4")

    # Verify committed manifest files match when present
    ds_path = M.DEFAULT_OUT_DIR / "dataset_matside_1075.jsonl"
    sp_path = M.DEFAULT_OUT_DIR / "splits_matside_1075.json"
    if ds_path.is_file() and sp_path.is_file():
        loaded = load_split_bouts(ds_path, splits_path=sp_path, split_name="train_unlabeled")
        assert len(loaded) == 952
        assert [r["match_id"] for r in loaded] == [r["match_id"] for r in rows]
