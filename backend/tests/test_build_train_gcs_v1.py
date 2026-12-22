"""Unit and invariant tests for the zero-cookie train_gcs_v1 manifest builder."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from rollmetrics.video.cv_batch_job import load_split_bouts
from rollmetrics.video.feature_extractor import mask_version_for_uri

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_builder() -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("build_train_gcs_v1", REPO_ROOT / "scripts/build_train_gcs_v1.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ibjjf_point_legality_and_four_way_disjointness(tmp_path: Path) -> None:
    B = _load_builder()

    assert B.is_valid_ibjjf_points(0, 0)
    assert B.is_valid_ibjjf_points(2, 11)
    assert not B.is_valid_ibjjf_points(1, 0)
    assert not B.is_valid_ibjjf_points(0, 1)
    assert not B.is_valid_ibjjf_points(-2, 0)
    assert not B.is_valid_ibjjf_points(None, 2)
    assert not B.is_valid_ibjjf_points(True, 2)
    assert not B.is_valid_ibjjf_points(2.5, 0)

    bench_path = tmp_path / "bench.jsonl"
    bench_rows = [
        {
            "match_id": "fac_cbjj_hud_KferX2roQCo_00000",
            "video_id": "KferX2roQCo",
            "event_id": "ev_brasilia_26",
            "event_name": "Bras\u00edlia IO 2026",
            "athlete_a": "Carlos Eduardo Neri",
            "athlete_b": "Murilo Nogueira Cardoso",
        },
        {
            "match_id": "fac_ibjjf_hud_heldvid_00100",
            "video_id": "heldvid_99",
            "event_id": "heldvid_99",
            "event_name": "Lisbon International Open 2026",
            "athlete_a": "Lucas Pinheiro",
            "athlete_b": "Marco Costa",
        },
    ]
    bench_path.write_text("\n".join(json.dumps(r) for r in bench_rows) + "\n", encoding="utf-8")
    exclusions = B.load_v22_benchmark_exclusions(bench_path)

    # 1. Exact match_id overlap rejected
    ok, reason = B.check_bout_disjoint(
        {
            "match_id": "fac_cbjj_hud_KferX2roQCo_00000",
            "video_id": "fresh_vid",
            "event_name": "2025 Pan Championship",
            "athlete_a": "A",
            "athlete_b": "B",
        },
        exclusions,
    )
    assert not ok and reason == "benchmark_match_id_overlap"

    # 2. video_id / event_id overlap rejected
    ok, reason = B.check_bout_disjoint(
        {
            "match_id": "fresh_mid",
            "video_id": "heldvid_99",
            "event_name": "2025 Pan Championship",
            "athlete_a": "A",
            "athlete_b": "B",
        },
        exclusions,
    )
    assert not ok and reason == "benchmark_video_id_overlap"

    # 3. Normalized IO / International Open venue overlap rejected
    ok, reason = B.check_bout_disjoint(
        {
            "match_id": "fresh_mid_2",
            "video_id": "fresh_vid_2",
            "event_name": "Lisbon IO 2026 | Mat 4",
            "athlete_a": "A",
            "athlete_b": "B",
        },
        exclusions,
    )
    assert not ok and reason == "benchmark_tournament_overlap"

    # 4. Reversed athlete pair overlap rejected
    ok, reason = B.check_bout_disjoint(
        {
            "match_id": "fresh_mid_3",
            "video_id": "fresh_vid_3",
            "event_name": "2025 World Championship",
            "athlete_a": "Marco Costa",
            "athlete_b": "Lucas Pinheiro",
        },
        exclusions,
    )
    assert not ok and reason == "benchmark_athlete_pair_overlap"

    # 5. Clean disjoint match passes
    ok, reason = B.check_bout_disjoint(
        {
            "match_id": "flo-2025-brasileir-0HxovlPc7eA-m04",
            "video_id": "0HxovlPc7eA",
            "event_name": "2025 IBJJF Brasileiros",
            "athlete_a": "Elijah Amir Dorsey",
            "athlete_b": "Tainan Dalpra Costa",
        },
        exclusions,
    )
    assert ok and reason == "ok"


def test_timeline_enrichment_uri_routing_and_split_loader(tmp_path: Path) -> None:
    B = _load_builder()
    exclusions = {"match_ids": set(), "video_ids": set(), "tournament_sigs": set(), "athlete_pairs": set()}

    canonical_rows = [
        {
            "match_id": "flo-clean-1",
            "video_id": "vid1",
            "footage_type": "broadcast_masked",
            "event_name": "2025 IBJJF Pan",
            "athlete_a": "Alpha",
            "athlete_b": "Bravo",
            "belt": "black",
            "uniform": "gi",
            "ground_truth": {"points_a": 2, "points_b": 4, "winner": "B", "method": "points", "verified_gold": True},
        },
        {
            "match_id": "youtube-colo-2j3INq1Kin0",
            "video_id": "2j3INq1Kin0",
            "footage_type": "broadcast_masked",
            "event_name": "2025 Crown",
            "athlete_a": "Helena Crevar",
            "athlete_b": "Sarah Galvao",
            "belt": "brown",
            "uniform": "gi",
            "ground_truth": {"points_a": 0, "points_b": 3, "winner": "B", "method": "points", "verified_gold": True},
        },
        {
            "match_id": "ibjjf-mat-1",
            "video_id": "vid3",
            "footage_type": "matside_no_scoreboard",
            "event_name": "2025 Atlanta Open",
            "athlete_a": "Charlie",
            "athlete_b": "Delta",
            "belt": "purple",
            "uniform": "nogi",
            "ground_truth": {"points_a": 0, "points_b": 0, "winner": "A", "method": "submission"},
        },
        {
            "match_id": "unlabeled-1",
            "video_id": "vid4",
            "footage_type": "broadcast_masked",
            "event_name": "2025 Open",
            "athlete_a": "Echo",
            "athlete_b": "Foxtrot",
            "ground_truth": {"points_a": None, "points_b": None},
        },
    ]

    labels_by_mid = {
        "flo-clean-1": {
            "events": [
                {"video_sec": 42.0, "match_elapsed_sec": 38.0, "athlete": "A", "pts_delta": 2},
                {"video_sec": 120.0, "match_elapsed_sec": 116.0, "athlete": "B", "pts_delta": 4},
            ]
        },
        # Inconsistent sum (2 != 3) must fall back cleanly to [] for Lattice-EM final-score supervision
        "youtube-colo-2j3INq1Kin0": {
            "events": [
                {"video_sec": 80.0, "athlete": "B", "pts_delta": 2},
            ]
        },
    }
    live_uris = {
        "gs://rollmetrics-ibjjf-vault/clips/flo-clean-1/masked.mp4",
        "gs://rollmetrics-ibjjf-vault/train_clips_gcs_v1/youtube-colo-2j3INq1Kin0/masked.mp4",
        "gs://rollmetrics-ibjjf-vault/train_clips_gcs_v1/ibjjf-mat-1/masked.mp4",
    }
    probe_by_mid = {
        "flo-clean-1": {"ok": True, "duration_sec": 300.0, "width": 854, "height": 480, "fps": 30.0},
        "youtube-colo-2j3INq1Kin0": {"ok": True, "duration_sec": 610.0, "width": 1280, "height": 720, "fps": 30.0},
        "ibjjf-mat-1": {"ok": True, "duration_sec": 450.0, "width": 1280, "height": 720, "fps": 30.0},
    }

    rows, splits_doc, rejections = B.build_train_gcs_v1_manifest(
        canonical_rows,
        exclusions,
        local_meta={"flo-clean-1": {"overlay_preset": "flograppling_lower_bar"}},
        labels_by_mid=labels_by_mid,
        probe_by_mid=probe_by_mid,
        live_gcs_uris=live_uris,
    )
    assert len(rows) == 3
    assert rejections == {"unlabeled_points": 1}

    by_mid = {r["match_id"]: r for r in rows}
    assert len(by_mid["flo-clean-1"]["ground_truth"]["timeline_events"]) == 2
    assert by_mid["youtube-colo-2j3INq1Kin0"]["ground_truth"]["timeline_events"] == []
    assert by_mid["youtube-colo-2j3INq1Kin0"]["hud_template"] == "flograppling_lower_bar"
    assert by_mid["ibjjf-mat-1"]["hud_template"] == "matside_no_scoreboard"

    for r in rows:
        assert r["split"] == "train"
        assert mask_version_for_uri(r["gcs_masked_uri"]) == "hudmask_v1"

    ds_path, sp_path = B.write_manifest_files(rows, splits_doc, tmp_path / "train_v1")
    loaded = load_split_bouts(ds_path, splits_path=sp_path, split_name="train")
    assert [r["match_id"] for r in loaded] == splits_doc["train"]


def test_real_canonical_corpus_yields_183_disjoint_bouts_across_161_venues() -> None:
    B = _load_builder()
    if not B.DEFAULT_CANONICAL_DATASET.is_file():
        pytest.skip("Private scoreboard_v2 manifest not tracked in public checkout")
    canonical_rows = [
        json.loads(line)
        for line in B.DEFAULT_CANONICAL_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exclusions = B.load_v22_benchmark_exclusions(
        B.DEFAULT_V22_DATASET,
        splits_paths=[B.DEFAULT_V23_SPLITS],
    )
    local_meta = B.load_local_bout_metadata(B.DEFAULT_CANONICAL_DATASET.parent)
    labels_by_mid = B.load_labels_map(B.DEFAULT_LABELS_JSONL)

    rows, splits_doc, rejections = B.build_train_gcs_v1_manifest(
        canonical_rows,
        exclusions,
        local_meta=local_meta,
        labels_by_mid=labels_by_mid,
        live_gcs_uris=None,
    )
    assert len(rows) == 183
    assert splits_doc["counts"]["total_bouts"] == 183
    assert splits_doc["counts"]["total_streams"] == 161
    assert splits_doc["counts"]["by_footage_type"] == {
        "broadcast_masked": 151,
        "matside": 5,
        "matside_no_scoreboard": 27,
    }
    assert all(key not in rejections for key in (
        "benchmark_match_id_overlap",
        "benchmark_video_id_overlap",
        "benchmark_tournament_overlap",
        "benchmark_athlete_pair_overlap",
    ))
    for r in rows:
        assert r["match_id"] not in exclusions["match_ids"]
        assert r["video_id"] not in exclusions["video_ids"]
        assert mask_version_for_uri(r["gcs_masked_uri"]) == "hudmask_v1"


def _load_student_v2_probe() -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(
        "eval_hand_student_v2_probe",
        REPO_ROOT / "scripts/eval_hand_student_v2_probe.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_student_v2_multiframe_pooling_and_venue_oof_probe() -> None:
    import cv2
    import numpy as np

    P = _load_student_v2_probe()
    sharp_img = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.rectangle(sharp_img, (16, 16), (48, 48), (255, 255, 255), 2)
    blur_img = np.full((64, 64, 3), 120, dtype=np.uint8)

    sh_hi, ct_hi = P.compute_frame_sharpness(sharp_img)
    sh_lo, ct_lo = P.compute_frame_sharpness(blur_img)
    assert sh_hi > sh_lo and ct_hi > ct_lo

    ok, enc = cv2.imencode(".jpg", sharp_img)
    assert ok
    buf = enc.reshape(-1)
    off = np.array([0, len(buf)], dtype=np.int64)
    assert P.decode_jpeg_sharpness(buf, off, 0) > 0.5

    embs = np.ones((4, 768), dtype=np.float32)
    val_logits = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)
    sig_logits = np.array([[2.0, 0.0, 0.0, 0.0, 0.0]] * 3 + [[0.0, 0.0, 0.0, 0.0, 3.0]], dtype=np.float32)
    sharp = np.array([5.0, 6.0, 5.5, 0.2], dtype=np.float32)
    contrast = np.array([0.3, 0.35, 0.32, 0.05], dtype=np.float32)
    pooled = P.pool_burst_multiframe_features(embs, val_logits, sig_logits, sharp, contrast)
    # Quality-weighted pooling downweights the blurry unusable 4th frame relative to uniform v1 mean
    assert float(pooled["pv_q"][0]) > float(pooled["pv_v1"][0])
    assert pooled["feat_v2"].shape == (768 * 2 + 24,)

    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(-1.0, 0.4, (12, 8)), rng.normal(1.0, 0.4, (12, 8))]).astype(np.float32)
    y = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    venues = np.array([f"v{i % 6}" for i in range(24)])
    is_human = np.array([True] * 18 + [False] * 6, dtype=bool)
    weights = np.where(is_human, 1.0, 0.5).astype(np.float32)
    oof = P.venue_grouped_oof_probe(X, y, venues, is_human, weights, n_classes=2, folds=3, use_teacher=True)
    assert np.allclose(oof[is_human].sum(axis=1), 1.0, atol=1e-5)
    assert float(np.mean(oof[is_human].argmax(axis=1) == y[is_human])) >= 0.85

