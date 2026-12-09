"""Unit tests for Cloud Run GCS-first temporal decoder training wrapper."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import cloud_temporal_train_wrapper as ctw


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_synthetic_fx2_arrays(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Builds a realistic fx2 feature-cache array dictionary covering all numeric + JPEG/polygon keys."""
    n_frames = 12
    n_det = 28
    n_raise = 6
    n_dense = 9

    meta = {
        "match_id": "fac_test_bout_0001",
        "fps": 6.0,
        "frame_hw": [1080, 1920],
        "extractor_version": "fx2-wide-prox-raise-6fps",
    }
    r_pv = rng.random((n_raise, 3), dtype=np.float32)
    r_pv[1, :] = np.nan  # Ensure NaN values stay bit-identical across round-trip
    dr_pv = rng.random((n_dense, 3), dtype=np.float32)
    dr_pv[0, 2] = np.nan

    return {
        "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        "t": np.linspace(0.0, 2.0, n_frames, dtype=np.float64),
        "cut_score": rng.random(n_frames, dtype=np.float32),
        "thumb": rng.integers(0, 256, size=(n_frames, 18, 32, 3), dtype=np.uint8),
        "det_off": np.linspace(0, n_det, n_frames + 1, dtype=np.int32),
        "det_xyxy": rng.uniform(0.0, 1920.0, size=(n_det, 4)).astype(np.float32),
        "det_tid": np.arange(n_det, dtype=np.int32),
        "det_conf": rng.random(n_det, dtype=np.float32),
        "det_dark": rng.random(n_det, dtype=np.float32),
        "ref_tid": np.full(n_frames, 3, dtype=np.int32),
        "ath_tid": np.tile(np.array([1, 2], dtype=np.int32), (n_frames, 1)),
        "ath_box": rng.uniform(0.0, 1080.0, size=(n_frames, 2, 4)).astype(np.float32),
        "sam_used": rng.integers(0, 2, size=n_frames, dtype=bool),
        "ath_kp": rng.uniform(0.0, 1920.0, size=(n_frames, 2, 17, 2)).astype(np.float32),
        "ath_sc": rng.random((n_frames, 2, 17), dtype=np.float32),
        "ath_has_pose": np.ones((n_frames, 2), dtype=bool),
        "ref_box": rng.uniform(0.0, 1920.0, size=(n_frames, 4)).astype(np.float32),
        "ref_crop": rng.integers(0, 1080, size=(n_frames, 4), dtype=np.int32),
        "ref_kp": rng.uniform(0.0, 384.0, size=(n_frames, 133, 2)).astype(np.float32),
        "ref_sc": rng.random((n_frames, 133), dtype=np.float32),
        "ref_has_kp": np.ones(n_frames, dtype=bool),
        "r_frame": np.arange(n_raise, dtype=np.int32),
        "r_arm": np.array([0, 1, 0, 1, 1, 0], dtype=np.int8),
        "r_strict": np.array([True, False, True, True, False, True], dtype=bool),
        "r_mp_found": np.ones(n_raise, dtype=bool),
        "r_mp_lms": rng.random((n_raise, 21, 3), dtype=np.float32),
        "r_tile_ok": np.ones(n_raise, dtype=bool),
        "r_tile_center": rng.uniform(0.0, 384.0, size=(n_raise, 2)).astype(np.float32),
        "r_tile_side": np.full(n_raise, 96.0, dtype=np.float32),
        "r_pv": r_pv,
        "r_ps": rng.random((n_raise, 5), dtype=np.float32),
        "r_emb": rng.standard_normal((n_raise, 768)).astype(np.float16),
        "dr_t": np.linspace(0.1, 1.9, n_dense, dtype=np.float64),
        "dr_episode": np.zeros(n_dense, dtype=np.int32),
        "dr_arm": np.ones(n_dense, dtype=np.int8),
        "dr_mp_lms": rng.random((n_dense, 21, 3), dtype=np.float32),
        "dr_tile_ok": np.ones(n_dense, dtype=bool),
        "dr_pv": dr_pv,
        "dr_ps": rng.random((n_dense, 5), dtype=np.float32),
        "dr_emb": rng.standard_normal((n_dense, 768)).astype(np.float16),
        # Heavy raw JPEG crops and segmentation polygons to be stripped
        "r_crop_off": np.linspace(0, 60000, n_raise + 1, dtype=np.int64),
        "r_crop_jpeg": rng.integers(0, 256, size=60000, dtype=np.uint8),
        "dr_crop_off": np.linspace(0, 90000, n_dense + 1, dtype=np.int64),
        "dr_crop_jpeg": rng.integers(0, 256, size=90000, dtype=np.uint8),
        "det_poly_off": np.linspace(0, 12000, n_det + 1, dtype=np.int32),
        "det_poly_xy": rng.uniform(0.0, 1920.0, size=(12000, 2)).astype(np.float32),
        "ath_poly_off": np.linspace(0, 6000, 2 * n_frames + 1, dtype=np.int32),
        "ath_poly_xy": rng.uniform(0.0, 1920.0, size=(6000, 2)).astype(np.float32),
    }


def _save_npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def test_collect_manifest_bouts_calibration_train_and_matside(tmp_path: Path) -> None:
    cal_ds = _write_jsonl(
        tmp_path / "dataset_hd_cal.jsonl",
        [
            {
                "match_id": "cal_v2_keep",
                "split": "calibration",
                "mask_version": "v2",
                "gcs_masked_uri": "gs://bucket/clips/cal_v2_keep/masked_v2.mp4",
            },
            {
                "match_id": "cal_v1_keep",
                "split": "calibration",
                "mask_version": "v1",
                "gcs_masked_uri": "gs://bucket/clips/cal_v1_keep/masked.mp4",
            },
            {
                "match_id": "cal_filtered_out",
                "split": "calibration",
                "mask_version": "v1",
                "gcs_masked_uri": "gs://bucket/clips/cal_filtered_out/masked.mp4",
            },
        ],
    )
    ids_dir = tmp_path / "shards"
    ids_dir.mkdir()
    (ids_dir / "cal_v2_keep.json").write_text("{}", encoding="utf-8")
    (ids_dir / "cal_v1_keep.json").write_text("{}", encoding="utf-8")

    train_ds = _write_jsonl(
        tmp_path / "dataset_train_gcs_v1.jsonl",
        [
            {
                "match_id": "train_mv_01",
                "split": "train",
                "mask_version": "v1",
                "gcs_masked_uri": "gs://bucket/clips/train_mv_01/masked.mp4",
            },
            # Duplicate of cal_v1_keep should deduplicate cleanly
            {
                "match_id": "cal_v1_keep",
                "split": "train",
                "mask_version": "v1",
                "gcs_masked_uri": "gs://bucket/clips/cal_v1_keep/masked.mp4",
            },
        ],
    )
    matside_ds = _write_jsonl(
        tmp_path / "dataset_matside_1075.jsonl",
        [
            {
                "match_id": "ibjjf_matside_01",
                "split": "train_unlabeled",
                "mask_version": "hudmask_v1",
                "gcs_masked_uri": "gs://bucket/clips/ibjjf_matside_01/raw.mp4",
            },
        ],
    )

    bouts = ctw.collect_manifest_bouts(
        [cal_ds, train_ds, matside_ds],
        ids_dir=ids_dir,
        primary_dataset=cal_ds,
    )
    by_mid = {b.match_id: b for b in bouts}
    assert set(by_mid.keys()) == {"cal_v2_keep", "cal_v1_keep", "train_mv_01", "ibjjf_matside_01"}
    assert [b.match_id for b in bouts] == sorted(by_mid.keys())

    assert by_mid["cal_v2_keep"].preferred_mv == "hudmask_v2"
    assert by_mid["cal_v2_keep"].candidate_mvs == ("hudmask_v2", "hudmask_v1")
    assert by_mid["cal_v1_keep"].preferred_mv == "hudmask_v1"
    assert by_mid["train_mv_01"].preferred_mv == "hudmask_v1"
    # Matside raw.mp4 resolves to hudmask_v1 in GCS while remembering uri_mv='raw'
    assert by_mid["ibjjf_matside_01"].preferred_mv == "hudmask_v1"
    assert by_mid["ibjjf_matside_01"].uri_mv == "raw"


def test_strict_refusal_of_heldout_rows_and_paths(tmp_path: Path) -> None:
    # 1. Heldout row inside a normal manifest must raise even if ids_dir would filter it out
    work_dir = tmp_path / "manifests"
    work_dir.mkdir()
    ids_dir = work_dir / "shards"
    ids_dir.mkdir()
    (ids_dir / "cal_ok.json").write_text("{}", encoding="utf-8")

    bad_ds = _write_jsonl(
        work_dir / "dataset_cal_contaminated.jsonl",
        [
            {
                "match_id": "cal_ok",
                "split": "calibration",
                "gcs_masked_uri": "gs://bucket/clips/cal_ok/masked.mp4",
            },
            {
                "match_id": "secret_heldout_01",
                "split": "heldout",
                "gcs_masked_uri": "gs://bucket/clips/secret_heldout_01/masked.mp4",
            },
        ],
    )
    with pytest.raises(ValueError, match="Refusing non-training/non-calibration row"):
        ctw.collect_manifest_bouts([bad_ds], ids_dir=ids_dir, primary_dataset=bad_ds)

    # 2. Variants of forbidden or unknown splits must raise
    for bad_split in ("heldout", "HELDOUT", "eval_heldout", "test", "", None, "validation"):
        with pytest.raises(ValueError, match="Refusing"):
            ctw.validate_non_heldout_row({"match_id": "m1", "split": bad_split})

    # 3. Any manifest filename or parent directory containing 'heldout' must raise immediately
    heldout_path = _write_jsonl(
        work_dir / "dataset_heldout.jsonl",
        [{"match_id": "m1", "split": "calibration", "gcs_masked_uri": "gs://b/m1/masked.mp4"}],
    )
    with pytest.raises(ValueError, match="Refusing heldout manifest path"):
        ctw.collect_manifest_bouts([heldout_path])

    heldout_dir_path = _write_jsonl(
        work_dir / "heldout" / "dataset.jsonl",
        [{"match_id": "m1", "split": "calibration", "gcs_masked_uri": "gs://b/m1/masked.mp4"}],
    )
    with pytest.raises(ValueError, match="Refusing heldout manifest path"):
        ctw.collect_manifest_bouts([heldout_dir_path])


def test_strip_jpegs_from_npz_roundtrip_bit_identical(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    arrays = _make_synthetic_fx2_arrays(rng)

    src_npz = tmp_path / "raw_features.npz"
    np.savez_compressed(src_npz, **arrays)

    # Mode A: Strip JPEGs + polygons (default)
    dst_full_strip = tmp_path / "stripped_full.npz"
    src_sz, dst_sz, dropped = ctw.strip_jpegs_from_npz(src_npz, dst_full_strip, strip_polygons=True)
    assert src_sz == src_npz.stat().st_size
    assert dst_sz == dst_full_strip.stat().st_size
    assert dst_sz < src_sz * 0.65
    assert set(dropped) == set(ctw.JPEG_BLOB_KEYS | ctw.POLYGON_BLOB_KEYS)

    with np.load(dst_full_strip, allow_pickle=False) as z:
        assert "r_crop_jpeg" not in z.files
        assert "dr_crop_jpeg" not in z.files
        assert "r_crop_off" not in z.files
        assert "dr_crop_off" not in z.files
        assert "det_poly_xy" not in z.files
        assert "ath_poly_xy" not in z.files
        for key, expected in arrays.items():
            if key in ctw.JPEG_BLOB_KEYS or key in ctw.POLYGON_BLOB_KEYS:
                continue
            assert key in z.files, f"Missing numeric key {key}"
            actual = z[key]
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            np.testing.assert_array_equal(actual, expected)

    # Mode B: Strip JPEGs only (preserve polygons)
    dst_jpeg_only = tmp_path / "stripped_jpegs_only.npz"
    _, _, dropped_jp = ctw.strip_jpegs_from_npz(src_npz, dst_jpeg_only, strip_polygons=False)
    assert set(dropped_jp) == set(ctw.JPEG_BLOB_KEYS)
    with np.load(dst_jpeg_only, allow_pickle=False) as z:
        assert "r_crop_jpeg" not in z.files
        assert "dr_crop_jpeg" not in z.files
        assert "det_poly_xy" in z.files
        assert "ath_poly_xy" in z.files
        np.testing.assert_array_equal(z["det_poly_xy"], arrays["det_poly_xy"])
        np.testing.assert_array_equal(z["r_pv"], arrays["r_pv"])
        np.testing.assert_array_equal(z["r_emb"], arrays["r_emb"])
        np.testing.assert_array_equal(z["dr_emb"], arrays["dr_emb"])
        np.testing.assert_array_equal(z["thumb"], arrays["thumb"])

    # Mode C: In-memory bytes stripping + in-place replacement
    dst_bytes = tmp_path / "from_bytes.npz"
    raw_bytes = src_npz.read_bytes()
    b_src, b_dst, _ = ctw.strip_jpegs_from_npz_bytes(raw_bytes, dst_bytes, strip_polygons=True)
    assert b_src == len(raw_bytes)
    assert b_dst < b_src
    with np.load(dst_bytes, allow_pickle=False) as z:
        assert "r_crop_jpeg" not in z.files
        np.testing.assert_array_equal(z["ath_kp"], arrays["ath_kp"])
        np.testing.assert_array_equal(z["ref_kp"], arrays["ref_kp"])

    # In-place atomic replacement
    inplace_npz = tmp_path / "inplace.npz"
    inplace_npz.write_bytes(raw_bytes)
    ctw.strip_jpegs_from_npz(inplace_npz, inplace_npz, strip_polygons=True)
    with np.load(inplace_npz, allow_pickle=False) as z:
        assert "r_crop_jpeg" not in z.files
        np.testing.assert_array_equal(z["r_ps"], arrays["r_ps"])


def test_resolve_gcs_uris_and_prefix_builder() -> None:
    prefix = ctw.build_gcs_cache_prefix(
        "gs://rollmetrics-ibjjf-vault/feature_cache/",
        "fx2-wide-prox-raise-6fps",
    )
    assert prefix == "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps"

    override = ctw.build_gcs_cache_prefix(
        "gs://ignored/root",
        "ignored",
        gcs_cache_prefix="gs://custom-bucket/custom-fx/",
    )
    assert override == "gs://custom-bucket/custom-fx"

    v2_uris = ctw.resolve_gcs_uris(
        {
            "match_id": "bout_v2",
            "gcs_masked_uri": "gs://rollmetrics-ibjjf-vault/factory_clips_hd/bout_v2/masked_v2.mp4",
            "mask_version": "v2",
        },
        prefix,
    )
    assert v2_uris == [
        (
            "hudmask_v2",
            "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps/hudmask_v2/bout_v2/features.npz",
            "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps/hudmask_v2/bout_v2/meta.json",
        ),
        (
            "hudmask_v1",
            "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps/hudmask_v1/bout_v2/features.npz",
            "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps/hudmask_v1/bout_v2/meta.json",
        ),
    ]

    matside_uris = ctw.resolve_gcs_uris(
        {
            "match_id": "ibjjf---5QVkV_0VM",
            "gcs_masked_uri": "gs://rollmetrics-ibjjf-vault/clips/ibjjf---5QVkV_0VM/raw.mp4",
            "mask_version": "hudmask_v1",
        },
        prefix,
    )
    assert matside_uris[0] == (
        "hudmask_v1",
        "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps/hudmask_v1/ibjjf---5QVkV_0VM/features.npz",
        "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps/hudmask_v1/ibjjf---5QVkV_0VM/meta.json",
    )


def test_download_bouts_strips_creates_matside_symlink_and_is_resumable(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw_npz = _save_npz_bytes(_make_synthetic_fx2_arrays(rng))
    meta_bytes = b'{"match_id": "ok", "fps": 6.0}\n'
    prefix = "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps"

    fake_gcs = {
        f"{prefix}/hudmask_v2/cal_v2_a/features.npz": raw_npz,
        f"{prefix}/hudmask_v2/cal_v2_a/meta.json": meta_bytes,
        f"{prefix}/hudmask_v1/matside_b/features.npz": raw_npz,
        f"{prefix}/hudmask_v1/matside_b/meta.json": meta_bytes,
    }
    fetch_calls: list[str] = []

    def fake_fetcher(uri: str) -> bytes | None:
        fetch_calls.append(uri)
        return fake_gcs.get(uri)

    bouts = [
        ctw.ManifestBout(
            match_id="cal_v2_a",
            split="calibration",
            gcs_masked_uri="gs://b/cal_v2_a/masked_v2.mp4",
            mask_version="v2",
            preferred_mv="hudmask_v2",
            candidate_mvs=("hudmask_v2", "hudmask_v1"),
            uri_mv="hudmask_v2",
            source="cal.jsonl",
        ),
        ctw.ManifestBout(
            match_id="matside_b",
            split="train_unlabeled",
            gcs_masked_uri="gs://b/matside_b/raw.mp4",
            mask_version="hudmask_v1",
            preferred_mv="hudmask_v1",
            candidate_mvs=("hudmask_v1", "hudmask_v2"),
            uri_mv="raw",
            source="matside.jsonl",
        ),
        ctw.ManifestBout(
            match_id="missing_c",
            split="train",
            gcs_masked_uri="gs://b/missing_c/masked.mp4",
            mask_version="v1",
            preferred_mv="hudmask_v1",
            candidate_mvs=("hudmask_v1", "hudmask_v2"),
            uri_mv="hudmask_v1",
            source="train.jsonl",
        ),
    ]

    cache_dir = tmp_path / "fx_cache"
    stats = ctw.download_bouts_from_gcs(
        bouts,
        cache_dir,
        prefix,
        strip_jpegs=True,
        strip_polygons=True,
        workers=4,
        fetcher=fake_fetcher,
    )
    assert stats["downloaded"] == 2
    assert stats["missing"] == 1
    assert stats["missing_ids"] == ["missing_c"]
    assert stats["stored_bytes"] < stats["raw_bytes"]

    assert (cache_dir / "hudmask_v2/cal_v2_a/features.npz").is_file()
    assert (cache_dir / "hudmask_v2/cal_v2_a/meta.json").is_file()
    assert (cache_dir / "hudmask_v1/matside_b/features.npz").is_file()
    # Zero-byte symlink allows `mask_version_for_uri(.../raw.mp4) == 'raw'` lookup to succeed
    assert (cache_dir / "raw/matside_b/features.npz").is_file()
    assert (cache_dir / "raw/matside_b").is_symlink()

    with np.load(cache_dir / "raw/matside_b/features.npz", allow_pickle=False) as z:
        assert "r_crop_jpeg" not in z.files
        assert "dr_crop_jpeg" not in z.files
        assert "r_pv" in z.files
        assert "ath_kp" in z.files

    # Second run skips already staged bouts without re-fetching them
    fetch_calls.clear()
    stats2 = ctw.download_bouts_from_gcs(
        bouts[:2],
        cache_dir,
        prefix,
        strip_jpegs=True,
        workers=2,
        fetcher=fake_fetcher,
    )
    assert stats2["skipped_existing"] == 2
    assert stats2["downloaded"] == 0
    assert fetch_calls == []


def test_collect_upload_artifacts_and_dry_run_cli(tmp_path: Path) -> None:
    run_tag = "unit_test_run"
    run_dir = tmp_path / "benchmarks/scoreboard_v2/cloud_runs" / run_tag
    (run_dir / "shards").mkdir(parents=True)
    (run_dir / "summary.json").write_text('{"points_mae": 0.60}\n', encoding="utf-8")
    (run_dir / "ablation_report.json").write_text("{}\n", encoding="utf-8")
    (run_dir / "shards/b1.json").write_text('{"match_id": "b1"}\n', encoding="utf-8")
    (run_dir / "ignore_large.bin").write_bytes(b"0" * 1024)

    model_dir = tmp_path / "data/runtime/models/temporal_decoder_v1"
    model_dir.mkdir(parents=True)
    model_npz = model_dir / "temporal_decoder_v1.npz"
    model_json = model_dir / "temporal_decoder_v1.json"
    model_npz.write_bytes(b"NPZ")
    model_json.write_text('{"version": 1}\n', encoding="utf-8")

    pairs = ctw.collect_upload_artifacts(
        run_tag=run_tag,
        model_out=model_npz,
        gcs_output_uri=f"gs://rollmetrics-ibjjf-vault/temporal_runs/{run_tag}",
        repo_root=tmp_path,
    )
    dests = {u for _, u in pairs}
    assert f"gs://rollmetrics-ibjjf-vault/temporal_runs/{run_tag}/summary.json" in dests
    assert f"gs://rollmetrics-ibjjf-vault/temporal_runs/{run_tag}/ablation_report.json" in dests
    assert f"gs://rollmetrics-ibjjf-vault/temporal_runs/{run_tag}/shards/b1.json" in dests
    assert f"gs://rollmetrics-ibjjf-vault/temporal_runs/{run_tag}/model/temporal_decoder_v1.npz" in dests
    assert f"gs://rollmetrics-ibjjf-vault/temporal_runs/{run_tag}/model/temporal_decoder_v1.json" in dests
    assert not any("ignore_large.bin" in u for u in dests)

    # Dry-run CLI check with clean manifest
    cal_ds = _write_jsonl(
        tmp_path / "cal.jsonl",
        [{"match_id": "b1", "split": "calibration", "gcs_masked_uri": "gs://b/b1/masked_v2.mp4", "mask_version": "v2"}],
    )
    ids_dir = tmp_path / "ids"
    ids_dir.mkdir()
    (ids_dir / "b1.json").write_text("{}", encoding="utf-8")

    rc = ctw.main([
        "--dry-run",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--",
        "--dataset",
        str(cal_ds),
        "--ids-from",
        str(ids_dir),
        "--run-tag",
        run_tag,
        "--epochs",
        "10",
    ])
    assert rc == 0


def test_collect_manifest_bouts_drops_low_res_480p_by_default(tmp_path: Path) -> None:
    ds = _write_jsonl(
        tmp_path / "mixed_res.jsonl",
        [
            {"match_id": "m_480", "split": "train", "height": 480, "gcs_masked_uri": "gs://b/m480/masked.mp4"},
            {"match_id": "m_720", "split": "train", "height": 720, "gcs_masked_uri": "gs://b/m720/masked.mp4"},
            {"match_id": "m_1080", "split": "calibration", "hd_height": 1080, "gcs_masked_uri": "gs://b/m1080/masked_v2.mp4"},
        ],
    )
    bouts = ctw.collect_manifest_bouts([ds])
    assert [b.match_id for b in bouts] == ["m_1080", "m_720"]

    all_bouts = ctw.collect_manifest_bouts([ds], min_height=0)
    assert [b.match_id for b in all_bouts] == ["m_1080", "m_480", "m_720"]


def test_discover_manifests_supports_repeated_and_comma_flags(tmp_path: Path) -> None:
    cal = _write_jsonl(tmp_path / "cal.jsonl", [{"match_id": "c1", "split": "calibration"}])
    t1 = _write_jsonl(tmp_path / "t1.jsonl", [{"match_id": "t1", "split": "train"}])
    t2 = _write_jsonl(tmp_path / "t2.jsonl", [{"match_id": "t2", "split": "train"}])
    st1 = _write_jsonl(tmp_path / "st1.jsonl", [{"match_id": "u1", "split": "train_unlabeled"}])
    st2 = _write_jsonl(tmp_path / "st2.jsonl", [{"match_id": "u2", "split": "train_unlabeled"}])

    manifests, primary, _ = ctw.discover_manifests_from_args(
        [
            "--dataset",
            str(cal),
            "--extra-train-dataset",
            str(t1),
            "--extra-train-dataset",
            str(t2),
            "--self-train-dataset",
            f"{st1},{st2}",
        ],
        [],
        repo_root=tmp_path,
    )
    assert primary == cal
    assert manifests == [cal, t1, t2, st1, st2]

