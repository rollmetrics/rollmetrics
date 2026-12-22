"""Unit tests for Cloud Run L4 GPU hand_student_v2 rescore worker and launcher."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "scripts", REPO_ROOT / "backend"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import rescore_gcs_cloud_job as rgc
from rescore_fx2_with_student_v2 import FAST_NPZ_KEYS
from rollmetrics.video.hand_student_v2 import EMBED_DIM, preprocess_raw_crop_to_tile


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _encode_jpeg_list(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    offs = [0]
    chunks: list[np.ndarray] = []
    for img in images:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        arr = enc.reshape(-1).astype(np.uint8)
        chunks.append(arr)
        offs.append(offs[-1] + len(arr))
    blob = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint8)
    return np.asarray(offs, dtype=np.int64), blob


def _make_synthetic_source_npz_bytes(
    rng: np.random.Generator,
    *,
    n_r: int = 4,
    n_dr: int = 6,
    include_dr: bool = True,
) -> tuple[bytes, dict[str, np.ndarray]]:
    n_frames = 10
    n_det = 14
    meta = {"match_id": "synthetic_hd_001", "fps": 6.0, "frame_hw": [720, 1280]}

    r_imgs = [rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8) for _ in range(n_r)]
    r_off, r_jpeg = _encode_jpeg_list(r_imgs)

    arrays: dict[str, np.ndarray] = {
        "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        "t": np.linspace(0.0, 3.0, n_frames, dtype=np.float64),
        "cut_score": rng.random(n_frames, dtype=np.float32),
        "thumb": rng.integers(0, 255, size=(n_frames, 18, 32, 3), dtype=np.uint8),
        "det_off": np.linspace(0, n_det, n_frames + 1, dtype=np.int32),
        "det_xyxy": rng.uniform(0.0, 1280.0, size=(n_det, 4)).astype(np.float32),
        "det_tid": np.arange(n_det, dtype=np.int32),
        "det_conf": rng.random(n_det, dtype=np.float32),
        "det_dark": rng.random(n_det, dtype=np.float32),
        "det_poly_off": np.arange(n_det + 1, dtype=np.int32),
        "det_poly_xy": rng.random((n_det, 2), dtype=np.float32),
        "ref_tid": np.full(n_frames, 5, dtype=np.int32),
        "ath_tid": np.tile(np.array([1, 2], dtype=np.int32), (n_frames, 1)),
        "ath_box": rng.uniform(0.0, 720.0, size=(n_frames, 2, 4)).astype(np.float32),
        "ath_poly_off": np.arange(n_frames * 2 + 1, dtype=np.int32),
        "ath_poly_xy": rng.random((n_frames * 2, 2), dtype=np.float32),
        "sam_used": rng.integers(0, 2, size=n_frames, dtype=bool),
        "ath_kp": rng.uniform(0.0, 1280.0, size=(n_frames, 2, 17, 2)).astype(np.float32),
        "ath_sc": rng.random((n_frames, 2, 17), dtype=np.float32),
        "ath_has_pose": np.ones((n_frames, 2), dtype=bool),
        "ref_box": rng.uniform(0.0, 720.0, size=(n_frames, 4)).astype(np.float32),
        "ref_crop": rng.integers(0, 500, size=(n_frames, 4), dtype=np.int32),
        "ref_kp": rng.uniform(0.0, 1280.0, size=(n_frames, 133, 2)).astype(np.float32),
        "ref_sc": rng.random((n_frames, 133), dtype=np.float32),
        "ref_has_kp": np.ones(n_frames, dtype=bool),
        "r_frame": np.arange(n_r, dtype=np.int32),
        "r_arm": np.zeros(n_r, dtype=np.int8),
        "r_strict": np.ones(n_r, dtype=bool),
        "r_mp_found": np.ones(n_r, dtype=bool),
        "r_mp_lms": rng.random((n_r, 21, 3), dtype=np.float32),
        "r_tile_ok": np.ones(n_r, dtype=bool),
        "r_tile_center": rng.uniform(0.0, 500.0, size=(n_r, 2)).astype(np.float32),
        "r_tile_side": np.full(n_r, 96.0, dtype=np.float32),
        "r_pv": np.zeros((n_r, 3), dtype=np.float32),
        "r_ps": np.zeros((n_r, 5), dtype=np.float32),
        "r_emb": np.zeros((n_r, EMBED_DIM), dtype=np.float16),
        "r_crop_off": r_off,
        "r_crop_jpeg": r_jpeg,
    }
    if include_dr:
        dr_imgs = [rng.integers(0, 255, size=(84, 84, 3), dtype=np.uint8) for _ in range(n_dr)]
        dr_off, dr_jpeg = _encode_jpeg_list(dr_imgs)
        arrays.update({
            "dr_t": np.linspace(0.1, 2.5, n_dr, dtype=np.float64),
            "dr_episode": np.zeros(n_dr, dtype=np.int32),
            "dr_arm": np.zeros(n_dr, dtype=np.int8),
            "dr_mp_lms": rng.random((n_dr, 21, 3), dtype=np.float32),
            "dr_tile_ok": np.ones(n_dr, dtype=bool),
            "dr_pv": np.zeros((n_dr, 3), dtype=np.float32),
            "dr_ps": np.zeros((n_dr, 5), dtype=np.float32),
            "dr_emb": np.zeros((n_dr, EMBED_DIM), dtype=np.float16),
            "dr_crop_off": dr_off,
            "dr_crop_jpeg": dr_jpeg,
        })

    return rgc.serialize_npz_bytes(arrays, compressed=True, compress_level=1), arrays


class _MockStudentV2:
    """Deterministic fake `HandStudentV2Inference` for fast CPU unit tests."""

    backend = "mock:cuda"

    def encode_tiles(
        self,
        tiles_bgr: list[np.ndarray],
        *,
        batch_size: int = 128,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del batch_size
        n = len(tiles_bgr)
        if n == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 5), dtype=np.float32),
                np.zeros((0, EMBED_DIM), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        means = np.array([float(t.mean()) / 255.0 for t in tiles_bgr], dtype=np.float32)
        pv = np.stack([0.6 + 0.1 * means, 0.25 - 0.05 * means, 0.15 - 0.05 * means], axis=1).astype(np.float32)
        ps = np.tile(np.array([0.8, 0.05, 0.05, 0.05, 0.05], dtype=np.float32), (n, 1))
        emb = np.broadcast_to(means[:, None], (n, EMBED_DIM)).astype(np.float32).copy()
        attn = (means * 2.0 - 1.0).astype(np.float32)
        return pv, ps, emb, attn

    def pool_embeddings_batch(
        self,
        z_seq: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bsz, _k_len, _ = z_seq.shape
        denom = np.maximum(1.0, mask.sum(axis=1, keepdims=True))
        w = mask / denom
        pooled = (z_seq * w[:, :, None]).sum(axis=1).astype(np.float32)
        pv = np.tile(np.array([0.7, 0.2, 0.1], dtype=np.float32), (bsz, 1))
        ps = np.tile(np.array([0.85, 0.05, 0.04, 0.03, 0.03], dtype=np.float32), (bsz, 1))
        return pv, ps, pooled, w.astype(np.float32)


class _MemoryGcsStore:
    """In-memory GCS store double supporting list_prefix, download_bytes, and upload_bytes."""

    def __init__(self, initial: dict[str, bytes] | None = None) -> None:
        self.objects: dict[str, bytes] = dict(initial or {})
        self.downloads: list[str] = []
        self.uploads: list[str] = []

    def list_prefix(self, gcs_prefix: str) -> list[tuple[str, int]]:
        bucket, prefix = rgc.parse_gcs_uri(gcs_prefix)
        pfx = f"{prefix}/" if prefix else ""
        res: list[tuple[str, int]] = []
        for uri, data in sorted(self.objects.items()):
            b, obj = rgc.parse_gcs_uri(uri)
            if b == bucket and obj.startswith(pfx):
                res.append((obj, len(data)))
        return res

    def download_bytes(self, uri: str) -> bytes | None:
        self.downloads.append(uri)
        return self.objects.get(uri)

    def upload_bytes(self, uri: str, data: bytes, *, content_type: str = "application/octet-stream") -> int:
        del content_type
        self.uploads.append(uri)
        self.objects[uri] = data
        return len(data)


def test_load_target_bouts_filters_480p_and_rejects_heldout(tmp_path: Path) -> None:
    heldout_path = _write_jsonl(tmp_path / "dataset_heldout.jsonl", [{"match_id": "m1", "split": "train"}])
    with pytest.raises(ValueError, match="heldout"):
        rgc.load_target_bouts([heldout_path])

    bad_row_path = _write_jsonl(tmp_path / "train.jsonl", [{"match_id": "m2", "split": "heldout"}])
    with pytest.raises(ValueError, match="Refusing"):
        rgc.load_target_bouts([bad_row_path])

    m1 = _write_jsonl(
        tmp_path / "matside.jsonl",
        [
            {"match_id": "b_hd_720", "split": "train_unlabeled", "mask_version": "hudmask_v1", "height": 720},
            {"match_id": "b_sd_480", "split": "train_unlabeled", "mask_version": "hudmask_v1", "height": 480},
            {"match_id": "b_no_h", "split": "train_unlabeled", "mask_version": "hudmask_v1"},
        ],
    )
    m2 = _write_jsonl(
        tmp_path / "hd36.jsonl",
        [
            {"match_id": "b_hd_720", "split": "train", "mask_version": "v1", "height": 720},
            {"match_id": "a_hd_1080", "split": "train", "mask_version": "v2", "hd_height": 1080},
        ],
    )
    bouts = rgc.load_target_bouts([m1, m2], min_height=720)
    assert [b.match_id for b in bouts] == ["a_hd_1080", "b_hd_720", "b_no_h"]
    assert bouts[0].mask_version == "hudmask_v2"
    assert bouts[0].candidate_mvs == ("hudmask_v2", "hudmask_v1")


def test_shard_bouts_partitions_15_tasks_cleanly() -> None:
    bouts = [
        rgc.TargetBout(
            match_id=f"m_{i:04d}",
            split="train_unlabeled",
            mask_version="hudmask_v1",
            candidate_mvs=("hudmask_v1", "hudmask_v2"),
            source="test.jsonl",
        )
        for i in range(988)
    ]
    seen: list[str] = []
    sizes: list[int] = []
    for idx in range(15):
        sh = rgc.shard_bouts(bouts, idx, 15)
        sizes.append(len(sh))
        seen.extend(b.match_id for b in sh)
    assert len(seen) == 988
    assert len(set(seen)) == 988
    assert min(sizes) == 65
    assert max(sizes) == 66


def test_preprocess_threadsafe_matches_student_v2_bit_exact() -> None:
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, size=(88, 88, 3), dtype=np.uint8)
    ref = preprocess_raw_crop_to_tile(raw)
    got = rgc.preprocess_raw_crop_threadsafe(raw)
    assert np.array_equal(ref, got)


def test_rescore_and_materialize_strips_blobs_and_matches_schema() -> None:
    rng = np.random.default_rng(123)
    raw_bytes, src_arrays = _make_synthetic_source_npz_bytes(rng, n_r=5, n_dr=7, include_dr=True)
    prepared = rgc.decode_and_prepare_bout_from_npz_bytes(raw_bytes, decode_workers=2)
    assert len(prepared.tiles) == 12

    clf = _MockStudentV2()
    overlay, cstats = rgc.rescore_prepared_bout(prepared, clf, batch_size=4)
    assert cstats == {"r_crops": 5, "dr_crops": 7}
    assert tuple(overlay.keys()) == rgc.OVERLAY_KEYS
    assert overlay["r_pv"].shape == (5, 3)
    assert overlay["r_ps"].shape == (5, 5)
    assert overlay["r_emb"].shape == (5, EMBED_DIM)
    assert overlay["r_emb"].dtype == np.float16
    assert overlay["dr_pv"].shape == (7, 3)
    assert overlay["dr_emb"].dtype == np.float16

    mat_arrays = rgc.build_materialized_fast_arrays(prepared.fast_arrays, overlay, mode="multiframe")
    assert set(mat_arrays.keys()).issubset(set(FAST_NPZ_KEYS))
    for forbidden in rgc.STRIPPED_BLOB_KEYS:
        assert forbidden not in mat_arrays

    mat_bytes = rgc.serialize_npz_bytes(mat_arrays, compressed=True, compress_level=1)
    with np.load(io.BytesIO(mat_bytes), allow_pickle=False) as loaded:
        assert np.array_equal(loaded["t"], src_arrays["t"])
        assert np.array_equal(loaded["r_pv"], overlay["r_pv"])
        assert np.array_equal(loaded["r_ps"], overlay["r_ps"])
        assert np.array_equal(loaded["r_emb"], overlay["r_emb"])
        assert np.array_equal(loaded["dr_pv"], overlay["dr_pv"])
        assert np.array_equal(loaded["dr_emb"], overlay["dr_emb"])


def test_rescore_handles_zero_crops_and_missing_dr() -> None:
    rng = np.random.default_rng(7)
    raw_bytes, _ = _make_synthetic_source_npz_bytes(rng, n_r=0, n_dr=0, include_dr=False)
    prepared = rgc.decode_and_prepare_bout_from_npz_bytes(raw_bytes, decode_workers=1)
    overlay, cstats = rgc.rescore_prepared_bout(prepared, _MockStudentV2())
    assert cstats == {"r_crops": 0, "dr_crops": 0}
    assert overlay["r_pv"].shape == (0, 3)
    assert overlay["dr_pv"].shape == (0, 3)


def test_run_rescore_shard_skips_existing_and_uploads_both_artifacts() -> None:
    rng = np.random.default_rng(99)
    raw_a, _ = _make_synthetic_source_npz_bytes(rng, n_r=3, n_dr=4)
    raw_b, _ = _make_synthetic_source_npz_bytes(rng, n_r=2, n_dr=2)

    src_pfx = "gs://test-bucket/feature_cache/fx2-wide-prox-raise-6fps"
    ov_pfx = "gs://test-bucket/feature_cache/fx2_student_v2_overlay"
    mat_pfx = "gs://test-bucket/feature_cache/fx2-student-v2-6fps"

    store = _MemoryGcsStore({
        f"{src_pfx}/hudmask_v1/bout_skip/features.npz": raw_a,
        f"{ov_pfx}/hudmask_v1/bout_skip.npz": b"existing_ov",
        f"{mat_pfx}/hudmask_v1/bout_skip/features.npz": b"existing_mat",
        f"{src_pfx}/hudmask_v1/bout_run/features.npz": raw_b,
    })

    shard = [
        rgc.TargetBout("bout_skip", "train_unlabeled", "hudmask_v1", ("hudmask_v1", "hudmask_v2"), "m.jsonl"),
        rgc.TargetBout("bout_run", "train", "hudmask_v1", ("hudmask_v1", "hudmask_v2"), "h.jsonl"),
    ]
    summary = rgc.run_rescore_shard(
        shard,
        _MockStudentV2(),
        store,
        gcs_src_prefix=src_pfx,
        gcs_overlay_prefix=ov_pfx,
        gcs_materialize_prefix=mat_pfx,
        prefetch_workers=1,
        decode_workers=1,
        upload_workers=1,
    )
    assert summary["skipped_existing"] == 1
    assert summary["rescored_ok"] == 1
    assert summary["failed"] == 0
    assert summary["missing_src"] == 0
    assert summary["r_crops"] == 2
    assert summary["dr_crops"] == 2

    ov_uri = f"{ov_pfx}/hudmask_v1/bout_run.npz"
    mat_uri = f"{mat_pfx}/hudmask_v1/bout_run/features.npz"
    assert ov_uri in store.objects
    assert mat_uri in store.objects
    assert store.downloads == [f"{src_pfx}/hudmask_v1/bout_run/features.npz"]

    with np.load(io.BytesIO(store.objects[mat_uri]), allow_pickle=False) as mat_z:
        assert "r_crop_jpeg" not in mat_z.files
        assert "det_poly_xy" not in mat_z.files
        assert mat_z["r_pv"].shape == (2, 3)


def test_real_988_hd_manifests_and_launcher_dry_run() -> None:
    if not all(p.is_file() for p in rgc.DEFAULT_DATASETS):
        pytest.skip("Private scoreboard_v2 manifest not tracked in public checkout")
    bouts = rgc.load_target_bouts(rgc.DEFAULT_DATASETS, min_height=720)
    assert len(bouts) == 988

    launcher = REPO_ROOT / "scripts/run_rescore_matside_cloud.sh"
    res = subprocess.run(
        ["bash", str(launcher), "unit_smoke", "--dry-run"],
        cwd=str(REPO_ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert "rollmetrics-rescore-v2-gpu" in res.stdout
    assert "--tasks 15" in res.stdout
    assert "--parallelism 15" in res.stdout
    assert "--memory 24Gi" in res.stdout
    assert "--cpu 6" in res.stdout
    assert "nvidia-l4" in res.stdout
