"""Unit tests for the Adaptive 15 fps Referee-Raise Burst Re-Sampler."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest
from rollmetrics.video.adaptive_burst_resampler import (
    apply_resampled_bursts_to_arrays,
    assert_masked_video_uri,
    assert_not_locked_heldout,
    compute_laplacian_sharpness,
    identify_resample_bursts,
    interpolate_roi_boxes,
    pool_local_15fps_windows_for_r_idxs,
    resample_burst_frames_15fps,
    score_resampled_burst_scaleaug,
    select_sharpest_indices,
    temporary_masked_video,
)
from rollmetrics.video.hand_student_v2 import EMBED_DIM


class _FakeScaleAugModel:
    """Deterministic lightweight stand-in for HandStudentV2Inference."""

    def encode_tiles(
        self,
        tiles_bgr: list[np.ndarray],
        *,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        del batch_size
        n = len(tiles_bgr)
        pvs = np.zeros((n, 3), dtype=np.float32)
        pss = np.zeros((n, 5), dtype=np.float32)
        embs = np.zeros((n, EMBED_DIM), dtype=np.float32)
        attns = np.zeros((n,), dtype=np.float32)
        for i, tile in enumerate(tiles_bgr):
            # Sharpness proxy encoded in tile variance drives higher p_points and lower p_unusable
            sharp = compute_laplacian_sharpness(tile)
            clarity = float(np.clip(sharp / (sharp + 120.0), 0.05, 0.96))
            pvs[i] = np.array([0.15, 0.70, 0.15], dtype=np.float32) if clarity > 0.5 else np.array([0.55, 0.25, 0.20], dtype=np.float32)
            pss[i] = np.array([clarity, 0.02, 0.01, 0.02, max(0.01, 0.95 - clarity)], dtype=np.float32)
            pss[i] /= pss[i].sum()
            embs[i, 0] = clarity
            embs[i, 1] = 1.0 - clarity
            attns[i] = clarity
        return pvs, pss, embs, attns

    def pool_embeddings_batch(
        self,
        z_seq: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bsz, k_len, _ = z_seq.shape
        pv = np.zeros((bsz, 3), dtype=np.float32)
        ps = np.zeros((bsz, 5), dtype=np.float32)
        b_emb = np.zeros((bsz, EMBED_DIM), dtype=np.float32)
        attn_w = np.zeros((bsz, k_len), dtype=np.float32)
        for b in range(bsz):
            valid = mask[b] > 0.5
            w = np.where(valid, np.maximum(0.05, z_seq[b, :, 0]), 0.0)
            w_sum = float(w.sum())
            w = w / w_sum if w_sum > 0 else np.where(valid, 1.0 / max(1, int(valid.sum())), 0.0)
            attn_w[b] = w.astype(np.float32)
            mean_c = float(np.sum(w * z_seq[b, :, 0]))
            b_emb[b] = np.sum(z_seq[b] * w[:, None], axis=0)
            ps[b] = np.array([mean_c, 0.02, 0.01, 0.02, max(0.01, 0.95 - mean_c)], dtype=np.float32)
            ps[b] /= ps[b].sum()
            pv[b] = np.array([0.12, 0.76, 0.12], dtype=np.float32) if mean_c > 0.5 else np.array([0.55, 0.25, 0.20], dtype=np.float32)
        return pv, ps, b_emb, attn_w


def _make_synthetic_fx2() -> dict[str, np.ndarray]:
    """Builds minimal 6 fps fx2 arrays with 3 distinct raise episodes."""
    t = np.arange(0, 120, dtype=np.float64) / 6.0  # 20 seconds at 6 fps
    # Burst 0 (right, 2.0..2.83s): clear high-confidence points raise (p_pts=0.94, p_unusable=0.02)
    # Burst 1 (right, 6.0..6.83s): blurry raise (p_pts=0.35, p_unusable=0.45)
    # Burst 2 (left, 11.0..11.67s): very low-conf noise (p_pts=0.04, p_unusable=0.08)
    r_frame = np.array([12, 13, 14, 15, 16, 17, 36, 37, 38, 39, 40, 41, 66, 67, 68, 69], dtype=np.int32)
    r_arm = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    r_tile_ok = np.ones(len(r_frame), dtype=bool)
    r_tile_center = np.tile(np.array([[160.0, 100.0]], dtype=np.float32), (len(r_frame), 1))
    r_tile_side = np.full(len(r_frame), 64.0, dtype=np.float32)

    r_ps = np.zeros((len(r_frame), 5), dtype=np.float32)
    r_ps[:6] = [0.94, 0.01, 0.01, 0.02, 0.02]
    r_ps[6:12] = [0.35, 0.05, 0.05, 0.10, 0.45]
    r_ps[12:] = [0.04, 0.04, 0.04, 0.80, 0.08]

    r_pv = np.tile(np.array([[0.60, 0.25, 0.15]], dtype=np.float32), (len(r_frame), 1))
    r_emb = np.zeros((len(r_frame), EMBED_DIM), dtype=np.float16)

    return {
        "t": t,
        "r_frame": r_frame,
        "r_arm": r_arm,
        "r_tile_ok": r_tile_ok,
        "r_tile_center": r_tile_center,
        "r_tile_side": r_tile_side,
        "r_ps": r_ps,
        "r_pv": r_pv,
        "r_emb": r_emb,
    }


def test_masked_video_guard_rejects_raw_and_unmasked() -> None:
    assert_masked_video_uri("gs://rollmetrics-ibjjf-vault/factory_clips_hd/abc/masked_v2.mp4")
    assert_masked_video_uri("/tmp/rm_burst15/clip_masked.mp4")

    for bad in (
        "gs://rollmetrics-ibjjf-vault/factory_clips_hd/abc/raw.mp4",
        "/tmp/rm_burst15/raw.mp4",
        "/tmp/rm_burst15/masked_raw.mp4",
        "/tmp/rm_burst15/unmasked_clip.mp4",
        "/tmp/rm_burst15/regular_video.mp4",
        "",
    ):
        with pytest.raises(ValueError):
            assert_masked_video_uri(bad)


def test_resample_burst_frames_guard_raises_before_open() -> None:
    roi = np.array([[1.0, 100.0, 100.0, 64.0]])
    with pytest.raises(ValueError, match="non-masked"):
        resample_burst_frames_15fps("/tmp/does_not_exist_raw.mp4", 1.0, 2.0, roi)


def test_locked_heldout_guard() -> None:
    assert_not_locked_heldout({"split": "train_cal", "video_id": "KferX2roQCo", "match_id": "m1"})
    with pytest.raises(ValueError, match="heldout split"):
        assert_not_locked_heldout({"split": "heldout", "video_id": "KferX2roQCo", "match_id": "m2"})
    with pytest.raises(ValueError, match="locked heldout stream"):
        assert_not_locked_heldout({"split": "train_cal", "video_id": "9HbgUSGukyQ", "match_id": "m3"})


def test_identify_resample_bursts_all_vs_smart_selective() -> None:
    arrays = _make_synthetic_fx2()

    smart = identify_resample_bursts(arrays, min_conf=0.05, target_blur_or_low_conf=True, is_720p=False)
    assert len(smart) == 3
    # Burst 0 is clean high-conf (not selected); Burst 1 is blurry + uncertain (selected); Burst 2 is noise (not selected)
    assert [b.selected for b in smart] == [False, True, False]
    assert "high_unusable" in smart[1].reasons
    assert "uncertain_points" in smart[1].reasons

    # 720p triggers Burst 0 (high conf) + Burst 1, still skips 0.04 noise Burst 2
    smart_720 = identify_resample_bursts(arrays, min_conf=0.05, mode="smart_selective", is_720p=True)
    assert [b.selected for b in smart_720] == [True, True, False]

    # all_raises with min_conf=0.0 selects all 3
    all_b = identify_resample_bursts(arrays, min_conf=0.0, mode="all_raises")
    assert [b.selected for b in all_b] == [True, True, True]
    assert pytest.approx(all_b[1].win_t0, abs=1e-4) == 5.5
    assert pytest.approx(all_b[1].win_t1, abs=1e-4) == 7.3333


def test_interpolate_roi_boxes_linear_and_padding() -> None:
    # 6 fps anchors moving linearly in cx, cy, side
    anchors = np.array([
        [2.0, 100.0, 200.0, 60.0],
        [3.0, 160.0, 140.0, 80.0],
    ])
    q = np.array([1.5, 2.0, 2.5, 3.0, 3.5])
    out = interpolate_roi_boxes(q, anchors, motion_pad_scale=1.15, min_side=56)
    assert out.shape == (5, 3)
    # Clamped before t=2.0
    assert np.allclose(out[0], [100.0, 200.0, 69.0])
    # Exact midpoint at t=2.5
    assert np.allclose(out[2], [130.0, 170.0, 70.0 * 1.15])
    # Clamped after t=3.0
    assert np.allclose(out[4], [160.0, 140.0, 80.0 * 1.15])

    # Also test (t, x0, y0, x1, y1) box format
    xyxy_anchors = np.array([
        [2.0, 70.0, 170.0, 130.0, 230.0],
        [3.0, 120.0, 100.0, 200.0, 180.0],
    ])
    out_xyxy = interpolate_roi_boxes(q, xyxy_anchors, motion_pad_scale=1.15, min_side=56)
    assert np.allclose(out_xyxy, out)


def test_laplacian_sharpness_ranking_and_core_mask() -> None:
    # Crisp checkerboard pattern vs heavily blurred copy
    crisp = np.zeros((80, 80, 3), dtype=np.uint8)
    for y in range(0, 80, 4):
        for x in range(0, 80, 4):
            if ((x // 4) + (y // 4)) % 2 == 0:
                crisp[y : y + 4, x : x + 4] = 240
    blurry = cv2.GaussianBlur(crisp, (15, 15), 5.0)
    s_crisp = compute_laplacian_sharpness(crisp)
    s_blur = compute_laplacian_sharpness(blurry)
    assert s_crisp > 10.0 * s_blur

    scores = [900.0, 10.0, 450.0, 50.0, 600.0, 30.0, 500.0, 850.0]
    # Pure top-3 picks indices 0 (900), 4 (600), 7 (850) in chronological order
    assert select_sharpest_indices(scores, top_k=3) == [0, 4, 7]
    # Core mask excludes outer padding indices 0 and 7 -> picks 2 (450), 4 (600), 6 (500)
    core = [False, True, True, True, True, True, True, False]
    assert select_sharpest_indices(scores, top_k=3, in_core_mask=core) == [2, 4, 6]


def test_resample_15fps_and_score_end_to_end(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic_match_masked_v2.mp4"
    fps = 30.0
    n_frames = 150  # 5.0 seconds
    h, w = 240, 320
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    try:
        for fi in range(n_frames):
            frame = np.full((h, w, 3), 24, dtype=np.uint8)
            # Hand moves linearly from x=120 to x=180 across t=1.5..3.5s
            cx = round(120 + 60 * (fi / max(1, n_frames - 1)))
            cy = 110
            patch = np.full((64, 64, 3), 30, dtype=np.uint8)
            # Brief sharp holds (2 native frames = 67ms each) amid motion-blurred transition frames
            if (fi % 12) in (0, 1):
                for col in range(8, 56, 6):
                    patch[10:54, col : col + 3] = 245
            else:
                patch[18:46, 18:46] = 135
                patch = cv2.GaussianBlur(patch, (15, 15), 5.0)
            frame[cy - 32 : cy + 32, cx - 32 : cx + 32] = patch
            writer.write(frame)
    finally:
        writer.release()

    roi_6fps = np.array([
        [2.0, 144.0, 110.0, 60.0],
        [3.0, 156.0, 110.0, 60.0],
    ])
    burst = resample_burst_frames_15fps(
        video_path,
        t0=2.0,
        t1=3.0,
        roi_boxes_6fps=roi_6fps,
        target_fps=15.0,
        pad_before_sec=0.5,
        pad_after_sec=0.5,
        motion_pad_scale=1.15,
    )
    # Window is [1.5s, 3.5s] = 2.0s at 15 fps -> ~31 frames (strictly << 150 full-video frames)
    assert 28 <= burst.n_frames_decoded <= 33
    assert burst.n_frames_decoded < burst.total_video_frames // 3
    assert burst.timestamps[0] >= 1.45
    assert burst.timestamps[-1] <= 3.55
    assert float(np.max(burst.sharpness)) > 3.0 * float(np.median(burst.sharpness))

    model = _FakeScaleAugModel()
    score_topk = score_resampled_burst_scaleaug(
        burst.tiles_224,
        burst.sharpness,
        model,
        top_k=5,
        mode="topk_sharp",
        already_preprocessed=True,
        decode_ms=burst.decode_ms,
    )
    score_all = score_resampled_burst_scaleaug(
        burst.tiles_224,
        burst.sharpness,
        model,
        top_k=5,
        mode="all",
        already_preprocessed=True,
        decode_ms=burst.decode_ms,
    )
    assert len(score_topk.selected_indices) == 5
    assert score_topk.selected_indices == sorted(score_topk.selected_indices)
    assert score_topk.sharpness_gain_ratio > 1.5
    assert score_topk.p_unusable < score_all.p_unusable
    assert score_topk.p_points > score_all.p_points
    assert score_topk.p_3 > score_topk.p_2


def test_apply_resampled_bursts_and_local_windows_do_not_mutate_inputs() -> None:
    arrays = _make_synthetic_fx2()
    orig_r_ps = arrays["r_ps"].copy()
    specs = identify_resample_bursts(arrays, min_conf=0.05, mode="smart_selective")
    target = next(s for s in specs if s.selected)

    model = _FakeScaleAugModel()
    tiles = [np.full((224, 224, 3), 120, dtype=np.uint8) for _ in range(8)]
    sharp = np.array([10.0, 20.0, 400.0, 380.0, 420.0, 390.0, 410.0, 15.0])
    sc = score_resampled_burst_scaleaug(tiles, sharp, model, top_k=5, already_preprocessed=True)

    patched = apply_resampled_bursts_to_arrays(arrays, [(target, sc)], strip_existing_dr=True)
    # Input arrays untouched
    assert np.array_equal(arrays["r_ps"], orig_r_ps)
    # Patched burst 1 updated, burst 0 untouched
    assert np.allclose(patched["r_ps"][0], orig_r_ps[0])
    assert np.allclose(patched["r_ps"][target.r_idxs[0]], sc.ps)

    # Also test dr_injection mode
    ts_15 = np.linspace(target.win_t0, target.win_t1, len(tiles))
    patched_dr = apply_resampled_bursts_to_arrays(
        arrays, [(target, sc)], inject_as_dr=True, burst_timestamps=[ts_15]
    )
    assert "dr_t" in patched_dr and len(patched_dr["dr_t"]) == 5
    assert np.all(patched_dr["dr_episode"] == target.burst_id)

    # Test local sliding window pooling
    embs = np.zeros((len(tiles), EMBED_DIM), dtype=np.float32)
    embs[:, 0] = 0.8
    pv_loc, ps_loc, emb_loc = pool_local_15fps_windows_for_r_idxs(
        target, ts_15, sharp, embs, arrays["t"], arrays["r_frame"], model, top_k=5
    )
    assert pv_loc.shape == (len(target.r_idxs), 3)
    assert ps_loc.shape == (len(target.r_idxs), 5)
    assert emb_loc.shape == (len(target.r_idxs), EMBED_DIM)


def test_temporary_masked_video_cleans_up_on_exception(tmp_path: Path) -> None:
    tmp_dir = tmp_path / "rm_burst15"
    created_paths: list[Path] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> mock.MagicMock:
        dst = Path(cmd[-1])
        dst.write_bytes(b"fake_masked_mp4")
        created_paths.append(dst)
        return mock.MagicMock(returncode=0, stderr="")

    with (
        mock.patch("rollmetrics.video.adaptive_burst_resampler.subprocess.run", side_effect=_fake_run),
        pytest.raises(RuntimeError, match="boom"),
        temporary_masked_video(
            "gs://rollmetrics-ibjjf-vault/factory_clips_hd/m1/masked_v2.mp4",
            tmp_dir=tmp_dir,
            match_id="m1",
        ) as local_p,
    ):
        assert local_p.is_file()
        raise RuntimeError("boom")

    assert len(created_paths) == 1
    assert not created_paths[0].exists()
