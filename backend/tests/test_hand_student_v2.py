"""Unit tests for Multi-Frame Hand Student v2 (Pillar 3 v2) and fx2 rescoring."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from rollmetrics.video.hand_student_v2 import (
    EMBED_DIM,
    HandStudentV2Inference,
    MultiFrameAttentionPooler,
    MultiFrameHandStudentV2,
    augment_burst_v2,
    augment_frame_v2,
    center_zoom_crop,
    compute_crop_sharpness,
    decode_fx2_crop_jpeg,
    evaluate_burst_predictions,
    export_student_v2_onnx,
    preprocess_raw_crop_to_tile,
)
from torch import nn

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rescore_fx2_with_student_v2 as rescore_mod


class _TinyMockDINOv2(nn.Module):
    """Lightweight deterministic backbone mimicking DINOv2's `forward_features` contract."""

    def __init__(self, embed_dim: int = 384) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.conv = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.conv(x)  # [B, C, 14, 14]
        patches = feat.flatten(2).transpose(1, 2)  # [B, 196, C]
        cls = patches.mean(dim=1)
        return {"x_norm_clstoken": cls, "x_norm_patchtokens": patches}


def test_preprocess_raw_crop_and_jpeg_decode_roundtrip() -> None:
    raw = np.full((64, 64, 3), 120, dtype=np.uint8)
    cv2.rectangle(raw, (18, 12), (44, 52), (220, 190, 160), -1)
    ok, enc = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    buf = np.frombuffer(enc.tobytes(), dtype=np.uint8)
    off = np.array([0, len(buf)], dtype=np.int64)

    dec = decode_fx2_crop_jpeg(buf, off, 0)
    assert dec is not None and dec.shape == (64, 64, 3)
    assert decode_fx2_crop_jpeg(buf, off, 5) is None

    tile = preprocess_raw_crop_to_tile(dec)
    assert tile.shape == (224, 224, 3)
    assert tile.dtype == np.uint8
    assert compute_crop_sharpness(tile) > 0.0


def test_pillar3_augment_frame_and_burst_shapes() -> None:
    rng = random.Random(123)
    base = np.random.default_rng(7).integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    aug1 = augment_frame_v2(base, rng)
    assert aug1.shape == (224, 224, 3)
    assert aug1.dtype == np.uint8

    burst = augment_burst_v2([base.copy() for _ in range(5)], rng)
    assert len(burst) == 5
    for fr in burst:
        assert fr.shape == (224, 224, 3)
        assert fr.dtype == np.uint8

    # Multi-scale tighter centered crop-zoom augmentation (MAD-trimmed a518b42 simulation)
    marker = np.zeros((224, 224, 3), dtype=np.uint8)
    marker[96:128, 96:128] = 255
    zoomed = center_zoom_crop(marker, 0.70)
    assert zoomed.shape == (224, 224, 3)
    assert zoomed.mean() > marker.mean() * 1.6

    aug_scaled = augment_frame_v2(base, rng, crop_scale_aug=True, target_scale=0.68)
    assert aug_scaled.shape == (224, 224, 3)
    burst_scaled = augment_burst_v2([base.copy() for _ in range(5)], rng, crop_scale_aug=True)
    assert len(burst_scaled) == 5
    for fr in burst_scaled:
        assert fr.shape == (224, 224, 3)


def test_attention_pooler_masking_invariance_and_single_frame() -> None:
    torch.manual_seed(0)
    pooler = MultiFrameAttentionPooler(embed_dim=EMBED_DIM, hidden_dim=128, num_heads=4, dropout=0.0).eval()
    z = torch.randn(1, 3, EMBED_DIM)
    mask_3 = torch.ones(1, 3)

    # Pad with extreme garbage values in slots 3..5; masked output must be identical
    z_pad = torch.cat([z, torch.full((1, 3, EMBED_DIM), 999.0)], dim=1)
    mask_pad = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])

    with torch.no_grad():
        lv1, ls1, emb1, w1 = pooler(z, mask_3)
        lv2, ls2, emb2, w2 = pooler(z_pad, mask_pad)
        lv_one, ls_one, emb_one, w_one = pooler(z[:, :1, :], torch.ones(1, 1))

    assert torch.allclose(lv1, lv2, atol=1e-4)
    assert torch.allclose(ls1, ls2, atol=1e-4)
    assert torch.allclose(emb1, emb2, atol=1e-4)
    assert float(w2[0, 3:].abs().max()) < 1e-6
    assert abs(float(w1.sum()) - 1.0) < 1e-5
    assert lv_one.shape == (1, 3) and ls_one.shape == (1, 5) and emb_one.shape == (1, EMBED_DIM)
    assert abs(float(w_one[0, 0]) - 1.0) < 1e-5


@pytest.mark.parametrize("raw_embed_dim", [384, 768])
def test_student_v2_onnx_export_parity_and_inference(tmp_path: Path, raw_embed_dim: int) -> None:
    torch.manual_seed(11)
    backbone = _TinyMockDINOv2(embed_dim=raw_embed_dim)
    model = MultiFrameHandStudentV2(
        backbone_name=f"mock_{raw_embed_dim}",
        custom_backbone=backbone,
        custom_raw_dim=raw_embed_dim * 2,
        dropout=0.0,
    ).eval()

    # Check burst forward produces expected shapes
    x_seq = torch.randn(2, 4, 3, 224, 224)
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
    with torch.no_grad():
        out = model.forward_burst(x_seq, mask)
    assert out["burst_value_logits"].shape == (2, 3)
    assert out["burst_signal_logits"].shape == (2, 5)
    assert out["burst_embedding"].shape == (2, EMBED_DIM)
    assert out["attn_weights"].shape == (2, 4)

    # Export all 3 ONNX graphs and verify strict < 1e-4 CPU parity
    info = export_student_v2_onnx(model, tmp_path, max_parity_err=1e-4)
    assert info["parity_ok"], info
    assert info["parity_max_err"] < 1e-4

    # Runtime wrapper end-to-end burst inference
    clf = HandStudentV2Inference(tmp_path, device="cpu")
    tiles = [np.full((224, 224, 3), 80 + i * 20, dtype=np.uint8) for i in range(4)]
    pred = clf.predict_burst(tiles)
    assert pred.pv.shape == (3,) and abs(float(pred.pv.sum()) - 1.0) < 1e-5
    assert pred.ps.shape == (5,) and abs(float(pred.ps.sum()) - 1.0) < 1e-5
    assert pred.burst_embedding.shape == (EMBED_DIM,)
    assert pred.attn_weights.shape == (4,) and abs(float(pred.attn_weights.sum()) - 1.0) < 1e-5


def test_evaluate_burst_predictions_metrics() -> None:
    preds = [
        {"burst_id": "b1", "label": "two", "pv": [0.95, 0.03, 0.02], "ps": [0.92, 0.03, 0.01, 0.02, 0.02]},
        {"burst_id": "b2", "label": "three", "pv": [0.05, 0.90, 0.05], "ps": [0.88, 0.04, 0.02, 0.03, 0.03]},
        {"burst_id": "b3", "label": "four", "pv": [0.10, 0.60, 0.30], "ps": [0.80, 0.10, 0.02, 0.04, 0.04]},
        {"burst_id": "b4", "label": "two", "pv": [0.85, 0.10, 0.05], "ps": [0.75, 0.10, 0.05, 0.05, 0.05]},
        {"burst_id": "b5", "label": "advantage", "pv": [0.4, 0.3, 0.3], "ps": [0.10, 0.80, 0.02, 0.04, 0.04]},
        {"burst_id": "b6", "label": "procedural", "pv": [0.4, 0.3, 0.3], "ps": [0.05, 0.05, 0.05, 0.80, 0.05]},
        {"burst_id": "b7", "label": "cant_tell", "pv": [0.4, 0.3, 0.3], "ps": [0.05, 0.05, 0.05, 0.05, 0.80]},
    ]
    m = evaluate_burst_predictions(preds)
    assert m["value_n"] == 4
    assert m["value_acc"] == pytest.approx(0.75, abs=1e-4)
    assert m["value_acc_top25"] == pytest.approx(1.0, abs=1e-4)
    assert m["value_acc_top50"] == pytest.approx(1.0, abs=1e-4)
    assert m["signal_acc"] == pytest.approx(1.0, abs=1e-4)
    assert m["points_vs_nonpoints_f1"] == pytest.approx(1.0, abs=1e-4)
    assert m["points_vs_nonpoints_auroc"] == pytest.approx(1.0, abs=1e-4)


def test_rescore_fx2_episode_grouping_and_overlay(tmp_path: Path) -> None:
    # Build mock student v2 ONNX
    model_dir = tmp_path / "model"
    model = MultiFrameHandStudentV2(
        backbone_name="mock",
        custom_backbone=_TinyMockDINOv2(embed_dim=384),
        custom_raw_dim=768,
        dropout=0.0,
    ).eval()
    export_student_v2_onnx(model, model_dir, max_parity_err=1e-4)
    clf = HandStudentV2Inference(model_dir, device="cpu")

    # Build a synthetic fx2 features.npz with 2 right-arm episodes and 1 left-arm dense episode
    raw_jpegs = []
    offs = [0]
    cur = 0
    for i in range(4):
        im = np.full((64, 64, 3), 50 + i * 40, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        b = enc.tobytes()
        raw_jpegs.append(b)
        cur += len(b)
        offs.append(cur)
    r_buf = np.frombuffer(b"".join(raw_jpegs), dtype=np.uint8)
    r_off = np.array(offs, dtype=np.int64)

    npz_path = tmp_path / "features.npz"
    np.savez(
        npz_path,
        t=np.array([0.0, 0.2, 0.4, 5.0, 5.2], dtype=np.float64),
        r_frame=np.array([0, 1, 2, 3], dtype=np.int32),
        r_arm=np.array([1, 1, 1, 1], dtype=np.int8),
        r_tile_ok=np.array([True, True, True, True], dtype=bool),
        r_crop_off=r_off,
        r_crop_jpeg=r_buf,
        dr_t=np.array([0.1, 0.2], dtype=np.float64),
        dr_episode=np.array([0, 0], dtype=np.int32),
        dr_arm=np.array([0, 0], dtype=np.int8),
        dr_tile_ok=np.array([True, True], dtype=bool),
        dr_crop_off=r_off[:3],
        dr_crop_jpeg=r_buf[: r_off[2]],
    )

    eps = rescore_mod.group_raise_episodes(
        np.array([0.0, 0.2, 0.4, 5.0]),
        np.array([1, 1, 1, 1]),
        np.array([True, True, True, True]),
        gap_sec=1.0,
    )
    assert eps == [[0, 1, 2], [3]]

    overlay, stats = rescore_mod.rescore_single_npz(npz_path, clf, batch_size=2)
    assert stats == {"r_crops": 4, "dr_crops": 2}
    assert overlay["r_pv"].shape == (4, 3)
    assert overlay["r_ps"].shape == (4, 5)
    assert overlay["r_emb"].shape == (4, EMBED_DIM)
    assert overlay["r_emb"].dtype == np.float16
    assert overlay["dr_pv"].shape == (2, 3)
    assert overlay["dr_ps"].shape == (2, 5)
    assert overlay["dr_emb"].shape == (2, EMBED_DIM)
    assert np.all(np.isfinite(overlay["r_pv"]))
    assert np.all(np.isfinite(overlay["dr_pv"]))
