#!/usr/bin/env python3
"""Pack leak-free Train-322 hand-burst dataset and train Hand Student v3 (DINOv2-B/14 + Glare Aug + Armband Head).

Strict anti-overfitting & zero-leakage invariants:
  - Training data (`dataset_v3_train322.npz`) contains ONLY Train-322 + external unlinked bursts.
    Machine-asserts 0 match_id overlap and 0 video_id/stream overlap with Dev-Val-87 (11 streams)
    and Heldout-103 (6 streams).
  - Cold Dev-Val-87 hand evaluation (`dev_val_cold_hand_eval.npz`) contains ONLY REDACTED_PRIVATE's 12 non-skip
    Dev-Val-87 cloud labels, used strictly for post-training cold aggregate verification.
  - Never overwrites `hand_student_v2*` GCS or local paths.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[4] if len(Path(__file__).resolve().parents) > 4 else Path(__file__).resolve().parent
for _p in (REPO_ROOT / "backend", REPO_ROOT / "scripts", Path("/tmp/v3_work/code/backend"), Path("/tmp/v3_work/code/scripts")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.video.hand_student import SIGNAL_CLASSES, _softmax, preprocess_batch
from rollmetrics.video.hand_student_v2 import (
    EMBED_DIM,
    HARD_BOUNDARY_LABELS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIG_OF_LABEL,
    STUDENT_V2_SIZE,
    VALUE_CLASSES,
    VALUE_MAP,
    HandStudentV2Inference,
    MultiFrameHandStudentV2,
    _binary_auroc,
    _BottleneckTemporalSelfAttention,
    augment_burst_v2,
    calibrate_v2_thresholds,
    evaluate_burst_predictions,
    load_dinov2_backbone,
    preprocess_raw_crop_to_tile,
)

HAND_CLASSES: tuple[str, ...] = ("armband", "no_armband", "both")
HAND_MAP: dict[str, int] = {"armband": 0, "no_armband": 1, "both": 2}

UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
SPLIT_MANIFEST = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
PRIOR_DATASET_V2 = REPO_ROOT / "data/runtime/models/hand_student_v2/dataset_v2.npz"
PRIOR_HUMAN_LABELS = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"
TRAIN_CLOUD_LABELS = UNIFORM_DIR / "train_cloud_labels.jsonl"
DEV_CLOUD_LABELS = UNIFORM_DIR / "dev_val_cold_hand_labels.jsonl"
CLOUD_RAW_ROOT = REPO_ROOT / "data/runtime/hand_crops/dec10_active_queue_v2/raw"


def _encode_bgr_jpeg(img: np.ndarray, quality: int = 95) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


def _decode_bgr_jpeg(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((STUDENT_V2_SIZE, STUDENT_V2_SIZE, 3), dtype=np.uint8)
    return img


def _stream_of_match_id(mid: str, vid_by_mid: dict[str, str]) -> str:
    if vid_by_mid.get(mid):
        return vid_by_mid[mid]
    m = re.match(r"^(?:fac|trn)_(?:cbjj_hud|ibjjf_hud|smoothcomp_pbjjf|smoothcomp_sauev)_(.+)_\d+$", mid)
    return m.group(1) if m else mid


def _normalize_hand(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in HAND_MAP:
        return s
    return "unknown"


def _assert_no_leak(mid: str, stream_id: str, forbidden_mids: set[str], forbidden_streams: set[str], tag: str) -> None:
    if mid in forbidden_mids:
        raise AssertionError(f"LEAKAGE BLOCKED ({tag}): match_id={mid}")
    if stream_id in forbidden_streams:
        raise AssertionError(f"LEAKAGE BLOCKED ({tag}): stream_id={stream_id} (match_id={mid})")
    for fs in forbidden_streams:
        if len(fs) >= 8 and (fs in mid or fs == stream_id):
            raise AssertionError(f"LEAKAGE BLOCKED ({tag}): forbidden stream {fs} in match_id={mid}")


def pack_datasets_v3(out_train_npz: Path, out_dev_eval_npz: Path) -> None:
    """Packs strictly leak-free Train-322 dataset and separate cold Dev-Val-87 human hand eval dataset."""
    sp = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_mids = set(sp["train_match_ids"])
    dev_mids = set(sp["dev_val_match_ids"])
    held_mids = set(sp["heldout_locked_match_ids"])
    dev_streams = set(sp["dev_val_streams"])

    gold_rows = [json.loads(ln) for ln in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    vid_by_mid = {str(r["match_id"]): str(r.get("video_id") or "") for r in gold_rows}
    held_streams = {vid_by_mid[m] for m in held_mids if vid_by_mid.get(m)}
    forbidden_train_mids = dev_mids | held_mids
    forbidden_train_streams = dev_streams | held_streams

    # Load prior human hand annotations
    prior_hand_by_bid: dict[str, str] = {}
    for ln in PRIOR_HUMAN_LABELS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        prior_hand_by_bid[str(rec["burst_id"])] = _normalize_hand(rec.get("hand"))

    # 1. Copy verified leak-free bursts from dataset_v2.npz
    with np.load(str(PRIOR_DATASET_V2), allow_pickle=False) as z2:
        blob2 = z2["jpeg_blob"]
        off2 = z2["frame_offsets"]
        rows2: list[dict[str, Any]] = json.loads(bytes(z2["meta_json"]).decode("utf-8"))

    jpeg_chunks: list[bytes] = []
    frame_offsets: list[int] = [0]
    cur_byte = 0
    meta_rows: list[dict[str, Any]] = []
    seen_bids: set[str] = set()

    for r in rows2:
        mid = str(r["match_id"])
        stream_id = _stream_of_match_id(mid, vid_by_mid)
        _assert_no_leak(mid, stream_id, forbidden_train_mids, forbidden_train_streams, "prior_v2")
        bid = str(r["burst_id"])
        seen_bids.add(bid)

        s0, s1 = int(r["std_slice"][0]), int(r["std_slice"][1])
        std_start = len(frame_offsets) - 1
        for fi in range(s0, s1):
            jb = blob2[int(off2[fi]) : int(off2[fi + 1])].tobytes()
            jpeg_chunks.append(jb)
            cur_byte += len(jb)
            frame_offsets.append(cur_byte)
        std_end = len(frame_offsets) - 1

        f0, f1 = int(r["fx2_slice"][0]), int(r["fx2_slice"][1])
        fx2_start = len(frame_offsets) - 1
        for fi in range(f0, f1):
            jb = blob2[int(off2[fi]) : int(off2[fi + 1])].tobytes()
            jpeg_chunks.append(jb)
            cur_byte += len(jb)
            frame_offsets.append(cur_byte)
        fx2_end = len(frame_offsets) - 1

        hand_lbl = prior_hand_by_bid.get(bid, "unknown") if r["src"] == "human" else "unknown"
        meta_rows.append({
            "burst_id": bid,
            "match_id": mid,
            "venue": stream_id,
            "arm": str(r.get("arm", "right")),
            "t0": float(r.get("t0", 0.0)),
            "t1": float(r.get("t1", 0.0)),
            "label": str(r["label"]),
            "hand": hand_lbl,
            "src": str(r["src"]),
            "origin": "prior_v2",
            "w": float(r["w"]),
            "std_slice": [std_start, std_end],
            "n_tiles": int(r.get("n_tiles", 0)),
            "fx2_slice": [fx2_start, fx2_end],
        })

    # 2. Append REDACTED_PRIVATE's Train-322 non-skip Active Queue v2 cloud bursts
    train_cloud = [json.loads(ln) for ln in TRAIN_CLOUD_LABELS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    added_cloud_tr = 0
    for rec in train_cloud:
        lbl = str(rec.get("label") or "").strip().lower()
        if lbl not in SIG_OF_LABEL:
            continue
        mid = str(rec["match_id"])
        assert mid in train_mids, f"Cloud train label outside Train-322: {mid}"
        stream_id = _stream_of_match_id(mid, vid_by_mid)
        _assert_no_leak(mid, stream_id, forbidden_train_mids, forbidden_train_streams, "cloud_train")
        bid = str(rec["burst_id"])
        if bid in seen_bids:
            continue
        seen_bids.add(bid)

        tiles_bytes: list[bytes] = []
        for rel in rec.get("frames", []):
            fp = CLOUD_RAW_ROOT / str(rel)
            raw = cv2.imread(str(fp))
            if raw is None:
                raise FileNotFoundError(f"Missing cloud crop JPEG: {fp}")
            tile = preprocess_raw_crop_to_tile(raw, size=STUDENT_V2_SIZE)
            tiles_bytes.append(_encode_bgr_jpeg(tile, quality=95))
        if not tiles_bytes:
            continue

        std_start = len(frame_offsets) - 1
        for jb in tiles_bytes:
            jpeg_chunks.append(jb)
            cur_byte += len(jb)
            frame_offsets.append(cur_byte)
        std_end = len(frame_offsets) - 1

        meta_rows.append({
            "burst_id": bid,
            "match_id": mid,
            "venue": stream_id,
            "arm": str(rec.get("arm", "right")),
            "t0": float(rec.get("t0", 0.0)),
            "t1": float(rec.get("t1", 0.0)),
            "label": lbl,
            "hand": _normalize_hand(rec.get("hand")),
            "src": "human",
            "origin": "cloud_active_v2",
            "w": 1.25,
            "std_slice": [std_start, std_end],
            "n_tiles": len(tiles_bytes),
            "fx2_slice": [std_end, std_end],
        })
        added_cloud_tr += 1

    # Final hard anti-leak verification on packed Train-322 dataset
    tr_mids_packed = {r["match_id"] for r in meta_rows}
    tr_streams_packed = {r["venue"] for r in meta_rows}
    assert not (tr_mids_packed & dev_mids), "Train dataset leaked Dev-Val match_id!"
    assert not (tr_mids_packed & held_mids), "Train dataset leaked Heldout match_id!"
    assert not (tr_streams_packed & dev_streams), "Train dataset leaked Dev-Val stream!"
    assert not (tr_streams_packed & held_streams), "Train dataset leaked Heldout stream!"

    out_train_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_train_npz,
        jpeg_blob=np.frombuffer(b"".join(jpeg_chunks), dtype=np.uint8),
        frame_offsets=np.asarray(frame_offsets, dtype=np.int64),
        meta_json=np.frombuffer(json.dumps(meta_rows).encode("utf-8"), dtype=np.uint8),
    )

    # 3. Pack completely separate cold Dev-Val-87 human hand eval dataset (12 non-skip bursts)
    dev_cloud = [json.loads(ln) for ln in DEV_CLOUD_LABELS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dv_chunks: list[bytes] = []
    dv_offs: list[int] = [0]
    dv_byte = 0
    dv_rows: list[dict[str, Any]] = []
    for rec in dev_cloud:
        lbl = str(rec.get("label") or "").strip().lower()
        if lbl not in SIG_OF_LABEL:
            continue
        mid = str(rec["match_id"])
        assert mid in dev_mids, f"Cold dev label outside Dev-Val-87: {mid}"
        assert mid not in held_mids and mid not in tr_mids_packed
        stream_id = _stream_of_match_id(mid, vid_by_mid)
        assert stream_id in dev_streams and stream_id not in tr_streams_packed

        tiles_bytes = []
        for rel in rec.get("frames", []):
            fp = CLOUD_RAW_ROOT / str(rel)
            raw = cv2.imread(str(fp))
            if raw is None:
                raise FileNotFoundError(f"Missing dev cloud crop JPEG: {fp}")
            tile = preprocess_raw_crop_to_tile(raw, size=STUDENT_V2_SIZE)
            tiles_bytes.append(_encode_bgr_jpeg(tile, quality=95))
        if not tiles_bytes:
            continue

        s0 = len(dv_offs) - 1
        for jb in tiles_bytes:
            dv_chunks.append(jb)
            dv_byte += len(jb)
            dv_offs.append(dv_byte)
        s1 = len(dv_offs) - 1
        dv_rows.append({
            "burst_id": str(rec["burst_id"]),
            "match_id": mid,
            "venue": stream_id,
            "arm": str(rec.get("arm", "right")),
            "t0": float(rec.get("t0", 0.0)),
            "t1": float(rec.get("t1", 0.0)),
            "label": lbl,
            "hand": _normalize_hand(rec.get("hand")),
            "src": "human",
            "origin": "cloud_active_v2_dev_cold",
            "w": 1.0,
            "std_slice": [s0, s1],
            "n_tiles": len(tiles_bytes),
            "fx2_slice": [s1, s1],
        })

    np.savez(
        out_dev_eval_npz,
        jpeg_blob=np.frombuffer(b"".join(dv_chunks), dtype=np.uint8),
        frame_offsets=np.asarray(dv_offs, dtype=np.int64),
        meta_json=np.frombuffer(json.dumps(dv_rows).encode("utf-8"), dtype=np.uint8),
    )

    n_h = sum(1 for r in meta_rows if r["src"] == "human")
    n_t = len(meta_rows) - n_h
    h_hands = Counter(r["hand"] for r in meta_rows if r["src"] == "human")
    dv_hands = Counter(r["hand"] for r in dv_rows)
    print(
        f"Packed Train-322 dataset: {out_train_npz} ({out_train_npz.stat().st_size / 1e6:.1f} MB) | "
        f"human={n_h} (prior=254 + cloud={added_cloud_tr}), teacher={n_t}, human_hands={dict(h_hands)}",
        flush=True,
    )
    print(
        f"Packed Cold Dev-Val hand eval: {out_dev_eval_npz} ({out_dev_eval_npz.stat().st_size / 1e6:.2f} MB) | "
        f"n={len(dv_rows)}, labels={dict(Counter(r['label'] for r in dv_rows))}, hands={dict(dv_hands)}",
        flush=True,
    )
    print("Zero-leakage assertions PASSED (0 Dev-Val, 0 Heldout match_id & stream overlap).", flush=True)


class PackedBurstDatasetV3:
    def __init__(self, npz_path: Path) -> None:
        with np.load(str(npz_path), allow_pickle=False) as z:
            self.jpeg_blob: np.ndarray = z["jpeg_blob"]
            self.frame_offsets: np.ndarray = z["frame_offsets"]
            self.rows: list[dict[str, Any]] = json.loads(bytes(z["meta_json"]).decode("utf-8"))

    def decode_index(self, fidx: int) -> np.ndarray:
        s0, s1 = int(self.frame_offsets[fidx]), int(self.frame_offsets[fidx + 1])
        return _decode_bgr_jpeg(self.jpeg_blob[s0:s1].tobytes())

    def std_indices(self, row_idx: int) -> list[int]:
        s0, s1 = self.rows[row_idx]["std_slice"]
        return list(range(int(s0), int(s1)))

    def tile_indices(self, row_idx: int) -> list[int]:
        s0, s1 = self.rows[row_idx]["std_slice"]
        nt = int(self.rows[row_idx].get("n_tiles", 0))
        return list(range(int(s0), min(int(s1), int(s0) + nt)))

    def fx2_indices(self, row_idx: int) -> list[int]:
        s0, s1 = self.rows[row_idx]["fx2_slice"]
        return list(range(int(s0), int(s1)))

    def decode_indices(self, indices: list[int]) -> list[np.ndarray]:
        return [self.decode_index(i) for i in indices]


def apply_glare_recovery_or_bloom(img: np.ndarray, rng: random.Random, *, mode: str) -> np.ndarray:
    """Applies upper-region local CLAHE + highlight-compressing gamma OR synthetic ceiling-LED backlight bloom."""
    h, w = img.shape[:2]
    if mode == "recover":
        # Upper-region highlight recovery: local CLAHE + gentle gamma compression on bright highlights
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch = lab[..., 0].astype(np.float32)
        upper_h = max(16, round(h * rng.uniform(0.55, 0.85)))
        clahe = cv2.createCLAHE(clipLimit=rng.uniform(1.8, 3.0), tileGridSize=(4, 4))
        l_clahe = clahe.apply(lab[:upper_h, :, 0]).astype(np.float32)
        gamma = rng.uniform(1.20, 1.65)
        l_gam = np.power(np.clip(l_clahe / 255.0, 0.0, 1.0), gamma) * 255.0
        # Smooth vertical blend mask into lower region
        blend = np.ones((upper_h, 1), dtype=np.float32)
        ramp = min(24, upper_h // 4)
        if ramp > 1:
            blend[-ramp:, 0] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        hi_mask = np.clip((l_ch[:upper_h] - 115.0) / 85.0, 0.25, 1.0)
        alpha = blend * hi_mask
        l_ch[:upper_h] = (1.0 - alpha) * l_ch[:upper_h] + alpha * l_gam
        lab[..., 0] = np.clip(l_ch, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Synthetic ceiling-LED backlight glare + upper-band haze (QoB30yjb1tk-style 720p washout)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = rng.uniform(0.15, 0.85) * w
    cy = rng.uniform(0.0, 0.42) * h
    sx = rng.uniform(0.25, 0.65) * w
    sy = rng.uniform(0.18, 0.48) * h
    gauss = np.exp(-0.5 * (((xx - cx) / max(1.0, sx)) ** 2 + ((yy - cy) / max(1.0, sy)) ** 2))
    strength = rng.uniform(35.0, 95.0)
    haze = rng.uniform(0.06, 0.20)
    out = img.astype(np.float32) * (1.0 - haze) + 245.0 * haze + (gauss[..., None] * strength)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def augment_burst_v3(
    frames: list[np.ndarray],
    rng: random.Random,
    *,
    size: int = STUDENT_V2_SIZE,
    glare_prob: float = 0.45,
) -> list[np.ndarray]:
    """Burst-consistent v3 augmentation: Pillar 3 scaleaug + upper-region glare/highlight recovery & bloom."""
    aug = augment_burst_v2(frames, rng, size=size, crop_scale_aug=True)
    if not aug or rng.random() >= glare_prob:
        return aug
    mode = "recover" if rng.random() < 0.50 else "bloom"
    return [apply_glare_recovery_or_bloom(im, rng, mode=mode) for im in aug]


class MultiFrameAttentionPoolerV3(nn.Module):
    """Fuses K frame embeddings [B, K, 768] into value, signal, and armband polarity logits."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.15,
        num_signals: int = len(SIGNAL_CLASSES),
        num_hands: int = len(HAND_CLASSES),
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.temporal_attn = _BottleneckTemporalSelfAttention(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.attn_scorer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.burst_norm = nn.LayerNorm(embed_dim)
        self.burst_drop = nn.Dropout(dropout)
        self.burst_value = nn.Linear(embed_dim, len(VALUE_CLASSES))
        self.burst_signal = nn.Linear(embed_dim, num_signals)
        self.burst_hand = nn.Linear(embed_dim, num_hands)

    def score_frame_attention(self, z: torch.Tensor) -> torch.Tensor:
        return self.attn_scorer(z)

    def forward(
        self,
        z_seq: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask_f = mask.to(dtype=z_seq.dtype)
        h = self.temporal_attn(z_seq, mask_f)
        raw_logits = self.attn_scorer(h).squeeze(-1)
        masked_logits = raw_logits + (mask_f - 1.0) * 1e4
        attn_weights = torch.softmax(masked_logits, dim=1) * mask_f
        attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        z_burst = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)
        z_head = self.burst_drop(self.burst_norm(z_burst))
        return (
            self.burst_value(z_head),
            self.burst_signal(z_head),
            self.burst_hand(z_head),
            z_burst,
            attn_weights,
        )


class MultiFrameHandStudentV3(nn.Module):
    """DINOv2-B/14 frame encoder + value/signal/armband heads + multi-frame attention pooler."""

    def __init__(
        self,
        *,
        backbone_name: str = "dinov2_vitb14",
        unfreeze_blocks: int = 6,
        dropout: float = 0.15,
        pretrained: bool = True,
        backbone_weights: Path | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.unfreeze_blocks = unfreeze_blocks
        self.backbone, raw_dim = load_dinov2_backbone(
            backbone_name,
            pretrained=pretrained,
            weights_path=backbone_weights,
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        blocks = getattr(self.backbone, "blocks", [])
        for blk in blocks[-unfreeze_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

        self.raw_dim = raw_dim
        if raw_dim != EMBED_DIM:
            self.emb_proj: nn.Module = nn.Sequential(
                nn.Linear(raw_dim, EMBED_DIM),
                nn.LayerNorm(EMBED_DIM),
            )
        else:
            self.emb_proj = nn.Identity()

        self.frame_drop = nn.Dropout(dropout)
        self.frame_value = nn.Linear(EMBED_DIM, len(VALUE_CLASSES))
        self.frame_signal = nn.Linear(EMBED_DIM, len(SIGNAL_CLASSES))
        self.frame_hand = nn.Linear(EMBED_DIM, len(HAND_CLASSES))
        self.pooler = MultiFrameAttentionPoolerV3(
            embed_dim=EMBED_DIM,
            hidden_dim=256,
            num_heads=4,
            dropout=dropout,
            num_signals=len(SIGNAL_CLASSES),
            num_hands=len(HAND_CLASSES),
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        raw = torch.cat([feats["x_norm_clstoken"], feats["x_norm_patchtokens"].mean(dim=1)], dim=1)
        return self.emb_proj(raw)

    def encode_frames(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.extract_embedding(x)
        zh = self.frame_drop(z)
        return (
            self.frame_value(zh),
            self.frame_signal(zh),
            self.frame_hand(zh),
            z,
            self.pooler.score_frame_attention(z),
        )

    def forward_burst(self, x_seq: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, k_len, c, h, w = x_seq.shape
        flat_x = x_seq.reshape(bsz * k_len, c, h, w)
        f_lv, f_ls, f_lh, flat_z, _ = self.encode_frames(flat_x)
        z_seq = flat_z.reshape(bsz, k_len, EMBED_DIM)
        b_lv, b_ls, b_lh, z_burst, attn_w = self.pooler(z_seq, mask)
        return {
            "burst_value_logits": b_lv,
            "burst_signal_logits": b_ls,
            "burst_hand_logits": b_lh,
            "burst_embedding": z_burst,
            "attn_weights": attn_w,
            "frame_value_logits": f_lv.reshape(bsz, k_len, len(VALUE_CLASSES)),
            "frame_signal_logits": f_ls.reshape(bsz, k_len, len(SIGNAL_CLASSES)),
            "frame_hand_logits": f_lh.reshape(bsz, k_len, len(HAND_CLASSES)),
            "frame_embeddings": z_seq,
        }


class _V3FrameLogitsWrapper(nn.Module):
    def __init__(self, model: MultiFrameHandStudentV3) -> None:
        super().__init__()
        self.m = model

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lv, ls, lh, _z, _a = self.m.encode_frames(pixels)
        return lv, ls, lh


class _V3FrameEmbWrapper(nn.Module):
    def __init__(self, model: MultiFrameHandStudentV3) -> None:
        super().__init__()
        self.m = model

    def forward(
        self, pixels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.m.encode_frames(pixels)


class _V3BurstPoolerWrapper(nn.Module):
    def __init__(self, pooler: MultiFrameAttentionPoolerV3) -> None:
        super().__init__()
        self.p = pooler

    def forward(
        self, embeddings: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.p(embeddings, mask)


def export_student_v3_onnx(model: MultiFrameHandStudentV3, out_dir: Path, *, max_parity_err: float = 1e-4) -> dict[str, Any]:
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()
    frame_onnx = out_dir / "student_v3.onnx"
    emb_onnx = out_dir / "student_v3_emb.onnx"
    burst_onnx = out_dir / "student_v3_burst.onnx"

    torch.manual_seed(0)
    sample_x = torch.randn(2, 3, STUDENT_V2_SIZE, STUDENT_V2_SIZE)
    sample_z = torch.randn(2, 5, EMBED_DIM)
    sample_m = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    onnx_extra: dict[str, Any] = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        onnx_extra["dynamo"] = False

    torch.onnx.export(
        _V3FrameLogitsWrapper(cpu_model).eval(),
        (sample_x,),
        str(frame_onnx),
        input_names=["pixels"],
        output_names=["value_logits", "signal_logits", "hand_logits"],
        dynamic_axes={
            "pixels": {0: "batch"},
            "value_logits": {0: "batch"},
            "signal_logits": {0: "batch"},
            "hand_logits": {0: "batch"},
        },
        opset_version=17,
        **onnx_extra,
    )

    torch.onnx.export(
        _V3FrameEmbWrapper(cpu_model).eval(),
        (sample_x,),
        str(emb_onnx),
        input_names=["pixels"],
        output_names=["value_logits", "signal_logits", "hand_logits", "embedding", "attn_logit"],
        dynamic_axes={
            "pixels": {0: "batch"},
            "value_logits": {0: "batch"},
            "signal_logits": {0: "batch"},
            "hand_logits": {0: "batch"},
            "embedding": {0: "batch"},
            "attn_logit": {0: "batch"},
        },
        opset_version=17,
        **onnx_extra,
    )

    torch.onnx.export(
        _V3BurstPoolerWrapper(cpu_model.pooler).eval(),
        (sample_z, sample_m),
        str(burst_onnx),
        input_names=["embeddings", "mask"],
        output_names=["value_logits", "signal_logits", "hand_logits", "burst_embedding", "attn_weights"],
        dynamic_axes={
            "embeddings": {0: "batch", 1: "frames"},
            "mask": {0: "batch", 1: "frames"},
            "value_logits": {0: "batch"},
            "signal_logits": {0: "batch"},
            "hand_logits": {0: "batch"},
            "burst_embedding": {0: "batch"},
            "attn_weights": {0: "batch", 1: "frames"},
        },
        opset_version=17,
        **onnx_extra,
    )

    torch.manual_seed(7)
    check_x = torch.randn(3, 3, STUDENT_V2_SIZE, STUDENT_V2_SIZE)
    check_z = torch.randn(3, 7, EMBED_DIM)
    check_m = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        tv, ts, th, te, ta = cpu_model.encode_frames(check_x)
        bv, bs, bh, be, bw = cpu_model.pooler(check_z, check_m)

    s_frame = ort.InferenceSession(str(frame_onnx), providers=["CPUExecutionProvider"])
    ov, osig, oh = s_frame.run(None, {"pixels": check_x.numpy()})
    err_frame = max(
        float(np.abs(ov - tv.numpy()).max()),
        float(np.abs(osig - ts.numpy()).max()),
        float(np.abs(oh - th.numpy()).max()),
    )

    s_emb = ort.InferenceSession(str(emb_onnx), providers=["CPUExecutionProvider"])
    ev, es, eh, ee, ea = s_emb.run(None, {"pixels": check_x.numpy()})
    err_emb = max(
        float(np.abs(ev - tv.numpy()).max()),
        float(np.abs(es - ts.numpy()).max()),
        float(np.abs(eh - th.numpy()).max()),
        float(np.abs(ee - te.numpy()).max()),
        float(np.abs(ea - ta.numpy()).max()),
    )

    s_burst = ort.InferenceSession(str(burst_onnx), providers=["CPUExecutionProvider"])
    obv, obs, obh, obe, obw = s_burst.run(None, {"embeddings": check_z.numpy(), "mask": check_m.numpy()})
    err_burst = max(
        float(np.abs(obv - bv.numpy()).max()),
        float(np.abs(obs - bs.numpy()).max()),
        float(np.abs(obh - bh.numpy()).max()),
        float(np.abs(obe - be.numpy()).max()),
        float(np.abs(obw - bw.numpy()).max()),
    )

    max_err = max(err_frame, err_emb, err_burst)
    return {
        "frame_onnx": frame_onnx.name,
        "emb_onnx": emb_onnx.name,
        "burst_onnx": burst_onnx.name,
        "parity_err_frame": err_frame,
        "parity_err_emb": err_emb,
        "parity_err_burst": err_burst,
        "parity_max_err": max_err,
        "parity_ok": bool(max_err < max_parity_err),
    }


def _make_stream_folds(rows: list[dict[str, Any]], folds: int = 5, seed: int = 42) -> dict[str, int]:
    """Deterministic 5-fold stream-grouped split over all human streams (balanced by human burst count)."""
    counts = Counter(str(r["venue"]) for r in rows if r["src"] == "human")
    streams = sorted(counts.keys())
    random.Random(seed).shuffle(streams)
    streams.sort(key=lambda s: -counts[s])
    fold_totals = [0] * folds
    fold_of: dict[str, int] = {}
    for s in streams:
        f = min(range(folds), key=lambda k: fold_totals[k])
        fold_of[s] = f
        fold_totals[f] += counts[s]
    return fold_of


def _sample_burst_frame_indices(ds: PackedBurstDatasetV3, row_idx: int, k_frames: int, rng: random.Random) -> list[int]:
    std = ds.std_indices(row_idx)
    tiles = ds.tile_indices(row_idx)
    fx2 = ds.fx2_indices(row_idx)

    r = rng.random()
    if fx2 and r < 0.40:
        pool = list(fx2)
    elif tiles and r < 0.75:
        pool = list(tiles)
    else:
        pool = list(std) + list(fx2)
    if not pool:
        pool = list(std) or list(fx2)
    if not pool:
        return []

    p_len = rng.random()
    if p_len < 0.10:
        target_k = 1
    elif p_len < 0.30 and k_frames >= 3:
        target_k = rng.randint(2, k_frames - 1)
    else:
        target_k = k_frames
    if len(pool) <= target_k:
        return pool
    chosen = sorted(rng.sample(range(len(pool)), target_k))
    return [pool[i] for i in chosen]


def _effective_sample_weight(row: dict[str, Any], hard_boundary_boost: float) -> float:
    w = float(row["w"])
    if row["src"] == "human" and row["label"] in HARD_BOUNDARY_LABELS:
        w *= hard_boundary_boost
    return w


def _frames_to_tensor(frames_bgr: list[np.ndarray], device: str) -> torch.Tensor:
    rgb = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in frames_bgr], axis=0)
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return ((x - mean) / std).to(device, non_blocking=True)


def evaluate_hand_predictions(preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluates burst predictions including armband polarity accuracy and AUROC."""
    base = evaluate_burst_predictions(preds)
    known = [r for r in preds if r.get("hand") in HAND_MAP and r.get("phand") is not None]
    if not known:
        base["hand_metrics"] = {"n": 0, "acc_3way": None, "acc_binary": None, "armband_auroc": None}
        return base

    y_true = np.array([HAND_MAP[str(r["hand"])] for r in known], dtype=np.int32)
    probs = np.array([r["phand"] for r in known], dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)
    acc3 = float(np.mean(y_pred == y_true))

    bin_mask = y_true < 2
    if np.any(bin_mask):
        yb_true = (y_true[bin_mask] == 0).astype(np.int32)  # 1 = armband, 0 = no_armband
        p_arm = probs[bin_mask, 0] / np.maximum(1e-6, probs[bin_mask, 0] + probs[bin_mask, 1])
        yb_pred = (p_arm >= 0.5).astype(np.int32)
        acc_bin = float(np.mean(yb_pred == yb_true))
        auroc = _binary_auroc(yb_true, p_arm)
        n_bin = int(bin_mask.sum())
    else:
        acc_bin, auroc, n_bin = float("nan"), float("nan"), 0

    base["hand_metrics"] = {
        "n": len(known),
        "n_binary": n_bin,
        "acc_3way": round(acc3, 4),
        "acc_binary": round(acc_bin, 4) if not math.isnan(acc_bin) else None,
        "armband_auroc": round(auroc, 4) if not math.isnan(auroc) else None,
    }
    return base


def train_v3_fold(
    ds: PackedBurstDatasetV3,
    tr_idx: list[int],
    *,
    backbone_name: str,
    unfreeze_blocks: int,
    k_frames: int,
    epochs: int,
    batch_bursts: int,
    lr_backbone: float,
    lr_head: float,
    hard_boundary_boost: float,
    human_oversample: int,
    glare_prob: float,
    hand_loss_weight: float,
    device: str,
    seed: int,
    backbone_weights: Path | None = None,
) -> MultiFrameHandStudentV3:
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    model = MultiFrameHandStudentV3(
        backbone_name=backbone_name,
        unfreeze_blocks=unfreeze_blocks,
        dropout=0.15,
        pretrained=True,
        backbone_weights=backbone_weights,
    ).to(device)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=0.05,
    )

    yv = {i: VALUE_MAP.get(ds.rows[i]["label"], -1) for i in tr_idx}
    ys = {i: SIGNAL_CLASSES.index(SIG_OF_LABEL[ds.rows[i]["label"]]) for i in tr_idx}
    yh = {
        i: (HAND_MAP.get(str(ds.rows[i].get("hand", "unknown")), -1) if ds.rows[i]["src"] == "human" else -1)
        for i in tr_idx
    }
    sw_map = {i: _effective_sample_weight(ds.rows[i], hard_boundary_boost) for i in tr_idx}

    vc = np.bincount([yv[i] for i in tr_idx if yv[i] >= 0], minlength=3).astype(float) + 1.0
    vw_raw = np.power(vc.sum() / (3.0 * vc), 0.75)
    vw = torch.tensor(vw_raw / vw_raw.mean(), dtype=torch.float32, device=device)

    sc = np.bincount([ys[i] for i in tr_idx], minlength=len(SIGNAL_CLASSES)).astype(float) + 1.0
    sw_raw = np.power(sc.sum() / (len(SIGNAL_CLASSES) * sc), 0.70)
    sw = torch.tensor(sw_raw / sw_raw.mean(), dtype=torch.float32, device=device)

    hc = np.bincount([yh[i] for i in tr_idx if yh[i] >= 0], minlength=len(HAND_CLASSES)).astype(float) + 1.0
    hw_raw = np.clip(np.power(hc.sum() / (len(HAND_CLASSES) * hc), 0.50), 0.5, 2.5)
    hw = torch.tensor(hw_raw / hw_raw.mean(), dtype=torch.float32, device=device)

    human_tr = [i for i in tr_idx if ds.rows[i]["src"] == "human"]
    teacher_tr = [i for i in tr_idx if ds.rows[i]["src"] != "human"]
    epoch_size = len(human_tr) * human_oversample + len(teacher_tr)
    steps_per_epoch = max(1, math.ceil(epoch_size / batch_bursts))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 3, 1, 1)
    n_workers = min(8, max(2, os.cpu_count() or 4))

    def _prepare_batch(batch_ids: list[int], batch_seed: int, pool: concurrent.futures.ThreadPoolExecutor) -> tuple[np.ndarray, np.ndarray]:
        bsz_l = len(batch_ids)
        x_arr = np.zeros((bsz_l, k_frames, STUDENT_V2_SIZE, STUDENT_V2_SIZE, 3), dtype=np.uint8)
        m_arr = np.zeros((bsz_l, k_frames), dtype=np.float32)

        def _prep_one(item: tuple[int, int]) -> tuple[int, list[np.ndarray]]:
            bi_l, ridx_l = item
            local_rng = random.Random(batch_seed * 1009 + bi_l)
            fidxs = _sample_burst_frame_indices(ds, ridx_l, k_frames, local_rng)
            imgs = augment_burst_v3(ds.decode_indices(fidxs), local_rng, size=STUDENT_V2_SIZE, glare_prob=glare_prob)
            return bi_l, [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs[:k_frames]]

        for bi_l, rgb_list in pool.map(_prep_one, enumerate(batch_ids)):
            for fi, im_rgb in enumerate(rgb_list):
                x_arr[bi_l, fi] = im_rgb
                m_arr[bi_l, fi] = 1.0
        return x_arr, m_arr

    model.train()
    step_counter = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for _ep in range(epochs):
            order = human_tr * human_oversample + teacher_tr
            rng.shuffle(order)
            for s in range(0, len(order), batch_bursts):
                batch_ids = order[s : s + batch_bursts]
                bsz = len(batch_ids)
                step_counter += 1
                x_np, m_np = _prepare_batch(batch_ids, seed * 1000003 + step_counter, pool)

                x_seq = (torch.from_numpy(x_np).permute(0, 1, 4, 2, 3).float() / 255.0 - mean_t) / std_t
                x_seq = x_seq.to(device, non_blocking=True)
                mask = torch.from_numpy(m_np).to(device, non_blocking=True)

                w_b = torch.tensor([sw_map[i] for i in batch_ids], dtype=torch.float32, device=device)
                tv_b = torch.tensor([yv[i] for i in batch_ids], dtype=torch.long, device=device)
                ts_b = torch.tensor([ys[i] for i in batch_ids], dtype=torch.long, device=device)
                th_b = torch.tensor([yh[i] for i in batch_ids], dtype=torch.long, device=device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_burst(x_seq, mask)
                    b_lv = out["burst_value_logits"]
                    b_ls = out["burst_signal_logits"]
                    b_lh = out["burst_hand_logits"]
                    f_lv = out["frame_value_logits"]
                    f_ls = out["frame_signal_logits"]
                    f_lh = out["frame_hand_logits"]
                    attn_w = out["attn_weights"]

                    loss_bs = (F.cross_entropy(b_ls, ts_b, weight=sw, label_smoothing=0.05, reduction="none") * w_b).mean()
                    vm = tv_b >= 0
                    loss_bv = (
                        (F.cross_entropy(b_lv[vm], tv_b[vm], weight=vw, label_smoothing=0.05, reduction="none") * w_b[vm]).mean()
                        if vm.any()
                        else torch.tensor(0.0, device=device)
                    )
                    hm = th_b >= 0
                    loss_bh = (
                        (F.cross_entropy(b_lh[hm], th_b[hm], weight=hw, label_smoothing=0.03, reduction="none") * w_b[hm]).mean()
                        if hm.any()
                        else torch.tensor(0.0, device=device)
                    )
                    loss_burst = loss_bs + 1.6 * loss_bv + hand_loss_weight * loss_bh

                    unif_w = mask / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                    frame_w = (0.25 * unif_w + 0.75 * attn_w.detach()) * w_b.unsqueeze(1)

                    ts_f = ts_b.unsqueeze(1).expand(-1, k_frames)
                    ce_fs = F.cross_entropy(
                        f_ls.reshape(-1, len(SIGNAL_CLASSES)),
                        ts_f.reshape(-1),
                        weight=sw,
                        label_smoothing=0.05,
                        reduction="none",
                    ).reshape(bsz, k_frames)
                    loss_fs = (ce_fs * frame_w).sum(dim=1).mean()

                    if vm.any():
                        tv_f = tv_b[vm].unsqueeze(1).expand(-1, k_frames)
                        ce_fv = F.cross_entropy(
                            f_lv[vm].reshape(-1, len(VALUE_CLASSES)),
                            tv_f.reshape(-1),
                            weight=vw,
                            label_smoothing=0.05,
                            reduction="none",
                        ).reshape(-1, k_frames)
                        loss_fv = (ce_fv * frame_w[vm]).sum(dim=1).mean()
                    else:
                        loss_fv = torch.tensor(0.0, device=device)

                    if hm.any():
                        th_f = th_b[hm].unsqueeze(1).expand(-1, k_frames)
                        ce_fh = F.cross_entropy(
                            f_lh[hm].reshape(-1, len(HAND_CLASSES)),
                            th_f.reshape(-1),
                            weight=hw,
                            label_smoothing=0.03,
                            reduction="none",
                        ).reshape(-1, k_frames)
                        loss_fh = (ce_fh * frame_w[hm]).sum(dim=1).mean()
                    else:
                        loss_fh = torch.tensor(0.0, device=device)

                    loss_frame = loss_fs + 1.6 * loss_fv + hand_loss_weight * loss_fh
                    loss = loss_burst + 0.35 * loss_frame

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

    return model


def train_v2_baseline_fold(
    ds: PackedBurstDatasetV3,
    tr_idx: list[int],
    *,
    unfreeze_blocks: int,
    k_frames: int,
    epochs: int,
    batch_bursts: int,
    device: str,
    seed: int,
    backbone_weights: Path | None = None,
) -> MultiFrameHandStudentV2:
    """Exact Hand Student v2_scaleaug baseline (DINOv2-S/14, zero glare aug, zero armband head) for apples-to-apples CV."""
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    model = MultiFrameHandStudentV2(
        backbone_name="dinov2_vits14",
        unfreeze_blocks=unfreeze_blocks,
        dropout=0.15,
        pretrained=True,
        backbone_weights=backbone_weights,
    ).to(device)
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 2.5e-5}, {"params": head_params, "lr": 8e-4}],
        weight_decay=0.05,
    )

    yv = {i: VALUE_MAP.get(ds.rows[i]["label"], -1) for i in tr_idx}
    ys = {i: SIGNAL_CLASSES.index(SIG_OF_LABEL[ds.rows[i]["label"]]) for i in tr_idx}
    sw_map = {i: _effective_sample_weight(ds.rows[i], 1.35) for i in tr_idx}
    vc = np.bincount([yv[i] for i in tr_idx if yv[i] >= 0], minlength=3).astype(float) + 1.0
    vw_raw = np.power(vc.sum() / (3.0 * vc), 0.75)
    vw = torch.tensor(vw_raw / vw_raw.mean(), dtype=torch.float32, device=device)
    sc = np.bincount([ys[i] for i in tr_idx], minlength=len(SIGNAL_CLASSES)).astype(float) + 1.0
    sw_raw = np.power(sc.sum() / (len(SIGNAL_CLASSES) * sc), 0.70)
    sw = torch.tensor(sw_raw / sw_raw.mean(), dtype=torch.float32, device=device)

    human_tr = [i for i in tr_idx if ds.rows[i]["src"] == "human"]
    teacher_tr = [i for i in tr_idx if ds.rows[i]["src"] != "human"]
    steps_per_epoch = max(1, math.ceil((len(human_tr) * 3 + len(teacher_tr)) / batch_bursts))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    mean_t = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 3, 1, 1)
    n_workers = min(8, max(2, os.cpu_count() or 4))

    model.train()
    step_counter = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for _ep in range(epochs):
            order = human_tr * 3 + teacher_tr
            rng.shuffle(order)
            for s in range(0, len(order), batch_bursts):
                batch_ids = order[s : s + batch_bursts]
                bsz = len(batch_ids)
                step_counter += 1
                x_arr = np.zeros((bsz, k_frames, STUDENT_V2_SIZE, STUDENT_V2_SIZE, 3), dtype=np.uint8)
                m_arr = np.zeros((bsz, k_frames), dtype=np.float32)

                b_seed = seed * 1000003 + step_counter

                def _prep(item: tuple[int, int], _b_seed: int = b_seed) -> tuple[int, list[np.ndarray]]:
                    bi_l, ridx_l = item
                    lrng = random.Random(_b_seed * 1009 + bi_l)
                    fidxs = _sample_burst_frame_indices(ds, ridx_l, k_frames, lrng)
                    imgs = augment_burst_v2(ds.decode_indices(fidxs), lrng, size=STUDENT_V2_SIZE, crop_scale_aug=True)
                    return bi_l, [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs[:k_frames]]

                for bi_l, rgb_list in pool.map(_prep, enumerate(batch_ids)):
                    for fi, im_rgb in enumerate(rgb_list):
                        x_arr[bi_l, fi] = im_rgb
                        m_arr[bi_l, fi] = 1.0

                x_seq = ((torch.from_numpy(x_arr).permute(0, 1, 4, 2, 3).float() / 255.0 - mean_t) / std_t).to(device, non_blocking=True)
                mask = torch.from_numpy(m_arr).to(device, non_blocking=True)
                w_b = torch.tensor([sw_map[i] for i in batch_ids], dtype=torch.float32, device=device)
                tv_b = torch.tensor([yv[i] for i in batch_ids], dtype=torch.long, device=device)
                ts_b = torch.tensor([ys[i] for i in batch_ids], dtype=torch.long, device=device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_burst(x_seq, mask)
                    b_lv, b_ls = out["burst_value_logits"], out["burst_signal_logits"]
                    f_lv, f_ls, attn_w = out["frame_value_logits"], out["frame_signal_logits"], out["attn_weights"]
                    loss_bs = (F.cross_entropy(b_ls, ts_b, weight=sw, label_smoothing=0.05, reduction="none") * w_b).mean()
                    vm = tv_b >= 0
                    loss_bv = (
                        (F.cross_entropy(b_lv[vm], tv_b[vm], weight=vw, label_smoothing=0.05, reduction="none") * w_b[vm]).mean()
                        if vm.any()
                        else torch.tensor(0.0, device=device)
                    )
                    unif_w = mask / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                    frame_w = (0.25 * unif_w + 0.75 * attn_w.detach()) * w_b.unsqueeze(1)
                    ts_f = ts_b.unsqueeze(1).expand(-1, k_frames)
                    loss_fs = (
                        F.cross_entropy(f_ls.reshape(-1, len(SIGNAL_CLASSES)), ts_f.reshape(-1), weight=sw, label_smoothing=0.05, reduction="none").reshape(bsz, k_frames)
                        * frame_w
                    ).sum(dim=1).mean()
                    if vm.any():
                        tv_f = tv_b[vm].unsqueeze(1).expand(-1, k_frames)
                        loss_fv = (
                            F.cross_entropy(f_lv[vm].reshape(-1, len(VALUE_CLASSES)), tv_f.reshape(-1), weight=vw, label_smoothing=0.05, reduction="none").reshape(-1, k_frames)
                            * frame_w[vm]
                        ).sum(dim=1).mean()
                    else:
                        loss_fv = torch.tensor(0.0, device=device)
                    loss = (loss_bs + 1.6 * loss_bv) + 0.35 * (loss_fs + 1.6 * loss_fv)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
    return model


@torch.no_grad()
def predict_v3_burst(model: MultiFrameHandStudentV3, imgs: list[np.ndarray], device: str) -> dict[str, np.ndarray]:
    if not imgs:
        return {
            "pv": np.full(3, 1.0 / 3.0, dtype=np.float32),
            "ps": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "phand": np.array([0.5, 0.5, 0.0], dtype=np.float32),
        }
    model.eval()
    x = _frames_to_tensor(imgs, device)
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
        _flv, _fls, _flh, z, _a = model.encode_frames(x)
        mask = torch.ones((1, len(imgs)), dtype=z.dtype, device=device)
        b_lv, b_ls, b_lh, _zb, _aw = model.pooler(z.unsqueeze(0), mask)
    return {
        "pv": b_lv[0].float().softmax(0).cpu().numpy(),
        "ps": b_ls[0].float().softmax(0).cpu().numpy(),
        "phand": b_lh[0].float().softmax(0).cpu().numpy(),
    }


@torch.no_grad()
def predict_v2_burst_torch(model: MultiFrameHandStudentV2, imgs: list[np.ndarray], device: str) -> dict[str, np.ndarray]:
    if not imgs:
        return {
            "pv": np.full(3, 1.0 / 3.0, dtype=np.float32),
            "ps": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
    model.eval()
    x = _frames_to_tensor(imgs, device)
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
        _flv, _fls, z, _a = model.encode_frames(x)
        mask = torch.ones((1, len(imgs)), dtype=z.dtype, device=device)
        b_lv, b_ls, _zb, _aw = model.pooler(z.unsqueeze(0), mask)
    return {
        "pv": b_lv[0].float().softmax(0).cpu().numpy(),
        "ps": b_ls[0].float().softmax(0).cpu().numpy(),
    }


class HandStudentV3Inference:
    """ONNXRuntime inference wrapper for Hand Student v3 (value, signal, armband polarity, 768-d embedding)."""

    def __init__(self, model_dir: Path, *, device: str = "cpu") -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        meta_p = self.model_dir / "student_v3_meta.json"
        self.meta: dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self._emb_sess = ort.InferenceSession(str(self.model_dir / "student_v3_emb.onnx"), providers=providers)
        self._burst_sess = ort.InferenceSession(str(self.model_dir / "student_v3_burst.onnx"), providers=providers)
        self.backend = f"onnxruntime:{self._emb_sess.get_providers()[0]}"

    def encode_tiles(
        self, tiles_bgr: list[np.ndarray], *, batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(tiles_bgr)
        if n == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 5), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, EMBED_DIM), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        pvs, pss, phs, embs, attns = [], [], [], [], []
        for s in range(0, n, batch_size):
            x = preprocess_batch(tiles_bgr[s : s + batch_size])
            lv, ls, lh, emb, al = self._emb_sess.run(None, {"pixels": x})
            pvs.append(_softmax(np.asarray(lv, dtype=np.float32)))
            pss.append(_softmax(np.asarray(ls, dtype=np.float32)))
            phs.append(_softmax(np.asarray(lh, dtype=np.float32)))
            embs.append(np.asarray(emb, dtype=np.float32))
            attns.append(np.asarray(al, dtype=np.float32).reshape(-1))
        return (
            np.concatenate(pvs, axis=0),
            np.concatenate(pss, axis=0),
            np.concatenate(phs, axis=0),
            np.concatenate(embs, axis=0),
            np.concatenate(attns, axis=0),
        )

    def pool_embeddings_batch(
        self, z_seq: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lv, ls, lh, b_emb, attn_w = self._burst_sess.run(
            None,
            {
                "embeddings": np.asarray(z_seq, dtype=np.float32),
                "mask": np.asarray(mask, dtype=np.float32),
            },
        )
        return (
            _softmax(np.asarray(lv, dtype=np.float32)),
            _softmax(np.asarray(ls, dtype=np.float32)),
            _softmax(np.asarray(lh, dtype=np.float32)),
            np.asarray(b_emb, dtype=np.float32),
            np.asarray(attn_w, dtype=np.float32),
        )

    def predict_burst(self, tiles_bgr: list[np.ndarray]) -> dict[str, np.ndarray]:
        if not tiles_bgr:
            return {
                "pv": np.full(3, 1.0 / 3.0, dtype=np.float32),
                "ps": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                "phand": np.array([0.5, 0.5, 0.0], dtype=np.float32),
            }
        _fpv, _fps, _fph, emb, _al = self.encode_tiles(tiles_bgr)
        mask = np.ones((1, len(tiles_bgr)), dtype=np.float32)
        pv, ps, ph, _be, _aw = self.pool_embeddings_batch(emb[None, :, :], mask)
        return {"pv": pv[0], "ps": ps[0], "phand": ph[0]}


def run_train_suite(args: argparse.Namespace) -> int:
    device = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[hand_student_v3] device={device}, data={args.data}, out={args.out_dir}", flush=True)
    if args.upload and ("hand_student_v2" in args.upload.rstrip("/").rsplit("/", 1)[-1]):
        raise ValueError(f"Refusing to overwrite protected v2 GCS path: {args.upload}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = PackedBurstDatasetV3(args.data)
    fold_of = _make_stream_folds(ds.rows, folds=args.folds, seed=42)
    n_h = sum(1 for r in ds.rows if r["src"] == "human")
    n_t = len(ds.rows) - n_h
    n_hand = sum(1 for r in ds.rows if r["src"] == "human" and r.get("hand") in HAND_MAP)
    print(
        f"[hand_student_v3] loaded {len(ds.rows)} Train-322 bursts ({n_h} human across {len(fold_of)} streams, "
        f"{n_hand} human with known hand polarity, {n_t} teacher)",
        flush=True,
    )

    vits_w = (args.weights_dir / "dinov2_vits14_pretrain.pth") if args.weights_dir else None
    vitb_w = (args.weights_dir / "dinov2_vitb14_pretrain.pth") if args.weights_dir else None

    # 1. Apples-to-apples 5-fold stream-grouped CV: v2_scaleaug baseline vs v3_vitb14
    v2_std_preds: list[dict[str, Any]] = []
    v3_std_preds: list[dict[str, Any]] = []
    v3_fx2_preds: list[dict[str, Any]] = []

    t_v2 = time.perf_counter()
    if not args.skip_v2_cv:
        for k in range(args.folds):
            te = [i for i, r in enumerate(ds.rows) if r["src"] == "human" and fold_of[r["venue"]] == k]
            tr = [i for i, r in enumerate(ds.rows) if fold_of.get(r["venue"], -1) != k]
            m2 = train_v2_baseline_fold(
                ds,
                tr,
                unfreeze_blocks=args.unfreeze_blocks,
                k_frames=args.k_frames,
                epochs=args.epochs_v2,
                batch_bursts=16,
                device=device,
                seed=100 + k,
                backbone_weights=vits_w,
            )
            for i in te:
                row = ds.rows[i]
                out2 = predict_v2_burst_torch(m2, ds.decode_indices(ds.std_indices(i)), device)
                v2_std_preds.append({
                    "burst_id": row["burst_id"],
                    "venue": row["venue"],
                    "label": row["label"],
                    "origin": row.get("origin", ""),
                    "pv": out2["pv"].tolist(),
                    "ps": out2["ps"].tolist(),
                })
            print(f"[v2_scaleaug_cv] fold {k+1}/{args.folds}: train={len(tr)} test={len(te)}", flush=True)
            del m2
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()
    v2_cv_sec = round(time.perf_counter() - t_v2, 1)

    t_v3 = time.perf_counter()
    for k in range(args.folds):
        te = [i for i, r in enumerate(ds.rows) if r["src"] == "human" and fold_of[r["venue"]] == k]
        tr = [i for i, r in enumerate(ds.rows) if fold_of.get(r["venue"], -1) != k]
        m3 = train_v3_fold(
            ds,
            tr,
            backbone_name="dinov2_vitb14",
            unfreeze_blocks=args.unfreeze_blocks,
            k_frames=args.k_frames,
            epochs=args.epochs_v3,
            batch_bursts=args.batch_bursts,
            lr_backbone=1.5e-5,
            lr_head=6e-4,
            hard_boundary_boost=1.35,
            human_oversample=3,
            glare_prob=0.45,
            hand_loss_weight=0.80,
            device=device,
            seed=200 + k,
            backbone_weights=vitb_w,
        )
        for i in te:
            row = ds.rows[i]
            out3 = predict_v3_burst(m3, ds.decode_indices(ds.std_indices(i)), device)
            v3_std_preds.append({
                "burst_id": row["burst_id"],
                "venue": row["venue"],
                "label": row["label"],
                "hand": row.get("hand", "unknown"),
                "origin": row.get("origin", ""),
                "pv": out3["pv"].tolist(),
                "ps": out3["ps"].tolist(),
                "phand": out3["phand"].tolist(),
            })
            fx2_idx = ds.fx2_indices(i)
            if fx2_idx:
                out_fx = predict_v3_burst(m3, ds.decode_indices(fx2_idx), device)
                v3_fx2_preds.append({
                    "burst_id": row["burst_id"],
                    "venue": row["venue"],
                    "label": row["label"],
                    "hand": row.get("hand", "unknown"),
                    "pv": out_fx["pv"].tolist(),
                    "ps": out_fx["ps"].tolist(),
                    "phand": out_fx["phand"].tolist(),
                })
        print(f"[v3_vitb14_cv] fold {k+1}/{args.folds}: train={len(tr)} test={len(te)}", flush=True)
        del m3
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()
    v3_cv_sec = round(time.perf_counter() - t_v3, 1)

    v2_cv_metrics = evaluate_burst_predictions(v2_std_preds) if v2_std_preds else None
    v3_cv_metrics = evaluate_hand_predictions(v3_std_preds)
    v3_fx2_metrics = evaluate_hand_predictions(v3_fx2_preds) if v3_fx2_preds else None
    v2_cloud_tr_metrics = (
        evaluate_burst_predictions([r for r in v2_std_preds if r.get("origin") == "cloud_active_v2"])
        if v2_std_preds
        else None
    )
    v3_cloud_tr_metrics = evaluate_hand_predictions([r for r in v3_std_preds if r.get("origin") == "cloud_active_v2"])

    print("[Train-322 5-Fold CV] v2_scaleaug:", json.dumps(v2_cv_metrics, indent=2), flush=True)
    print("[Train-322 5-Fold CV] v3_vitb14:  ", json.dumps(v3_cv_metrics, indent=2), flush=True)

    # 2. Train final Hand Student v3 on ALL Train-322 bursts (0 Dev-Val, 0 Heldout)
    t_fin = time.perf_counter()
    final_model = train_v3_fold(
        ds,
        list(range(len(ds.rows))),
        backbone_name="dinov2_vitb14",
        unfreeze_blocks=args.unfreeze_blocks,
        k_frames=args.k_frames,
        epochs=args.epochs_v3,
        batch_bursts=args.batch_bursts,
        lr_backbone=1.5e-5,
        lr_head=6e-4,
        hard_boundary_boost=1.35,
        human_oversample=3,
        glare_prob=0.45,
        hand_loss_weight=0.80,
        device=device,
        seed=2026,
        backbone_weights=vitb_w,
    )
    train_fin_sec = round(time.perf_counter() - t_fin, 1)

    onnx_info = export_student_v3_onnx(final_model, args.out_dir, max_parity_err=1e-4)
    print(f"[final] ONNX export: {json.dumps(onnx_info)}", flush=True)
    if not onnx_info["parity_ok"]:
        raise RuntimeError(f"ONNX parity exceeded 1e-4: {onnx_info}")

    # 3. Cold evaluation on untouched Dev-Val-87 human labels (n=12 non-skip, aggregate metrics ONLY)
    cold_dev_eval: dict[str, Any] = {}
    if args.dev_eval_data and args.dev_eval_data.is_file():
        ds_dv = PackedBurstDatasetV3(args.dev_eval_data)
        # Verify zero overlap with training dataset
        tr_mids = {r["match_id"] for r in ds.rows}
        tr_streams = {r["venue"] for r in ds.rows}
        for r in ds_dv.rows:
            assert r["match_id"] not in tr_mids and r["venue"] not in tr_streams, "Dev-Val cold eval overlap!"

        v3_inf = HandStudentV3Inference(args.out_dir, device=device)
        dv_v3_preds: list[dict[str, Any]] = []
        for i, row in enumerate(ds_dv.rows):
            imgs = ds_dv.decode_indices(ds_dv.std_indices(i))
            p3 = v3_inf.predict_burst(imgs)
            dv_v3_preds.append({
                "burst_id": row["burst_id"],
                "venue": row["venue"],
                "label": row["label"],
                "hand": row.get("hand", "unknown"),
                "pv": p3["pv"].tolist(),
                "ps": p3["ps"].tolist(),
                "phand": p3["phand"].tolist(),
            })
        cold_dev_eval["v3_vitb14_cold_dev_val"] = evaluate_hand_predictions(dv_v3_preds)

        if args.v2_model_dir and (args.v2_model_dir / "student_v2_emb.onnx").is_file():
            v2_inf = HandStudentV2Inference(args.v2_model_dir, device=device)
            dv_v2_preds: list[dict[str, Any]] = []
            for i, row in enumerate(ds_dv.rows):
                imgs = ds_dv.decode_indices(ds_dv.std_indices(i))
                p2 = v2_inf.predict_burst(imgs)
                dv_v2_preds.append({
                    "burst_id": row["burst_id"],
                    "venue": row["venue"],
                    "label": row["label"],
                    "pv": p2.pv.tolist(),
                    "ps": p2.ps.tolist(),
                })
            cold_dev_eval["v2_scaleaug_cold_dev_val"] = evaluate_burst_predictions(dv_v2_preds)

        print("[Cold Untouched Dev-Val-87 Human Bursts (Aggregate ONLY)]:", json.dumps(cold_dev_eval, indent=2), flush=True)

    cal = calibrate_v2_thresholds(v3_std_preds)
    meta = {
        "model": "hand_student_v3_train322",
        "backbone": "dinov2_vitb14",
        "unfreeze_blocks": args.unfreeze_blocks,
        "embed_dim": EMBED_DIM,
        "input_size": STUDENT_V2_SIZE,
        "k_frames_train": args.k_frames,
        "crop_scale_aug": True,
        "glare_aug_prob": 0.45,
        "value_classes": list(VALUE_CLASSES),
        "signal_classes": list(SIGNAL_CLASSES),
        "hand_classes": list(HAND_CLASSES),
        "rows_human": n_h,
        "rows_human_with_hand": n_hand,
        "rows_teacher": n_t,
        "epochs": args.epochs_v3,
        "train_wall_sec": train_fin_sec,
        "cv_v2_wall_sec": v2_cv_sec,
        "cv_v3_wall_sec": v3_cv_sec,
        "cv_v2_scaleaug_train322": v2_cv_metrics,
        "cv_v3_train322": v3_cv_metrics,
        "cv_v3_fx2_train322": v3_fx2_metrics,
        "cv_v2_cloud_train322": v2_cloud_tr_metrics,
        "cv_v3_cloud_train322": v3_cloud_tr_metrics,
        "cold_dev_val_hand_eval": cold_dev_eval,
        **cal,
        **onnx_info,
    }

    pt_path = args.out_dir / "student_v3.pt"
    torch.save({"state_dict": final_model.to("cpu").state_dict(), "meta": meta}, pt_path)
    (args.out_dir / "student_v3_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "student_v3.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "preds_v3_train322_cv.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in v3_std_preds),
        encoding="utf-8",
    )
    if v2_std_preds:
        (args.out_dir / "preds_v2_train322_cv.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in v2_std_preds),
            encoding="utf-8",
        )

    if args.upload:
        dst = args.upload.rstrip("/") + "/"
        files = [
            pt_path,
            args.out_dir / "student_v3_meta.json",
            args.out_dir / "student_v3.json",
            args.out_dir / "student_v3.onnx",
            args.out_dir / "student_v3_emb.onnx",
            args.out_dir / "student_v3_burst.onnx",
            args.out_dir / "preds_v3_train322_cv.jsonl",
        ]
        if (args.out_dir / "preds_v2_train322_cv.jsonl").is_file():
            files.append(args.out_dir / "preds_v2_train322_cv.jsonl")
        subprocess.run(["gcloud", "storage", "cp", *[str(f) for f in files], dst], check=True)
        print(f"[final] uploaded {len(files)} artifacts to {dst}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-data", action="store_true", help="Pack leak-free Train-322 & Cold Dev-Val datasets")
    ap.add_argument("--out-train-npz", type=Path, default=UNIFORM_DIR / "dataset_v3_train322.npz")
    ap.add_argument("--out-dev-npz", type=Path, default=UNIFORM_DIR / "dev_val_cold_hand_eval.npz")
    ap.add_argument("--data", type=Path, default=UNIFORM_DIR / "dataset_v3_train322.npz")
    ap.add_argument("--dev-eval-data", type=Path, default=UNIFORM_DIR / "dev_val_cold_hand_eval.npz")
    ap.add_argument("--v2-model-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/runtime/models/hand_student_v3_train322")
    ap.add_argument("--weights-dir", type=Path, default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--k-frames", type=int, default=5)
    ap.add_argument("--epochs-v2", type=int, default=10)
    ap.add_argument("--epochs-v3", type=int, default=10)
    ap.add_argument("--unfreeze-blocks", type=int, default=6)
    ap.add_argument("--batch-bursts", type=int, default=12)
    ap.add_argument("--skip-v2-cv", action="store_true")
    ap.add_argument("--upload", type=str, default="")
    args = ap.parse_args()

    if args.pack_data:
        pack_datasets_v3(args.out_train_npz, args.out_dev_npz)
        return 0
    return run_train_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
