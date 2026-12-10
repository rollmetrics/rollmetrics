"""Multi-frame attention-pooled hand-signal classifier v2 (Pillar 3 v2, pure CV at inference).

Upgrades single-frame `hand_student_v1` with:
  1. Multi-frame temporal self-attention and learned quality-attention pooling across K frames per burst.
  2. Dual-branch supervision: burst-level heads over attention-pooled embeddings plus attention-weighted
     per-frame heads so blurry transition frames are downweighted instead of corrupting frame gradients.
  3. Pillar 3 low-resolution arena augmentations (16-48 px downscale, directional motion blur, JPEG q=30-75,
     +/-20 deg rotation, causal RTMW crop drift, color jitter, horizontal flip).
  4. Drop-in ONNX exports with < 1e-4 PyTorch-to-ONNX parity:
       - `student_v2.onnx`:       pixels [B, 3, 224, 224] -> (value_logits [B, 3], signal_logits [B, 5])
       - `student_v2_emb.onnx`:   pixels [B, 3, 224, 224] -> (value_logits, signal_logits, embedding [B, 768], attn_logit [B, 1])
       - `student_v2_burst.onnx`: (embeddings [B, K, 768], mask [B, K]) -> (value_logits, signal_logits, burst_embedding [B, 768], attn_weights [B, K])
"""

from __future__ import annotations

import inspect
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from rollmetrics.video.hand_student import (
    _CLAHE,
    SIGNAL_CLASSES,
    STUDENT_SIZE,
    TILE_BORDER,
    TILE_SIZE,
    _softmax,
    preprocess_batch,
)

STUDENT_V2_SIZE = STUDENT_SIZE
EMBED_DIM = 768
VALUE_CLASSES: tuple[str, ...] = ("two", "three", "four")
VALUE_MAP: dict[str, int] = {"two": 0, "three": 1, "four": 2}
SIG_OF_LABEL: dict[str, str] = {
    "two": "points",
    "three": "points",
    "four": "points",
    "points_unclear": "points",
    "advantage": "advantage",
    "open_palm": "advantage",
    "penalty": "penalty",
    "fist": "penalty",
    "winner_raise": "other",
    "procedural": "other",
    "cancel_score": "other",
    "deduction": "other",
    "dq": "other",
    "not_signal": "other",
    "cant_tell": "unusable",
    "hand_not_visible": "unusable",
    "ref_not_tracked": "unusable",
    "other_mat_ref": "unusable",
}
HARD_BOUNDARY_LABELS: frozenset[str] = frozenset({
    "advantage",
    "open_palm",
    "procedural",
    "other_mat_ref",
    "winner_raise",
    "cancel_score",
    "penalty",
    "fist",
    "three",
    "four",
})

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_raw_crop_to_tile(raw_bgr: np.ndarray, size: int = STUDENT_V2_SIZE) -> np.ndarray:
    """Transforms a raw `crop_pad` hand crop (e.g. decoded `r_crop_jpeg`) into the 224x224 CLAHE tile."""
    if raw_bgr is None or raw_bgr.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    side = max(raw_bgr.shape[:2])
    interp = cv2.INTER_CUBIC if side < TILE_SIZE else cv2.INTER_AREA
    tile = cv2.resize(raw_bgr, (TILE_SIZE, TILE_SIZE), interpolation=interp)
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    tile = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    b = TILE_BORDER
    tile = tile[b:-b, b:-b]
    return cv2.resize(tile, (size, size), interpolation=cv2.INTER_CUBIC)


def decode_fx2_crop_jpeg(buf: np.ndarray, off: np.ndarray, idx: int) -> np.ndarray | None:
    """Decodes one JPEG crop slice from cached `r_crop_jpeg` or `dr_crop_jpeg` arrays."""
    if idx < 0 or idx + 1 >= len(off):
        return None
    s0, s1 = int(off[idx]), int(off[idx + 1])
    if s1 <= s0 or s1 > len(buf):
        return None
    arr = np.frombuffer(buf[s0:s1].tobytes(), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def compute_crop_sharpness(bgr: np.ndarray) -> float:
    """Computes log(1 + Laplacian variance) on the inner 60% ROI of a hand crop."""
    if bgr is None or bgr.size == 0:
        return 0.0
    h, w = bgr.shape[:2]
    y0, y1 = h // 5, max(h // 5 + 1, (4 * h) // 5)
    x0, x1 = w // 5, max(w // 5 + 1, (4 * w) // 5)
    roi = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi if roi.size else bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return math.log1p(max(0.0, lap_var))


def _apply_motion_blur(img: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    """Applies a 1D directional linear motion blur kernel."""
    k = max(3, int(ksize) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def _apply_jpeg_compression(img: np.ndarray, quality: int) -> np.ndarray:
    """Simulates broadcast / Smoothcomp H.264 + JPEG compression artifacts."""
    q = int(np.clip(quality, 20, 95))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        return img
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec if dec is not None else img


def _apply_color_jitter(img: np.ndarray, rng: random.Random, *, alpha: float, beta: float, sat_scale: float) -> np.ndarray:
    """Applies brightness, contrast, and saturation jitter in BGR uint8."""
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if abs(sat_scale - 1.0) > 0.02:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0.0, 255.0)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.25:
        # Subtle white-balance channel gain drift across arena lighting
        gains = np.array([rng.uniform(0.92, 1.08) for _ in range(3)], dtype=np.float32).reshape(1, 1, 3)
        out = np.clip(out.astype(np.float32) * gains, 0.0, 255.0).astype(np.uint8)
    return out


def center_zoom_crop(
    img: np.ndarray,
    scale: float,
    *,
    jitter_x: float = 0.0,
    jitter_y: float = 0.0,
    size: int = STUDENT_V2_SIZE,
) -> np.ndarray:
    """Centered zoom crop simulating tighter MAD-trimmed hand crops with optional causal center drift."""
    h, w = img.shape[:2]
    if h != size or w != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        h = size
    s = float(np.clip(scale, 0.45, 1.0))
    cw = max(16, round(h * s))
    max_off = max(0, h - cw)
    cx = h * 0.5 + jitter_x * h
    cy = h * 0.5 + jitter_y * h
    x0 = int(np.clip(round(cx - cw * 0.5), 0, max_off))
    y0 = int(np.clip(round(cy - cw * 0.5), 0, max_off))
    crop = img[y0 : y0 + cw, x0 : x0 + cw]
    if crop.shape[0] != size or crop.shape[1] != size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    return crop


def augment_frame_v2(
    img: np.ndarray,
    rng: random.Random,
    *,
    size: int = STUDENT_V2_SIZE,
    flip: bool | None = None,
    base_lowres: int | None = None,
    jpeg_q: int | None = None,
    alpha: float | None = None,
    beta: float | None = None,
    sat_scale: float | None = None,
    extra_blur: bool = False,
    crop_scale_aug: bool = False,
    target_scale: float | None = None,
) -> np.ndarray:
    """Pillar 3 low-resolution arena augmentation for one 224x224 hand tile."""
    h, w = img.shape[:2]
    if h != size or w != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        h = size

    # Random crop + slight translation drift simulating causal RTMW hand center jitter.
    # When crop_scale_aug=True, center the tighter zoom (0.55..1.00) on the hand with +/-8%
    # translation jitter to match MAD-trimmed a518b42 crops while keeping fingers in frame.
    if crop_scale_aug:
        scale = target_scale if target_scale is not None else rng.uniform(0.58, 1.0)
        scale = float(np.clip(scale, 0.55, 1.0))
        cw = max(16, round(h * scale))
        max_off = max(0, h - cw)
        cx = h * 0.5 + rng.uniform(-0.08, 0.08) * h
        cy = h * 0.5 + rng.uniform(-0.08, 0.08) * h
        x0 = int(np.clip(round(cx - cw * 0.5), 0, max_off))
        y0 = int(np.clip(round(cy - cw * 0.5), 0, max_off))
    else:
        scale = target_scale if target_scale is not None else rng.uniform(0.72, 1.0)
        cw = max(16, round(h * scale))
        x0 = rng.randint(0, max(0, h - cw))
        y0 = rng.randint(0, max(0, h - cw))
    im = img[y0 : y0 + cw, x0 : x0 + cw]

    # Rotation +/- 20 deg
    ang = rng.uniform(-20.0, 20.0)
    mat = cv2.getRotationMatrix2D((cw / 2.0, cw / 2.0), ang, 1.0)
    im = cv2.warpAffine(im, mat, (cw, cw), borderMode=cv2.BORDER_REFLECT)

    # Low-resolution arena downscale (16-48 px -> 224 px)
    if base_lowres is not None:
        d = int(np.clip(base_lowres + rng.randint(-4, 4), 16, 64))
        down_interp = cv2.INTER_AREA if rng.random() < 0.7 else cv2.INTER_LINEAR
        im = cv2.resize(cv2.resize(im, (d, d), interpolation=down_interp), (size, size), interpolation=cv2.INTER_CUBIC)
    elif rng.random() < 0.55:
        d = rng.randint(16, 48)
        down_interp = cv2.INTER_AREA if rng.random() < 0.7 else cv2.INTER_LINEAR
        im = cv2.resize(cv2.resize(im, (d, d), interpolation=down_interp), (size, size), interpolation=cv2.INTER_CUBIC)
    else:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC)

    # Directional motion blur or Gaussian blur
    if extra_blur or rng.random() < 0.35:
        if rng.random() < 0.65:
            ksize = rng.choice([5, 7, 9]) if extra_blur else rng.choice([3, 5, 7])
            im = _apply_motion_blur(im, ksize, rng.uniform(0.0, 180.0))
        else:
            ksize = rng.choice([5, 7]) if extra_blur else rng.choice([3, 5])
            im = cv2.GaussianBlur(im, (ksize, ksize), 0)

    # Horizontal flip
    do_flip = flip if flip is not None else (rng.random() < 0.5)
    if do_flip:
        im = cv2.flip(im, 1)

    # Color / lighting jitter
    a_val = alpha if alpha is not None else rng.uniform(0.78, 1.25)
    b_val = beta if beta is not None else rng.uniform(-22.0, 22.0)
    s_val = sat_scale if sat_scale is not None else rng.uniform(0.75, 1.25)
    im = _apply_color_jitter(im, rng, alpha=a_val, beta=b_val, sat_scale=s_val)

    # JPEG compression q=30-75
    if jpeg_q is not None:
        im = _apply_jpeg_compression(im, jpeg_q)
    elif rng.random() < 0.45:
        im = _apply_jpeg_compression(im, rng.randint(30, 75))

    return im


def augment_burst_v2(
    frames: list[np.ndarray],
    rng: random.Random,
    *,
    size: int = STUDENT_V2_SIZE,
    crop_scale_aug: bool = False,
) -> list[np.ndarray]:
    """Burst-consistent camera augmentation plus per-frame motion blur so attention learns frame quality."""
    if not frames:
        return []
    burst_flip = rng.random() < 0.5
    burst_lowres = rng.randint(16, 48) if rng.random() < 0.55 else None
    burst_jpeg = rng.randint(30, 75) if rng.random() < 0.50 else None
    burst_alpha = rng.uniform(0.80, 1.22)
    burst_beta = rng.uniform(-18.0, 18.0)
    burst_sat = rng.uniform(0.78, 1.22)
    burst_scale: float | None = None
    if crop_scale_aug:
        # 55% MAD-trimmed tight centered zoom (0.58..0.86), 45% standard context (0.82..1.00)
        burst_scale = rng.uniform(0.58, 0.86) if rng.random() < 0.55 else rng.uniform(0.82, 1.0)

    # With multi-frame bursts (K >= 3), selectively blur 1 random frame half the time so the
    # attention pooler explicitly learns to downweight motion-blurred frames.
    blur_idx = rng.randrange(len(frames)) if (len(frames) >= 3 and rng.random() < 0.5) else -1
    out: list[np.ndarray] = []
    for idx, fr in enumerate(frames):
        fr_scale = (
            float(np.clip(burst_scale * rng.uniform(0.94, 1.06), 0.55, 1.0))
            if burst_scale is not None
            else None
        )
        out.append(
            augment_frame_v2(
                fr,
                rng,
                size=size,
                flip=burst_flip,
                base_lowres=burst_lowres,
                jpeg_q=burst_jpeg,
                alpha=burst_alpha * rng.uniform(0.95, 1.05),
                beta=burst_beta + rng.uniform(-5.0, 5.0),
                sat_scale=burst_sat,
                extra_blur=(idx == blur_idx),
                crop_scale_aug=crop_scale_aug,
                target_scale=fr_scale,
            )
        )
    return out


class _BottleneckTemporalSelfAttention(nn.Module):
    """ONNX opset-17 friendly multi-head self-attention over K burst frames."""

    def __init__(self, embed_dim: int = EMBED_DIM, hidden_dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, hidden_dim * 3)
        self.proj = nn.Linear(hidden_dim, embed_dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.full((embed_dim,), 0.1))

    def forward(self, z_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # z_seq: [B, K, D], mask: [B, K] float (1.0 valid, 0.0 pad)
        bsz, k_len, _ = z_seq.shape
        x = self.norm(z_seq)
        qkv = self.qkv(x).reshape(bsz, k_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, K, Dh]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, K, K]
        key_mask = (mask[:, None, None, :] - 1.0) * 1e4  # 0 for valid, -1e4 for padded keys
        attn_weights = torch.softmax(attn_scores + key_mask, dim=-1)
        attn_weights = self.drop(attn_weights)
        ctx = torch.matmul(attn_weights, v)  # [B, H, K, Dh]
        ctx = ctx.permute(0, 2, 1, 3).reshape(bsz, k_len, self.hidden_dim)
        delta = self.drop(self.proj(ctx))
        return z_seq + self.gamma * delta


class MultiFrameAttentionPooler(nn.Module):
    """Fuses K frame embeddings [B, K, 768] into burst logits and a 768-d burst embedding."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_signals: int = len(SIGNAL_CLASSES),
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

    def score_frame_attention(self, z: torch.Tensor) -> torch.Tensor:
        """Scores per-frame quality/attention logits [..., 1] from frame embeddings [..., D]."""
        return self.attn_scorer(z)

    def forward(
        self,
        z_seq: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(burst_value_logits [B, 3], burst_signal_logits [B, 5], z_burst [B, D], attn_weights [B, K])`."""
        mask_f = mask.to(dtype=z_seq.dtype)
        h = self.temporal_attn(z_seq, mask_f)
        # Combine pre-interaction quality score and contextualized score via the same scorer
        raw_logits = self.attn_scorer(h).squeeze(-1)  # [B, K]
        masked_logits = raw_logits + (mask_f - 1.0) * 1e4
        attn_weights = torch.softmax(masked_logits, dim=1)  # [B, K]
        # Re-zero padded positions cleanly even if all slots were padded
        attn_weights = attn_weights * mask_f
        denom = attn_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        attn_weights = attn_weights / denom

        z_burst = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)  # [B, D]
        z_head = self.burst_drop(self.burst_norm(z_burst))
        return self.burst_value(z_head), self.burst_signal(z_head), z_burst, attn_weights


def load_dinov2_backbone(
    backbone_name: str = "dinov2_vits14",
    *,
    pretrained: bool = True,
    weights_path: Path | None = None,
) -> tuple[nn.Module, int]:
    """Loads DINOv2-S/14 (raw_dim=768) or DINOv2-B/14 (raw_dim=1536) from local cache or hub."""
    hub_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if weights_path is not None and weights_path.is_file() and hub_dir.is_dir():
        model = torch.hub.load(str(hub_dir), backbone_name, source="local", pretrained=False, verbose=False)
        state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=True)
    elif hub_dir.is_dir():
        model = torch.hub.load(str(hub_dir), backbone_name, source="local", pretrained=pretrained, verbose=False)
    else:
        model = torch.hub.load("facebookresearch/dinov2", backbone_name, pretrained=pretrained, trust_repo=True, verbose=False)
    embed_dim = int(getattr(model, "embed_dim", 384))
    return model, embed_dim * 2


class MultiFrameHandStudentV2(nn.Module):
    """Shared DINOv2 frame encoder + per-frame heads + multi-frame attention pooler."""

    def __init__(
        self,
        *,
        backbone_name: str = "dinov2_vits14",
        unfreeze_blocks: int = 6,
        dropout: float = 0.15,
        pretrained: bool = True,
        backbone_weights: Path | None = None,
        custom_backbone: nn.Module | None = None,
        custom_raw_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.unfreeze_blocks = unfreeze_blocks

        if custom_backbone is not None:
            self.backbone = custom_backbone
            raw_dim = int(custom_raw_dim or EMBED_DIM)
        else:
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
        self.pooler = MultiFrameAttentionPooler(
            embed_dim=EMBED_DIM,
            hidden_dim=256,
            num_heads=4,
            dropout=dropout,
            num_signals=len(SIGNAL_CLASSES),
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts 768-d frame embeddings from normalized NCHW pixels [N, 3, 224, 224]."""
        feats = self.backbone.forward_features(x)
        raw = torch.cat([feats["x_norm_clstoken"], feats["x_norm_patchtokens"].mean(dim=1)], dim=1)
        return self.emb_proj(raw)

    def encode_frames(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-frame forward: `(value_logits [N, 3], signal_logits [N, 5], embedding [N, 768], attn_logit [N, 1])`."""
        z = self.extract_embedding(x)
        zh = self.frame_drop(z)
        return self.frame_value(zh), self.frame_signal(zh), z, self.pooler.score_frame_attention(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop-in single-frame forward matching `hand_student_v1`: `(value_logits, signal_logits)`."""
        lv, ls, _z, _a = self.encode_frames(x)
        return lv, ls

    def forward_burst(
        self,
        x_seq: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Multi-frame burst forward on `x_seq [B, K, 3, 224, 224]` and float `mask [B, K]`."""
        bsz, k_len, c, h, w = x_seq.shape
        flat_x = x_seq.reshape(bsz * k_len, c, h, w)
        f_lv, f_ls, flat_z, _ = self.encode_frames(flat_x)
        z_seq = flat_z.reshape(bsz, k_len, EMBED_DIM)
        b_lv, b_ls, z_burst, attn_w = self.pooler(z_seq, mask)
        return {
            "burst_value_logits": b_lv,
            "burst_signal_logits": b_ls,
            "burst_embedding": z_burst,
            "attn_weights": attn_w,
            "frame_value_logits": f_lv.reshape(bsz, k_len, len(VALUE_CLASSES)),
            "frame_signal_logits": f_ls.reshape(bsz, k_len, len(SIGNAL_CLASSES)),
            "frame_embeddings": z_seq,
        }


class _FrameLogitsOnlyWrapper(nn.Module):
    def __init__(self, model: MultiFrameHandStudentV2) -> None:
        super().__init__()
        self.m = model

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lv, ls, _z, _a = self.m.encode_frames(pixels)
        return lv, ls


class _FrameWithEmbWrapper(nn.Module):
    def __init__(self, model: MultiFrameHandStudentV2) -> None:
        super().__init__()
        self.m = model

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.m.encode_frames(pixels)


class _BurstPoolerWrapper(nn.Module):
    def __init__(self, pooler: MultiFrameAttentionPooler) -> None:
        super().__init__()
        self.p = pooler

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.p(embeddings, mask)


def export_student_v2_onnx(
    model: MultiFrameHandStudentV2,
    out_dir: Path,
    *,
    max_parity_err: float = 1e-4,
) -> dict[str, Any]:
    """Exports single-frame, embedding, and multi-frame burst ONNX graphs and verifies CPU parity."""
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()

    frame_onnx = out_dir / "student_v2.onnx"
    emb_onnx = out_dir / "student_v2_emb.onnx"
    burst_onnx = out_dir / "student_v2_burst.onnx"

    torch.manual_seed(0)
    sample_x = torch.randn(2, 3, STUDENT_V2_SIZE, STUDENT_V2_SIZE)
    sample_z = torch.randn(2, 5, EMBED_DIM)
    sample_m = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    onnx_extra: dict[str, Any] = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        onnx_extra["dynamo"] = False

    # 1. Drop-in single-frame ONNX
    torch.onnx.export(
        _FrameLogitsOnlyWrapper(cpu_model).eval(),
        (sample_x,),
        str(frame_onnx),
        input_names=["pixels"],
        output_names=["value_logits", "signal_logits"],
        dynamic_axes={"pixels": {0: "batch"}, "value_logits": {0: "batch"}, "signal_logits": {0: "batch"}},
        opset_version=17,
        **onnx_extra,
    )

    # 2. Per-frame embedding + attention-logit ONNX
    torch.onnx.export(
        _FrameWithEmbWrapper(cpu_model).eval(),
        (sample_x,),
        str(emb_onnx),
        input_names=["pixels"],
        output_names=["value_logits", "signal_logits", "embedding", "attn_logit"],
        dynamic_axes={
            "pixels": {0: "batch"},
            "value_logits": {0: "batch"},
            "signal_logits": {0: "batch"},
            "embedding": {0: "batch"},
            "attn_logit": {0: "batch"},
        },
        opset_version=17,
        **onnx_extra,
    )

    # 3. Multi-frame attention pooler ONNX (dynamic B and dynamic K)
    torch.onnx.export(
        _BurstPoolerWrapper(cpu_model.pooler).eval(),
        (sample_z, sample_m),
        str(burst_onnx),
        input_names=["embeddings", "mask"],
        output_names=["value_logits", "signal_logits", "burst_embedding", "attn_weights"],
        dynamic_axes={
            "embeddings": {0: "batch", 1: "frames"},
            "mask": {0: "batch", 1: "frames"},
            "value_logits": {0: "batch"},
            "signal_logits": {0: "batch"},
            "burst_embedding": {0: "batch"},
            "attn_weights": {0: "batch", 1: "frames"},
        },
        opset_version=17,
        **onnx_extra,
    )

    # Parity checks on unseen batch sizes and K lengths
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
        tv, ts, te, ta = cpu_model.encode_frames(check_x)
        bv, bs, be, bw = cpu_model.pooler(check_z, check_m)

    s_frame = ort.InferenceSession(str(frame_onnx), providers=["CPUExecutionProvider"])
    ov, osig = s_frame.run(None, {"pixels": check_x.numpy()})
    err_frame = max(float(np.abs(ov - tv.numpy()).max()), float(np.abs(osig - ts.numpy()).max()))

    s_emb = ort.InferenceSession(str(emb_onnx), providers=["CPUExecutionProvider"])
    ev, es, ee, ea = s_emb.run(None, {"pixels": check_x.numpy()})
    err_emb = max(
        float(np.abs(ev - tv.numpy()).max()),
        float(np.abs(es - ts.numpy()).max()),
        float(np.abs(ee - te.numpy()).max()),
        float(np.abs(ea - ta.numpy()).max()),
    )

    s_burst = ort.InferenceSession(str(burst_onnx), providers=["CPUExecutionProvider"])
    obv, obs, obe, obw = s_burst.run(None, {"embeddings": check_z.numpy(), "mask": check_m.numpy()})
    err_burst = max(
        float(np.abs(obv - bv.numpy()).max()),
        float(np.abs(obs - bs.numpy()).max()),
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


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney / rank AUROC without external dependencies."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_labels = y_true[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[sorted_labels == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def calibrate_v2_thresholds(
    preds: list[dict[str, Any]],
    *,
    target_acc: float = 0.95,
    min_n: int = 10,
    max_false_suppress: float = 0.03,
) -> dict[str, Any]:
    """Computes OOF confidence gates matching `train_hand_student.calibrate_thresholds`."""
    val = sorted((r for r in preds if r["label"] in VALUE_MAP), key=lambda r: -max(r["pv"]))
    value_thr, cov, acc_at = 1.0, 0, float("nan")
    hits = 0
    for i, r in enumerate(val):
        hits += int(int(np.argmax(r["pv"])) == VALUE_MAP[r["label"]])
        if i + 1 >= min_n and hits / (i + 1) >= target_acc:
            value_thr, cov, acc_at = float(max(r["pv"])), i + 1, hits / (i + 1)

    nonpts_thr, nonpts_n, nonpts_fs = 1.0, 0, float("nan")
    for t in np.arange(0.50, 0.96, 0.05):
        sub = [r for r in preds if int(np.argmax(r["ps"])) != 0 and max(r["ps"]) >= t]
        if len(sub) < min_n:
            continue
        fs = float(np.mean([SIG_OF_LABEL[r["label"]] == "points" for r in sub]))
        if fs <= max_false_suppress:
            nonpts_thr, nonpts_n, nonpts_fs = round(float(t), 2), len(sub), fs
            break

    return {
        "value_threshold": round(value_thr, 4),
        "value_threshold_coverage": f"{cov}/{len(val)}",
        "value_acc_at_threshold": round(acc_at, 4) if cov else None,
        "value_target_acc": target_acc,
        "nonpoints_threshold": nonpts_thr,
        "nonpoints_calls_at_threshold": nonpts_n,
        "nonpoints_false_suppress_rate": round(nonpts_fs, 4) if nonpts_n else None,
    }


def evaluate_burst_predictions(preds: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes full v1 vs v2 venue-CV metrics on human burst predictions."""
    val = [r for r in preds if r["label"] in VALUE_MAP]
    val_correct = [int(int(np.argmax(r["pv"])) == VALUE_MAP[r["label"]]) for r in val]
    value_acc = float(np.mean(val_correct)) if val else float("nan")

    conf_val = sorted(val, key=lambda r: -max(r["pv"]))
    n25 = max(1, len(conf_val) // 4) if conf_val else 0
    n50 = max(1, len(conf_val) // 2) if conf_val else 0
    value_acc_top25 = (
        float(np.mean([int(int(np.argmax(r["pv"])) == VALUE_MAP[r["label"]]) for r in conf_val[:n25]]))
        if n25
        else float("nan")
    )
    value_acc_top50 = (
        float(np.mean([int(int(np.argmax(r["pv"])) == VALUE_MAP[r["label"]]) for r in conf_val[:n50]]))
        if n50
        else float("nan")
    )

    sig_true = np.array([SIGNAL_CLASSES.index(SIG_OF_LABEL[r["label"]]) for r in preds], dtype=np.int32)
    sig_pred = np.array([int(np.argmax(r["ps"])) for r in preds], dtype=np.int32)
    signal_acc = float(np.mean(sig_pred == sig_true)) if len(preds) else float("nan")

    # Binary points vs non-points F1 / precision / recall / AUROC
    pts_true = (sig_true == 0).astype(np.int32)
    pts_pred = (sig_pred == 0).astype(np.int32)
    pts_prob = np.array([float(r["ps"][0]) for r in preds], dtype=np.float64)
    tp = int(np.sum((pts_true == 1) & (pts_pred == 1)))
    fp = int(np.sum((pts_true == 0) & (pts_pred == 1)))
    fn = int(np.sum((pts_true == 1) & (pts_pred == 0)))
    prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    auroc = _binary_auroc(pts_true, pts_prob)

    # Per-signal-class recall
    per_sig: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(SIGNAL_CLASSES):
        m = sig_true == idx
        n_c = int(m.sum())
        per_sig[cls_name] = {
            "n": n_c,
            "recall": round(float(np.mean(sig_pred[m] == idx)), 4) if n_c else None,
        }

    # Per-value-class recall
    per_val: dict[str, dict[str, Any]] = {}
    for cls_name, idx in VALUE_MAP.items():
        sub = [r for r in val if r["label"] == cls_name]
        per_val[cls_name] = {
            "n": len(sub),
            "recall": round(float(np.mean([int(np.argmax(r["pv"])) == idx for r in sub])), 4) if sub else None,
        }

    cal = calibrate_v2_thresholds(preds)
    return {
        "value_acc": round(value_acc, 4) if not math.isnan(value_acc) else None,
        "value_n": len(val),
        "value_acc_top25": round(value_acc_top25, 4) if not math.isnan(value_acc_top25) else None,
        "value_acc_top50": round(value_acc_top50, 4) if not math.isnan(value_acc_top50) else None,
        "signal_acc": round(signal_acc, 4) if not math.isnan(signal_acc) else None,
        "signal_n": len(preds),
        "points_vs_nonpoints_f1": round(f1, 4),
        "points_vs_nonpoints_precision": round(prec, 4),
        "points_vs_nonpoints_recall": round(rec, 4),
        "points_vs_nonpoints_auroc": round(auroc, 4) if not math.isnan(auroc) else None,
        "per_signal": per_sig,
        "per_value": per_val,
        "calibrated_gates": cal,
    }


@dataclass
class BurstPrediction:
    pv: np.ndarray
    ps: np.ndarray
    burst_embedding: np.ndarray
    attn_weights: np.ndarray


class HandStudentV2Inference:
    """ONNXRuntime inference wrapper for single-frame and multi-frame attention-pooled bursts."""

    def __init__(self, model_dir: Path, *, device: str = "cpu") -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        meta_p = self.model_dir / "student_v2_meta.json"
        self.meta: dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        emb_path = self.model_dir / "student_v2_emb.onnx"
        burst_path = self.model_dir / "student_v2_burst.onnx"
        self._emb_sess = ort.InferenceSession(str(emb_path), providers=providers)
        self._burst_sess = ort.InferenceSession(str(burst_path), providers=providers)
        self.backend = f"onnxruntime:{self._emb_sess.get_providers()[0]}"

    def encode_tiles(
        self,
        tiles_bgr: list[np.ndarray],
        *,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Runs per-frame ONNX on `tiles_bgr` -> `(pv [N, 3], ps [N, 5], emb [N, 768], attn_logit [N])`."""
        n = len(tiles_bgr)
        if n == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 5), dtype=np.float32),
                np.zeros((0, EMBED_DIM), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        pvs, pss, embs, attns = [], [], [], []
        for s in range(0, n, batch_size):
            x = preprocess_batch(tiles_bgr[s : s + batch_size])
            lv, ls, emb, al = self._emb_sess.run(None, {"pixels": x})
            pvs.append(_softmax(np.asarray(lv, dtype=np.float32)))
            pss.append(_softmax(np.asarray(ls, dtype=np.float32)))
            embs.append(np.asarray(emb, dtype=np.float32))
            attns.append(np.asarray(al, dtype=np.float32).reshape(-1))
        return (
            np.concatenate(pvs, axis=0),
            np.concatenate(pss, axis=0),
            np.concatenate(embs, axis=0),
            np.concatenate(attns, axis=0),
        )

    def pool_embeddings_batch(
        self,
        z_seq: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Runs burst attention pooler ONNX on `[B, K, 768]` + `[B, K]` -> `(pv, ps, burst_emb, attn_w)`."""
        lv, ls, b_emb, attn_w = self._burst_sess.run(
            None,
            {
                "embeddings": np.asarray(z_seq, dtype=np.float32),
                "mask": np.asarray(mask, dtype=np.float32),
            },
        )
        return (
            _softmax(np.asarray(lv, dtype=np.float32)),
            _softmax(np.asarray(ls, dtype=np.float32)),
            np.asarray(b_emb, dtype=np.float32),
            np.asarray(attn_w, dtype=np.float32),
        )

    def predict_burst(self, tiles_bgr: list[np.ndarray]) -> BurstPrediction:
        """Predicts multi-frame burst probabilities and attention weights from a list of 224x224 tiles."""
        if not tiles_bgr:
            return BurstPrediction(
                pv=np.full(3, 1.0 / 3.0, dtype=np.float32),
                ps=np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                burst_embedding=np.zeros(EMBED_DIM, dtype=np.float32),
                attn_weights=np.zeros(0, dtype=np.float32),
            )
        _fpv, _fps, emb, _al = self.encode_tiles(tiles_bgr)
        mask = np.ones((1, len(tiles_bgr)), dtype=np.float32)
        pv, ps, b_emb, attn_w = self.pool_embeddings_batch(emb[None, :, :], mask)
        return BurstPrediction(pv=pv[0], ps=ps[0], burst_embedding=b_emb[0], attn_weights=attn_w[0])
