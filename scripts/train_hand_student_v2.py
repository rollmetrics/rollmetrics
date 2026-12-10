#!/usr/bin/env python3
"""Multi-frame Hand Student v2 training, 5-fold venue-grouped CV, and ONNX export (Pillar 3 v2).

Supports:
  1. Packing a compact self-contained JPEG dataset (`--pack-data`) combining:
       - Standard burst tiles + raw harvest crops (254 human + 1,544 teacher bursts, zero heldout overlap)
       - Native `fx2-wide-prox-raise-6fps` `r_crop_jpeg` / `dr_crop_jpeg` crops matched to bursts
  2. Strict 5-fold venue-grouped CV on all 254 human labels comparing:
       - `v1_baseline`: exact `hand_student_v1` single-frame recipe on the same 254 human + 1,544 teacher split
       - `v2_vits14`:   MultiFrameHandStudentV2 (DINOv2-S/14, last 6 blocks, K=5 attention pooling, Pillar 3 aug)
       - `v2_vitb14`:   MultiFrameHandStudentV2 (DINOv2-B/14 + 768-d proj, last 6 blocks, K=5 attention pooling)
  3. Final model training on all 1,798 bursts, OOF threshold calibration, and `< 1e-4` parity ONNX export:
       - `student_v2.onnx`, `student_v2_emb.onnx`, `student_v2_burst.onnx`, `student_v2.pt`, `student_v2_meta.json`

Usage:
  # Pack local dataset (~230 MB) for Cloud Run L4 GPU or local training
  .venv/bin/python scripts/train_hand_student_v2.py --pack-data data/runtime/models/hand_student_v2/dataset_v2.npz

  # Run full v1 vs v2 CV comparison + final export on GPU (or MPS/CPU)
  python scripts/train_hand_student_v2.py --data dataset_v2.npz --out-dir out_v2 --run-suite
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import random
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

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.video.hand_student import SIGNAL_CLASSES
from rollmetrics.video.hand_student_v2 import (
    HARD_BOUNDARY_LABELS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIG_OF_LABEL,
    STUDENT_V2_SIZE,
    VALUE_CLASSES,
    VALUE_MAP,
    MultiFrameHandStudentV2,
    augment_burst_v2,
    calibrate_v2_thresholds,
    center_zoom_crop,
    compute_crop_sharpness,
    decode_fx2_crop_jpeg,
    evaluate_burst_predictions,
    export_student_v2_onnx,
    load_dinov2_backbone,
    preprocess_raw_crop_to_tile,
)

DEFAULT_FX2_CACHE = REPO_ROOT / "data/runtime/feature_cache/fx2-wide-prox-raise-6fps"
DEFAULT_HELDOUT = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_heldout.jsonl"
DEFAULT_V1_CACHE = REPO_ROOT / "data/runtime/models/hand_student_v1"
DEFAULT_OUT_DIR = REPO_ROOT / "data/runtime/models/hand_student_v2"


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


def _load_heldout_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {json.loads(line)["match_id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def pack_dataset_v2(
    out_npz: Path,
    *,
    fx2_cache: Path = DEFAULT_FX2_CACHE,
    v1_cache: Path = DEFAULT_V1_CACHE,
    max_fx2_frames: int = 8,
) -> Path:
    """Packs all human + teacher bursts (std tiles/crops + matched fx2 native crops) into one compact `.npz`."""
    import train_hand_from_labels as M
    import train_hand_student as S

    heldout_ids = _load_heldout_ids(DEFAULT_HELDOUT)
    raw_rows = S.build_rows(use_teacher=True)
    rows = [r for r in raw_rows if r.get("match_id") not in heldout_ids]
    if len(rows) != len(raw_rows):
        print(f"WARNING: dropped {len(raw_rows) - len(rows)} heldout rows!", flush=True)

    # Map fx2 features.npz paths (preferring hudmask_v2 over hudmask_v1)
    npz_by_mid: dict[str, Path] = {}
    for mv in ("hudmask_v2", "hudmask_v1"):
        sub = fx2_cache / mv
        if sub.is_dir():
            for d in sorted(sub.iterdir()):
                f_npz = d / "features.npz"
                if f_npz.is_file() and d.name not in npz_by_mid and d.name not in heldout_ids:
                    npz_by_mid[d.name] = f_npz

    rows_by_mid: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        mid = str(r["match_id"])
        if mid in npz_by_mid:
            rows_by_mid.setdefault(mid, []).append(idx)

    # Extract matched fx2 native crops per burst (processed through exact build_student_hand_crop transform)
    fx2_tiles_by_idx: dict[int, list[bytes]] = {}
    for mid, idxs in rows_by_mid.items():
        with np.load(str(npz_by_mid[mid]), allow_pickle=False) as z:
            files = set(z.files)
            t = z["t"]
            r_frame = z["r_frame"]
            r_arm = z["r_arm"]
            r_ok = z["r_tile_ok"]
            r_off = z["r_crop_off"] if "r_crop_off" in files else np.zeros(0, dtype=np.int64)
            r_buf = z["r_crop_jpeg"] if "r_crop_jpeg" in files else np.zeros(0, dtype=np.uint8)
            r_times = t[r_frame] if len(r_frame) else np.zeros(0, dtype=np.float64)

            dr_t = z["dr_t"] if "dr_t" in files else np.zeros(0, dtype=np.float64)
            dr_arm = z["dr_arm"] if "dr_arm" in files else np.zeros(0, dtype=np.int8)
            dr_ok = z["dr_tile_ok"] if "dr_tile_ok" in files else np.zeros(0, dtype=bool)
            dr_off = z["dr_crop_off"] if "dr_crop_off" in files else np.zeros(0, dtype=np.int64)
            dr_buf = z["dr_crop_jpeg"] if "dr_crop_jpeg" in files else np.zeros(0, dtype=np.uint8)

            for ridx in idxs:
                row = rows[ridx]
                arm_c = 1 if row.get("arm") == "right" else 0
                t0 = float(row.get("t0", 0.0)) - 0.35
                t1 = float(row.get("t1", 0.0)) + 0.35
                cands: list[tuple[float, float, np.ndarray]] = []

                r_sel = np.where((r_arm == arm_c) & r_ok & (r_times >= t0) & (r_times <= t1))[0]
                for ri in r_sel:
                    raw_bgr = decode_fx2_crop_jpeg(r_buf, r_off, int(ri))
                    if raw_bgr is not None:
                        tile = preprocess_raw_crop_to_tile(raw_bgr)
                        cands.append((float(r_times[ri]), compute_crop_sharpness(tile), tile))

                dr_sel = np.where((dr_arm == arm_c) & dr_ok & (dr_t >= t0) & (dr_t <= t1))[0]
                for di in dr_sel:
                    raw_bgr = decode_fx2_crop_jpeg(dr_buf, dr_off, int(di))
                    if raw_bgr is not None:
                        tile = preprocess_raw_crop_to_tile(raw_bgr)
                        cands.append((float(dr_t[di]), compute_crop_sharpness(tile), tile))

                if not cands:
                    continue
                cands.sort(key=lambda item: item[0])
                if len(cands) > max_fx2_frames:
                    # Keep a mix of temporally spread frames + sharpest frames (preserving time order)
                    spread = set(np.linspace(0, len(cands) - 1, max_fx2_frames // 2, dtype=int).tolist())
                    by_sharp = sorted(range(len(cands)), key=lambda i: -cands[i][1])
                    for si in by_sharp:
                        if len(spread) >= max_fx2_frames:
                            break
                        spread.add(si)
                    chosen = [cands[i] for i in sorted(spread)]
                else:
                    chosen = cands
                fx2_tiles_by_idx[ridx] = [_encode_bgr_jpeg(item[2], quality=95) for item in chosen]

    jpeg_chunks: list[bytes] = []
    frame_offsets: list[int] = [0]
    cur_byte = 0
    meta_rows: list[dict[str, Any]] = []
    n_std_total = 0
    n_fx2_total = 0
    n_h_fx2 = 0
    n_t_fx2 = 0

    for idx, r in enumerate(rows):
        npy_path = v1_cache / f"{M.safe(r['burst_id'])}.npy"
        if npy_path.is_file():
            arr = np.load(npy_path)
        else:
            fr = S.frames_for(r)
            arr = np.stack(fr) if fr else np.zeros((0, STUDENT_V2_SIZE, STUDENT_V2_SIZE, 3), dtype=np.uint8)

        # Count how many side.mp4 tiles exist (first `n_tiles` frames in arr are temporally ordered tiles)
        tile_vid = M.POOLS[M.pool_of(r["match_id"])] / "videos" / f"{M.safe(r['burst_id'])}_side.mp4"
        n_tiles = min(6, len(arr)) if tile_vid.is_file() else 0

        std_start = len(frame_offsets) - 1
        for img in arr:
            jb = _encode_bgr_jpeg(img, quality=95)
            jpeg_chunks.append(jb)
            cur_byte += len(jb)
            frame_offsets.append(cur_byte)
        std_end = len(frame_offsets) - 1
        n_std_total += std_end - std_start

        fx2_start = len(frame_offsets) - 1
        fx2_list = fx2_tiles_by_idx.get(idx, [])
        for jb in fx2_list:
            jpeg_chunks.append(jb)
            cur_byte += len(jb)
            frame_offsets.append(cur_byte)
        fx2_end = len(frame_offsets) - 1
        n_fx2_total += fx2_end - fx2_start
        if fx2_end > fx2_start:
            if r["src"] == "human":
                n_h_fx2 += 1
            else:
                n_t_fx2 += 1

        meta_rows.append({
            "burst_id": str(r["burst_id"]),
            "match_id": str(r["match_id"]),
            "venue": str(r["venue"]),
            "arm": str(r.get("arm", "right")),
            "t0": float(r.get("t0", 0.0)),
            "t1": float(r.get("t1", 0.0)),
            "label": str(r["label"]),
            "src": str(r["src"]),
            "w": float(r["w"]),
            "std_slice": [std_start, std_end],
            "n_tiles": int(n_tiles),
            "fx2_slice": [fx2_start, fx2_end],
        })

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    blob = np.frombuffer(b"".join(jpeg_chunks), dtype=np.uint8)
    offsets_arr = np.asarray(frame_offsets, dtype=np.int64)
    meta_bytes = np.frombuffer(json.dumps(meta_rows).encode("utf-8"), dtype=np.uint8)
    np.savez(out_npz, jpeg_blob=blob, frame_offsets=offsets_arr, meta_json=meta_bytes)
    size_mb = out_npz.stat().st_size / (1024 * 1024)
    print(
        f"Packed {out_npz} ({size_mb:.1f} MB): {len(meta_rows)} bursts "
        f"(std_frames={n_std_total}, fx2_frames={n_fx2_total}, human_fx2={n_h_fx2}, teacher_fx2={n_t_fx2})",
        flush=True,
    )
    return out_npz


class PackedBurstDataset:
    """In-memory JPEG-compressed burst store (~230 MB RAM) with fast on-the-fly decode."""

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


def _make_venue_folds(rows: list[dict[str, Any]], folds: int = 5, seed: int = 42) -> dict[str, int]:
    """Exact 5-fold venue-grouped split matching `scripts/train_hand_student.py`."""
    venues = sorted({r["venue"] for r in rows if r["src"] == "human"})
    random.Random(seed).shuffle(venues)
    return {v: k % folds for k, v in enumerate(venues)}


def _frames_to_tensor(frames_bgr: list[np.ndarray], device: str) -> torch.Tensor:
    rgb = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in frames_bgr], axis=0)
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return ((x - mean) / std).to(device, non_blocking=True)


def _v1_augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Exact single-frame augmentation from `scripts/train_hand_student.py` for apples-to-apples v1 baseline."""
    h = img.shape[0]
    s = rng.uniform(0.75, 1.0)
    cw = int(h * s)
    x0, y0 = rng.randint(0, h - cw), rng.randint(0, h - cw)
    im = img[y0 : y0 + cw, x0 : x0 + cw]
    ang = rng.uniform(-18, 18)
    m_rot = cv2.getRotationMatrix2D((cw / 2, cw / 2), ang, 1.0)
    im = cv2.warpAffine(im, m_rot, (cw, cw), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        d = rng.randint(24, 64)
        im = cv2.resize(cv2.resize(im, (d, d), interpolation=cv2.INTER_AREA), (cw, cw), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.3:
        k = rng.choice([3, 5])
        im = cv2.GaussianBlur(im, (k, k), 0)
    if rng.random() < 0.5:
        im = cv2.flip(im, 1)
    im = cv2.convertScaleAbs(im, alpha=rng.uniform(0.8, 1.25), beta=rng.uniform(-20, 20))
    return cv2.resize(im, (STUDENT_V2_SIZE, STUDENT_V2_SIZE))


class _StudentV1Baseline(torch.nn.Module):
    """Exact `hand_student_v1` architecture (DINOv2-S/14, last 4 blocks, 2 linear heads)."""

    def __init__(self, weights_path: Path | None = None) -> None:
        super().__init__()
        self.backbone, raw_dim = load_dinov2_backbone("dinov2_vits14", pretrained=True, weights_path=weights_path)
        for p in self.backbone.parameters():
            p.requires_grad = False
        for blk in self.backbone.blocks[-4:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.backbone.norm.parameters():
            p.requires_grad = True
        self.value = torch.nn.Linear(raw_dim, len(VALUE_CLASSES))
        self.signal = torch.nn.Linear(raw_dim, len(SIGNAL_CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.backbone.forward_features(x)
        z = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)
        return self.value(z), self.signal(z)


def _train_v1_fold(
    ds: PackedBurstDataset,
    tr_idx: list[int],
    *,
    epochs: int,
    device: str,
    seed: int,
    weights_path: Path | None = None,
) -> _StudentV1Baseline:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = _StudentV1Baseline(weights_path=weights_path).to(device)
    heads = list(model.value.parameters()) + list(model.signal.parameters())
    head_ids = {id(p) for p in heads}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": 2e-5}, {"params": heads, "lr": 1e-3}], weight_decay=0.05)

    yv = {i: VALUE_MAP.get(ds.rows[i]["label"], -1) for i in tr_idx}
    ys = {i: SIGNAL_CLASSES.index(SIG_OF_LABEL[ds.rows[i]["label"]]) for i in tr_idx}
    vc = np.bincount([yv[i] for i in tr_idx if yv[i] >= 0], minlength=3).astype(float) + 1.0
    vw = torch.tensor(vc.sum() / (3.0 * vc), dtype=torch.float32, device=device)
    sc = np.bincount([ys[i] for i in tr_idx], minlength=len(SIGNAL_CLASSES)).astype(float) + 1.0
    sw = torch.tensor(sc.sum() / (len(SIGNAL_CLASSES) * sc), dtype=torch.float32, device=device)

    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    model.train()
    for _ in range(epochs):
        items: list[tuple[int, int]] = []
        for i in tr_idx:
            fidxs = ds.std_indices(i)
            if ds.rows[i]["src"] != "human":
                rng.shuffle(fidxs)
                fidxs = fidxs[:4]
            items.extend((i, fidx) for fidx in fidxs)
        rng.shuffle(items)
        for b in range(0, len(items), 32):
            chunk = items[b : b + 32]
            imgs = [_v1_augment(ds.decode_index(fidx), rng) for _, fidx in chunk]
            x = _frames_to_tensor(imgs, device)
            w = torch.tensor([ds.rows[i]["w"] for i, _ in chunk], dtype=torch.float32, device=device)
            tv = torch.tensor([yv[i] for i, _ in chunk], dtype=torch.long, device=device)
            ts = torch.tensor([ys[i] for i, _ in chunk], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                lv, ls = model(x)
                loss_s = (F.cross_entropy(ls, ts, weight=sw, reduction="none") * w).mean()
                m = tv >= 0
                loss_v = (F.cross_entropy(lv[m], tv[m], weight=vw, reduction="none") * w[m]).mean() if m.any() else 0.0
                loss = loss_s + 1.5 * loss_v
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def _predict_v1(model: _StudentV1Baseline, imgs: list[np.ndarray], device: str) -> tuple[np.ndarray, np.ndarray]:
    if not imgs:
        return np.full(3, 1.0 / 3.0, dtype=np.float32), np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    model.eval()
    x = _frames_to_tensor(imgs, device)
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
        lv, ls = model(x)
    pv = lv.float().softmax(1).mean(0).cpu().numpy()
    ps = ls.float().softmax(1).mean(0).cpu().numpy()
    return pv, ps


def _sample_burst_frame_indices(
    ds: PackedBurstDataset,
    row_idx: int,
    k_frames: int,
    rng: random.Random,
    *,
    use_fx2_crops: bool = True,
) -> list[int]:
    """Samples up to `k_frames` temporally ordered frames from tiles, fx2 crops, or full burst pool."""
    std = ds.std_indices(row_idx)
    tiles = ds.tile_indices(row_idx)
    fx2 = ds.fx2_indices(row_idx) if use_fx2_crops else []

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

    # Train variable sequence lengths (1..k_frames) so pooler generalizes cleanly to short/long episodes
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


def train_v2_fold(
    ds: PackedBurstDataset,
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
    use_fx2_crops: bool,
    label_smoothing: float,
    frame_aux_weight: float,
    device: str,
    seed: int,
    backbone_weights: Path | None = None,
    crop_scale_aug: bool = False,
) -> MultiFrameHandStudentV2:
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    model = MultiFrameHandStudentV2(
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
    sw_map = {i: _effective_sample_weight(ds.rows[i], hard_boundary_boost) for i in tr_idx}

    # Tempered inverse-frequency class weights (sqrt-dampened to avoid overfitting ultra-rare penalty=5)
    vc = np.bincount([yv[i] for i in tr_idx if yv[i] >= 0], minlength=3).astype(float) + 1.0
    vw_raw = np.power(vc.sum() / (3.0 * vc), 0.75)
    vw = torch.tensor(vw_raw / vw_raw.mean(), dtype=torch.float32, device=device)

    sc = np.bincount([ys[i] for i in tr_idx], minlength=len(SIGNAL_CLASSES)).astype(float) + 1.0
    sw_raw = np.power(sc.sum() / (len(SIGNAL_CLASSES) * sc), 0.70)
    sw = torch.tensor(sw_raw / sw_raw.mean(), dtype=torch.float32, device=device)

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

    def _prepare_batch(batch_ids: list[int], batch_seed: int) -> tuple[np.ndarray, np.ndarray]:
        bsz_l = len(batch_ids)
        x_arr = np.zeros((bsz_l, k_frames, STUDENT_V2_SIZE, STUDENT_V2_SIZE, 3), dtype=np.uint8)
        m_arr = np.zeros((bsz_l, k_frames), dtype=np.float32)

        def _prep_one(item: tuple[int, int]) -> tuple[int, list[np.ndarray]]:
            bi_l, ridx_l = item
            local_rng = random.Random(batch_seed * 1009 + bi_l)
            fidxs = _sample_burst_frame_indices(ds, ridx_l, k_frames, local_rng, use_fx2_crops=use_fx2_crops)
            imgs = augment_burst_v2(
                ds.decode_indices(fidxs),
                local_rng,
                size=STUDENT_V2_SIZE,
                crop_scale_aug=crop_scale_aug,
            )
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
                x_np, m_np = _prepare_batch(batch_ids, seed * 1000003 + step_counter)

                x_seq = (torch.from_numpy(x_np).permute(0, 1, 4, 2, 3).float() / 255.0 - mean_t) / std_t
                x_seq = x_seq.to(device, non_blocking=True)
                mask = torch.from_numpy(m_np).to(device, non_blocking=True)

                w_b = torch.tensor([sw_map[i] for i in batch_ids], dtype=torch.float32, device=device)
                tv_b = torch.tensor([yv[i] for i in batch_ids], dtype=torch.long, device=device)
                ts_b = torch.tensor([ys[i] for i in batch_ids], dtype=torch.long, device=device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_burst(x_seq, mask)
                    b_lv = out["burst_value_logits"]
                    b_ls = out["burst_signal_logits"]
                    f_lv = out["frame_value_logits"]
                    f_ls = out["frame_signal_logits"]
                    attn_w = out["attn_weights"]  # [B, K]

                    # Primary burst loss
                    loss_bs = (F.cross_entropy(b_ls, ts_b, weight=sw, label_smoothing=label_smoothing, reduction="none") * w_b).mean()
                    vm = tv_b >= 0
                    loss_bv = (
                        (F.cross_entropy(b_lv[vm], tv_b[vm], weight=vw, label_smoothing=label_smoothing, reduction="none") * w_b[vm]).mean()
                        if vm.any()
                        else torch.tensor(0.0, device=device)
                    )
                    loss_burst = loss_bs + 1.6 * loss_bv

                    # Attention-weighted MIL per-frame auxiliary loss (downweights blurry transition frames)
                    unif_w = mask / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                    frame_w = (0.25 * unif_w + 0.75 * attn_w.detach()) * w_b.unsqueeze(1)
                    ts_f = ts_b.unsqueeze(1).expand(-1, k_frames)
                    ce_fs = F.cross_entropy(
                        f_ls.reshape(-1, len(SIGNAL_CLASSES)),
                        ts_f.reshape(-1),
                        weight=sw,
                        label_smoothing=label_smoothing,
                        reduction="none",
                    ).reshape(bsz, k_frames)
                    loss_fs = (ce_fs * frame_w).sum(dim=1).mean()

                    if vm.any():
                        tv_f = tv_b[vm].unsqueeze(1).expand(-1, k_frames)
                        ce_fv = F.cross_entropy(
                            f_lv[vm].reshape(-1, len(VALUE_CLASSES)),
                            tv_f.reshape(-1),
                            weight=vw,
                            label_smoothing=label_smoothing,
                            reduction="none",
                        ).reshape(-1, k_frames)
                        loss_fv = (ce_fv * frame_w[vm]).sum(dim=1).mean()
                    else:
                        loss_fv = torch.tensor(0.0, device=device)

                    loss_frame = loss_fs + 1.6 * loss_fv
                    loss = loss_burst + frame_aux_weight * loss_frame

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


@torch.no_grad()
def predict_v2_burst(
    model: MultiFrameHandStudentV2,
    imgs: list[np.ndarray],
    device: str,
) -> dict[str, np.ndarray]:
    """Evaluates a burst of `N` frames returning multi-frame attention-pooled and per-frame mean probs."""
    if not imgs:
        return {
            "pv": np.full(3, 1.0 / 3.0, dtype=np.float32),
            "ps": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "frame_pv": np.full(3, 1.0 / 3.0, dtype=np.float32),
            "frame_ps": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "attn_w": np.zeros(0, dtype=np.float32),
        }
    model.eval()
    x = _frames_to_tensor(imgs, device)
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
        f_lv, f_ls, z, _a = model.encode_frames(x)
        mask = torch.ones((1, len(imgs)), dtype=z.dtype, device=device)
        b_lv, b_ls, _zb, attn_w = model.pooler(z.unsqueeze(0), mask)
    return {
        "pv": b_lv[0].float().softmax(0).cpu().numpy(),
        "ps": b_ls[0].float().softmax(0).cpu().numpy(),
        "frame_pv": f_lv.float().softmax(1).mean(0).cpu().numpy(),
        "frame_ps": f_ls.float().softmax(1).mean(0).cpu().numpy(),
        "attn_w": attn_w[0].float().cpu().numpy(),
    }


def run_v1_baseline_cv(
    ds: PackedBurstDataset,
    fold_of: dict[str, int],
    *,
    folds: int,
    epochs: int,
    device: str,
    weights_dir: Path | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    vits_w = (weights_dir / "dinov2_vits14_pretrain.pth") if weights_dir else None
    std_preds: list[dict[str, Any]] = []
    fx2_preds: list[dict[str, Any]] = []

    for k in range(folds):
        te = [i for i, r in enumerate(ds.rows) if r["src"] == "human" and fold_of[r["venue"]] == k]
        tr = [i for i, r in enumerate(ds.rows) if fold_of.get(r["venue"], -1) != k]
        model = _train_v1_fold(ds, tr, epochs=epochs, device=device, seed=k, weights_path=vits_w)
        for i in te:
            row = ds.rows[i]
            pv, ps = _predict_v1(model, ds.decode_indices(ds.std_indices(i)), device)
            std_preds.append({"burst_id": row["burst_id"], "venue": row["venue"], "label": row["label"], "pv": pv.tolist(), "ps": ps.tolist()})
            fx2_idx = ds.fx2_indices(i)
            if fx2_idx:
                fpv, fps = _predict_v1(model, ds.decode_indices(fx2_idx), device)
                fx2_preds.append({"burst_id": row["burst_id"], "venue": row["venue"], "label": row["label"], "pv": fpv.tolist(), "ps": fps.tolist()})
        print(f"[v1_baseline] fold {k}/{folds}: train={len(tr)} test={len(te)}", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

    return {
        "name": "v1_baseline_vits14",
        "wall_sec": round(time.perf_counter() - t0, 1),
        "std_metrics": evaluate_burst_predictions(std_preds),
        "fx2_metrics": evaluate_burst_predictions(fx2_preds) if fx2_preds else None,
        "std_preds": std_preds,
        "fx2_preds": fx2_preds,
    }


def run_v2_cv(
    ds: PackedBurstDataset,
    fold_of: dict[str, int],
    *,
    name: str,
    backbone_name: str,
    unfreeze_blocks: int,
    k_frames: int,
    epochs: int,
    batch_bursts: int,
    lr_backbone: float,
    lr_head: float,
    hard_boundary_boost: float,
    human_oversample: int,
    use_fx2_crops: bool,
    folds: int,
    device: str,
    weights_dir: Path | None,
    crop_scale_aug: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    w_path = (weights_dir / f"{backbone_name}_pretrain.pth") if weights_dir else None
    std_preds: list[dict[str, Any]] = []
    std_frame_preds: list[dict[str, Any]] = []
    std_zoom_preds: list[dict[str, Any]] = []
    fx2_preds: list[dict[str, Any]] = []
    fx2_zoom_preds: list[dict[str, Any]] = []
    all_preds: list[dict[str, Any]] = []

    for k in range(folds):
        te = [i for i, r in enumerate(ds.rows) if r["src"] == "human" and fold_of[r["venue"]] == k]
        tr = [i for i, r in enumerate(ds.rows) if fold_of.get(r["venue"], -1) != k]
        model = train_v2_fold(
            ds,
            tr,
            backbone_name=backbone_name,
            unfreeze_blocks=unfreeze_blocks,
            k_frames=k_frames,
            epochs=epochs,
            batch_bursts=batch_bursts,
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            hard_boundary_boost=hard_boundary_boost,
            human_oversample=human_oversample,
            use_fx2_crops=use_fx2_crops,
            label_smoothing=0.05,
            frame_aux_weight=0.35,
            device=device,
            seed=100 + k,
            backbone_weights=w_path,
            crop_scale_aug=crop_scale_aug,
        )
        for i in te:
            row = ds.rows[i]
            std_imgs = ds.decode_indices(ds.std_indices(i))
            out_std = predict_v2_burst(model, std_imgs, device)
            std_preds.append({
                "burst_id": row["burst_id"],
                "venue": row["venue"],
                "label": row["label"],
                "pv": out_std["pv"].tolist(),
                "ps": out_std["ps"].tolist(),
            })
            std_frame_preds.append({
                "burst_id": row["burst_id"],
                "venue": row["venue"],
                "label": row["label"],
                "pv": out_std["frame_pv"].tolist(),
                "ps": out_std["frame_ps"].tolist(),
            })
            std_zoom_imgs = [center_zoom_crop(im, 0.78) for im in std_imgs]
            out_std_z = predict_v2_burst(model, std_zoom_imgs, device)
            std_zoom_preds.append({
                "burst_id": row["burst_id"],
                "venue": row["venue"],
                "label": row["label"],
                "pv": out_std_z["pv"].tolist(),
                "ps": out_std_z["ps"].tolist(),
            })
            fx2_idx = ds.fx2_indices(i)
            if fx2_idx:
                fx2_imgs = ds.decode_indices(fx2_idx)
                out_fx2 = predict_v2_burst(model, fx2_imgs, device)
                fx2_preds.append({
                    "burst_id": row["burst_id"],
                    "venue": row["venue"],
                    "label": row["label"],
                    "pv": out_fx2["pv"].tolist(),
                    "ps": out_fx2["ps"].tolist(),
                })
                fx2_zoom_imgs = [center_zoom_crop(im, 0.82) for im in fx2_imgs]
                out_fx2_z = predict_v2_burst(model, fx2_zoom_imgs, device)
                fx2_zoom_preds.append({
                    "burst_id": row["burst_id"],
                    "venue": row["venue"],
                    "label": row["label"],
                    "pv": out_fx2_z["pv"].tolist(),
                    "ps": out_fx2_z["ps"].tolist(),
                })
                out_all = predict_v2_burst(model, std_imgs + fx2_imgs, device)
                all_preds.append({
                    "burst_id": row["burst_id"],
                    "venue": row["venue"],
                    "label": row["label"],
                    "pv": out_all["pv"].tolist(),
                    "ps": out_all["ps"].tolist(),
                })
            else:
                all_preds.append(std_preds[-1])
        print(f"[{name}] fold {k}/{folds}: train={len(tr)} test={len(te)}", flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

    return {
        "name": name,
        "backbone": backbone_name,
        "unfreeze_blocks": unfreeze_blocks,
        "k_frames": k_frames,
        "epochs": epochs,
        "crop_scale_aug": crop_scale_aug,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "std_metrics": evaluate_burst_predictions(std_preds),
        "std_frame_only_metrics": evaluate_burst_predictions(std_frame_preds),
        "std_zoom078_metrics": evaluate_burst_predictions(std_zoom_preds),
        "fx2_metrics": evaluate_burst_predictions(fx2_preds) if fx2_preds else None,
        "fx2_zoom082_metrics": evaluate_burst_predictions(fx2_zoom_preds) if fx2_zoom_preds else None,
        "all_metrics": evaluate_burst_predictions(all_preds),
        "std_preds": std_preds,
        "fx2_preds": fx2_preds,
    }


def _selection_score(res: dict[str, Any]) -> float:
    """Composite venue-CV selection score balancing std + fx2 signal/value/F1."""
    sm = res["std_metrics"]
    fm = res.get("fx2_metrics") or sm
    return (
        0.35 * float(sm["value_acc"] or 0.0)
        + 0.30 * float(sm["signal_acc"] or 0.0)
        + 0.15 * float(sm["points_vs_nonpoints_f1"] or 0.0)
        + 0.10 * float(fm["value_acc"] or 0.0)
        + 0.10 * float(fm["signal_acc"] or 0.0)
    )


def train_and_export_final(
    ds: PackedBurstDataset,
    winner_cv: dict[str, Any],
    *,
    out_dir: Path,
    unfreeze_blocks: int,
    k_frames: int,
    epochs: int,
    batch_bursts: int,
    lr_backbone: float,
    lr_head: float,
    hard_boundary_boost: float,
    human_oversample: int,
    use_fx2_crops: bool,
    device: str,
    weights_dir: Path | None,
    upload_gcs: str = "",
    crop_scale_aug: bool = False,
    model_name: str = "hand_student_v2",
) -> dict[str, Any]:
    backbone_name = str(winner_cv["backbone"])
    w_path = (weights_dir / f"{backbone_name}_pretrain.pth") if weights_dir else None
    all_idx = list(range(len(ds.rows)))
    n_h = sum(1 for r in ds.rows if r["src"] == "human")
    n_t = len(ds.rows) - n_h
    print(
        f"[final] training {model_name} ({backbone_name}, crop_scale_aug={crop_scale_aug}) "
        f"on {n_h} human + {n_t} teacher bursts ({epochs} epochs)...",
        flush=True,
    )
    t0 = time.perf_counter()
    model = train_v2_fold(
        ds,
        all_idx,
        backbone_name=backbone_name,
        unfreeze_blocks=unfreeze_blocks,
        k_frames=k_frames,
        epochs=epochs,
        batch_bursts=batch_bursts,
        lr_backbone=lr_backbone,
        lr_head=lr_head,
        hard_boundary_boost=hard_boundary_boost,
        human_oversample=human_oversample,
        use_fx2_crops=use_fx2_crops,
        label_smoothing=0.05,
        frame_aux_weight=0.35,
        device=device,
        seed=2026,
        backbone_weights=w_path,
        crop_scale_aug=crop_scale_aug,
    )
    train_sec = round(time.perf_counter() - t0, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_info = export_student_v2_onnx(model, out_dir, max_parity_err=1e-4)
    print(f"[final] ONNX export: {json.dumps(onnx_info)}", flush=True)
    if not onnx_info["parity_ok"]:
        raise RuntimeError(f"ONNX parity exceeded 1e-4: {onnx_info}")

    cal = calibrate_v2_thresholds(winner_cv["std_preds"])
    meta = {
        "model": model_name,
        "backbone": backbone_name,
        "unfreeze_blocks": unfreeze_blocks,
        "embed_dim": 768,
        "input_size": STUDENT_V2_SIZE,
        "k_frames_train": k_frames,
        "crop_scale_aug": crop_scale_aug,
        "value_classes": list(VALUE_CLASSES),
        "signal_classes": list(SIGNAL_CLASSES),
        "rows_human": n_h,
        "rows_teacher": n_t,
        "epochs": epochs,
        "train_wall_sec": train_sec,
        "hard_boundary_boost": hard_boundary_boost,
        "use_fx2_crops": use_fx2_crops,
        "cv_std": winner_cv["std_metrics"],
        "cv_std_frame_only": winner_cv["std_frame_only_metrics"],
        "cv_std_zoom078": winner_cv.get("std_zoom078_metrics"),
        "cv_fx2": winner_cv["fx2_metrics"],
        "cv_fx2_zoom082": winner_cv.get("fx2_zoom082_metrics"),
        "cv_all": winner_cv["all_metrics"],
        **cal,
        **onnx_info,
    }
    pt_path = out_dir / "student_v2.pt"
    torch.save({"state_dict": model.to("cpu").state_dict(), "meta": meta}, pt_path)
    meta_path = out_dir / "student_v2_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Also write drop-in student_v2.json next to student_v2.onnx for HandStudentClassifier compatibility
    (out_dir / "student_v2.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if upload_gcs:
        dst = upload_gcs.rstrip("/") + "/"
        files = [
            pt_path,
            meta_path,
            out_dir / "student_v2.json",
            out_dir / "student_v2.onnx",
            out_dir / "student_v2_emb.onnx",
            out_dir / "student_v2_burst.onnx",
        ]
        for extra in ("cv_comparison.json", "preds_v1_baseline.jsonl", "preds_v2_winner.jsonl", "preds_v2_winner_fx2.jsonl"):
            ep = out_dir / extra
            if ep.is_file():
                files.append(ep)
        subprocess.run(["gcloud", "storage", "cp", *[str(f) for f in files], dst], check=True)
        print(f"[final] uploaded {len(files)} artifacts to {dst}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-data", type=Path, default=None, help="Pack local bursts + fx2 crops to .npz and exit")
    ap.add_argument("--data", type=Path, default=DEFAULT_OUT_DIR / "dataset_v2.npz")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--weights-dir", type=Path, default=None, help="Optional dir with predownloaded dinov2_*.pth")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--k-frames", type=int, default=5)
    ap.add_argument("--epochs-s", type=int, default=12)
    ap.add_argument("--epochs-b", type=int, default=10)
    ap.add_argument("--v1-epochs", type=int, default=6)
    ap.add_argument("--unfreeze-blocks", type=int, default=6)
    ap.add_argument("--batch-bursts", type=int, default=16)
    ap.add_argument("--hard-boundary-boost", type=float, default=1.35)
    ap.add_argument("--human-oversample", type=int, default=3)
    ap.add_argument("--run-suite", action="store_true", help="Run v1 baseline + v2 S/14 + v2 B/14 CV + final export")
    ap.add_argument("--skip-vitb", action="store_true", help="Skip ViT-B/14 candidate in --run-suite")
    ap.add_argument("--skip-v1", action="store_true", help="Skip v1 baseline in --run-suite")
    ap.add_argument("--crop-scale-aug", action="store_true", help="Enable multi-scale tighter centered crop-zoom aug")
    ap.add_argument("--model-name", type=str, default="", help="Override model name in metadata")
    ap.add_argument("--force-backbone", type=str, default="", help="Force final backbone (dinov2_vits14 or dinov2_vitb14)")
    ap.add_argument("--upload", type=str, default="", help="Optional GCS destination prefix")
    args = ap.parse_args()

    if args.pack_data is not None:
        pack_dataset_v2(args.pack_data)
        return 0

    device = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}, data: {args.data}, out: {args.out_dir}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = PackedBurstDataset(args.data)
    n_h = sum(1 for r in ds.rows if r["src"] == "human")
    n_t = len(ds.rows) - n_h
    fold_of = _make_venue_folds(ds.rows, folds=args.folds, seed=42)
    print(
        f"Loaded {len(ds.rows)} bursts ({n_h} human across {len(fold_of)} venues, {n_t} teacher), "
        f"human labels={dict(Counter(r['label'] for r in ds.rows if r['src'] == 'human'))}",
        flush=True,
    )

    comparison: dict[str, Any] = {"rows_human": n_h, "rows_teacher": n_t, "human_venues": len(fold_of), "folds": args.folds}
    candidates: list[dict[str, Any]] = []

    if not args.skip_v1:
        v1_res = run_v1_baseline_cv(
            ds,
            fold_of,
            folds=args.folds,
            epochs=args.v1_epochs,
            device=device,
            weights_dir=args.weights_dir,
        )
        comparison["v1_baseline"] = {k: v for k, v in v1_res.items() if not k.endswith("_preds")}
        (args.out_dir / "preds_v1_baseline.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in v1_res["std_preds"]),
            encoding="utf-8",
        )
        print("[v1_baseline] STD:", json.dumps(v1_res["std_metrics"], indent=2), flush=True)
        if v1_res["fx2_metrics"]:
            print("[v1_baseline] FX2:", json.dumps(v1_res["fx2_metrics"], indent=2), flush=True)

    v2s_name = "v2_vits14_scaleaug" if args.crop_scale_aug else "v2_vits14"
    v2s_res = run_v2_cv(
        ds,
        fold_of,
        name=v2s_name,
        backbone_name="dinov2_vits14",
        unfreeze_blocks=args.unfreeze_blocks,
        k_frames=args.k_frames,
        epochs=args.epochs_s,
        batch_bursts=args.batch_bursts,
        lr_backbone=2.5e-5,
        lr_head=8e-4,
        hard_boundary_boost=args.hard_boundary_boost,
        human_oversample=args.human_oversample,
        use_fx2_crops=True,
        folds=args.folds,
        device=device,
        weights_dir=args.weights_dir,
        crop_scale_aug=args.crop_scale_aug,
    )
    comparison[v2s_name] = {k: v for k, v in v2s_res.items() if not k.endswith("_preds")}
    candidates.append(v2s_res)
    print(f"[{v2s_name}] STD:", json.dumps(v2s_res["std_metrics"], indent=2), flush=True)
    print(f"[{v2s_name}] STD_ZOOM078:", json.dumps(v2s_res["std_zoom078_metrics"], indent=2), flush=True)
    if v2s_res["fx2_metrics"]:
        print(f"[{v2s_name}] FX2:", json.dumps(v2s_res["fx2_metrics"], indent=2), flush=True)
    if v2s_res["fx2_zoom082_metrics"]:
        print(f"[{v2s_name}] FX2_ZOOM082:", json.dumps(v2s_res["fx2_zoom082_metrics"], indent=2), flush=True)

    if not args.skip_vitb:
        v2b_name = "v2_vitb14_scaleaug" if args.crop_scale_aug else "v2_vitb14"
        v2b_res = run_v2_cv(
            ds,
            fold_of,
            name=v2b_name,
            backbone_name="dinov2_vitb14",
            unfreeze_blocks=args.unfreeze_blocks,
            k_frames=args.k_frames,
            epochs=args.epochs_b,
            batch_bursts=max(8, args.batch_bursts // 2),
            lr_backbone=1.5e-5,
            lr_head=6e-4,
            hard_boundary_boost=args.hard_boundary_boost,
            human_oversample=args.human_oversample,
            use_fx2_crops=True,
            folds=args.folds,
            device=device,
            weights_dir=args.weights_dir,
            crop_scale_aug=args.crop_scale_aug,
        )
        comparison[v2b_name] = {k: v for k, v in v2b_res.items() if not k.endswith("_preds")}
        candidates.append(v2b_res)
        print(f"[{v2b_name}] STD:", json.dumps(v2b_res["std_metrics"], indent=2), flush=True)
        if v2b_res["fx2_metrics"]:
            print(f"[{v2b_name}] FX2:", json.dumps(v2b_res["fx2_metrics"], indent=2), flush=True)

    if args.force_backbone:
        winner = next((c for c in candidates if c["backbone"] == args.force_backbone), candidates[0])
    else:
        winner = max(candidates, key=_selection_score)

    comparison["selected_winner"] = winner["name"]
    comparison["selection_scores"] = {c["name"]: round(_selection_score(c), 4) for c in candidates}
    (args.out_dir / "cv_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "preds_v2_winner.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in winner["std_preds"]),
        encoding="utf-8",
    )
    if winner.get("fx2_preds"):
        (args.out_dir / "preds_v2_winner_fx2.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in winner["fx2_preds"]),
            encoding="utf-8",
        )

    final_epochs = args.epochs_b if winner["backbone"] == "dinov2_vitb14" else args.epochs_s
    final_batch = max(8, args.batch_bursts // 2) if winner["backbone"] == "dinov2_vitb14" else args.batch_bursts
    final_lr_b = 1.5e-5 if winner["backbone"] == "dinov2_vitb14" else 2.5e-5
    final_lr_h = 6e-4 if winner["backbone"] == "dinov2_vitb14" else 8e-4
    model_name = args.model_name or ("hand_student_v2_scaleaug" if args.crop_scale_aug else "hand_student_v2")
    train_and_export_final(
        ds,
        winner,
        out_dir=args.out_dir,
        unfreeze_blocks=args.unfreeze_blocks,
        k_frames=args.k_frames,
        epochs=final_epochs,
        batch_bursts=final_batch,
        lr_backbone=final_lr_b,
        lr_head=final_lr_h,
        hard_boundary_boost=args.hard_boundary_boost,
        human_oversample=args.human_oversample,
        use_fx2_crops=True,
        device=device,
        weights_dir=args.weights_dir,
        upload_gcs=args.upload,
        crop_scale_aug=args.crop_scale_aug,
        model_name=model_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
