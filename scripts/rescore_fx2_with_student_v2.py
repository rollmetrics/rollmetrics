#!/usr/bin/env python3
"""Rescore cached `fx2-wide-prox-raise-6fps` hand crops with `hand_student_v2` (no video decoding, no YOLO/RTMW).

Decodes `r_crop_jpeg` and `dr_crop_jpeg` directly from `features.npz`, runs `student_v2_emb.onnx`
for per-frame `(pv, ps, emb, attn_logit)`, applies multi-frame attention pooling (`student_v2_burst.onnx`)
within each arm's temporal raise episode (local sliding window `K` so multi-call raises stay sharp),
and writes compact overlay `.npz` files containing both multi-frame pooled (`r_pv`, `r_ps`, `r_emb`,
`dr_pv`, `dr_ps`, `dr_emb`) and single-frame (`*_frame`) outputs.

Also supports `--materialize-cache-dir` to build a lightweight `FAST_NPZ_KEYS` cache directory that
`scripts/train_temporal_decoder.py --cache-dir <dir>` can evaluate directly on the 254 v2.3 bouts.

Usage:
  # Local rescore + materialize fast cache for train_temporal_decoder.py
  .venv/bin/python scripts/rescore_fx2_with_student_v2.py \
      --model-dir data/runtime/models/hand_student_v2 \
      --cache-dir data/runtime/feature_cache/fx2-wide-prox-raise-6fps \
      --overlay-dir data/runtime/feature_cache/fx2_student_v2_overlay \
      --materialize-dir data/runtime/feature_cache/fx2-student-v2-6fps \
      --device cpu

  # Materialize fast cache from precomputed GPU overlays (e.g. downloaded from GCS)
  .venv/bin/python scripts/rescore_fx2_with_student_v2.py \
      --materialize-only \
      --cache-dir data/runtime/feature_cache/fx2-wide-prox-raise-6fps \
      --overlay-dir data/runtime/feature_cache/fx2_student_v2_overlay \
      --materialize-dir data/runtime/feature_cache/fx2-student-v2-6fps \
      --mode multiframe
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.video.hand_student_v2 import (
    EMBED_DIM,
    HandStudentV2Inference,
    preprocess_raw_crop_to_tile,
)

DEFAULT_DATASET = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
DEFAULT_IDS_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards"
DEFAULT_CACHE_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-wide-prox-raise-6fps"
DEFAULT_MODEL_DIR = REPO_ROOT / "data/runtime/models/hand_student_v2"
DEFAULT_OVERLAY_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2_student_v2_overlay"
DEFAULT_MATERIALIZE_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-student-v2-6fps"

FAST_NPZ_KEYS: tuple[str, ...] = (
    "meta_json",
    "t",
    "cut_score",
    "thumb",
    "det_off",
    "det_xyxy",
    "det_tid",
    "det_conf",
    "det_dark",
    "ref_tid",
    "ath_tid",
    "ath_box",
    "sam_used",
    "ath_kp",
    "ath_sc",
    "ath_has_pose",
    "ref_box",
    "ref_crop",
    "ref_kp",
    "ref_sc",
    "ref_has_kp",
    "r_frame",
    "r_arm",
    "r_strict",
    "r_mp_found",
    "r_mp_lms",
    "r_tile_ok",
    "r_tile_center",
    "r_tile_side",
    "r_pv",
    "r_ps",
    "r_emb",
    "dr_t",
    "dr_episode",
    "dr_arm",
    "dr_mp_lms",
    "dr_tile_ok",
    "dr_pv",
    "dr_ps",
    "dr_emb",
)


def group_raise_episodes(
    times: np.ndarray,
    arms: np.ndarray,
    valid_mask: np.ndarray,
    *,
    gap_sec: float = 1.0,
    episode_ids: np.ndarray | None = None,
) -> list[list[int]]:
    """Groups valid raise indices into temporal episodes on the same arm (or by explicit `dr_episode`)."""
    n = len(valid_mask)
    if n == 0:
        return []

    if episode_ids is not None and len(episode_ids) == n:
        by_ep: dict[tuple[int, int], list[int]] = {}
        for i in range(n):
            if not bool(valid_mask[i]):
                continue
            key = (int(episode_ids[i]), int(arms[i]))
            by_ep.setdefault(key, []).append(i)
        episodes = list(by_ep.values())
        for ep in episodes:
            ep.sort(key=lambda idx: float(times[idx]))
        return episodes

    episodes = []
    for arm_val in (0, 1):
        idxs = [i for i in range(n) if bool(valid_mask[i]) and int(arms[i]) == arm_val]
        idxs.sort(key=lambda idx: float(times[idx]))
        cur: list[int] = []
        last_t = -1e9
        for idx in idxs:
            ti = float(times[idx])
            if cur and (ti - last_t) > gap_sec:
                episodes.append(cur)
                cur = []
            cur.append(idx)
            last_t = ti
        if cur:
            episodes.append(cur)
    return episodes


def pool_episode_windows(
    clf: HandStudentV2Inference,
    frame_embs: np.ndarray,
    valid_mask: np.ndarray,
    episodes: list[list[int]],
    *,
    window_k: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applies `student_v2_burst.onnx` to a local window of up to `window_k` frames per episode frame."""
    n = len(valid_mask)
    out_pv = np.full((n, 3), np.nan, dtype=np.float32)
    out_ps = np.full((n, 5), np.nan, dtype=np.float32)
    out_emb = np.zeros((n, EMBED_DIM), dtype=np.float16)
    if n == 0 or not episodes:
        return out_pv, out_ps, out_emb

    half = max(1, window_k // 2)
    target_indices: list[int] = []
    windows: list[list[int]] = []
    for ep in episodes:
        ep_len = len(ep)
        for pos, idx in enumerate(ep):
            if ep_len <= window_k:
                win = ep
            else:
                s0 = max(0, pos - half)
                s1 = min(ep_len, s0 + window_k)
                s0 = max(0, s1 - window_k)
                win = ep[s0:s1]
            target_indices.append(idx)
            windows.append(win)

    max_k = max(len(w) for w in windows)
    batch_size = 256
    for s in range(0, len(windows), batch_size):
        chunk_w = windows[s : s + batch_size]
        chunk_idx = target_indices[s : s + batch_size]
        bsz = len(chunk_w)
        z_seq = np.zeros((bsz, max_k, EMBED_DIM), dtype=np.float32)
        m_seq = np.zeros((bsz, max_k), dtype=np.float32)
        for bi, w_idxs in enumerate(chunk_w):
            k_i = len(w_idxs)
            z_seq[bi, :k_i] = frame_embs[w_idxs]
            m_seq[bi, :k_i] = 1.0
        pv_b, ps_b, emb_b, _aw = clf.pool_embeddings_batch(z_seq, m_seq)
        for bi, idx in enumerate(chunk_idx):
            out_pv[idx] = pv_b[bi]
            out_ps[idx] = ps_b[bi]
            out_emb[idx] = emb_b[bi].astype(np.float16)

    return out_pv, out_ps, out_emb


def rescore_single_npz(
    npz_path: Path,
    clf: HandStudentV2Inference,
    *,
    batch_size: int = 64,
    r_window_k: int = 7,
    dr_window_k: int = 9,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Rescores `r_crop_jpeg` and `dr_crop_jpeg` inside one `features.npz` into an overlay dict."""
    with np.load(str(npz_path), allow_pickle=False) as z:
        files = set(z.files)
        t = z["t"]
        r_frame = z["r_frame"]
        r_arm = z["r_arm"]
        r_tile_ok = z["r_tile_ok"].astype(bool)
        r_off = z["r_crop_off"] if "r_crop_off" in files else np.zeros(0, dtype=np.int64)
        r_buf = z["r_crop_jpeg"] if "r_crop_jpeg" in files else np.zeros(0, dtype=np.uint8)
        r_times = t[r_frame] if len(r_frame) else np.zeros(0, dtype=np.float64)

        has_dr = "dr_tile_ok" in files and "dr_crop_off" in files and "dr_crop_jpeg" in files
        dr_t = z["dr_t"] if has_dr else np.zeros(0, dtype=np.float64)
        dr_ep = z["dr_episode"] if (has_dr and "dr_episode" in files) else np.zeros(0, dtype=np.int32)
        dr_arm = z["dr_arm"] if has_dr else np.zeros(0, dtype=np.int8)
        dr_tile_ok = z["dr_tile_ok"].astype(bool) if has_dr else np.zeros(0, dtype=bool)
        dr_off = z["dr_crop_off"] if has_dr else np.zeros(0, dtype=np.int64)
        dr_buf = z["dr_crop_jpeg"] if has_dr else np.zeros(0, dtype=np.uint8)

    # Decode and CLAHE-preprocess all valid r and dr crops in parallel across CPU cores
    r_jobs: list[tuple[int, bytes]] = []
    for i in range(len(r_tile_ok)):
        if not bool(r_tile_ok[i]):
            continue
        if i + 1 < len(r_off):
            s0, s1 = int(r_off[i]), int(r_off[i + 1])
            if s1 > s0 and s1 <= len(r_buf):
                r_jobs.append((i, r_buf[s0:s1].tobytes()))

    dr_jobs: list[tuple[int, bytes]] = []
    for i in range(len(dr_tile_ok)):
        if not bool(dr_tile_ok[i]):
            continue
        if i + 1 < len(dr_off):
            s0, s1 = int(dr_off[i]), int(dr_off[i + 1])
            if s1 > s0 and s1 <= len(dr_buf):
                dr_jobs.append((i, dr_buf[s0:s1].tobytes()))

    def _decode_and_prep(raw_bytes: bytes) -> np.ndarray | None:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        import cv2

        raw = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if raw is None:
            return None
        return preprocess_raw_crop_to_tile(raw)

    all_raw = [b for _, b in r_jobs] + [b for _, b in dr_jobs]
    if len(all_raw) >= 32:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
            decoded_all = list(ex.map(_decode_and_prep, all_raw))
    else:
        decoded_all = [_decode_and_prep(b) for b in all_raw]

    r_valid_idx: list[int] = []
    dr_valid_idx: list[int] = []
    tiles: list[np.ndarray] = []
    for (ri, _), tile in zip(r_jobs, decoded_all[: len(r_jobs)], strict=True):
        if tile is not None:
            r_valid_idx.append(ri)
            tiles.append(tile)
    n_r_dec = len(r_valid_idx)
    for (di, _), tile in zip(dr_jobs, decoded_all[len(r_jobs) :], strict=True):
        if tile is not None:
            dr_valid_idx.append(di)
            tiles.append(tile)

    all_pv, all_ps, all_emb, all_attn = clf.encode_tiles(tiles, batch_size=batch_size)

    # Scatter per-frame predictions for r_*
    n_r = len(r_tile_ok)
    r_pv_f = np.full((n_r, 3), np.nan, dtype=np.float32)
    r_ps_f = np.full((n_r, 5), np.nan, dtype=np.float32)
    r_emb_f = np.zeros((n_r, EMBED_DIM), dtype=np.float32)
    r_attn = np.zeros(n_r, dtype=np.float32)
    r_dec_mask = np.zeros(n_r, dtype=bool)
    for j, ri in enumerate(r_valid_idx):
        r_pv_f[ri] = all_pv[j]
        r_ps_f[ri] = all_ps[j]
        r_emb_f[ri] = all_emb[j]
        r_attn[ri] = all_attn[j]
        r_dec_mask[ri] = True

    r_eps = group_raise_episodes(r_times, r_arm, r_dec_mask, gap_sec=1.0)
    r_pv_b, r_ps_b, r_emb_b = pool_episode_windows(clf, r_emb_f, r_dec_mask, r_eps, window_k=r_window_k)

    # Scatter per-frame predictions for dr_*
    n_dr = len(dr_tile_ok)
    dr_pv_f = np.full((n_dr, 3), np.nan, dtype=np.float32)
    dr_ps_f = np.full((n_dr, 5), np.nan, dtype=np.float32)
    dr_emb_f = np.zeros((n_dr, EMBED_DIM), dtype=np.float32)
    dr_attn = np.zeros(n_dr, dtype=np.float32)
    dr_dec_mask = np.zeros(n_dr, dtype=bool)
    for j, di in enumerate(dr_valid_idx):
        k = n_r_dec + j
        dr_pv_f[di] = all_pv[k]
        dr_ps_f[di] = all_ps[k]
        dr_emb_f[di] = all_emb[k]
        dr_attn[di] = all_attn[k]
        dr_dec_mask[di] = True

    dr_eps = group_raise_episodes(dr_t, dr_arm, dr_dec_mask, gap_sec=1.0, episode_ids=dr_ep if len(dr_ep) == n_dr else None)
    dr_pv_b, dr_ps_b, dr_emb_b = pool_episode_windows(clf, dr_emb_f, dr_dec_mask, dr_eps, window_k=dr_window_k)

    overlay = {
        "r_pv": r_pv_b,
        "r_ps": r_ps_b,
        "r_emb": r_emb_b,
        "r_pv_frame": r_pv_f,
        "r_ps_frame": r_ps_f,
        "r_emb_frame": r_emb_f.astype(np.float16),
        "r_attn_logit": r_attn,
        "dr_pv": dr_pv_b,
        "dr_ps": dr_ps_b,
        "dr_emb": dr_emb_b,
        "dr_pv_frame": dr_pv_f,
        "dr_ps_frame": dr_ps_f,
        "dr_emb_frame": dr_emb_f.astype(np.float16),
        "dr_attn_logit": dr_attn,
    }
    stats = {"r_crops": n_r_dec, "dr_crops": len(dr_valid_idx)}
    return overlay, stats


def _load_target_bouts(dataset_path: Path, ids_dir: Path | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if ids_dir is not None and ids_dir.is_dir():
        keep = {p.stem for p in ids_dir.glob("*.json")}
        if keep:
            rows = [r for r in rows if r["match_id"] in keep]
    return rows


def _resolve_local_npz(row: dict[str, Any], cache_dir: Path) -> tuple[str, Path | None]:
    mv = str(row.get("mask_version") or "hudmask_v1")
    mid = str(row["match_id"])
    for cand_mv in (mv, "hudmask_v2", "hudmask_v1"):
        p = cache_dir / cand_mv / mid / "features.npz"
        if p.is_file():
            return cand_mv, p
    return mv, None


def materialize_fast_cache(
    rows: list[dict[str, Any]],
    cache_dir: Path,
    overlay_dir: Path,
    materialize_dir: Path,
    *,
    mode: str = "multiframe",
) -> int:
    """Writes lightweight `FAST_NPZ_KEYS` `features.npz` with v2 student overlays for `train_temporal_decoder.py`."""
    n_written = 0
    for row in rows:
        mv, src_npz = _resolve_local_npz(row, cache_dir)
        if src_npz is None:
            continue
        mid = str(row["match_id"])
        ov_path = overlay_dir / mv / f"{mid}.npz"
        if not ov_path.is_file():
            ov_path = overlay_dir / f"{mid}.npz"
        if not ov_path.is_file():
            continue

        out_npz = materialize_dir / mv / mid / "features.npz"
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        with np.load(str(src_npz), allow_pickle=False) as src, np.load(str(ov_path), allow_pickle=False) as ov:
            arrays = {k: src[k] for k in FAST_NPZ_KEYS if k in src.files}
            if mode == "frame":
                arrays["r_pv"] = ov["r_pv_frame"]
                arrays["r_ps"] = ov["r_ps_frame"]
                arrays["r_emb"] = ov["r_emb_frame"]
                arrays["dr_pv"] = ov["dr_pv_frame"]
                arrays["dr_ps"] = ov["dr_ps_frame"]
                arrays["dr_emb"] = ov["dr_emb_frame"]
            elif mode == "blend":
                # Multi-frame attention-pooled probabilities + per-frame embeddings
                arrays["r_pv"] = ov["r_pv"]
                arrays["r_ps"] = ov["r_ps"]
                arrays["r_emb"] = ov["r_emb_frame"]
                arrays["dr_pv"] = ov["dr_pv"]
                arrays["dr_ps"] = ov["dr_ps"]
                arrays["dr_emb"] = ov["dr_emb_frame"]
            else:
                arrays["r_pv"] = ov["r_pv"]
                arrays["r_ps"] = ov["r_ps"]
                arrays["r_emb"] = ov["r_emb"]
                arrays["dr_pv"] = ov["dr_pv"]
                arrays["dr_ps"] = ov["dr_ps"]
                arrays["dr_emb"] = ov["dr_emb"]
        np.savez(out_npz, **arrays)
        n_written += 1
    print(f"Materialized {n_written}/{len(rows)} fast cache files into {materialize_dir} (mode={mode})", flush=True)
    return n_written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ids-from", type=Path, default=DEFAULT_IDS_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--gcs-cache-prefix", type=str, default="", help="Optional GCS fx2 prefix (streams per bout on GPU)")
    ap.add_argument("--overlay-dir", type=Path, default=DEFAULT_OVERLAY_DIR)
    ap.add_argument("--gcs-overlay-prefix", type=str, default="", help="Optional GCS upload prefix for overlay .npz files")
    ap.add_argument("--materialize-dir", type=Path, default=None)
    ap.add_argument("--materialize-only", action="store_true")
    ap.add_argument("--mode", choices=("multiframe", "frame", "blend"), default="multiframe")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--r-window-k", type=int, default=7)
    ap.add_argument("--dr-window-k", type=int, default=9)
    ap.add_argument("--max-bouts", type=int, default=0)
    ap.add_argument("--task-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    ap.add_argument("--task-count", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    args = ap.parse_args()

    ids_dir = args.ids_from if (args.ids_from is not None and args.ids_from.is_dir()) else None
    rows = _load_target_bouts(args.dataset, ids_dir)
    if args.max_bouts > 0:
        rows = rows[: args.max_bouts]
    if args.task_count > 1 and not args.materialize_only:
        rows = [r for idx, r in enumerate(rows) if idx % args.task_count == args.task_index]
    print(
        f"Target bouts: {len(rows)} (shard {args.task_index}/{args.task_count}, dataset={args.dataset})",
        flush=True,
    )

    if args.materialize_only:
        if args.materialize_dir is None:
            raise ValueError("--materialize-dir is required with --materialize-only")
        materialize_fast_cache(rows, args.cache_dir, args.overlay_dir, args.materialize_dir, mode=args.mode)
        return 0

    clf = HandStudentV2Inference(args.model_dir, device=args.device)
    print(f"Loaded hand_student_v2 from {args.model_dir} ({clf.backend})", flush=True)

    t0 = time.perf_counter()
    tot_r, tot_dr, done = 0, 0, 0
    with tempfile.TemporaryDirectory(prefix="rm_rescore_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for idx, row in enumerate(rows):
            mid = str(row["match_id"])
            mv = str(row.get("mask_version") or "hudmask_v1")
            out_ov = args.overlay_dir / mv / f"{mid}.npz"
            if out_ov.is_file():
                done += 1
                continue

            local_mv, src_npz = _resolve_local_npz(row, args.cache_dir)
            tmp_npz: Path | None = None
            if src_npz is None and args.gcs_cache_prefix:
                gcs_root = args.gcs_cache_prefix.rstrip("/")
                for cand_mv in (mv, "hudmask_v2", "hudmask_v1"):
                    uri = f"{gcs_root}/{cand_mv}/{mid}/features.npz"
                    cand_tmp = tmp_dir / f"{mid}.npz"
                    res = subprocess.run(["gcloud", "storage", "cp", uri, str(cand_tmp)], check=False, capture_output=True)
                    if res.returncode == 0 and cand_tmp.is_file():
                        local_mv = cand_mv
                        src_npz = cand_tmp
                        tmp_npz = cand_tmp
                        break

            if src_npz is None:
                print(f"WARNING: missing features.npz for {mid}", flush=True)
                continue

            overlay, stats = rescore_single_npz(
                src_npz,
                clf,
                batch_size=args.batch_size,
                r_window_k=args.r_window_k,
                dr_window_k=args.dr_window_k,
            )
            out_ov = args.overlay_dir / local_mv / f"{mid}.npz"
            out_ov.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_ov, **overlay)
            tot_r += stats["r_crops"]
            tot_dr += stats["dr_crops"]
            done += 1
            if tmp_npz is not None:
                tmp_npz.unlink(missing_ok=True)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
                dt = time.perf_counter() - t0
                rate = (tot_r + tot_dr) / max(0.1, dt)
                print(
                    f"[{idx + 1}/{len(rows)}] done={done} r_crops={tot_r} dr_crops={tot_dr} "
                    f"({rate:.1f} crops/s, {dt:.1f}s)",
                    flush=True,
                )

    if args.gcs_overlay_prefix:
        dst = args.gcs_overlay_prefix.rstrip("/")
        print(f"Uploading overlays from {args.overlay_dir} to {dst}...", flush=True)
        subprocess.run(["gcloud", "storage", "rsync", "-r", str(args.overlay_dir), dst], check=True)

    if args.materialize_dir is not None:
        materialize_fast_cache(rows, args.cache_dir, args.overlay_dir, args.materialize_dir, mode=args.mode)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
