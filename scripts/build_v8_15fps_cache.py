#!/usr/bin/env python3
"""Track 3 (Pure-CV v8): Multi-Scale Crop TTA Ablation & 410-Match 15 fps Burst Feature Cache Builder.

Uses `ThreadPoolExecutor` for parallel GCS masked-video download + 15 fps OpenCV seeking/decoding,
thread-local `cv2.CLAHE` instances (guaranteeing bit-exact thread safety with zero LUT races),
lazy top-K tile preprocessing (avoiding wasted CLAHE on non-top-K frames), and batched Apple Silicon
MPS inference under a single lock with `hand_student_v2_scaleaug`.

Modes:
  1. `tta_ablation` (Stage 3a): Evaluates single-scale 1.0x vs 2-scale crop TTA (1.0x + 0.85x tight zoom)
     on the exact 40 hard Cal v2.4 matches using frozen Pure-CV v7 (`temporal_decoder_v7.npz`).
  2. `build_cache` (Stage 3b): Runs `adaptive_15fps_dr_inject_smart_selective` (plus 2-scale TTA only if
     enabled via `--cache-mode tta2_prob|tta2_emb`) across all 410 Dec10_Data_Pin `split == "train_cal"`
     Gold HD matches, writing isolated, resumable `.npz` caches to:
     `data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug/{match_id}/features.npz`.

Strict guardrails:
  - ZERO access to Dec10_Data_Pin `split == "heldout"` or locked heldout streams.
  - 100% masked video inputs only (`"masked" in uri and "raw.mp4" not in uri`).
  - Temporary MP4s under `/tmp/rm_v8_15fps/` are deleted immediately in `finally:`.
  - NEVER overwrites any existing feature caches or `models/*`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_adaptive_15fps_bursts import (
    evaluate_arrays_on_match,
    select_hard_40_cal_v24,
    summarize_config_results,
)
from rollmetrics.video.adaptive_burst_resampler import (
    FastScaleAugStudentRunner,
    ResampleBurstSpec,
    ResampledBurstScore,
    apply_resampled_bursts_to_arrays,
    assert_masked_video_uri,
    assert_not_locked_heldout,
    compute_laplacian_sharpness,
    identify_resample_bursts,
    interpolate_roi_boxes,
    select_sharpest_indices,
)
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.hand_student import MIN_HAND_SIDE, TILE_BORDER, TILE_SIZE, crop_pad
from rollmetrics.video.hand_student_v2 import (
    EMBED_DIM,
    STUDENT_V2_SIZE,
    HandStudentV2Inference,
)
from rollmetrics.video.temporal_match_decoder import NumpyTemporalEpisodeClassifier

GOLD_PIN_PATH = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
STUDENT_DIR = REPO_ROOT / "data/runtime/models/hand_student_v2_scaleaug"
V7_MODEL_PATH = REPO_ROOT / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv/model/temporal_decoder_v7.npz"
DEFAULT_TMP_DIR = Path("/tmp/rm_v8_15fps")
DEFAULT_OUT_CACHE_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug"
DEFAULT_GOAL_DIR = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal"

SOURCE_CACHE_DIRS: tuple[Path, ...] = (
    REPO_ROOT / "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps",
    REPO_ROOT / "data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps",
    REPO_ROOT / "data/runtime/feature_cache/fx2-heldout-a518b42-scaleaug-6fps",
)

_TL_CLAHE = threading.local()


class _FastGCSMaskedDownloader:
    """Thread-safe streaming GCS downloader using cached gcloud bearer token (10x faster than CLI subprocess)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token: str = ""
        self._token_ts: float = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=30.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=12),
        )

    def _get_token(self, *, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.monotonic()
            if not force_refresh and self._token and (now - self._token_ts) < 2400.0:
                return self._token
            self._token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
            self._token_ts = now
            return self._token

    @contextlib.contextmanager
    def temporary_masked_video(self, gcs_uri_or_path: str | Path, *, tmp_dir: Path, match_id: str) -> Iterator[Path]:
        ref_str = assert_masked_video_uri(gcs_uri_or_path)
        if not ref_str.startswith("gs://"):
            local_p = Path(ref_str)
            if not local_p.is_file():
                raise FileNotFoundError(f"Local masked video missing: {local_p}")
            yield local_p
            return

        bkt, obj = ref_str[5:].split("/", 1)
        url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{quote(obj, safe='')}?alt=media"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(ref_str).name
        if "masked" not in suffix.lower():
            suffix = f"{match_id}_masked.mp4"
        dst = tmp_dir / f"{match_id}_{uuid.uuid4().hex[:8]}_{suffix}"
        try:
            for attempt in range(2):
                tok = self._get_token(force_refresh=(attempt > 0))
                with self._client.stream("GET", url, headers={"Authorization": f"Bearer {tok}"}) as resp:
                    if resp.status_code == 401 and attempt == 0:
                        continue
                    resp.raise_for_status()
                    with dst.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                break
            if not dst.is_file() or dst.stat().st_size == 0:
                raise RuntimeError(f"Downloaded empty masked clip for {match_id}: {ref_str}")
            yield dst
        finally:
            dst.unlink(missing_ok=True)

    def close(self) -> None:
        self._client.close()


_GCS_DL = _FastGCSMaskedDownloader()


def _get_thread_clahe() -> cv2.CLAHE:
    c = getattr(_TL_CLAHE, "clahe", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(3, 3))
        _TL_CLAHE.clahe = c
    return c


def preprocess_raw_crop_threadsafe(raw_bgr: np.ndarray, size: int = STUDENT_V2_SIZE) -> np.ndarray:
    """Bit-exact thread-safe equivalent of `hand_student_v2.preprocess_raw_crop_to_tile`."""
    if raw_bgr is None or raw_bgr.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    side = max(raw_bgr.shape[:2])
    interp = cv2.INTER_CUBIC if side < TILE_SIZE else cv2.INTER_AREA
    tile = cv2.resize(raw_bgr, (TILE_SIZE, TILE_SIZE), interpolation=interp)
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _get_thread_clahe().apply(lab[..., 0])
    tile = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    b = TILE_BORDER
    tile = tile[b:-b, b:-b]
    return cv2.resize(tile, (size, size), interpolation=cv2.INTER_CUBIC)


def tight_center_crop(raw_bgr: np.ndarray, scale: float = 0.85) -> np.ndarray:
    """Extracts a centered `scale` tight zoom crop from a square raw hand crop."""
    h, w = raw_bgr.shape[:2]
    nh = max(8, round(h * float(scale)))
    nw = max(8, round(w * float(scale)))
    y0 = max(0, (h - nh) // 2)
    x0 = max(0, (w - nw) // 2)
    return raw_bgr[y0 : y0 + nh, x0 : x0 + nw]


def decode_burst_raw_15fps_fast(
    cap: cv2.VideoCapture,
    native_fps: float,
    total_frames: int,
    spec: ResampleBurstSpec,
    *,
    cur_pos: int = -1,
    target_fps: float = 15.0,
    pad_before_sec: float = 0.5,
    pad_after_sec: float = 0.5,
    motion_pad_scale: float = 1.15,
    min_side: int = MIN_HAND_SIDE,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float, int]:
    """Seeks `[t0 - 0.5s, t1 + 0.5s]` at 15 fps, extracts raw crops & Laplacian sharpness (skipping non-top-K CLAHE)."""
    win_t0 = max(0.0, float(spec.t0) - float(pad_before_sec))
    win_t1 = max(win_t0, float(spec.t1) + float(pad_after_sec))

    t_dec0 = time.perf_counter()
    fi_start = max(0, round(win_t0 * native_fps))
    fi_end = round(win_t1 * native_fps)
    if total_frames > 0:
        fi_start = min(fi_start, max(0, total_frames - 1))
        fi_end = min(fi_end, max(0, total_frames - 1))

    step = max(1.0, native_fps / float(target_fps))
    wanted_fis: list[int] = []
    k = 0
    while True:
        fi_val = round(fi_start + k * step)
        if fi_val > fi_end:
            break
        if not wanted_fis or fi_val > wanted_fis[-1]:
            wanted_fis.append(fi_val)
        k += 1
    if not wanted_fis and fi_end >= fi_start:
        wanted_fis = [fi_start]

    timestamps: list[float] = []
    raw_crops: list[np.ndarray] = []
    sharpness_vals: list[float] = []
    pos = cur_pos

    if wanted_fis:
        q_times = np.asarray([fi / native_fps for fi in wanted_fis], dtype=np.float64)
        interp_rois = interpolate_roi_boxes(
            q_times,
            spec.roi_boxes_6fps,
            motion_pad_scale=motion_pad_scale,
            min_side=min_side,
        )
        # Forward-grab if next burst is within ~6s ahead of current decode cursor (avoids expensive GOP re-seek)
        if pos < 0 or wanted_fis[0] < pos or (wanted_fis[0] - pos) > 180:
            cap.set(cv2.CAP_PROP_POS_FRAMES, wanted_fis[0])
            pos = wanted_fis[0]
        for idx_w, fi_target in enumerate(wanted_fis):
            while pos < fi_target:
                if not cap.grab():
                    pos = -1
                    break
                pos += 1
            if pos < 0:
                break
            if not cap.grab():
                pos = -1
                break
            pos += 1
            ok, frame_bgr = cap.retrieve()
            if not ok or frame_bgr is None:
                break

            cx, cy, side_f = float(interp_rois[idx_w, 0]), float(interp_rois[idx_w, 1]), float(interp_rois[idx_w, 2])
            side_i = int(max(min_side, round(side_f)))
            raw = crop_pad(frame_bgr, cx, cy, side_i)
            sharp = compute_laplacian_sharpness(raw)
            timestamps.append(float(q_times[idx_w]))
            raw_crops.append(raw)
            sharpness_vals.append(sharp)

    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    return (
        np.asarray(timestamps, dtype=np.float64),
        raw_crops,
        np.asarray(sharpness_vals, dtype=np.float64),
        decode_ms,
        pos,
    )


def load_train_cal_410_rows(gold_pin_path: Path = GOLD_PIN_PATH) -> list[dict[str, Any]]:
    """Loads strictly `split == 'train_cal'` (410 Gold HD matches) and enforces zero heldout access."""
    rows: list[dict[str, Any]] = []
    for line in gold_pin_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("split") or "") != "train_cal":
            continue
        assert_not_locked_heldout(r)
        assert_masked_video_uri(str(r.get("gcs_masked_uri") or ""))
        rows.append(r)
    if len(rows) != 410:
        raise RuntimeError(f"Expected 410 train_cal rows, found {len(rows)}")
    rows.sort(key=lambda r: str(r["match_id"]))
    return rows


def build_source_npz_index(rows: list[dict[str, Any]]) -> dict[str, Path]:
    """Maps each allowed `train_cal` match_id to its read-only 6 fps scaleaug features.npz."""
    idx: dict[str, Path] = {}
    for r in rows:
        assert_not_locked_heldout(r)
        mid = str(r["match_id"])
        hit: Path | None = None
        for cd in SOURCE_CACHE_DIRS:
            matches = list(cd.glob(f"*/{mid}/features.npz"))
            if matches:
                hit = matches[0]
                break
        if hit is None:
            raise FileNotFoundError(f"Could not find source 6fps features.npz for {mid}")
        idx[mid] = hit
    return idx


def _build_burst_score(
    *,
    pv: np.ndarray,
    ps: np.ndarray,
    b_emb: np.ndarray,
    aw: np.ndarray,
    fpv: np.ndarray,
    fps: np.ndarray,
    femb: np.ndarray,
    sel_idxs: list[int],
    sharpness: np.ndarray,
    baseline_sharpness: float,
    decode_ms: float,
    inf_ms: float,
    mode: str,
) -> ResampledBurstScore:
    all_sharp = float(np.mean(sharpness)) if len(sharpness) else 0.0
    sel_sharp = float(np.mean(sharpness[sel_idxs])) if sel_idxs else 0.0
    denom = baseline_sharpness if baseline_sharpness > 1e-6 else all_sharp
    gain = float(sel_sharp / denom) if denom > 1e-6 else 1.0
    pv32 = np.asarray(pv, dtype=np.float32)
    ps32 = np.asarray(ps, dtype=np.float32)
    return ResampledBurstScore(
        p_points=float(ps32[0]),
        p_2=float(pv32[0]),
        p_3=float(pv32[1]),
        p_4=float(pv32[2]),
        p_unusable=float(ps32[4]),
        ps=ps32,
        pv=pv32,
        burst_embedding=np.asarray(b_emb, dtype=np.float32),
        attn_weights=np.asarray(aw, dtype=np.float32),
        frame_pv=np.asarray(fpv, dtype=np.float32),
        frame_ps=np.asarray(fps, dtype=np.float32),
        frame_emb=np.asarray(femb, dtype=np.float32),
        selected_indices=list(sel_idxs),
        selected_sharpness_mean=sel_sharp,
        all_sharpness_mean=all_sharp,
        sharpness_gain_ratio=gain,
        decode_ms=float(decode_ms),
        inference_ms=float(inf_ms),
        mode=mode,
    )


def decode_and_score_match_smart_selective(
    row: dict[str, Any],
    source_npz: Path,
    student: FastScaleAugStudentRunner,
    mps_lock: threading.Lock,
    *,
    tmp_dir: Path,
    top_k: int = 5,
    tta_scale: float = 0.85,
    compute_tta: bool = True,
) -> dict[str, Any]:
    """Downloads masked MP4, decodes smart-selective 15 fps bursts, and scores top-K core frames."""
    assert_not_locked_heldout(row)
    mid = str(row["match_id"])
    gcs_uri = assert_masked_video_uri(str(row["gcs_masked_uri"]))
    is_720p = int(row.get("resolution_height", 1080)) <= 720

    t_m0 = time.perf_counter()
    bf = BoutFeatures.load(source_npz)
    specs_smart = identify_resample_bursts(
        bf.arrays, min_conf=0.05, mode="smart_selective", is_720p=is_720p
    )
    selected_specs = [s for s in specs_smart if s.selected]

    t_6fps = bf.arrays["t"]
    r_frame = bf.arrays["r_frame"]

    decoded_items: list[dict[str, Any]] = []
    match_full_15fps_frames = 0
    total_decoded_frames = 0
    total_decode_ms = 0.0
    dl_sec = 0.0

    if selected_specs:
        t_dl0 = time.perf_counter()
        with _GCS_DL.temporary_masked_video(gcs_uri, tmp_dir=tmp_dir, match_id=mid) as local_mp4:
            dl_sec = time.perf_counter() - t_dl0
            cap = cv2.VideoCapture(str(local_mp4))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open masked video for {mid}: {local_mp4}")
            try:
                n_tot_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                nat_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                if not math.isfinite(nat_fps) or nat_fps <= 0.0:
                    nat_fps = 30.0
                match_full_15fps_frames = round(n_tot_vid * (15.0 / max(1.0, nat_fps)))
                cur_pos = -1

                for spec in selected_specs:
                    ts_b, raw_crops, sharp_b, dec_ms, cur_pos = decode_burst_raw_15fps_fast(
                        cap, nat_fps, n_tot_vid, spec, cur_pos=cur_pos
                    )
                    if len(raw_crops) == 0:
                        continue
                    total_decoded_frames += len(raw_crops)
                    total_decode_ms += dec_ms

                    t_r_orig = t_6fps[r_frame[spec.r_idxs]]
                    near_6 = sorted({int(np.argmin(np.abs(ts_b - float(tr)))) for tr in t_r_orig})
                    sharp_6 = float(np.mean(sharp_b[near_6]))

                    core_mask = (ts_b >= spec.t0 - 0.15) & (ts_b <= spec.t1 + 0.15)
                    sel_idxs = select_sharpest_indices(sharp_b, top_k=top_k, in_core_mask=core_mask)
                    if not sel_idxs:
                        continue

                    tiles_1x = [preprocess_raw_crop_threadsafe(raw_crops[i], size=STUDENT_V2_SIZE) for i in sel_idxs]
                    tiles_tight = (
                        [
                            preprocess_raw_crop_threadsafe(
                                tight_center_crop(raw_crops[i], scale=tta_scale), size=STUDENT_V2_SIZE
                            )
                            for i in sel_idxs
                        ]
                        if compute_tta
                        else []
                    )
                    decoded_items.append({
                        "spec": spec,
                        "timestamps": ts_b,
                        "sharpness": sharp_b,
                        "sharp_6fps": sharp_6,
                        "sel_idxs": sel_idxs,
                        "tiles_1x": tiles_1x,
                        "tiles_tight": tiles_tight,
                        "decode_ms": dec_ms,
                    })
            finally:
                cap.release()
    else:
        if len(t_6fps) >= 2:
            match_full_15fps_frames = round((float(t_6fps[-1]) - float(t_6fps[0])) * 15.0)

    updates_1x: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
    updates_tta_prob: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
    updates_tta_emb: list[tuple[ResampleBurstSpec, ResampledBurstScore]] = []
    burst_timestamps_list: list[np.ndarray] = []

    inf_1x_ms = 0.0
    inf_tta_ms = 0.0
    n_tiles_1x = sum(len(it["tiles_1x"]) for it in decoded_items)

    if decoded_items:
        flat_1x = [tile for it in decoded_items for tile in it["tiles_1x"]]
        flat_tight = [tile for it in decoded_items for tile in it["tiles_tight"]] if compute_tta else []

        with mps_lock:
            t_i0 = time.perf_counter()
            fpv_1x, fps_1x, femb_1x, _ = student.encode_tiles(flat_1x, batch_size=64)
            b_cnt = len(decoded_items)
            max_k = max(len(it["sel_idxs"]) for it in decoded_items)
            z1 = np.zeros((b_cnt, max_k, EMBED_DIM), dtype=np.float32)
            m_seq = np.zeros((b_cnt, max_k), dtype=np.float32)
            off = 0
            slices: list[tuple[int, int]] = []
            for bi, it in enumerate(decoded_items):
                k_i = len(it["sel_idxs"])
                slices.append((off, off + k_i))
                z1[bi, :k_i] = femb_1x[off : off + k_i]
                m_seq[bi, :k_i] = 1.0
                off += k_i
            pv1_b, ps1_b, emb1_b, aw1_b = student.pool_embeddings_batch(z1, m_seq)
            inf_1x_ms = (time.perf_counter() - t_i0) * 1000.0

            if compute_tta and flat_tight:
                t_i1 = time.perf_counter()
                fpv_t, fps_t, femb_t, _ = student.encode_tiles(flat_tight, batch_size=64)
                z2 = np.zeros((b_cnt, max_k, EMBED_DIM), dtype=np.float32)
                for bi, (s0, s1) in enumerate(slices):
                    k_i = s1 - s0
                    z2[bi, :k_i] = femb_t[s0:s1]
                pv2_b, ps2_b, emb2_b, aw2_b = student.pool_embeddings_batch(z2, m_seq)
                z_avg = 0.5 * (z1 + z2)
                pv_e_b, ps_e_b, emb_e_b, aw_e_b = student.pool_embeddings_batch(z_avg, m_seq)
                inf_tta_ms = inf_1x_ms + (time.perf_counter() - t_i1) * 1000.0

        for bi, it in enumerate(decoded_items):
            s0, s1 = slices[bi]
            k_i = s1 - s0
            spec = it["spec"]
            sel_idxs = it["sel_idxs"]
            sharpness = it["sharpness"]
            sharp_6 = it["sharp_6fps"]
            dec_ms = it["decode_ms"]
            burst_timestamps_list.append(it["timestamps"])

            sc1 = _build_burst_score(
                pv=pv1_b[bi],
                ps=ps1_b[bi],
                b_emb=emb1_b[bi],
                aw=aw1_b[bi, :k_i],
                fpv=fpv_1x[s0:s1],
                fps=fps_1x[s0:s1],
                femb=femb_1x[s0:s1],
                sel_idxs=sel_idxs,
                sharpness=sharpness,
                baseline_sharpness=sharp_6,
                decode_ms=dec_ms,
                inf_ms=inf_1x_ms / max(1, b_cnt),
                mode="topk_sharp_1x",
            )
            updates_1x.append((spec, sc1))

            if compute_tta and flat_tight:
                sc_tp = _build_burst_score(
                    pv=0.5 * (pv1_b[bi] + pv2_b[bi]),
                    ps=0.5 * (ps1_b[bi] + ps2_b[bi]),
                    b_emb=0.5 * (emb1_b[bi] + emb2_b[bi]),
                    aw=0.5 * (aw1_b[bi, :k_i] + aw2_b[bi, :k_i]),
                    fpv=0.5 * (fpv_1x[s0:s1] + fpv_t[s0:s1]),
                    fps=0.5 * (fps_1x[s0:s1] + fps_t[s0:s1]),
                    femb=0.5 * (femb_1x[s0:s1] + femb_t[s0:s1]),
                    sel_idxs=sel_idxs,
                    sharpness=sharpness,
                    baseline_sharpness=sharp_6,
                    decode_ms=dec_ms,
                    inf_ms=inf_tta_ms / max(1, b_cnt),
                    mode="topk_sharp_tta2_prob",
                )
                sc_te = _build_burst_score(
                    pv=0.5 * (pv_e_b[bi] + 0.5 * (pv1_b[bi] + pv2_b[bi])),
                    ps=0.5 * (ps_e_b[bi] + 0.5 * (ps1_b[bi] + ps2_b[bi])),
                    b_emb=emb_e_b[bi],
                    aw=aw_e_b[bi, :k_i],
                    fpv=0.5 * (fpv_1x[s0:s1] + fpv_t[s0:s1]),
                    fps=0.5 * (fps_1x[s0:s1] + fps_t[s0:s1]),
                    femb=0.5 * (femb_1x[s0:s1] + femb_t[s0:s1]),
                    sel_idxs=sel_idxs,
                    sharpness=sharpness,
                    baseline_sharpness=sharp_6,
                    decode_ms=dec_ms,
                    inf_ms=inf_tta_ms / max(1, b_cnt),
                    mode="topk_sharp_tta2_emb",
                )
                updates_tta_prob.append((spec, sc_tp))
                updates_tta_emb.append((spec, sc_te))

    arr_1x = apply_resampled_bursts_to_arrays(
        bf.arrays, updates_1x, inject_as_dr=True, burst_timestamps=burst_timestamps_list
    )
    arr_tta_prob = (
        apply_resampled_bursts_to_arrays(
            bf.arrays, updates_tta_prob, inject_as_dr=True, burst_timestamps=burst_timestamps_list
        )
        if compute_tta
        else None
    )
    arr_tta_emb = (
        apply_resampled_bursts_to_arrays(
            bf.arrays, updates_tta_emb, inject_as_dr=True, burst_timestamps=burst_timestamps_list
        )
        if compute_tta
        else None
    )

    sharp_6_list = [it["sharp_6fps"] for it in decoded_items]
    sharp_15_list = [sc.selected_sharpness_mean for _, sc in updates_1x]

    return {
        "match_id": mid,
        "bf": bf,
        "arr_1x": arr_1x,
        "arr_tta_prob": arr_tta_prob,
        "arr_tta_emb": arr_tta_emb,
        "telemetry": {
            "match_id": mid,
            "n_bursts_total": len(specs_smart),
            "n_bursts_selected": len(selected_specs),
            "n_bursts_decoded": len(decoded_items),
            "n_frames_decoded": total_decoded_frames,
            "full_15fps_frames": match_full_15fps_frames,
            "n_tiles_1x": n_tiles_1x,
            "download_sec": round(dl_sec, 3),
            "decode_ms": round(total_decode_ms, 2),
            "inf_1x_ms": round(inf_1x_ms, 2),
            "inf_tta_ms": round(inf_tta_ms, 2),
            "wall_sec": round(time.perf_counter() - t_m0, 3),
            "sharp_6fps_sum": round(float(sum(sharp_6_list)), 3),
            "sharp_15fps_core_sum": round(float(sum(sharp_15_list)), 3),
            "sharp_burst_count": len(sharp_6_list),
            "p_unusable_6fps_sum": round(float(sum(s.baseline_p_unusable for s, _ in updates_1x)), 5),
            "p_unusable_15fps_1x_sum": round(float(sum(sc.p_unusable for _, sc in updates_1x)), 5),
            "p_unusable_15fps_tta_sum": (
                round(float(sum(sc.p_unusable for _, sc in updates_tta_prob)), 5) if updates_tta_prob else 0.0
            ),
        },
    }


def cleanup_tmp_dir(tmp_dir: Path) -> int:
    """Removes any leftover temp files under `tmp_dir` and returns count of remaining files."""
    if not tmp_dir.exists():
        return 0
    for p in list(tmp_dir.iterdir()):
        if p.is_file():
            p.unlink(missing_ok=True)
    rem = [p for p in tmp_dir.iterdir() if p.is_file()]
    if not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()
    return len(rem)


def run_tta_ablation(args: argparse.Namespace) -> int:
    """Stage 3a: Compare 1.0x single-scale vs 2-scale crop TTA (1.0x + 0.85x) on 40 hard Cal v2.4 matches."""
    t_all = time.perf_counter()
    selected_rows = select_hard_40_cal_v24(args.gold_pin)
    src_index = build_source_npz_index(selected_rows)

    student = FastScaleAugStudentRunner(args.student_dir, device=args.device)
    cpu_onnx = HandStudentV2Inference(args.student_dir, device="cpu")
    v7_clf = NumpyTemporalEpisodeClassifier.load(args.v7_model)
    print(
        f"[stage3a] 40 hard Cal v2.4 matches | student={student.backend} | workers={args.workers} (threadsafe-clahe) | tta_scale={args.tta_scale}",
        flush=True,
    )

    dummy_tiles = [np.full((224, 224, 3), 120, dtype=np.uint8) for _ in range(10)]
    _ = cpu_onnx.encode_tiles(dummy_tiles[:2], batch_size=2)
    tc0 = time.perf_counter()
    _ = cpu_onnx.encode_tiles(dummy_tiles, batch_size=10)
    cpu_ms_per_tile = ((time.perf_counter() - tc0) * 1000.0) / 10.0

    mps_lock = threading.Lock()
    configs = (
        "baseline_6fps_r_only",
        "ref_existing_a518b42_r_plus_dr",
        "adaptive_15fps_1x",
        "adaptive_15fps_tta2_prob",
        "adaptive_15fps_tta2_emb",
    )
    per_cfg: dict[str, list[dict[str, Any]]] = {c: [] for c in configs}
    telemetries: list[dict[str, Any]] = []
    done_cnt = 0
    print_lock = threading.Lock()

    def _worker(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
        mid = str(row["match_id"])
        res = decode_and_score_match_smart_selective(
            row,
            src_index[mid],
            student,
            mps_lock,
            tmp_dir=args.tmp_dir,
            top_k=args.top_k,
            tta_scale=args.tta_scale,
            compute_tta=True,
        )
        bf = res["bf"]
        arr_6_only = {k: v for k, v in bf.arrays.items() if not k.startswith("dr_")}
        evals = {
            "baseline_6fps_r_only": evaluate_arrays_on_match(row, bf, arr_6_only, v7_clf),
            "ref_existing_a518b42_r_plus_dr": evaluate_arrays_on_match(row, bf, bf.arrays, v7_clf),
            "adaptive_15fps_1x": evaluate_arrays_on_match(row, bf, res["arr_1x"], v7_clf),
            "adaptive_15fps_tta2_prob": evaluate_arrays_on_match(row, bf, res["arr_tta_prob"], v7_clf),
            "adaptive_15fps_tta2_emb": evaluate_arrays_on_match(row, bf, res["arr_tta_emb"], v7_clf),
        }
        return row, evals, res["telemetry"]

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_worker, r) for r in selected_rows]
            for fut in concurrent.futures.as_completed(futs):
                row, evals, tel = fut.result()
                telemetries.append(tel)
                for c in configs:
                    per_cfg[c].append(evals[c])
                with print_lock:
                    done_cnt += 1
                    print(
                        f"[{done_cnt:2d}/40] {row['match_id']} ({row['_hard_slice']}) "
                        f"6fps={evals['baseline_6fps_r_only']['err_best']:.1f} "
                        f"1x={evals['adaptive_15fps_1x']['err_best']:.1f} "
                        f"tta_prob={evals['adaptive_15fps_tta2_prob']['err_best']:.1f} "
                        f"tta_emb={evals['adaptive_15fps_tta2_emb']['err_best']:.1f} "
                        f"(dec={tel['decode_ms']:.0f}ms 1x={tel['inf_1x_ms']:.0f}ms tta={tel['inf_tta_ms']:.0f}ms)",
                        flush=True,
                    )
    finally:
        rem = cleanup_tmp_dir(args.tmp_dir)
        assert rem == 0, f"Temp dir {args.tmp_dir} not empty: {rem} files left"

    summaries = {c: summarize_config_results(per_cfg[c]) for c in configs}
    n_m = len(telemetries)
    tot_b = sum(t["sharp_burst_count"] for t in telemetries)
    s6_mean = sum(t["sharp_6fps_sum"] for t in telemetries) / max(1, tot_b)
    s15_mean = sum(t["sharp_15fps_core_sum"] for t in telemetries) / max(1, tot_b)
    dec_ms_m = sum(t["decode_ms"] for t in telemetries) / max(1, n_m)
    inf_1x_ms_m = sum(t["inf_1x_ms"] for t in telemetries) / max(1, n_m)
    inf_tta_ms_m = sum(t["inf_tta_ms"] for t in telemetries) / max(1, n_m)
    tiles_1x_m = sum(t["n_tiles_1x"] for t in telemetries) / max(1, n_m)
    decoded_frac_pct = 100.0 * sum(t["n_frames_decoded"] for t in telemetries) / max(
        1, sum(t["full_15fps_frames"] for t in telemetries)
    )

    m1x = summaries["adaptive_15fps_1x"]["v7_mae"]
    mtp = summaries["adaptive_15fps_tta2_prob"]["v7_mae"]
    mte = summaries["adaptive_15fps_tta2_emb"]["v7_mae"]
    best_tta_name = "adaptive_15fps_tta2_prob" if mtp <= mte else "adaptive_15fps_tta2_emb"
    best_tta_mae = min(mtp, mte)
    extra_mps_ms = inf_tta_ms_m - inf_1x_ms_m
    keep_tta = (best_tta_mae < m1x) and (best_tta_mae < 1.9250) and (extra_mps_ms <= 2000.0)
    chosen_mode = ("tta2_prob" if best_tta_name == "adaptive_15fps_tta2_prob" else "tta2_emb") if keep_tta else "1x"

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "n_matches": n_m,
        "heldout_overlap": 0,
        "all_masked_uris": True,
        "tta_scale": args.tta_scale,
        "wall_time_sec": round(time.perf_counter() - t_all, 1),
        "sharpness_6fps_mean": round(s6_mean, 2),
        "sharpness_15fps_core_mean": round(s15_mean, 2),
        "sharpness_lift_pct": round(100.0 * (s15_mean - s6_mean) / max(1e-6, s6_mean), 2),
        "decoded_frac_vs_full_15fps_pct": round(decoded_frac_pct, 2),
        "latency_per_match": {
            "decode_ms": round(dec_ms_m, 1),
            "inf_1x_mps_ms": round(inf_1x_ms_m, 1),
            "inf_tta2_mps_ms": round(inf_tta_ms_m, 1),
            "extra_tta_mps_ms": round(extra_mps_ms, 1),
            "total_1x_mps_sec": round((dec_ms_m + inf_1x_ms_m) / 1000.0, 3),
            "total_tta2_mps_sec": round((dec_ms_m + inf_tta_ms_m) / 1000.0, 3),
            "total_1x_cpu_onnx_sec": round((dec_ms_m + tiles_1x_m * cpu_ms_per_tile) / 1000.0, 3),
            "total_tta2_cpu_onnx_sec": round((dec_ms_m + 2.0 * tiles_1x_m * cpu_ms_per_tile) / 1000.0, 3),
        },
        "configs": summaries,
        "decision": {
            "keep_tta": keep_tta,
            "chosen_cache_mode": chosen_mode,
            "mae_1x": m1x,
            "mae_tta2_prob": mtp,
            "mae_tta2_emb": mte,
            "best_tta_name": best_tta_name,
            "best_tta_delta_vs_1x": round(best_tta_mae - m1x, 4),
        },
    }

    args.goal_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.goal_dir / "stage3a_tta_ablation.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Stage 3a Multi-Scale Crop TTA Ablation (40 Hard Cal v2.4 Matches) ===", flush=True)
    for c in configs:
        s = summaries[c]
        a3 = s["finger_val_by_class"]["+3"]["acc"]
        a3_s = f"{100.0*a3:.1f}%" if a3 is not None else "n/a"
        print(
            f"  {c:34s} | MAE={s['v7_mae']:.4f} (720k={s['v7_mae_720p_kids']:.4f} 10+={s['v7_mae_high_10p']:.4f}) "
            f"| Ex={s['v7_exact_pct']:.1f}% <=2={s['v7_le2_pct']:.1f}% | AUC={s['auc_mean']:.4f} "
            f"| Finger={100.0*s['finger_val_overall_acc']:.1f}% +3Pass={a3_s}",
            flush=True,
        )
    print(
        f"  Latency/match: decode={dec_ms_m:.0f}ms, 1x_mps={inf_1x_ms_m:.0f}ms, tta2_mps={inf_tta_ms_m:.0f}ms "
        f"(+{extra_mps_ms:.0f}ms) | Sharpness: {s6_mean:.1f} -> {s15_mean:.1f} ({report['sharpness_lift_pct']:+.1f}%)",
        flush=True,
    )
    print(f"  DECISION: keep_tta={keep_tta} -> chosen_cache_mode={chosen_mode} (wrote {out_json})", flush=True)
    return 0


def run_build_cache(args: argparse.Namespace) -> int:
    """Stage 3b: Build isolated 15 fps burst-injected feature cache for all 410 train_cal Gold HD matches."""
    t_all = time.perf_counter()
    rows_410 = load_train_cal_410_rows(args.gold_pin)
    src_index = build_source_npz_index(rows_410)
    out_dir: Path = args.out_cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tel_path = out_dir / "build_telemetry.jsonl"
    existing_tel: dict[str, dict[str, Any]] = {}
    if tel_path.is_file():
        for line in tel_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                existing_tel[str(d["match_id"])] = d

    pending_rows: list[dict[str, Any]] = []
    skipped = 0
    for r in rows_410:
        mid = str(r["match_id"])
        dst_npz = out_dir / mid / "features.npz"
        if dst_npz.is_file() and dst_npz.stat().st_size > 1024 and not args.force:
            skipped += 1
        else:
            pending_rows.append(r)

    use_tta_mode = str(args.cache_mode)
    compute_tta = use_tta_mode in ("tta2_prob", "tta2_emb")
    print(
        f"[stage3b] train_cal=410 | pending={len(pending_rows)} | already_cached={skipped} "
        f"| mode={use_tta_mode} | workers={args.workers} (threadsafe-clahe) | out={out_dir}",
        flush=True,
    )

    student = FastScaleAugStudentRunner(args.student_dir, device=args.device) if pending_rows else None
    v7_clf = NumpyTemporalEpisodeClassifier.load(args.v7_model)
    mps_lock = threading.Lock()
    io_lock = threading.Lock()
    done_cnt = skipped

    def _process_one(row: dict[str, Any]) -> dict[str, Any]:
        assert student is not None
        mid = str(row["match_id"])
        res = decode_and_score_match_smart_selective(
            row,
            src_index[mid],
            student,
            mps_lock,
            tmp_dir=args.tmp_dir,
            top_k=args.top_k,
            tta_scale=args.tta_scale,
            compute_tta=compute_tta,
        )
        bf_src: BoutFeatures = res["bf"]
        if use_tta_mode == "tta2_prob":
            arr_new = res["arr_tta_prob"]
        elif use_tta_mode == "tta2_emb":
            arr_new = res["arr_tta_emb"]
        else:
            arr_new = res["arr_1x"]

        meta_new = dict(bf_src.meta)
        meta_new["adaptive_15fps_v8"] = {
            "policy": "smart_selective",
            "mode": use_tta_mode,
            "top_k": int(args.top_k),
            "tta_scale": float(args.tta_scale) if compute_tta else 1.0,
            "inject_as_dr": True,
            "source_cache": src_index[mid].parent.parent.parent.name,
        }
        bf_new = BoutFeatures(arrays=arr_new, meta=meta_new)

        dst_dir = out_dir / mid
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_npz = dst_dir / "features.npz"
        tmp_npz = dst_dir / f".features.{os.getpid()}.{threading.get_ident()}.tmp"
        data_bytes = bf_new.to_bytes()
        tmp_npz.write_bytes(data_bytes)
        tmp_npz.replace(dst_npz)

        row_eval_in = dict(row)
        row_eval_in["_hard_slice"] = "train_cal"
        ev_6 = evaluate_arrays_on_match(
            row_eval_in, bf_src, {k: v for k, v in bf_src.arrays.items() if not k.startswith("dr_")}, v7_clf
        )
        ev_ref = evaluate_arrays_on_match(row_eval_in, bf_src, bf_src.arrays, v7_clf)
        ev_15 = evaluate_arrays_on_match(row_eval_in, bf_src, arr_new, v7_clf)

        tel = dict(res["telemetry"])
        tel["npz_bytes"] = len(data_bytes)
        tel["cache_mode"] = use_tta_mode
        tel["v7_err_6fps_r_only"] = ev_6["err_best"]
        tel["v7_err_ref_6fps_dr"] = ev_ref["err_best"]
        tel["v7_err_15fps_v8"] = ev_15["err_best"]
        tel["val_records_6fps_r_only"] = ev_6["val_records"]
        tel["val_records_ref_6fps_dr"] = ev_ref["val_records"]
        tel["val_records_15fps_v8"] = ev_15["val_records"]
        return tel

    try:
        if pending_rows:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = [pool.submit(_process_one, r) for r in pending_rows]
                for fut in concurrent.futures.as_completed(futs):
                    tel = fut.result()
                    with io_lock:
                        done_cnt += 1
                        existing_tel[str(tel["match_id"])] = tel
                        with tel_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(tel) + "\n")
                        if done_cnt % 10 == 0 or done_cnt == 410 or done_cnt <= 5:
                            elap = time.perf_counter() - t_all
                            done_now = done_cnt - skipped
                            rate = elap / max(1, done_now)
                            eta = rate * max(0, 410 - done_cnt)
                            print(
                                f"[stage3b {done_cnt:3d}/410] {tel['match_id']} "
                                f"bursts={tel['n_bursts_decoded']}/{tel['n_bursts_total']} "
                                f"wall={tel['wall_sec']:.1f}s (avg={rate:.2f}s/match, ETA={eta/60.0:.1f}m)",
                                flush=True,
                            )
    finally:
        rem = cleanup_tmp_dir(args.tmp_dir)
        assert rem == 0, f"Temp dir {args.tmp_dir} not empty after build: {rem} files left"

    # Strict 410/410 verification
    valid_cnt = 0
    total_bytes = 0
    for r in rows_410:
        mid = str(r["match_id"])
        p = out_dir / mid / "features.npz"
        if not p.is_file():
            raise RuntimeError(f"Missing built features.npz for {mid}")
        with np.load(str(p), allow_pickle=False) as z:
            assert "t" in z.files and "r_ps" in z.files and "meta_json" in z.files, f"Corrupt npz for {mid}"
        valid_cnt += 1
        total_bytes += p.stat().st_size

    assert valid_cnt == 410, f"Expected 410 valid .npz files, got {valid_cnt}"
    assert not args.tmp_dir.exists() or not any(args.tmp_dir.iterdir()), f"{args.tmp_dir} is not empty!"

    tels = [existing_tel[str(r["match_id"])] for r in rows_410 if str(r["match_id"]) in existing_tel]
    tot_b = sum(t["sharp_burst_count"] for t in tels)
    s6_mean = sum(t["sharp_6fps_sum"] for t in tels) / max(1, tot_b)
    s15_mean = sum(t["sharp_15fps_core_sum"] for t in tels) / max(1, tot_b)
    decoded_frac_pct = 100.0 * sum(t["n_frames_decoded"] for t in tels) / max(
        1, sum(t["full_15fps_frames"] for t in tels)
    )

    def _finger_stats(key: str) -> dict[str, Any]:
        pairs = [pair for t in tels for pair in (t.get(key) or [])]
        out: dict[str, Any] = {
            "n": len(pairs),
            "acc": round(sum(1 for g, p in pairs if g == p) / max(1, len(pairs)), 4),
        }
        for c in (2, 3, 4):
            sub = [(g, p) for g, p in pairs if g == c]
            out[f"+{c}_n"] = len(sub)
            out[f"+{c}_acc"] = round(sum(1 for g, p in sub if g == p) / max(1, len(sub)), 4) if sub else None
        return out

    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "cache_dir": str(out_dir.resolve().relative_to(REPO_ROOT)),
        "cache_mode": use_tta_mode,
        "valid_npz_count": valid_cnt,
        "total_size_mb": round(total_bytes / (1024 * 1024), 1),
        "heldout_overlap": 0,
        "tmp_dir_clean": True,
        "build_wall_sec": round(time.perf_counter() - t_all, 1),
        "matches_with_telemetry": len(tels),
        "bursts_selected_per_match": round(sum(t["n_bursts_selected"] for t in tels) / max(1, len(tels)), 2),
        "bursts_total_per_match": round(sum(t["n_bursts_total"] for t in tels) / max(1, len(tels)), 2),
        "decoded_frames_per_match": round(sum(t["n_frames_decoded"] for t in tels) / max(1, len(tels)), 1),
        "decoded_frac_vs_full_15fps_pct": round(decoded_frac_pct, 2),
        "decode_ms_per_match": round(sum(t["decode_ms"] for t in tels) / max(1, len(tels)), 1),
        "inf_ms_per_match": round(
            sum(t["inf_tta_ms" if compute_tta else "inf_1x_ms"] for t in tels) / max(1, len(tels)), 1
        ),
        "sharpness_6fps_mean": round(s6_mean, 2),
        "sharpness_15fps_core_mean": round(s15_mean, 2),
        "sharpness_lift_pct": round(100.0 * (s15_mean - s6_mean) / max(1e-6, s6_mean), 2),
        "frozen_v7_mae_6fps_r_only": round(float(np.mean([t["v7_err_6fps_r_only"] for t in tels])), 4) if tels else None,
        "frozen_v7_mae_ref_6fps_dr": round(float(np.mean([t["v7_err_ref_6fps_dr"] for t in tels])), 4) if tels else None,
        "frozen_v7_mae_15fps_v8": round(float(np.mean([t["v7_err_15fps_v8"] for t in tels])), 4) if tels else None,
        "finger_acc_6fps_r_only": _finger_stats("val_records_6fps_r_only"),
        "finger_acc_ref_6fps_dr": _finger_stats("val_records_ref_6fps_dr"),
        "finger_acc_15fps_v8": _finger_stats("val_records_15fps_v8"),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.goal_dir.mkdir(parents=True, exist_ok=True)
    (args.goal_dir / "stage3b_cache_build_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[stage3b] COMPLETE: 410/410 valid .npz ({summary['total_size_mb']} MB) in {summary['build_wall_sec']}s", flush=True)
    print(
        f"[stage3b] Sharpness: {s6_mean:.1f} -> {s15_mean:.1f} ({summary['sharpness_lift_pct']:+.1f}%) | "
        f"Decoded: {decoded_frac_pct:.1f}% of 15fps | "
        f"Frozen v7 MAE: 6fps_r={summary['frozen_v7_mae_6fps_r_only']} -> 15fps_v8={summary['frozen_v7_mae_15fps_v8']} "
        f"(ref_gpu_dr={summary['frozen_v7_mae_ref_6fps_dr']})",
        flush=True,
    )
    f6 = summary["finger_acc_6fps_r_only"]
    f15 = summary["finger_acc_15fps_v8"]
    print(
        f"[stage3b] Finger Acc: {100*f6['acc']:.1f}% -> {100*f15['acc']:.1f}% | "
        f"+3 Pass Acc: {100*f6['+3_acc']:.1f}% -> {100*f15['+3_acc']:.1f}% ({(f15['+3_acc']-f6['+3_acc'])*100:+.2f} pp)",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-CV v8 15 fps Burst TTA Ablation & 410-Match Cache Builder")
    ap.add_argument("--mode", required=True, choices=("tta_ablation", "build_cache"))
    ap.add_argument("--gold-pin", type=Path, default=GOLD_PIN_PATH)
    ap.add_argument("--student-dir", type=Path, default=STUDENT_DIR)
    ap.add_argument("--v7-model", type=Path, default=V7_MODEL_PATH)
    ap.add_argument("--out-cache-dir", type=Path, default=DEFAULT_OUT_CACHE_DIR)
    ap.add_argument("--goal-dir", type=Path, default=DEFAULT_GOAL_DIR)
    ap.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    ap.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda:0"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--tta-scale", type=float, default=0.85)
    ap.add_argument("--cache-mode", default="1x", choices=("1x", "tta2_prob", "tta2_emb"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.mode == "tta_ablation":
        return run_tta_ablation(args)
    return run_build_cache(args)


if __name__ == "__main__":
    raise SystemExit(main())
