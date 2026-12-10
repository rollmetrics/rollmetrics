#!/usr/bin/env python3
"""Parallel Cloud Run L4 GPU rescore worker for `fx2-wide-prox-raise-6fps` -> `hand_student_v2`.

Streams source `features.npz` files from GCS via GCP-internal HTTP, decodes `r_crop_jpeg` and
`dr_crop_jpeg` with thread-local CLAHE preprocessing matching `preprocess_raw_crop_to_tile`,
runs `hand_student_v2` (`student_v2_emb.onnx` + `student_v2_burst.onnx`) on CUDA L4 GPU, and
uploads both:
  1. Compact compressed overlay `.npz` to
     `gs://rollmetrics-ibjjf-vault/feature_cache/fx2_student_v2_overlay/{hudmask_v1,hudmask_v2}/<match_id>.npz`
  2. Stripped materialized `features.npz` (`FAST_NPZ_KEYS`, zero raw JPEG or polygon blobs,
     `multiframe` attention-pooled `r_pv`/`r_ps`/`r_emb`/`dr_pv`/`dr_ps`/`dr_emb`) to
     `gs://rollmetrics-ibjjf-vault/feature_cache/fx2-student-v2-6fps/{hudmask_v1,hudmask_v2}/<match_id>/features.npz`

Strictly rejects any `heldout` manifest path or row and any `< 720p` bout.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rescore_fx2_with_student_v2 import (
    FAST_NPZ_KEYS,
    group_raise_episodes,
    pool_episode_windows,
)
from rollmetrics.video.hand_student import TILE_BORDER, TILE_SIZE
from rollmetrics.video.hand_student_v2 import (
    EMBED_DIM,
    STUDENT_V2_SIZE,
    HandStudentV2Inference,
)

DEFAULT_DATASETS: tuple[Path, ...] = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/dataset_matside_1075.jsonl",
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1/dataset_train_gcs_hd_v1.jsonl",
)
DEFAULT_GCS_SRC_PREFIX = "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-wide-prox-raise-6fps"
DEFAULT_GCS_OVERLAY_PREFIX = "gs://rollmetrics-ibjjf-vault/feature_cache/fx2_student_v2_overlay"
DEFAULT_GCS_MATERIALIZE_PREFIX = "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-student-v2-6fps"
DEFAULT_MODEL_DIR = Path("/tmp/rescore_v2/model")

ALLOWED_SPLITS: frozenset[str] = frozenset({"calibration", "train", "train_unlabeled"})
FORBIDDEN_SPLITS: frozenset[str] = frozenset({"heldout", "test", "eval_heldout"})
DEFAULT_MIN_HEIGHT: int = 720

STRIPPED_BLOB_KEYS: frozenset[str] = frozenset({
    "r_crop_jpeg",
    "r_crop_off",
    "dr_crop_jpeg",
    "dr_crop_off",
    "det_poly_xy",
    "det_poly_off",
    "ath_poly_xy",
    "ath_poly_off",
})

OVERLAY_KEYS: tuple[str, ...] = (
    "r_pv",
    "r_ps",
    "r_emb",
    "r_pv_frame",
    "r_ps_frame",
    "r_emb_frame",
    "r_attn_logit",
    "dr_pv",
    "dr_ps",
    "dr_emb",
    "dr_pv_frame",
    "dr_ps_frame",
    "dr_emb_frame",
    "dr_attn_logit",
)

_THREAD_LOCAL = threading.local()


@dataclass(frozen=True)
class TargetBout:
    """Normalized non-heldout HD bout descriptor for sharded GCS rescoring."""

    match_id: str
    split: str
    mask_version: str
    candidate_mvs: tuple[str, ...]
    source: str


@dataclass
class PreparedBout:
    """In-memory decoded hand tiles and stripped fast-cache arrays for one bout."""

    fast_arrays: dict[str, np.ndarray]
    tiles: list[np.ndarray]
    r_valid_idx: list[int]
    dr_valid_idx: list[int]
    n_r: int
    n_dr: int
    r_times: np.ndarray
    r_arm: np.ndarray
    dr_t: np.ndarray
    dr_arm: np.ndarray
    dr_ep: np.ndarray


def validate_non_heldout_path(path: Path) -> None:
    """Refuses any manifest filename or directory referencing heldout data."""
    lower_parts = [p.lower() for p in path.parts[-3:]]
    if any("heldout" in part for part in lower_parts):
        raise ValueError(f"Refusing heldout manifest path: {path}")


def validate_non_heldout_row(row: dict[str, Any], *, source: str = "") -> None:
    """Strictly refuses heldout, test, missing, or unknown split rows."""
    mid = str(row.get("match_id") or "<missing>")
    split_raw = str(row.get("split") or "").strip().lower()
    src_note = f" in {source}" if source else ""
    if not split_raw or "heldout" in split_raw or split_raw in FORBIDDEN_SPLITS or split_raw not in ALLOWED_SPLITS:
        raise ValueError(
            f"Refusing non-training/non-calibration row{src_note}: match_id={mid!r} split={row.get('split')!r}"
        )


def row_video_height(row: dict[str, Any]) -> int | None:
    """Returns recorded integer video height (`hd_height`, `height`, or `video_height`), if present."""
    for key in ("hd_height", "height", "video_height"):
        val = row.get(key)
        if val is None or val == "":
            continue
        try:
            h = int(val)
        except (TypeError, ValueError):
            continue
        if h > 0:
            return h
    return None


def resolve_mask_version_candidates(row: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Normalizes `v1`/`v2`/`hudmask_v1`/`hudmask_v2` into ordered candidate mask directories."""
    raw = str(row.get("mask_version") or "").strip()
    if raw.startswith("hudmask_"):
        preferred = raw
    elif raw.startswith("v"):
        preferred = f"hudmask_{raw}"
    else:
        preferred = "hudmask_v1"

    cands: list[str] = []
    for mv in (preferred, "hudmask_v2", "hudmask_v1"):
        if mv.startswith("hudmask_") and mv not in cands:
            cands.append(mv)
    return preferred, tuple(cands)


def load_target_bouts(
    dataset_paths: Sequence[Path],
    *,
    min_height: int = DEFAULT_MIN_HEIGHT,
    max_bouts: int = 0,
    allow_heldout: bool = False,
) -> list[TargetBout]:
    """Loads, validates, deduplicates, and sorts `>= min_height` bouts from JSONL manifests."""
    by_mid: dict[str, TargetBout] = {}
    dropped_low_res = 0

    for ds_path in dataset_paths:
        if not allow_heldout:
            validate_non_heldout_path(ds_path)
        if not ds_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {ds_path}")
        for line_no, line in enumerate(ds_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not allow_heldout:
                validate_non_heldout_row(row, source=f"{ds_path}:{line_no}")
            else:
                split_raw = str(row.get("split") or "").strip().lower()
                if split_raw not in ALLOWED_SPLITS and split_raw != "heldout":
                    raise ValueError(
                        f"Refusing unknown split row in {ds_path}:{line_no}: "
                        f"match_id={row.get('match_id')!r} split={row.get('split')!r}"
                    )
            mid = str(row.get("match_id") or "").strip()
            if not mid:
                raise ValueError(f"Missing match_id at {ds_path}:{line_no}")
            if min_height > 0:
                h = row_video_height(row)
                if h is not None and h < min_height:
                    dropped_low_res += 1
                    continue
            if mid in by_mid:
                continue
            preferred, cands = resolve_mask_version_candidates(row)
            by_mid[mid] = TargetBout(
                match_id=mid,
                split=str(row["split"]).strip(),
                mask_version=preferred,
                candidate_mvs=cands,
                source=str(ds_path),
            )

    if dropped_low_res:
        print(f"[rescore_gcs] dropped {dropped_low_res} low-res (<{min_height}p) rows", flush=True)

    bouts = [by_mid[k] for k in sorted(by_mid.keys())]
    if max_bouts > 0:
        bouts = bouts[:max_bouts]
    return bouts


def shard_bouts(bouts: Sequence[TargetBout], task_index: int, task_count: int) -> list[TargetBout]:
    """Round-robin deterministic sharding across Cloud Run tasks."""
    if task_count <= 1:
        return list(bouts)
    if task_index < 0 or task_index >= task_count:
        raise ValueError(f"Invalid shard index {task_index} for task_count={task_count}")
    return [b for idx, b in enumerate(bouts) if idx % task_count == task_index]


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Splits `gs://bucket/path/to/obj` into `(bucket, object_name)`."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = uri[len("gs://") :]
    bucket, sep, obj = rest.partition("/")
    if not bucket or not sep:
        raise ValueError(f"Malformed GCS URI: {uri!r}")
    return bucket, obj.strip("/")


def index_existing_gcs_features(
    objects: Iterable[tuple[str, int]],
    prefix_obj: str,
) -> dict[str, dict[str, str]]:
    """Indexes `<prefix>/<mv>/<match_id>/features.npz` objects with size > 0 into `{mid: {mv: obj}}`."""
    root = prefix_obj.strip("/")
    root_slash = f"{root}/" if root else ""
    out: dict[str, dict[str, str]] = {}
    for name, size in objects:
        if size <= 0 or not name.endswith("/features.npz"):
            continue
        if root_slash and not name.startswith(root_slash):
            continue
        rel = name[len(root_slash) :] if root_slash else name
        parts = rel.split("/")
        if len(parts) != 3:
            continue
        mv, mid, fname = parts
        if fname == "features.npz" and mv.startswith("hudmask_") and mid:
            out.setdefault(mid, {})[mv] = name
    return out


def index_existing_gcs_overlays(
    objects: Iterable[tuple[str, int]],
    prefix_obj: str,
) -> dict[str, dict[str, str]]:
    """Indexes `<prefix>/<mv>/<match_id>.npz` objects with size > 0 into `{mid: {mv: obj}}`."""
    root = prefix_obj.strip("/")
    root_slash = f"{root}/" if root else ""
    out: dict[str, dict[str, str]] = {}
    for name, size in objects:
        if size <= 0 or not name.endswith(".npz"):
            continue
        if root_slash and not name.startswith(root_slash):
            continue
        rel = name[len(root_slash) :] if root_slash else name
        parts = rel.split("/")
        if len(parts) != 2:
            continue
        mv, fname = parts
        mid = fname[:-4]
        if mv.startswith("hudmask_") and mid:
            out.setdefault(mid, {})[mv] = name
    return out


def _get_thread_clahe() -> Any:
    clahe = getattr(_THREAD_LOCAL, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(3, 3))
        _THREAD_LOCAL.clahe = clahe
    return clahe


def preprocess_raw_crop_threadsafe(raw_bgr: np.ndarray, size: int = STUDENT_V2_SIZE) -> np.ndarray:
    """Thread-safe CLAHE crop preprocessing matching `hand_student_v2.preprocess_raw_crop_to_tile`."""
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


def decode_and_prepare_bout_from_npz_bytes(
    raw_npz_bytes: bytes,
    *,
    decode_workers: int = 4,
) -> PreparedBout:
    """Extracts `FAST_NPZ_KEYS` and decodes `r_crop_jpeg`/`dr_crop_jpeg` tiles from raw `.npz` bytes.

    Skips decompressing heavy segmentation polygon blobs (`det_poly_xy`, `ath_poly_xy`) completely.
    """
    with np.load(io.BytesIO(raw_npz_bytes), allow_pickle=False) as z:
        files = set(z.files)
        fast_arrays: dict[str, np.ndarray] = {}
        for key in FAST_NPZ_KEYS:
            if key in files:
                fast_arrays[key] = z[key]

        t = fast_arrays["t"] if "t" in fast_arrays else np.zeros(0, dtype=np.float64)
        r_frame = fast_arrays["r_frame"] if "r_frame" in fast_arrays else np.zeros(0, dtype=np.int32)
        r_arm = fast_arrays["r_arm"] if "r_arm" in fast_arrays else np.zeros(0, dtype=np.int8)
        r_tile_ok = (
            fast_arrays["r_tile_ok"].astype(bool)
            if "r_tile_ok" in fast_arrays
            else np.zeros(0, dtype=bool)
        )
        r_off = z["r_crop_off"] if "r_crop_off" in files else np.zeros(0, dtype=np.int64)
        r_buf = z["r_crop_jpeg"] if "r_crop_jpeg" in files else np.zeros(0, dtype=np.uint8)
        r_times = t[r_frame] if len(r_frame) else np.zeros(0, dtype=np.float64)

        has_dr = "dr_tile_ok" in files and "dr_crop_off" in files and "dr_crop_jpeg" in files
        dr_t = fast_arrays["dr_t"] if (has_dr and "dr_t" in fast_arrays) else np.zeros(0, dtype=np.float64)
        dr_ep = fast_arrays["dr_episode"] if (has_dr and "dr_episode" in fast_arrays) else np.zeros(0, dtype=np.int32)
        dr_arm = fast_arrays["dr_arm"] if (has_dr and "dr_arm" in fast_arrays) else np.zeros(0, dtype=np.int8)
        dr_tile_ok = (
            fast_arrays["dr_tile_ok"].astype(bool)
            if (has_dr and "dr_tile_ok" in fast_arrays)
            else np.zeros(0, dtype=bool)
        )
        dr_off = z["dr_crop_off"] if has_dr else np.zeros(0, dtype=np.int64)
        dr_buf = z["dr_crop_jpeg"] if has_dr else np.zeros(0, dtype=np.uint8)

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

    # Release raw JPEG blob buffers before decoding
    del r_buf, dr_buf

    def _decode_and_prep(raw_bytes: bytes) -> np.ndarray | None:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        raw = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if raw is None:
            return None
        return preprocess_raw_crop_threadsafe(raw)

    all_raw = [b for _, b in r_jobs] + [b for _, b in dr_jobs]
    if decode_workers > 1 and len(all_raw) >= 32:
        with concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers) as ex:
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
    for (di, _), tile in zip(dr_jobs, decoded_all[len(r_jobs) :], strict=True):
        if tile is not None:
            dr_valid_idx.append(di)
            tiles.append(tile)

    return PreparedBout(
        fast_arrays=fast_arrays,
        tiles=tiles,
        r_valid_idx=r_valid_idx,
        dr_valid_idx=dr_valid_idx,
        n_r=len(r_tile_ok),
        n_dr=len(dr_tile_ok),
        r_times=r_times,
        r_arm=r_arm,
        dr_t=dr_t,
        dr_arm=dr_arm,
        dr_ep=dr_ep,
    )


def rescore_prepared_bout(
    prepared: PreparedBout,
    clf: Any,
    *,
    batch_size: int = 128,
    r_window_k: int = 7,
    dr_window_k: int = 9,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Runs `hand_student_v2` encoder + multi-frame attention pooler on a prepared bout."""
    all_pv, all_ps, all_emb, all_attn = clf.encode_tiles(prepared.tiles, batch_size=batch_size)

    n_r = prepared.n_r
    r_pv_f = np.full((n_r, 3), np.nan, dtype=np.float32)
    r_ps_f = np.full((n_r, 5), np.nan, dtype=np.float32)
    r_emb_f = np.zeros((n_r, EMBED_DIM), dtype=np.float32)
    r_attn = np.zeros(n_r, dtype=np.float32)
    r_dec_mask = np.zeros(n_r, dtype=bool)
    for j, ri in enumerate(prepared.r_valid_idx):
        r_pv_f[ri] = all_pv[j]
        r_ps_f[ri] = all_ps[j]
        r_emb_f[ri] = all_emb[j]
        r_attn[ri] = all_attn[j]
        r_dec_mask[ri] = True

    r_eps = group_raise_episodes(prepared.r_times, prepared.r_arm, r_dec_mask, gap_sec=1.0)
    r_pv_b, r_ps_b, r_emb_b = pool_episode_windows(clf, r_emb_f, r_dec_mask, r_eps, window_k=r_window_k)

    n_r_dec = len(prepared.r_valid_idx)
    n_dr = prepared.n_dr
    dr_pv_f = np.full((n_dr, 3), np.nan, dtype=np.float32)
    dr_ps_f = np.full((n_dr, 5), np.nan, dtype=np.float32)
    dr_emb_f = np.zeros((n_dr, EMBED_DIM), dtype=np.float32)
    dr_attn = np.zeros(n_dr, dtype=np.float32)
    dr_dec_mask = np.zeros(n_dr, dtype=bool)
    for j, di in enumerate(prepared.dr_valid_idx):
        k = n_r_dec + j
        dr_pv_f[di] = all_pv[k]
        dr_ps_f[di] = all_ps[k]
        dr_emb_f[di] = all_emb[k]
        dr_attn[di] = all_attn[k]
        dr_dec_mask[di] = True

    dr_eps = group_raise_episodes(
        prepared.dr_t,
        prepared.dr_arm,
        dr_dec_mask,
        gap_sec=1.0,
        episode_ids=prepared.dr_ep if len(prepared.dr_ep) == n_dr else None,
    )
    dr_pv_b, dr_ps_b, dr_emb_b = pool_episode_windows(clf, dr_emb_f, dr_dec_mask, dr_eps, window_k=dr_window_k)

    overlay: dict[str, np.ndarray] = {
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
    stats = {"r_crops": n_r_dec, "dr_crops": len(prepared.dr_valid_idx)}
    return overlay, stats


def build_materialized_fast_arrays(
    fast_arrays: dict[str, np.ndarray],
    overlay: dict[str, np.ndarray],
    *,
    mode: str = "multiframe",
) -> dict[str, np.ndarray]:
    """Builds the stripped `FAST_NPZ_KEYS` feature dictionary matching `rescore_fx2_with_student_v2.py`."""
    arrays = {k: fast_arrays[k] for k in FAST_NPZ_KEYS if k in fast_arrays}
    if mode == "frame":
        arrays["r_pv"] = overlay["r_pv_frame"]
        arrays["r_ps"] = overlay["r_ps_frame"]
        arrays["r_emb"] = overlay["r_emb_frame"]
        arrays["dr_pv"] = overlay["dr_pv_frame"]
        arrays["dr_ps"] = overlay["dr_ps_frame"]
        arrays["dr_emb"] = overlay["dr_emb_frame"]
    elif mode == "blend":
        arrays["r_pv"] = overlay["r_pv"]
        arrays["r_ps"] = overlay["r_ps"]
        arrays["r_emb"] = overlay["r_emb_frame"]
        arrays["dr_pv"] = overlay["dr_pv"]
        arrays["dr_ps"] = overlay["dr_ps"]
        arrays["dr_emb"] = overlay["dr_emb_frame"]
    elif mode == "multiframe":
        arrays["r_pv"] = overlay["r_pv"]
        arrays["r_ps"] = overlay["r_ps"]
        arrays["r_emb"] = overlay["r_emb"]
        arrays["dr_pv"] = overlay["dr_pv"]
        arrays["dr_ps"] = overlay["dr_ps"]
        arrays["dr_emb"] = overlay["dr_emb"]
    else:
        raise ValueError(f"Unsupported materialize mode: {mode!r}")
    return arrays


def serialize_npz_bytes(
    arrays: dict[str, np.ndarray],
    *,
    compressed: bool = True,
    compress_level: int = 1,
) -> bytes:
    """Serializes an array dictionary into `.npz` archive bytes in memory."""
    out = io.BytesIO()
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    kw: dict[str, Any] = {"compression": compression}
    if compressed:
        kw["compresslevel"] = compress_level
    with zipfile.ZipFile(out, "w", **kw) as zf:
        for key, arr in arrays.items():
            buf = io.BytesIO()
            np.save(buf, np.asarray(arr), allow_pickle=False)
            zf.writestr(f"{key}.npy", buf.getvalue())
    return out.getvalue()


class _GcsTokenProvider:
    """Thread-safe OAuth2 bearer token cache using GCE metadata server with gcloud CLI fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token = ""
        self._expires_at = 0.0

    def get_token(self) -> str:
        now = time.monotonic()
        with self._lock:
            if self._token and now < self._expires_at - 120.0:
                return self._token
            token, ttl = self._fetch_metadata_token()
            if not token:
                token, ttl = self._fetch_gcloud_token()
            if not token:
                raise RuntimeError("Unable to acquire GCS OAuth2 token from GCE metadata or gcloud CLI")
            self._token = token
            self._expires_at = time.monotonic() + ttl
            return token

    @staticmethod
    def _fetch_metadata_token() -> tuple[str, float]:
        import httpx

        url = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
        try:
            resp = httpx.get(url, headers={"Metadata-Flavor": "Google"}, timeout=1.5)
            if resp.status_code == 200:
                payload = resp.json()
                tok = str(payload.get("access_token") or "")
                ttl = float(payload.get("expires_in") or 1800.0)
                return tok, ttl
        except (OSError, ValueError, httpx.HTTPError):
            return "", 0.0
        return "", 0.0

    @staticmethod
    def _fetch_gcloud_token() -> tuple[str, float]:
        try:
            res = subprocess.run(
                ["gcloud", "auth", "print-access-token"],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
            tok = res.stdout.strip()
            if res.returncode == 0 and tok:
                return tok, 2400.0
        except (OSError, subprocess.SubprocessError):
            return "", 0.0
        return "", 0.0


class HttpGcsStore:
    """Thread-safe direct GCS JSON API client (list, download, upload with retries)."""

    def __init__(self) -> None:
        self._tokens = _GcsTokenProvider()
        self._local = threading.local()

    def _client(self) -> Any:
        import httpx

        client = getattr(self._local, "client", None)
        if client is None:
            client = httpx.Client(timeout=httpx.Timeout(180.0, connect=15.0))
            self._local.client = client
        return client

    def list_prefix(self, gcs_prefix: str) -> list[tuple[str, int]]:
        """Lists all `(object_name, size_bytes)` entries under `gs://bucket/prefix`."""
        import httpx

        bucket, obj_prefix = parse_gcs_uri(gcs_prefix)
        prefix_q = f"{obj_prefix}/" if obj_prefix else ""
        items: list[tuple[str, int]] = []
        page_token: str | None = None

        while True:
            params: dict[str, str] = {
                "prefix": prefix_q,
                "fields": "items(name,size),nextPageToken",
                "maxResults": "1000",
            }
            if page_token:
                params["pageToken"] = page_token
            url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o"
            payload: dict[str, Any] | None = None
            for attempt in range(4):
                try:
                    token = self._tokens.get_token()
                    resp = self._client().get(url, params=params, headers={"Authorization": f"Bearer {token}"})
                    if resp.status_code == 200:
                        payload = resp.json()
                        break
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(0.5 * (2**attempt))
                        continue
                    raise RuntimeError(f"GCS list HTTP {resp.status_code} for {gcs_prefix}: {resp.text[:240]}")
                except httpx.HTTPError:
                    if attempt == 3:
                        raise
                    time.sleep(0.5 * (2**attempt))
            if payload is None:
                raise RuntimeError(f"GCS list failed after retries for {gcs_prefix}")
            for entry in payload.get("items") or []:
                name = str(entry.get("name") or "")
                size = int(entry.get("size") or 0)
                if name:
                    items.append((name, size))
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return items

    def download_bytes(self, uri: str) -> bytes | None:
        """Downloads a GCS object to bytes, returning None on HTTP 404."""
        import httpx

        bucket, obj = parse_gcs_uri(uri)
        encoded = urllib.parse.quote(obj, safe="")
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded}?alt=media"
        for attempt in range(4):
            try:
                token = self._tokens.get_token()
                resp = self._client().get(url, headers={"Authorization": f"Bearer {token}"})
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code == 404:
                    return None
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(f"GCS download HTTP {resp.status_code} for {uri}: {resp.text[:240]}")
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"GCS download failed after retries for {uri}")

    def upload_bytes(self, uri: str, data: bytes, *, content_type: str = "application/octet-stream") -> int:
        """Uploads raw bytes to a GCS object URI via simple media upload with retries."""
        import httpx

        bucket, obj = parse_gcs_uri(uri)
        encoded = urllib.parse.quote(obj, safe="")
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?uploadType=media&name={encoded}"
        for attempt in range(4):
            try:
                token = self._tokens.get_token()
                resp = self._client().post(
                    url,
                    content=data,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": content_type,
                    },
                )
                if resp.status_code in (200, 201):
                    return len(data)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(f"GCS upload HTTP {resp.status_code} for {uri}: {resp.text[:240]}")
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"GCS upload failed after retries for {uri}")


def resolve_source_object(
    bout: TargetBout,
    src_index: dict[str, dict[str, str]],
) -> tuple[str, str] | None:
    """Resolves `(mask_version, object_name)` for a bout using the upfront GCS source index."""
    by_mv = src_index.get(bout.match_id)
    if not by_mv:
        return None
    for mv in bout.candidate_mvs:
        if mv in by_mv:
            return mv, by_mv[mv]
    first_mv = min(by_mv.keys())
    return first_mv, by_mv[first_mv]


def run_rescore_shard(
    shard: Sequence[TargetBout],
    clf: Any,
    store: Any,
    *,
    gcs_src_prefix: str,
    gcs_overlay_prefix: str,
    gcs_materialize_prefix: str,
    mode: str = "multiframe",
    batch_size: int = 128,
    r_window_k: int = 7,
    dr_window_k: int = 9,
    prefetch_workers: int = 2,
    decode_workers: int = 2,
    upload_workers: int = 3,
    compress_level: int = 1,
    overwrite: bool = False,
    task_index: int = 0,
    task_count: int = 1,
) -> dict[str, Any]:
    """Executes pipelined GCS download -> GPU rescore -> GCS overlay + materialized upload for one shard."""
    t_start = time.perf_counter()

    src_bucket, src_prefix_obj = parse_gcs_uri(gcs_src_prefix)
    ov_bucket, ov_prefix_obj = parse_gcs_uri(gcs_overlay_prefix)
    mat_bucket, mat_prefix_obj = parse_gcs_uri(gcs_materialize_prefix)

    src_index = index_existing_gcs_features(store.list_prefix(gcs_src_prefix), src_prefix_obj)
    ov_index = index_existing_gcs_overlays(store.list_prefix(gcs_overlay_prefix), ov_prefix_obj)
    mat_index = index_existing_gcs_features(store.list_prefix(gcs_materialize_prefix), mat_prefix_obj)

    pending: list[tuple[TargetBout, str, str]] = []
    skipped_existing = 0
    missing_ids: list[str] = []

    for bout in shard:
        already_mat = bout.match_id in mat_index
        already_ov = bout.match_id in ov_index
        if not overwrite and already_mat and already_ov:
            skipped_existing += 1
            continue
        resolved = resolve_source_object(bout, src_index)
        if resolved is None:
            missing_ids.append(bout.match_id)
            continue
        mv, src_obj = resolved
        pending.append((bout, mv, f"gs://{src_bucket}/{src_obj}"))

    print(
        f"[shard {task_index}/{task_count}] total={len(shard)} pending={len(pending)} "
        f"skip_existing={skipped_existing} missing_src={len(missing_ids)} "
        f"(index_sec={time.perf_counter() - t_start:.1f}s)",
        flush=True,
    )

    stats: dict[str, Any] = {
        "task_index": task_index,
        "task_count": task_count,
        "shard_total": len(shard),
        "skipped_existing": skipped_existing,
        "pending": len(pending),
        "rescored_ok": 0,
        "missing_src": len(missing_ids),
        "failed": 0,
        "r_crops": 0,
        "dr_crops": 0,
        "overlay_bytes": 0,
        "materialized_bytes": 0,
        "missing_ids": sorted(missing_ids),
        "failed_ids": [],
        "errors": [],
    }
    if not pending:
        stats["wall_sec"] = round(time.perf_counter() - t_start, 2)
        stats["crops_per_sec"] = 0.0
        return stats

    def _prefetch_one(item: tuple[TargetBout, str, str]) -> tuple[TargetBout, str, PreparedBout]:
        bout, mv, src_uri = item
        raw_bytes = store.download_bytes(src_uri)
        if raw_bytes is None:
            raise FileNotFoundError(f"Source object disappeared: {src_uri}")
        prepared = decode_and_prepare_bout_from_npz_bytes(raw_bytes, decode_workers=decode_workers)
        return bout, mv, prepared

    def _upload_one(
        mid: str,
        mv: str,
        overlay: dict[str, np.ndarray],
        mat_arrays: dict[str, np.ndarray],
    ) -> tuple[str, int, int]:
        ov_bytes = serialize_npz_bytes(overlay, compressed=True, compress_level=compress_level)
        mat_bytes = serialize_npz_bytes(mat_arrays, compressed=True, compress_level=compress_level)
        ov_uri = f"gs://{ov_bucket}/{ov_prefix_obj}/{mv}/{mid}.npz"
        mat_uri = f"gs://{mat_bucket}/{mat_prefix_obj}/{mv}/{mid}/features.npz"
        n_ov = store.upload_bytes(ov_uri, ov_bytes)
        n_mat = store.upload_bytes(mat_uri, mat_bytes)
        return mid, n_ov, n_mat

    t_work = time.perf_counter()
    max_prefetch_queue = max(2, prefetch_workers + 1)
    max_upload_queue = max(2, upload_workers + 1)
    upload_futs: list[tuple[str, concurrent.futures.Future[tuple[str, int, int]]]] = []

    def _drain_uploads(limit: int) -> None:
        while len(upload_futs) > limit:
            u_mid, fut = upload_futs.pop(0)
            try:
                _, n_ov, n_mat = fut.result()
                stats["rescored_ok"] += 1
                stats["overlay_bytes"] += n_ov
                stats["materialized_bytes"] += n_mat
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                stats["failed_ids"].append(u_mid)
                stats["errors"].append(f"upload:{u_mid}: {exc}")
                print(f"[shard {task_index}] ERROR uploading {u_mid}: {exc}", flush=True)

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, prefetch_workers)) as prefetch_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, upload_workers)) as upload_pool,
    ):
        prefetch_queue: list[tuple[str, concurrent.futures.Future[tuple[TargetBout, str, PreparedBout]]]] = []
        next_submit = 0

        def _fill_prefetch() -> None:
            nonlocal next_submit
            while next_submit < len(pending) and len(prefetch_queue) < max_prefetch_queue:
                item = pending[next_submit]
                prefetch_queue.append((item[0].match_id, prefetch_pool.submit(_prefetch_one, item)))
                next_submit += 1

        _fill_prefetch()
        processed = 0
        while prefetch_queue:
            p_mid, p_fut = prefetch_queue.pop(0)
            _fill_prefetch()
            try:
                bout, mv, prepared = p_fut.result()
                overlay, cstats = rescore_prepared_bout(
                    prepared,
                    clf,
                    batch_size=batch_size,
                    r_window_k=r_window_k,
                    dr_window_k=dr_window_k,
                )
                mat_arrays = build_materialized_fast_arrays(prepared.fast_arrays, overlay, mode=mode)
                stats["r_crops"] += cstats["r_crops"]
                stats["dr_crops"] += cstats["dr_crops"]
                del prepared
                upload_futs.append(
                    (bout.match_id, upload_pool.submit(_upload_one, bout.match_id, mv, overlay, mat_arrays))
                )
                _drain_uploads(max_upload_queue)
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                stats["failed_ids"].append(p_mid)
                stats["errors"].append(f"rescore:{p_mid}: {exc}")
                print(f"[shard {task_index}] ERROR rescoring {p_mid}: {exc}", flush=True)

            processed += 1
            if processed % 10 == 0 or processed == len(pending):
                dt = max(0.1, time.perf_counter() - t_work)
                tot_crops = stats["r_crops"] + stats["dr_crops"]
                print(
                    f"[shard {task_index}/{task_count}] [{processed}/{len(pending)}] "
                    f"ok={stats['rescored_ok']} inflight_up={len(upload_futs)} fail={stats['failed']} "
                    f"r_crops={stats['r_crops']} dr_crops={stats['dr_crops']} "
                    f"({tot_crops / dt:.1f} crops/s, {dt:.1f}s)",
                    flush=True,
                )

        _drain_uploads(0)

    wall_sec = time.perf_counter() - t_start
    work_sec = max(0.1, time.perf_counter() - t_work)
    tot_crops = stats["r_crops"] + stats["dr_crops"]
    stats["wall_sec"] = round(wall_sec, 2)
    stats["work_sec"] = round(work_sec, 2)
    stats["crops_per_sec"] = round(tot_crops / work_sec, 2)
    stats["failed_ids"] = sorted(stats["failed_ids"])
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parallel Cloud Run GPU rescore worker for hand_student_v2")
    ap.add_argument(
        "--dataset",
        type=Path,
        action="append",
        default=None,
        help="Non-heldout JSONL manifest path (repeatable; defaults to matside_1075 + train_gcs_hd_v1)",
    )
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--gcs-src-prefix", type=str, default=DEFAULT_GCS_SRC_PREFIX)
    ap.add_argument("--gcs-overlay-prefix", type=str, default=DEFAULT_GCS_OVERLAY_PREFIX)
    ap.add_argument("--gcs-materialize-prefix", type=str, default=DEFAULT_GCS_MATERIALIZE_PREFIX)
    ap.add_argument("--gcs-summary-prefix", type=str, default="")
    ap.add_argument("--mode", choices=("multiframe", "frame", "blend"), default="multiframe")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--r-window-k", type=int, default=7)
    ap.add_argument("--dr-window-k", type=int, default=9)
    ap.add_argument("--prefetch-workers", type=int, default=2)
    ap.add_argument("--decode-workers", type=int, default=2)
    ap.add_argument("--upload-workers", type=int, default=3)
    ap.add_argument("--compress-level", type=int, default=1)
    ap.add_argument("--min-height", type=int, default=DEFAULT_MIN_HEIGHT)
    ap.add_argument("--max-bouts", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument(
        "--allow-heldout",
        action="store_true",
        help="Explicit opt-in for pure CV feature rescoring of heldout manifests (never training or tuning).",
    )
    ap.add_argument("--task-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    ap.add_argument("--task-count", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    args = ap.parse_args(argv)

    datasets = list(args.dataset) if args.dataset else list(DEFAULT_DATASETS)
    all_bouts = load_target_bouts(
        datasets,
        min_height=args.min_height,
        max_bouts=args.max_bouts,
        allow_heldout=args.allow_heldout,
    )
    shard = shard_bouts(all_bouts, args.task_index, args.task_count)
    print(
        f"[rescore_gcs] Loaded {len(all_bouts)} total HD bouts across {len(datasets)} manifests; "
        f"shard {args.task_index}/{args.task_count} owns {len(shard)} bouts",
        flush=True,
    )

    clf = HandStudentV2Inference(args.model_dir, device=args.device)
    print(f"[rescore_gcs] Loaded hand_student_v2 from {args.model_dir} ({clf.backend})", flush=True)

    store = HttpGcsStore()
    summary = run_rescore_shard(
        shard,
        clf,
        store,
        gcs_src_prefix=args.gcs_src_prefix,
        gcs_overlay_prefix=args.gcs_overlay_prefix,
        gcs_materialize_prefix=args.gcs_materialize_prefix,
        mode=args.mode,
        batch_size=args.batch_size,
        r_window_k=args.r_window_k,
        dr_window_k=args.dr_window_k,
        prefetch_workers=args.prefetch_workers,
        decode_workers=args.decode_workers,
        upload_workers=args.upload_workers,
        compress_level=args.compress_level,
        overwrite=args.overwrite,
        task_index=args.task_index,
        task_count=args.task_count,
    )
    summary["backend"] = clf.backend
    summary["mode"] = args.mode
    summary["datasets"] = [str(p) for p in datasets]
    print(f"[rescore_gcs] SHARD_SUMMARY {json.dumps(summary)}", flush=True)

    if args.gcs_summary_prefix:
        sum_root = args.gcs_summary_prefix.rstrip("/")
        sum_uri = f"{sum_root}/task_{args.task_index:03d}.json"
        store.upload_bytes(
            sum_uri,
            json.dumps(summary, indent=2).encode("utf-8"),
            content_type="application/json",
        )
        print(f"[rescore_gcs] Uploaded task summary to {sum_uri}", flush=True)

    if summary["failed"] > 0:
        return 1
    if summary["missing_src"] > 0 and not args.allow_missing:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
