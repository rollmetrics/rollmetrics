#!/usr/bin/env python3
"""Cloud Run GCS-first wrapper for Temporal IBJJF Match Decoder training and Pillar 8 self-training.

Runs inside the prebuilt `rollmetrics-cv-gpu:cache-v1` (or `student-v1`) Cloud Run L4 GPU image with
zero local Mac disk usage:
  1. Reads one or more non-heldout bout manifests (calibration, train, train_unlabeled/matside) and
     strictly refuses any `heldout` row or path.
  2. Parallel-downloads ONLY the needed `features.npz` (and optional `meta.json`) files from
     `gs://rollmetrics-ibjjf-vault/feature_cache/<extractor_version>/{hudmask_v1,hudmask_v2}/<match_id>/`
     into ephemeral `/tmp/fx_cache/` at GCP-internal network speed.
  3. On-the-fly strips heavy raw JPEG crop blobs (`r_crop_jpeg`, `dr_crop_jpeg`, and optionally
     segmentation polygon blobs `det_poly_xy`, `ath_poly_xy`) directly from the ZIP container while
     keeping every numeric array (`SoftIBJJFStateGraph`, `r_pv`, `r_ps`, `r_emb`, `dr_*`, `ath_kp`,
     `ref_kp`, `thumb`, `meta_json`) bit-for-bit identical so all 1,403 bouts fit cleanly in Cloud
     Run ephemeral tmpfs RAM.
  4. Invokes `scripts/train_temporal_decoder.py` with `--cache-dir /tmp/fx_cache` plus all forwarded
     arguments.
  5. Uploads ONLY the compact outputs (`summary.json`, `ablation_report.json`, `shards/*.json`,
     `temporal_decoder_*.npz`, `temporal_decoder_*.json`, and `run_manifest.json`; total < 5 MB)
     back to `gs://rollmetrics-ibjjf-vault/temporal_runs/<run_tag>/`.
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
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))

from rollmetrics.video.feature_extractor import EXTRACTOR_VERSION, mask_version_for_uri

DEFAULT_GCS_CACHE_ROOT = "gs://rollmetrics-ibjjf-vault/feature_cache"
DEFAULT_EXTRACTOR_VERSION = EXTRACTOR_VERSION
DEFAULT_GCS_OUTPUT_ROOT = "gs://rollmetrics-ibjjf-vault/temporal_runs"
DEFAULT_CACHE_DIR = Path("/tmp/fx_cache")
DEFAULT_TRAIN_SCRIPT = REPO / "scripts/train_temporal_decoder.py"
DEFAULT_IDS_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards"
DEFAULT_MODEL_REL = Path("data/runtime/models/temporal_decoder_v1/temporal_decoder_v1.npz")
_V23_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
_V22_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"
DEFAULT_DATASET = _V23_DATASET if _V23_DATASET.is_file() else _V22_DATASET

ALLOWED_SPLITS: frozenset[str] = frozenset({"calibration", "train", "train_unlabeled"})
FORBIDDEN_SPLITS: frozenset[str] = frozenset({"heldout", "test", "eval_heldout"})
DEFAULT_MIN_HEIGHT: int = 720

JPEG_BLOB_KEYS: frozenset[str] = frozenset({
    "r_crop_jpeg",
    "r_crop_off",
    "dr_crop_jpeg",
    "dr_crop_off",
})
POLYGON_BLOB_KEYS: frozenset[str] = frozenset({
    "det_poly_xy",
    "det_poly_off",
    "ath_poly_xy",
    "ath_poly_off",
})

# Forwarded train_temporal_decoder.py flags whose values are manifest JSONL paths to stage in cache
MANIFEST_ARG_FLAGS: tuple[str, ...] = (
    "--dataset",
    "--extra-train-dataset",
    "--matside-dataset",
    "--unlabeled-dataset",
    "--self-train-dataset",
)


@dataclass(frozen=True)
class ManifestBout:
    """Normalized bout descriptor needed to fetch and stage a feature cache entry."""

    match_id: str
    split: str
    gcs_masked_uri: str
    mask_version: str
    preferred_mv: str
    candidate_mvs: tuple[str, ...]
    uri_mv: str
    source: str


def build_gcs_cache_prefix(
    gcs_cache_root: str = DEFAULT_GCS_CACHE_ROOT,
    extractor_version: str = DEFAULT_EXTRACTOR_VERSION,
    gcs_cache_prefix: str = "",
) -> str:
    """Builds the normalized GCS feature-cache prefix without a trailing slash."""
    if gcs_cache_prefix.strip():
        return gcs_cache_prefix.strip().rstrip("/")
    return f"{gcs_cache_root.strip().rstrip('/')}/{extractor_version.strip().strip('/')}"


def validate_non_heldout_path(path: Path) -> None:
    """Refuses any manifest filename or immediate directory referencing heldout data."""
    if "heldout" in path.name.lower() or "heldout" in path.parent.name.lower():
        raise ValueError(f"Refusing heldout manifest path: {path}")


def validate_non_heldout_row(row: dict[str, Any], *, source: str = "") -> None:
    """Strictly refuses heldout, test, missing, or unknown split rows (zero-leakage gate)."""
    mid = str(row.get("match_id") or "<missing>")
    split_raw = str(row.get("split") or "").strip().lower()
    src_note = f" in {source}" if source else ""
    if not split_raw or "heldout" in split_raw or split_raw in FORBIDDEN_SPLITS or split_raw not in ALLOWED_SPLITS:
        raise ValueError(
            f"Refusing non-training/non-calibration row{src_note}: match_id={mid!r} split={row.get('split')!r}"
        )


def resolve_mask_versions(row: dict[str, Any]) -> tuple[str, list[str], str]:
    """Resolves `(preferred_gcs_mv, ordered_candidate_mvs, uri_mv)` for a manifest row.

    Calibration v2.3 rows carry `masked_v2.mp4` (`hudmask_v2`) or `masked.mp4` (`hudmask_v1`).
    Matside self-training rows carry `raw.mp4` (`uri_mv='raw'`) alongside `mask_version='hudmask_v1'`,
    so checking `field_mv` after `uri_mv` maps matside bouts directly to `hudmask_v1` in GCS.
    """
    uri_mv = mask_version_for_uri(str(row.get("gcs_masked_uri") or ""))
    raw_field_mv = str(row.get("mask_version") or "").strip()
    if not raw_field_mv:
        field_mv = ""
    elif raw_field_mv.startswith("hudmask_"):
        field_mv = raw_field_mv
    elif raw_field_mv.startswith("v"):
        field_mv = f"hudmask_{raw_field_mv}"
    else:
        field_mv = raw_field_mv

    if uri_mv.startswith("hudmask_"):
        preferred = uri_mv
    elif field_mv.startswith("hudmask_"):
        preferred = field_mv
    else:
        preferred = "hudmask_v1"

    candidates: list[str] = []
    for mv in (preferred, field_mv, "hudmask_v2", "hudmask_v1"):
        if mv and mv.startswith("hudmask_") and mv not in candidates:
            candidates.append(mv)
    return preferred, candidates, uri_mv


def resolve_gcs_uris(row: dict[str, Any], gcs_cache_prefix: str) -> list[tuple[str, str, str]]:
    """Returns ordered `(mask_version, features_npz_uri, meta_json_uri)` candidates for a row."""
    mid = str(row["match_id"]).strip()
    if not mid:
        raise ValueError("Manifest row missing match_id")
    root = gcs_cache_prefix.strip().rstrip("/")
    _, candidates, _ = resolve_mask_versions(row)
    return [(mv, f"{root}/{mv}/{mid}/features.npz", f"{root}/{mv}/{mid}/meta.json") for mv in candidates]


def row_video_height(row: dict[str, Any]) -> int | None:
    """Returns integer video height (`hd_height` or `height`) if recorded on a manifest row."""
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


def collect_manifest_bouts(
    dataset_paths: Sequence[Path],
    *,
    ids_dir: Path | None = None,
    primary_dataset: Path | None = None,
    min_height: int = DEFAULT_MIN_HEIGHT,
) -> list[ManifestBout]:
    """Collects deduplicated, non-heldout bout descriptors across one or more JSONL manifests.

    Every row in every manifest is validated against the zero-heldout gate BEFORE `ids_dir`
    filtering so accidental heldout leakage is always caught loudly. Rows whose recorded video
    height is strictly below `min_height` (default 720p, dropping legacy 480p clips) are skipped.
    """
    keep_primary: set[str] | None = None
    if ids_dir is not None and ids_dir.is_dir():
        ids = {p.stem for p in ids_dir.glob("*.json")}
        if ids:
            keep_primary = ids

    primary_resolved = primary_dataset.resolve() if primary_dataset is not None else None
    by_mid: dict[str, ManifestBout] = {}
    dropped_low_res = 0

    for ds_path in dataset_paths:
        validate_non_heldout_path(ds_path)
        if not ds_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {ds_path}")
        is_primary = primary_resolved is not None and ds_path.resolve() == primary_resolved

        for line_no, line in enumerate(ds_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            validate_non_heldout_row(row, source=f"{ds_path}:{line_no}")
            mid = str(row.get("match_id") or "").strip()
            if not mid:
                raise ValueError(f"Missing match_id at {ds_path}:{line_no}")
            if min_height > 0:
                h = row_video_height(row)
                if h is not None and h < min_height:
                    dropped_low_res += 1
                    continue
            if is_primary and keep_primary is not None and mid not in keep_primary:
                continue
            if mid in by_mid:
                continue
            preferred, candidates, uri_mv = resolve_mask_versions(row)
            by_mid[mid] = ManifestBout(
                match_id=mid,
                split=str(row["split"]).strip(),
                gcs_masked_uri=str(row.get("gcs_masked_uri") or ""),
                mask_version=str(row.get("mask_version") or ""),
                preferred_mv=preferred,
                candidate_mvs=tuple(candidates),
                uri_mv=uri_mv,
                source=str(ds_path),
            )

    if dropped_low_res:
        print(
            f"[cloud_temporal_train] dropped {dropped_low_res} low-res (<{min_height}p) rows",
            flush=True,
        )
    return [by_mid[k] for k in sorted(by_mid.keys())]


def _resolve_drop_keys(*, strip_polygons: bool, drop_keys: Iterable[str] | None) -> frozenset[str]:
    if drop_keys is not None:
        return frozenset(drop_keys)
    return (JPEG_BLOB_KEYS | POLYGON_BLOB_KEYS) if strip_polygons else JPEG_BLOB_KEYS


def strip_jpegs_from_npz_bytes(
    raw_bytes: bytes,
    dst_path: Path,
    *,
    strip_polygons: bool = True,
    drop_keys: Iterable[str] | None = None,
    compress_level: int = 1,
) -> tuple[int, int, list[str]]:
    """Strips raw JPEG (and optional polygon) `.npy` entries from `.npz` bytes into `dst_path`.

    Operates directly on `.npy` archive members without deserializing arrays, preserving every
    kept numeric array (`r_pv`, `r_ps`, `r_emb`, `dr_*`, `ath_kp`, `ref_kp`, `thumb`, `meta_json`)
    bit-for-bit identically while avoiding writing large raw `.npz` files to tmpfs.
    """
    drop = _resolve_drop_keys(strip_polygons=strip_polygons, drop_keys=drop_keys)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    dropped: list[str] = []
    try:
        with (
            zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zin,
            zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compress_level) as zout,
        ):
            for info in zin.infolist():
                key = info.filename.removesuffix(".npy")
                if key in drop:
                    dropped.append(key)
                    continue
                zout.writestr(info.filename, zin.read(info.filename))
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return len(raw_bytes), dst_path.stat().st_size, sorted(dropped)


def strip_jpegs_from_npz(
    src_path: Path,
    dst_path: Path,
    *,
    strip_polygons: bool = True,
    drop_keys: Iterable[str] | None = None,
    compress_level: int = 1,
) -> tuple[int, int, list[str]]:
    """Strips raw JPEG (and optional polygon) arrays from `src_path` into `dst_path` atomically.

    Safe when `src_path == dst_path` (atomic replace via temporary sibling file).
    """
    drop = _resolve_drop_keys(strip_polygons=strip_polygons, drop_keys=drop_keys)
    src_size = src_path.stat().st_size
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    dropped: list[str] = []
    try:
        with (
            zipfile.ZipFile(src_path, "r") as zin,
            zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compress_level) as zout,
        ):
            for info in zin.infolist():
                key = info.filename.removesuffix(".npy")
                if key in drop:
                    dropped.append(key)
                    continue
                zout.writestr(info.filename, zin.read(info.filename))
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return src_size, dst_path.stat().st_size, sorted(dropped)


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Splits `gs://bucket/path/to/obj` into `(bucket, object_name)`."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = uri[len("gs://") :]
    bucket, sep, obj = rest.partition("/")
    if not bucket or not sep or not obj:
        raise ValueError(f"Malformed GCS URI: {uri!r}")
    return bucket, obj


class _GcsTokenProvider:
    """Thread-safe OAuth2 bearer token cache using GCE metadata server with gcloud CLI fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token: str = ""
        self._expires_at: float = 0.0

    def get_token(self) -> str | None:
        now = time.monotonic()
        with self._lock:
            if self._token and now < self._expires_at - 120.0:
                return self._token
            token, ttl = self._fetch_metadata_token()
            if not token:
                token, ttl = self._fetch_gcloud_token()
            if token:
                self._token = token
                self._expires_at = time.monotonic() + ttl
                return token
            return None

    @staticmethod
    def _fetch_metadata_token() -> tuple[str, float]:
        try:
            import httpx
        except ImportError:
            return "", 0.0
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


def _ensure_uri_mv_symlink(cache_dir: Path, actual_mv: str, uri_mv: str, match_id: str) -> None:
    """Creates a zero-byte symlink under `cache_dir/<uri_mv>/<match_id>` when `uri_mv != actual_mv`.

    Allows `train_temporal_decoder.py`'s `resolve_bout_npz_path` (which derives `uri_mv` from
    `gcs_masked_uri`, e.g., `raw` for matside `raw.mp4`) to locate caches stored in `hudmask_v1`.
    """
    if not uri_mv or uri_mv == actual_mv or uri_mv == "unknown":
        return
    alias_dir = cache_dir / uri_mv
    alias_dir.mkdir(parents=True, exist_ok=True)
    link_path = alias_dir / match_id
    if link_path.exists() or link_path.is_symlink():
        return
    target = Path("..") / actual_mv / match_id
    try:
        os.symlink(str(target), str(link_path))
    except FileExistsError:
        pass


def _make_gcs_fetcher(*, use_gcloud_cli: bool = False) -> Callable[[str], bytes | None]:
    """Builds a thread-safe callable that downloads a GCS object URI to bytes (or None on 404)."""
    if not use_gcloud_cli:
        try:
            import httpx
        except ImportError:
            httpx = None
        if httpx is not None:
            tok_provider = _GcsTokenProvider()
            if tok_provider.get_token():
                local_state = threading.local()

                def _get_client() -> Any:
                    client = getattr(local_state, "client", None)
                    if client is None:
                        client = httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0))
                        local_state.client = client
                    return client

                def _fetch_http(uri: str) -> bytes | None:
                    bucket, obj = parse_gcs_uri(uri)
                    encoded_obj = urllib.parse.quote(obj, safe="")
                    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded_obj}?alt=media"
                    for attempt in range(3):
                        token = tok_provider.get_token()
                        if not token:
                            break
                        resp = _get_client().get(url, headers={"Authorization": f"Bearer {token}"})
                        if resp.status_code == 200:
                            return resp.content
                        if resp.status_code == 404:
                            return None
                        if resp.status_code in (429, 500, 502, 503, 504):
                            time.sleep(0.5 * (2**attempt))
                            continue
                        raise RuntimeError(f"GCS HTTP {resp.status_code} for {uri}: {resp.text[:200]}")
                    raise RuntimeError(f"Failed to download {uri} via GCS HTTP API")

                return _fetch_http

    def _fetch_gcloud(uri: str) -> bytes | None:
        res = subprocess.run(["gcloud", "storage", "cat", uri], check=False, capture_output=True)
        if res.returncode == 0:
            return res.stdout
        stderr_l = res.stderr.decode("utf-8", errors="ignore").lower()
        if "not found" in stderr_l or "matched no objects" in stderr_l or "404" in stderr_l:
            return None
        raise RuntimeError(f"gcloud storage cat failed for {uri}: {stderr_l[:240]}")

    return _fetch_gcloud


def download_bouts_from_gcs(
    bouts: Sequence[ManifestBout],
    cache_dir: Path,
    gcs_cache_prefix: str,
    *,
    strip_jpegs: bool = True,
    strip_polygons: bool = True,
    workers: int = 16,
    use_gcloud_cli: bool = False,
    fetcher: Callable[[str], bytes | None] | None = None,
) -> dict[str, Any]:
    """Parallel-downloads needed `features.npz` + `meta.json` caches from GCS into `cache_dir`.

    When `strip_jpegs=True`, strips JPEG blobs (and polygon blobs when `strip_polygons=True`)
    directly from downloaded bytes before writing to ephemeral disk so peak tmpfs footprint stays
    well inside Cloud Run container RAM even across all 1,403 bouts.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    fetch_fn = fetcher if fetcher is not None else _make_gcs_fetcher(use_gcloud_cli=use_gcloud_cli)

    t0 = time.perf_counter()
    stats_lock = threading.Lock()
    stats: dict[str, Any] = {
        "requested": len(bouts),
        "downloaded": 0,
        "skipped_existing": 0,
        "missing": 0,
        "raw_bytes": 0,
        "stored_bytes": 0,
        "missing_ids": [],
    }
    completed = 0

    def _process_one(bout: ManifestBout) -> None:
        nonlocal completed
        # Resumable skip if already staged under any candidate mask_version
        for mv in bout.candidate_mvs:
            existing = cache_dir / mv / bout.match_id / "features.npz"
            if existing.is_file() and existing.stat().st_size > 0:
                _ensure_uri_mv_symlink(cache_dir, mv, bout.uri_mv, bout.match_id)
                with stats_lock:
                    stats["skipped_existing"] += 1
                    stats["stored_bytes"] += existing.stat().st_size
                    completed += 1
                return

        candidates = resolve_gcs_uris(
            {
                "match_id": bout.match_id,
                "gcs_masked_uri": bout.gcs_masked_uri,
                "mask_version": bout.mask_version,
            },
            gcs_cache_prefix,
        )
        found_mv: str | None = None
        raw_npz: bytes | None = None
        meta_uri_found = ""
        for mv, npz_uri, meta_uri in candidates:
            blob = fetch_fn(npz_uri)
            if blob is not None:
                found_mv = mv
                raw_npz = blob
                meta_uri_found = meta_uri
                break

        if found_mv is None or raw_npz is None:
            with stats_lock:
                stats["missing"] += 1
                stats["missing_ids"].append(bout.match_id)
                completed += 1
            return

        dst_dir = cache_dir / found_mv / bout.match_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_npz = dst_dir / "features.npz"

        if strip_jpegs:
            raw_sz, stored_sz, _ = strip_jpegs_from_npz_bytes(
                raw_npz,
                dst_npz,
                strip_polygons=strip_polygons,
            )
        else:
            raw_sz = len(raw_npz)
            tmp_npz = dst_npz.with_name(f".{dst_npz.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp_npz.write_bytes(raw_npz)
            os.replace(tmp_npz, dst_npz)
            stored_sz = raw_sz

        # Free raw bytes immediately before optional small meta.json fetch
        del raw_npz

        meta_bytes = fetch_fn(meta_uri_found)
        if meta_bytes is not None:
            (dst_dir / "meta.json").write_bytes(meta_bytes)

        _ensure_uri_mv_symlink(cache_dir, found_mv, bout.uri_mv, bout.match_id)

        with stats_lock:
            stats["downloaded"] += 1
            stats["raw_bytes"] += raw_sz
            stats["stored_bytes"] += stored_sz
            completed += 1
            if completed % 50 == 0 or completed == len(bouts):
                dt = max(1e-3, time.perf_counter() - t0)
                raw_mb = stats["raw_bytes"] / 1e6
                stored_mb = stats["stored_bytes"] / 1e6
                print(
                    f"[fx_stage] {completed}/{len(bouts)} bouts "
                    f"(dl={stats['downloaded']} skip={stats['skipped_existing']} miss={stats['missing']}) | "
                    f"raw={raw_mb:.1f} MB -> disk={stored_mb:.1f} MB ({raw_mb / dt:.1f} MB/s)",
                    flush=True,
                )

    max_workers = max(1, min(int(workers), max(1, len(bouts))))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_one, b) for b in bouts]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    stats["wall_sec"] = round(time.perf_counter() - t0, 2)
    stats["missing_ids"] = sorted(stats["missing_ids"])
    return stats


def _extract_flag_value(args: Sequence[str], flag: str) -> str | None:
    vals = _extract_all_flag_values(args, flag)
    return vals[0] if vals else None


def _extract_all_flag_values(args: Sequence[str], flag: str) -> list[str]:
    vals: list[str] = []
    for idx, tok in enumerate(args):
        raw: str | None = None
        if tok == flag and idx + 1 < len(args):
            raw = args[idx + 1]
        elif tok.startswith(f"{flag}="):
            raw = tok.split("=", 1)[1]
        if raw:
            for part in raw.split(","):
                p_clean = part.strip()
                if p_clean:
                    vals.append(p_clean)
    return vals


def _has_flag(args: Sequence[str], flag: str) -> bool:
    return any(tok == flag or tok.startswith(f"{flag}=") for tok in args)


def _strip_flag_from_forwarded(args: Sequence[str], flag: str) -> list[str]:
    out: list[str] = []
    skip_next = False
    for tok in args:
        if skip_next:
            skip_next = False
            continue
        if tok == flag:
            skip_next = True
            continue
        if tok.startswith(f"{flag}="):
            continue
        out.append(tok)
    return out


def discover_manifests_from_args(
    forwarded_args: Sequence[str],
    extra_manifests: Sequence[Path],
    *,
    repo_root: Path = REPO,
) -> tuple[list[Path], Path, Path | None]:
    """Resolves all manifest paths, primary dataset path, and `ids_dir` from forwarded CLI args."""
    ds_raw = _extract_flag_value(forwarded_args, "--dataset")
    primary_ds = Path(ds_raw) if ds_raw else (repo_root / DEFAULT_DATASET.relative_to(REPO))
    if not primary_ds.is_absolute() and not primary_ds.is_file() and (repo_root / primary_ds).is_file():
        primary_ds = repo_root / primary_ds

    ids_raw = _extract_flag_value(forwarded_args, "--ids-from")
    ids_dir: Path | None
    if ids_raw:
        ids_dir = Path(ids_raw)
        if not ids_dir.is_absolute() and not ids_dir.is_dir() and (repo_root / ids_dir).is_dir():
            ids_dir = repo_root / ids_dir
    else:
        cand_ids = repo_root / DEFAULT_IDS_DIR.relative_to(REPO)
        ids_dir = cand_ids if cand_ids.is_dir() else None

    manifests: list[Path] = [primary_ds]
    seen = {primary_ds.resolve()} if primary_ds.exists() else {primary_ds}

    for flag in MANIFEST_ARG_FLAGS[1:]:
        for val in _extract_all_flag_values(forwarded_args, flag):
            p = Path(val)
            if not p.is_absolute() and not p.is_file() and (repo_root / p).is_file():
                p = repo_root / p
            key = p.resolve() if p.exists() else p
            if key not in seen:
                seen.add(key)
                manifests.append(p)

    for p in extra_manifests:
        if not p.is_absolute() and not p.is_file() and (repo_root / p).is_file():
            p = repo_root / p
        key = p.resolve() if p.exists() else p
        if key not in seen:
            seen.add(key)
            manifests.append(p)

    return manifests, primary_ds, ids_dir


def collect_upload_artifacts(
    *,
    run_tag: str,
    model_out: Path,
    gcs_output_uri: str,
    repo_root: Path = REPO,
) -> list[tuple[Path, str]]:
    """Collects ONLY compact training outputs (`summary.json`, `ablation_report.json`, `shards/*.json`, model `.npz`/`.json`)."""
    gcs_base = gcs_output_uri.strip().rstrip("/")
    pairs: list[tuple[Path, str]] = []

    run_dir = repo_root / "benchmarks/scoreboard_v2/cloud_runs" / run_tag
    for name in ("summary.json", "ablation_report.json"):
        p = run_dir / name
        if p.is_file():
            pairs.append((p, f"{gcs_base}/{name}"))

    shards_dir = run_dir / "shards"
    if shards_dir.is_dir():
        for sp in sorted(shards_dir.glob("*.json")):
            pairs.append((sp, f"{gcs_base}/shards/{sp.name}"))

    # Model checkpoint (.npz + .json) and any sibling temporal_decoder_*.npz/.json produced by the run
    seen_models: set[Path] = set()
    for mp in (model_out, model_out.with_suffix(".json")):
        if mp.is_file():
            seen_models.add(mp.resolve())
            pairs.append((mp, f"{gcs_base}/model/{mp.name}"))
    if model_out.parent.is_dir():
        for mp in sorted(model_out.parent.glob("temporal_decoder_*")):
            if mp.is_file() and mp.suffix in (".npz", ".json") and mp.resolve() not in seen_models:
                seen_models.add(mp.resolve())
                pairs.append((mp, f"{gcs_base}/model/{mp.name}"))

    return pairs


def upload_training_outputs(
    *,
    run_tag: str,
    model_out: Path,
    gcs_output_uri: str,
    manifest_payload: dict[str, Any],
    repo_root: Path = REPO,
    uploader: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    """Uploads compact training artifacts and `run_manifest.json` to GCS."""
    gcs_base = gcs_output_uri.strip().rstrip("/")
    pairs = collect_upload_artifacts(
        run_tag=run_tag,
        model_out=model_out,
        gcs_output_uri=gcs_base,
        repo_root=repo_root,
    )

    run_dir = repo_root / "benchmarks/scoreboard_v2/cloud_runs" / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_local = run_dir / "run_manifest.json"
    total_bytes = sum(p.stat().st_size for p, _ in pairs)
    payload = {
        **manifest_payload,
        "gcs_output_uri": gcs_base,
        "uploaded_files": [uri for _, uri in pairs] + [f"{gcs_base}/run_manifest.json"],
        "artifact_bytes": total_bytes,
    }
    manifest_local.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pairs.append((manifest_local, f"{gcs_base}/run_manifest.json"))

    if uploader is not None:
        for local_p, gcs_uri in pairs:
            uploader(local_p, gcs_uri)
    else:
        # Fast bulk upload for shards directory + individual tiny files
        shards_dir = run_dir / "shards"
        non_shard_pairs = [(p, u) for p, u in pairs if p.parent != shards_dir]
        if shards_dir.is_dir() and any(shards_dir.glob("*.json")):
            subprocess.run(
                ["gcloud", "storage", "cp", "-r", str(shards_dir), f"{gcs_base}/"],
                check=True,
            )
        for local_p, gcs_uri in non_shard_pairs:
            subprocess.run(["gcloud", "storage", "cp", str(local_p), gcs_uri], check=True)

    return {
        "gcs_output_uri": gcs_base,
        "uploaded_count": len(pairs),
        "total_bytes": sum(p.stat().st_size for p, _ in pairs),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="GCS-first Cloud Run GPU training wrapper for scripts/train_temporal_decoder.py"
    )
    ap.add_argument("--gcs-cache-root", default=DEFAULT_GCS_CACHE_ROOT)
    ap.add_argument("--extractor-version", default=DEFAULT_EXTRACTOR_VERSION)
    ap.add_argument("--gcs-cache-prefix", default="", help="Optional full GCS cache prefix override")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--gcs-output-uri", default="", help="GCS destination prefix for compact training outputs")
    ap.add_argument(
        "--extra-manifest",
        dest="extra_manifests",
        action="append",
        type=Path,
        default=[],
        help="Additional non-heldout JSONL manifest to stage into --cache-dir (repeatable)",
    )
    ap.add_argument(
        "--strip-jpegs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip r_crop_jpeg/dr_crop_jpeg blobs on download (default: enabled)",
    )
    ap.add_argument(
        "--strip-polygons",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also strip det_poly_xy/ath_poly_xy polygon blobs when --strip-jpegs is enabled (default: enabled)",
    )
    ap.add_argument("--download-workers", type=int, default=16)
    ap.add_argument(
        "--min-height",
        type=int,
        default=DEFAULT_MIN_HEIGHT,
        help="Minimum video height in pixels (default: 720; drops legacy 480p clips)",
    )
    ap.add_argument("--use-gcloud-cli", action="store_true", help="Force gcloud storage CLI instead of GCS HTTP API")
    ap.add_argument("--skip-download", action="store_true", help="Skip GCS download (use pre-staged --cache-dir)")
    ap.add_argument("--skip-upload", action="store_true", help="Skip uploading outputs back to GCS")
    ap.add_argument("--train-script", type=Path, default=DEFAULT_TRAIN_SCRIPT)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifests, print planned GCS staging and train command, then exit 0",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args, forwarded = ap.parse_known_args(argv)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    # Strip any duplicate --cache-dir in forwarded args so our ephemeral --cache-dir always wins
    forwarded = _strip_flag_from_forwarded(forwarded, "--cache-dir")

    run_tag = _extract_flag_value(forwarded, "--run-tag") or "cache_v23_fx2_temporal_v3"
    model_out_raw = _extract_flag_value(forwarded, "--model-out")
    model_out = Path(model_out_raw) if model_out_raw else (REPO / DEFAULT_MODEL_REL)
    if not model_out.is_absolute():
        model_out = REPO / model_out

    gcs_cache_prefix = build_gcs_cache_prefix(
        gcs_cache_root=args.gcs_cache_root,
        extractor_version=args.extractor_version,
        gcs_cache_prefix=args.gcs_cache_prefix,
    )
    gcs_output_uri = (args.gcs_output_uri or f"{DEFAULT_GCS_OUTPUT_ROOT}/{run_tag}").rstrip("/")

    manifests, primary_ds, ids_dir = discover_manifests_from_args(forwarded, args.extra_manifests, repo_root=REPO)
    bouts = collect_manifest_bouts(
        manifests,
        ids_dir=ids_dir,
        primary_dataset=primary_ds,
        min_height=args.min_height,
    )

    split_counts: dict[str, int] = {}
    mv_counts: dict[str, int] = {}
    for b in bouts:
        split_counts[b.split] = split_counts.get(b.split, 0) + 1
        mv_counts[b.preferred_mv] = mv_counts.get(b.preferred_mv, 0) + 1

    train_cmd = [sys.executable, str(args.train_script), "--cache-dir", str(args.cache_dir), *forwarded]

    print(
        f"[cloud_temporal_train] run_tag={run_tag} bouts={len(bouts)} splits={split_counts} "
        f"mask_versions={mv_counts} strip_jpegs={args.strip_jpegs} strip_polygons={args.strip_polygons}",
        flush=True,
    )
    print(f"[cloud_temporal_train] gcs_cache_prefix={gcs_cache_prefix}", flush=True)
    print(f"[cloud_temporal_train] gcs_output_uri={gcs_output_uri}", flush=True)

    if args.dry_run:
        sample_uris = [resolve_gcs_uris({"match_id": b.match_id, "gcs_masked_uri": b.gcs_masked_uri, "mask_version": b.mask_version}, gcs_cache_prefix)[0][1] for b in bouts[:5]]
        print(f"[cloud_temporal_train] DRY RUN sample GCS URIs: {sample_uris}", flush=True)
        print(f"[cloud_temporal_train] DRY RUN train cmd: {' '.join(train_cmd)}", flush=True)
        return 0

    dl_stats: dict[str, Any] = {"requested": len(bouts), "skipped_download": True}
    if not args.skip_download:
        dl_stats = download_bouts_from_gcs(
            bouts,
            args.cache_dir,
            gcs_cache_prefix,
            strip_jpegs=args.strip_jpegs,
            strip_polygons=args.strip_polygons,
            workers=args.download_workers,
            use_gcloud_cli=args.use_gcloud_cli,
        )
        print(
            f"[cloud_temporal_train] staging complete in {dl_stats['wall_sec']}s: "
            f"dl={dl_stats['downloaded']} skip={dl_stats['skipped_existing']} miss={dl_stats['missing']} "
            f"raw={dl_stats['raw_bytes'] / 1e9:.2f} GB -> disk={dl_stats['stored_bytes'] / 1e9:.2f} GB",
            flush=True,
        )

    t_train = time.perf_counter()
    print(f"[cloud_temporal_train] launching: {' '.join(train_cmd)}", flush=True)
    res = subprocess.run(train_cmd, check=False)
    train_wall = round(time.perf_counter() - t_train, 2)
    if res.returncode != 0:
        print(f"[cloud_temporal_train] training exited with code {res.returncode} after {train_wall}s", flush=True)
        return int(res.returncode)

    if not args.skip_upload and not _has_flag(forwarded, "--skip-export"):
        up_stats = upload_training_outputs(
            run_tag=run_tag,
            model_out=model_out,
            gcs_output_uri=gcs_output_uri,
            manifest_payload={
                "run_tag": run_tag,
                "extractor_version": args.extractor_version,
                "gcs_cache_prefix": gcs_cache_prefix,
                "bouts_requested": len(bouts),
                "splits": split_counts,
                "download_stats": {k: v for k, v in dl_stats.items() if k != "missing_ids"},
                "missing_count": len(dl_stats.get("missing_ids", [])),
                "train_wall_sec": train_wall,
                "forwarded_args": list(forwarded),
            },
            repo_root=REPO,
        )
        print(
            f"[cloud_temporal_train] uploaded {up_stats['uploaded_count']} compact artifacts "
            f"({up_stats['total_bytes'] / 1e6:.2f} MB) to {up_stats['gcs_output_uri']}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
