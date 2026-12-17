#!/usr/bin/env python3
"""CUDA L4 GPU rescore worker: rescore all 409 Train-322 + Dev-Val-87 raw fx2 caches with Hand Student v3.

Strict zero-leakage & isolation invariants:
  - Rescores ONLY match_ids explicitly listed in split_manifest_v2.json's train_match_ids + dev_val_match_ids (409).
  - Hard-asserts zero overlap with heldout_locked_match_ids (103) and quarantined corrupt match.
  - Writes ONLY to isolated GCS overlay prefix (`fx2_student_v3_train322`), refusing any `v2` path.
  - Streams raw features.npz from GCS over GCP-internal HTTP with parallel prefetch/decode/upload.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

for _p in (
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parents[4] / "backend" if len(Path(__file__).resolve().parents) > 4 else Path("/tmp/v3_work/code/backend"),
    Path(__file__).resolve().parents[4] / "scripts" if len(Path(__file__).resolve().parents) > 4 else Path("/tmp/v3_work/code/scripts"),
    Path("/tmp/v3_work/code/backend"),
    Path("/tmp/v3_work/code/scripts"),
    Path("/tmp/v3_work/code"),
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pack_and_train_hand_student_v3 import HandStudentV3Inference
from rescore_fx2_with_student_v2 import group_raise_episodes
from rollmetrics.video.hand_student import TILE_BORDER, TILE_SIZE
from rollmetrics.video.hand_student_v2 import EMBED_DIM, STUDENT_V2_SIZE

_TL_CLAHE = threading.local()


def _get_clahe() -> cv2.CLAHE:
    c = getattr(_TL_CLAHE, "clahe", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(3, 3))
        _TL_CLAHE.clahe = c
    return c


def preprocess_raw_crop_threadsafe(raw_bgr: np.ndarray, size: int = STUDENT_V2_SIZE) -> np.ndarray:
    if raw_bgr is None or raw_bgr.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    side = max(raw_bgr.shape[:2])
    interp = cv2.INTER_CUBIC if side < TILE_SIZE else cv2.INTER_AREA
    tile = cv2.resize(raw_bgr, (TILE_SIZE, TILE_SIZE), interpolation=interp)
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _get_clahe().apply(lab[..., 0])
    tile = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    b = TILE_BORDER
    tile = tile[b:-b, b:-b]
    return cv2.resize(tile, (size, size), interpolation=cv2.INTER_CUBIC)


class GCSHttpHelper:
    """Fast thread-safe GCS HTTP download/upload using GCE metadata token or gcloud fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tok = ""
        self._ts = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=120.0, write=120.0, pool=60.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=20),
        )

    def _token(self, *, force: bool = False) -> str:
        with self._lock:
            now = time.monotonic()
            if not force and self._tok and (now - self._ts) < 1800.0:
                return self._tok
            with contextlib.suppress(httpx.HTTPError, OSError, KeyError, ValueError):
                r = self._client.get(
                    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                    headers={"Metadata-Flavor": "Google"},
                    timeout=3.0,
                )
                if r.status_code == 200:
                    self._tok = str(r.json()["access_token"])
                    self._ts = now
                    return self._tok
            self._tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
            self._ts = now
            return self._tok

    @staticmethod
    def _split_uri(uri: str) -> tuple[str, str]:
        assert uri.startswith("gs://"), f"Not a gs:// URI: {uri}"
        bkt, _, obj = uri[5:].partition("/")
        return bkt, obj

    def download_bytes(self, uri: str) -> bytes:
        bkt, obj = self._split_uri(uri)
        url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                tok = self._token(force=(attempt > 0))
                resp = self._client.get(url, headers={"Authorization": f"Bearer {tok}"})
                if resp.status_code == 401 and attempt < 2:
                    continue
                resp.raise_for_status()
                return resp.content
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed downloading {uri}: {last_exc}")

    def upload_bytes(self, uri: str, payload: bytes) -> None:
        bkt, obj = self._split_uri(uri)
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{bkt}/o"
            f"?uploadType=media&name={urllib.parse.quote(obj, safe='')}"
        )
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                tok = self._token(force=(attempt > 0))
                resp = self._client.post(
                    url,
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/octet-stream"},
                    content=payload,
                )
                if resp.status_code == 401 and attempt < 2:
                    continue
                resp.raise_for_status()
                return
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed uploading {uri}: {last_exc}")

    def list_existing_stems(self, gcs_prefix: str) -> set[str]:
        bkt, prefix = self._split_uri(gcs_prefix.rstrip("/") + "/")
        stems: set[str] = set()
        page_token = ""
        while True:
            params: dict[str, str] = {"prefix": prefix, "maxResults": "1000"}
            if page_token:
                params["pageToken"] = page_token
            url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o"
            tok = self._token()
            resp = self._client.get(url, params=params, headers={"Authorization": f"Bearer {tok}"})
            if resp.status_code == 404:
                return stems
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("items") or []:
                name = str(item.get("name") or "")
                if name.endswith(".npz"):
                    stems.add(Path(name).stem)
            page_token = str(data.get("nextPageToken") or "")
            if not page_token:
                break
        return stems

    def close(self) -> None:
        self._client.close()


def pool_episode_windows_v3(
    clf: HandStudentV3Inference,
    frame_embs: np.ndarray,
    valid_mask: np.ndarray,
    episodes: list[list[int]],
    *,
    window_k: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(valid_mask)
    out_pv = np.full((n, 3), np.nan, dtype=np.float32)
    out_ps = np.full((n, 5), np.nan, dtype=np.float32)
    out_ph = np.full((n, 3), np.nan, dtype=np.float32)
    out_emb = np.zeros((n, EMBED_DIM), dtype=np.float16)
    if n == 0 or not episodes:
        return out_pv, out_ps, out_ph, out_emb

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
        pv_b, ps_b, ph_b, emb_b, _aw = clf.pool_embeddings_batch(z_seq, m_seq)
        for bi, idx in enumerate(chunk_idx):
            out_pv[idx] = pv_b[bi]
            out_ps[idx] = ps_b[bi]
            out_ph[idx] = ph_b[bi]
            out_emb[idx] = emb_b[bi].astype(np.float16)
    return out_pv, out_ps, out_ph, out_emb


def decode_raw_npz_bytes(raw_bytes: bytes) -> dict[str, Any]:
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as z:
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

    r_valid_idx: list[int] = []
    dr_valid_idx: list[int] = []
    tiles: list[np.ndarray] = []

    for i in range(len(r_tile_ok)):
        if not bool(r_tile_ok[i]) or i + 1 >= len(r_off):
            continue
        s0, s1 = int(r_off[i]), int(r_off[i + 1])
        if s1 > s0 and s1 <= len(r_buf):
            raw = cv2.imdecode(np.frombuffer(r_buf[s0:s1].tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is not None:
                r_valid_idx.append(i)
                tiles.append(preprocess_raw_crop_threadsafe(raw))

    for i in range(len(dr_tile_ok)):
        if not bool(dr_tile_ok[i]) or i + 1 >= len(dr_off):
            continue
        s0, s1 = int(dr_off[i]), int(dr_off[i + 1])
        if s1 > s0 and s1 <= len(dr_buf):
            raw = cv2.imdecode(np.frombuffer(dr_buf[s0:s1].tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is not None:
                dr_valid_idx.append(i)
                tiles.append(preprocess_raw_crop_threadsafe(raw))

    return {
        "n_r": len(r_tile_ok),
        "n_dr": len(dr_tile_ok),
        "r_times": r_times,
        "r_arm": r_arm,
        "dr_t": dr_t,
        "dr_arm": dr_arm,
        "dr_ep": dr_ep,
        "r_valid_idx": r_valid_idx,
        "dr_valid_idx": dr_valid_idx,
        "tiles": tiles,
    }


def score_prepared_bout(prep: dict[str, Any], clf: HandStudentV3Inference, *, batch_size: int = 128) -> dict[str, np.ndarray]:
    all_pv, all_ps, all_ph, all_emb, all_attn = clf.encode_tiles(prep["tiles"], batch_size=batch_size)
    n_r = int(prep["n_r"])
    n_dr = int(prep["n_dr"])
    r_valid_idx: list[int] = prep["r_valid_idx"]
    dr_valid_idx: list[int] = prep["dr_valid_idx"]
    n_r_dec = len(r_valid_idx)

    r_pv_f = np.full((n_r, 3), np.nan, dtype=np.float32)
    r_ps_f = np.full((n_r, 5), np.nan, dtype=np.float32)
    r_ph_f = np.full((n_r, 3), np.nan, dtype=np.float32)
    r_emb_f = np.zeros((n_r, EMBED_DIM), dtype=np.float32)
    r_attn = np.zeros(n_r, dtype=np.float32)
    r_dec_mask = np.zeros(n_r, dtype=bool)
    for j, ri in enumerate(r_valid_idx):
        r_pv_f[ri] = all_pv[j]
        r_ps_f[ri] = all_ps[j]
        r_ph_f[ri] = all_ph[j]
        r_emb_f[ri] = all_emb[j]
        r_attn[ri] = all_attn[j]
        r_dec_mask[ri] = True

    r_eps = group_raise_episodes(prep["r_times"], prep["r_arm"], r_dec_mask, gap_sec=1.0)
    r_pv_b, r_ps_b, r_ph_b, r_emb_b = pool_episode_windows_v3(clf, r_emb_f, r_dec_mask, r_eps, window_k=7)

    dr_pv_f = np.full((n_dr, 3), np.nan, dtype=np.float32)
    dr_ps_f = np.full((n_dr, 5), np.nan, dtype=np.float32)
    dr_ph_f = np.full((n_dr, 3), np.nan, dtype=np.float32)
    dr_emb_f = np.zeros((n_dr, EMBED_DIM), dtype=np.float32)
    dr_attn = np.zeros(n_dr, dtype=np.float32)
    dr_dec_mask = np.zeros(n_dr, dtype=bool)
    for j, di in enumerate(dr_valid_idx):
        k = n_r_dec + j
        dr_pv_f[di] = all_pv[k]
        dr_ps_f[di] = all_ps[k]
        dr_ph_f[di] = all_ph[k]
        dr_emb_f[di] = all_emb[k]
        dr_attn[di] = all_attn[k]
        dr_dec_mask[di] = True

    dr_ep = prep["dr_ep"]
    dr_eps = group_raise_episodes(
        prep["dr_t"],
        prep["dr_arm"],
        dr_dec_mask,
        gap_sec=1.0,
        episode_ids=dr_ep if len(dr_ep) == n_dr else None,
    )
    dr_pv_b, dr_ps_b, dr_ph_b, dr_emb_b = pool_episode_windows_v3(clf, dr_emb_f, dr_dec_mask, dr_eps, window_k=9)

    return {
        "r_pv": r_pv_b,
        "r_ps": r_ps_b,
        "r_phand": r_ph_b,
        "r_emb": r_emb_b,
        "r_pv_frame": r_pv_f,
        "r_ps_frame": r_ps_f,
        "r_phand_frame": r_ph_f,
        "r_attn_logit": r_attn,
        "dr_pv": dr_pv_b,
        "dr_ps": dr_ps_b,
        "dr_phand": dr_ph_b,
        "dr_emb": dr_emb_b,
        "dr_pv_frame": dr_pv_f,
        "dr_ps_frame": dr_ps_f,
        "dr_phand_frame": dr_ph_f,
        "dr_attn_logit": dr_attn,
        "dr_t": prep["dr_t"].astype(np.float64),
        "r_times": prep["r_times"].astype(np.float64),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="JSON list of 409 {match_id, split, gcs_raw_uri}")
    ap.add_argument("--split-manifest", type=Path, required=True, help="split_manifest_v2.json for hard heldout guard")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--gcs-overlay-prefix", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--prefetch-workers", type=int, default=4)
    ap.add_argument("--upload-workers", type=int, default=4)
    args = ap.parse_args()

    out_pref = args.gcs_overlay_prefix.rstrip("/")
    if "student_v2" in out_pref or "scaleaug" in out_pref:
        raise ValueError(f"Refusing to write to protected v2 GCS overlay prefix: {out_pref}")

    sp = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    allowed_ids = set(sp["train_match_ids"]) | set(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    quarantined = set(sp.get("quarantined_corrupt_ids") or [])

    entries: list[dict[str, Any]] = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert len(entries) == 409, f"Expected 409 manifest entries, got {len(entries)}"
    for e in entries:
        mid = str(e["match_id"])
        assert mid in allowed_ids, f"Unallowed match_id in rescore manifest: {mid}"
        assert mid not in held_ids, f"HELDOUT LEAK BLOCKED: {mid}"
        assert mid not in quarantined, f"QUARANTINED MATCH BLOCKED: {mid}"

    task_idx = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
    task_cnt = int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1"))
    my_entries = [e for idx, e in enumerate(entries) if idx % task_cnt == task_idx]

    gcs = GCSHttpHelper()
    existing = gcs.list_existing_stems(out_pref)
    todo = [e for e in my_entries if str(e["match_id"]) not in existing]
    print(
        f"[rescore_v3] task {task_idx+1}/{task_cnt}: assigned={len(my_entries)}, already_done={len(my_entries)-len(todo)}, todo={len(todo)}",
        flush=True,
    )
    if not todo:
        gcs.close()
        return 0

    clf = HandStudentV3Inference(args.model_dir, device=args.device)
    print(f"[rescore_v3] loaded Hand Student v3 ONNX ({clf.backend})", flush=True)

    t0 = time.perf_counter()
    total_r = 0
    total_dr = 0
    done = 0

    def _fetch_and_decode(entry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        raw = gcs.download_bytes(str(entry["gcs_raw_uri"]))
        return entry, decode_raw_npz_bytes(raw)

    def _upload_overlay(dst_uri: str, overlay: dict[str, np.ndarray]) -> None:
        buf = io.BytesIO()
        np.savez_compressed(buf, **overlay)
        gcs.upload_bytes(dst_uri, buf.getvalue())

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.prefetch_workers)) as fetch_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.upload_workers)) as up_pool,
    ):
        in_flight: list[concurrent.futures.Future[tuple[dict[str, Any], dict[str, Any]]]] = []
        up_futures: list[concurrent.futures.Future[None]] = []
        max_prefetch = max(4, args.prefetch_workers * 2)
        next_i = 0

        while next_i < len(todo) and len(in_flight) < max_prefetch:
            in_flight.append(fetch_pool.submit(_fetch_and_decode, todo[next_i]))
            next_i += 1

        while in_flight:
            fut = in_flight.pop(0)
            entry, prep = fut.result()
            if next_i < len(todo):
                in_flight.append(fetch_pool.submit(_fetch_and_decode, todo[next_i]))
                next_i += 1

            mid = str(entry["match_id"])
            overlay = score_prepared_bout(prep, clf, batch_size=args.batch_size)
            total_r += len(prep["r_valid_idx"])
            total_dr += len(prep["dr_valid_idx"])
            dst_uri = f"{out_pref}/{mid}.npz"
            up_futures.append(up_pool.submit(_upload_overlay, dst_uri, overlay))

            # Bound queued upload memory
            if len(up_futures) >= max(4, args.upload_workers * 2):
                up_futures.pop(0).result()

            done += 1
            if done % 25 == 0 or done == len(todo):
                elapsed = time.perf_counter() - t0
                rate = done / max(0.1, elapsed)
                eta = (len(todo) - done) / max(1e-4, rate)
                print(
                    f"[rescore_v3] {done}/{len(todo)} matches ({rate:.2f}/s, ETA {eta:.0f}s) | "
                    f"r_crops={total_r}, dr_crops={total_dr}",
                    flush=True,
                )

        for uf in up_futures:
            uf.result()

    gcs.close()
    print(
        f"[rescore_v3] COMPLETE: {done} matches in {time.perf_counter()-t0:.1f}s "
        f"(r_crops={total_r}, dr_crops={total_dr}) -> {out_pref}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
