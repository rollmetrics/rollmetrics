#!/usr/bin/env python3
"""Phase 5C: Pack Leak-Free Dual-Crop (336px Hand + 224px Torso/Armband) Train-322 Dataset
and Train Dual-Branch Hand Student v4 (DINOv2-B/14, bf16, FP16 ONNX Export).

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams, Dev-Val-87 = 11 streams,
     Heldout-103 = 6 streams LOCKED).
  2. ALL training bursts come strictly from Train-322 + verified-disjoint external human bursts:
     machine-asserts 0 overlap with Dev-Val-87 and Heldout-103 on BOTH match_id and video_id/stream.
  3. Step 4 8fps Blind Micro-VAR verified labels are loaded STRICTLY from Train-322 cache files ONLY.
  4. Cold Dev-Val-87 human hand eval (`n = 12`) is packed separately and evaluated strictly in
     aggregate (ZERO per-match error inspection or printing).
  5. Writes ONLY to isolated step5_fast_cv_v4 and gs://rollmetrics-model-vault/models/fast_cv_v4_train322/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import gc
import inspect
import io
import json
import math
import random
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = (
    Path(__file__).resolve().parents[5]
    if len(Path(__file__).resolve().parents) > 5
    else Path(__file__).resolve().parent
)
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP5_DIR,
    Path("/tmp/p5c/code/backend"),
    Path("/tmp/p5c/code/data/runtime/score_cycles/uniform_v2"),
    Path("/tmp/p5c/code/data/runtime/score_cycles/uniform_v2/step5_fast_cv_v4"),
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pack_and_train_hand_student_v3 import (
    HAND_CLASSES,
    HAND_MAP,
    MultiFrameAttentionPoolerV3,
    apply_glare_recovery_or_bloom,
    evaluate_hand_predictions,
)
from rollmetrics.video.hand_student import SIGNAL_CLASSES, _softmax
from rollmetrics.video.hand_student_v2 import (
    EMBED_DIM,
    HARD_BOUNDARY_LABELS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIG_OF_LABEL,
    VALUE_CLASSES,
    VALUE_MAP,
    augment_burst_v2,
    calibrate_v2_thresholds,
    load_dinov2_backbone,
)

HAND_SIZE_V4 = 336
TORSO_SIZE_V4 = 224
K_FRAMES_V4 = 7

_TL_GLARE = threading.local()
_TL_HAND = threading.local()


def _get_glare_clahe() -> cv2.CLAHE:
    c = getattr(_TL_GLARE, "c", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(10, 10))
        _TL_GLARE.c = c
    return c


def _get_hand_clahe() -> cv2.CLAHE:
    c = getattr(_TL_HAND, "c", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(3, 3))
        _TL_HAND.c = c
    return c


def _recover_glare_336(bgr: np.ndarray) -> np.ndarray:
    if bgr is None or bgr.size == 0:
        return np.zeros((HAND_SIZE_V4, HAND_SIZE_V4, 3), dtype=np.uint8)
    h = bgr.shape[0]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    up_h = max(1, int(0.60 * h))
    non_black = np.max(bgr[:up_h], axis=2) > 8
    up_vals = l_ch[:up_h][non_black]
    rec = bgr
    if up_vals.size >= 64:
        med_up = float(np.median(up_vals))
        p80 = float(np.percentile(up_vals, 80))
        p92 = float(np.percentile(up_vals, 92))
        if med_up >= 126.0 or p80 >= 172.0:
            strength = max(
                float(np.clip((p80 - 166.0) / 34.0, 0.0, 1.0)),
                float(np.clip((p92 - 208.0) / 32.0, 0.0, 1.0)) if med_up >= 128.0 else 0.0,
                float(np.clip((med_up - 138.0) / 38.0, 0.0, 1.0)),
            )
            if strength > 0.04:
                norm_hi = np.clip((l_ch - 120.0) / 135.0, 0.0, 1.0)
                l_sh_u8 = np.clip(np.round(l_ch - (strength * 38.0) * (norm_hi**1.20)), 0, 255).astype(np.uint8)
                l_clahe = _get_glare_clahe().apply(l_sh_u8).astype(np.float32)
                blur = cv2.GaussianBlur(l_clahe, (0, 0), sigmaX=1.1)
                l_crisp = l_clahe + (0.50 * strength) * (l_clahe - blur)
                vy = np.ones((h, 1), dtype=np.float32)
                taper = int(0.58 * h)
                if h > taper:
                    vy[taper:, 0] = np.linspace(1.0, 0.10, h - taper, dtype=np.float32)
                w_map = (strength * 0.88) * vy * np.clip((l_ch - 75.0) / 80.0, 0.20, 1.0) * (np.max(bgr, axis=2) > 8)
                lab_o = lab.copy()
                lab_o[:, :, 0] = np.clip(np.round((1.0 - w_map) * l_ch + w_map * l_crisp), 0, 255).astype(np.uint8)
                rec = cv2.cvtColor(lab_o, cv2.COLOR_LAB2BGR)
    interp = cv2.INTER_CUBIC if min(rec.shape[:2]) < HAND_SIZE_V4 else cv2.INTER_AREA
    tile = cv2.resize(rec, (HAND_SIZE_V4, HAND_SIZE_V4), interpolation=interp)
    lab2 = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    lab2[..., 0] = _get_hand_clahe().apply(lab2[..., 0])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def _encode_jpeg(img: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


def _decode_jpeg(raw: bytes, size: int) -> np.ndarray:
    if not raw:
        return np.zeros((size, size, 3), dtype=np.uint8)
    arr = np.frombuffer(raw, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    if im.shape[0] != size or im.shape[1] != size:
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_CUBIC if im.shape[0] < size else cv2.INTER_AREA)
    return im


def _stream_of_match_id(mid: str, vid_by_mid: dict[str, str]) -> str:
    if vid_by_mid.get(mid):
        return vid_by_mid[mid]
    m = re.match(r"^(?:fac|trn)_(?:cbjj_hud|ibjjf_hud|smoothcomp_pbjjf|smoothcomp_sauev)_(.+)_\d+$", mid)
    return m.group(1) if m else mid


def _normalize_hand(val: Any) -> str:
    s = str(val or "").strip().lower()
    return s if s in HAND_MAP else "unknown"


def _assert_no_leak(mid: str, stream_id: str, forbidden_mids: set[str], forbidden_streams: set[str], tag: str) -> None:
    if mid in forbidden_mids:
        raise AssertionError(f"LEAKAGE BLOCKED ({tag}): match_id={mid}")
    if stream_id in forbidden_streams:
        raise AssertionError(f"LEAKAGE BLOCKED ({tag}): stream_id={stream_id} (match_id={mid})")
    for fs in forbidden_streams:
        if len(fs) >= 8 and (fs in mid or fs == stream_id):
            raise AssertionError(f"LEAKAGE BLOCKED ({tag}): forbidden stream {fs} in match_id={mid}")


class GCSHelper:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tok = ""
        self._ts = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=180.0, write=180.0, pool=60.0),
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
    def _split(uri: str) -> tuple[str, str]:
        assert uri.startswith("gs://")
        bkt, _, obj = uri[5:].partition("/")
        return bkt, obj

    def download_bytes(self, uri: str) -> bytes | None:
        bkt, obj = self._split(uri)
        url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        for attempt in range(3):
            try:
                tok = self._token(force=(attempt > 0))
                resp = self._client.get(url, headers={"Authorization": f"Bearer {tok}"})
                if resp.status_code == 404:
                    return None
                if resp.status_code == 401 and attempt < 2:
                    continue
                resp.raise_for_status()
                return resp.content
            except (httpx.HTTPError, OSError):
                time.sleep(1.2 * (attempt + 1))
        return None

    def upload_file(self, src: Path, uri: str) -> None:
        subprocess.run(["gcloud", "storage", "cp", str(src), uri], check=True)

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------------------
# Phase 5C-1: Pack Dual-Crop Train-322 + Cold Dev-Val-87 Datasets from fx4
# ---------------------------------------------------------------------------
def _extract_fx4_crop_pool(raw_bytes: bytes) -> list[dict[str, Any]]:
    """Parses one match's fx4 crops.npz into chronological 15fps (t, arm, hand336_jpg, torso224_jpg) records."""
    out: list[dict[str, Any]] = []
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as z:
        for pref in ("r", "dr"):
            t_arr = z[f"{pref}_t"]
            arm_arr = z[f"{pref}_arm"]
            ok_arr = z[f"{pref}_tile_ok"].astype(bool)
            h_off = z[f"{pref}_hand336_off"]
            h_buf = z[f"{pref}_hand336_jpeg"]
            t_off = z[f"{pref}_torso224_off"]
            t_buf = z[f"{pref}_torso224_jpeg"]
            for i in range(len(t_arr)):
                if not bool(ok_arr[i]):
                    continue
                hs0, hs1 = int(h_off[i]), int(h_off[i + 1])
                ts0, ts1 = int(t_off[i]), int(t_off[i + 1])
                if hs1 <= hs0 or ts1 <= ts0:
                    continue
                out.append({
                    "t": float(t_arr[i]),
                    "arm": "right" if int(arm_arr[i]) == 1 else "left",
                    "hand_jpg": h_buf[hs0:hs1].tobytes(),
                    "torso_jpg": t_buf[ts0:ts1].tobytes(),
                })
    out.sort(key=lambda x: x["t"])
    return out


def _group_crop_episodes(pool: list[dict[str, Any]], gap_sec: float = 1.2) -> list[list[dict[str, Any]]]:
    by_arm: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}
    for it in pool:
        by_arm[it["arm"]].append(it)
    eps: list[list[dict[str, Any]]] = []
    for arm_list in by_arm.values():
        cur: list[dict[str, Any]] = []
        for it in arm_list:
            if cur and (it["t"] - cur[-1]["t"]) > gap_sec:
                eps.append(cur)
                cur = []
            cur.append(it)
        if cur:
            eps.append(cur)
    eps.sort(key=lambda e: e[0]["t"])
    return eps


def _subsample_k(items: list[Any], k: int = K_FRAMES_V4) -> list[Any]:
    if len(items) <= k:
        return list(items)
    idxs = np.linspace(0, len(items) - 1, k).round().astype(int).tolist()
    return [items[i] for i in idxs]


def _pick_window_frames(
    pool: list[dict[str, Any]],
    t0: float,
    t1: float,
    *,
    arm: str | None = None,
    pad: float = 0.40,
    k: int = K_FRAMES_V4,
) -> list[dict[str, Any]]:
    sub = [
        it for it in pool
        if (t0 - pad) <= it["t"] <= (t1 + pad) and (arm is None or arm not in ("left", "right") or it["arm"] == arm)
    ]
    if not sub and arm in ("left", "right"):
        sub = [it for it in pool if (t0 - pad) <= it["t"] <= (t1 + pad)]
    if not sub:
        return []
    # Deduplicate frames closer than 0.05s
    dedup: list[dict[str, Any]] = []
    for it in sub:
        if not dedup or (it["t"] - dedup[-1]["t"]) >= 0.05:
            dedup.append(it)
    return _subsample_k(dedup, k=k)


def pack_dual_datasets_v4(
    *,
    split_manifest: Path,
    gold_jsonl: Path,
    prior_v3_npz: Path,
    dev_cold_v3_npz: Path,
    step4_cache_dir: Path,
    gcs_fx4_prefix: str,
    out_train_npz: Path,
    out_dev_npz: Path,
    workers: int = 12,
) -> dict[str, Any]:
    """Packs leak-free Train-322 dual-crop dataset + separate cold Dev-Val-87 dual-crop eval dataset."""
    sp = json.loads(split_manifest.read_text(encoding="utf-8"))
    train_ids = set(sp["train_match_ids"])
    dev_ids = set(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    dev_streams = set(sp["dev_val_streams"])
    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(held_ids) == 103
    assert not (train_ids & dev_ids) and not (train_ids & held_ids)

    gold_rows = [json.loads(ln) for ln in gold_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    gold_by_mid = {str(r["match_id"]): r for r in gold_rows}
    vid_by_mid = {str(r["match_id"]): str(r.get("video_id") or "") for r in gold_rows}
    held_streams = {vid_by_mid[m] for m in held_ids if vid_by_mid.get(m)}
    forbidden_train_mids = dev_ids | held_ids
    forbidden_train_streams = dev_streams | held_streams

    # Identify all matches whose fx4 crops.npz we need (Train-322 + the matches in Dev-Val cold eval)
    with np.load(str(dev_cold_v3_npz), allow_pickle=False) as zd:
        dv_v3_blob = zd["jpeg_blob"]
        dv_v3_off = zd["frame_offsets"]
        dv_v3_rows: list[dict[str, Any]] = json.loads(bytes(zd["meta_json"]).decode("utf-8"))
    dv_eval_mids = {str(r["match_id"]) for r in dv_v3_rows}
    assert dv_eval_mids.issubset(dev_ids)

    need_mids = sorted(train_ids | dv_eval_mids)
    gcs = GCSHelper()
    t0_dl = time.perf_counter()
    print(f"[pack_v4] fetching fx4 crops.npz for {len(need_mids)} matches (322 Train + {len(dv_eval_mids)} Dev eval)...", flush=True)

    def _fetch_one(mid: str) -> tuple[str, list[dict[str, Any]]]:
        raw = gcs.download_bytes(f"{gcs_fx4_prefix.rstrip('/')}/{mid}/crops.npz")
        if raw is None:
            return mid, []
        return mid, _extract_fx4_crop_pool(raw)

    pools_by_mid: dict[str, list[dict[str, Any]]] = {}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for mid, cpool in pool.map(_fetch_one, need_mids):
                pools_by_mid[mid] = cpool
    finally:
        gcs.close()
    print(
        f"[pack_v4] fetched {sum(1 for v in pools_by_mid.values() if v)}/{len(need_mids)} non-empty fx4 crop pools "
        f"in {time.perf_counter() - t0_dl:.1f}s",
        flush=True,
    )

    # Storage buffers for Train-322 dual-crop dataset
    hand_chunks: list[bytes] = []
    hand_offs: list[int] = [0]
    hand_byte = 0
    torso_chunks: list[bytes] = []
    torso_offs: list[int] = [0]
    torso_byte = 0
    meta_rows: list[dict[str, Any]] = []
    covered_times: dict[str, list[float]] = defaultdict(list)

    def _append_dual_frames(h_jpgs: list[bytes], t_jpgs: list[bytes]) -> tuple[list[int], list[int]]:
        nonlocal hand_byte, torso_byte
        assert len(h_jpgs) == len(t_jpgs)
        hs0 = len(hand_offs) - 1
        ts0 = len(torso_offs) - 1
        for hb, tb in zip(h_jpgs, t_jpgs, strict=True):
            hand_chunks.append(hb)
            hand_byte += len(hb)
            hand_offs.append(hand_byte)
            torso_chunks.append(tb)
            torso_byte += len(tb)
            torso_offs.append(torso_byte)
        return [hs0, len(hand_offs) - 1], [ts0, len(torso_offs) - 1]

    # -------------------------------------------------------------------------
    # SOURCE 1: All 288 Human Bursts (3x upweighted!) + 1,544 Verified Leak-Free Teacher Bursts from v3
    # -------------------------------------------------------------------------
    with np.load(str(prior_v3_npz), allow_pickle=False) as z3:
        blob3 = z3["jpeg_blob"]
        off3 = z3["frame_offsets"]
        rows3: list[dict[str, Any]] = json.loads(bytes(z3["meta_json"]).decode("utf-8"))

    n_human = 0
    n_human_dual = 0
    n_prior_teacher = 0
    n_prior_teacher_dual = 0
    for r in rows3:
        src_r = str(r.get("src"))
        if src_r not in ("human", "teacher"):
            continue
        mid = str(r["match_id"])
        stream_id = _stream_of_match_id(mid, vid_by_mid)
        _assert_no_leak(mid, stream_id, forbidden_train_mids, forbidden_train_streams, f"prior_{src_r}_v3")
        lbl = str(r["label"]).lower()
        if lbl not in SIG_OF_LABEL:
            continue

        arm = str(r.get("arm", "right")).lower()
        t0_b = float(r.get("t0", 0.0))
        t1_b = float(r.get("t1", t0_b + 1.2))
        cpool = pools_by_mid.get(mid, [])
        fx4_frames = _pick_window_frames(cpool, t0_b, t1_b, arm=arm, pad=0.55, k=K_FRAMES_V4) if cpool else []

        # Original curated hand crops (upscaled to 336x336 glare-recovered)
        s0, s1 = int(r["std_slice"][0]), int(r["std_slice"][1])
        std_h_jpgs: list[bytes] = []
        std_t_jpgs: list[bytes] = []
        has_torso_std = False
        sub_idxs = _subsample_k(list(range(s0, s1)), k=K_FRAMES_V4)
        for idx_local, fi in enumerate(sub_idxs):
            raw_b = blob3[int(off3[fi]) : int(off3[fi + 1])].tobytes()
            im = _decode_jpeg(raw_b, 224)
            im336 = _recover_glare_336(im)
            std_h_jpgs.append(_encode_jpeg(im336, quality=90))
            if fx4_frames:
                tb = fx4_frames[min(len(fx4_frames) - 1, idx_local * len(fx4_frames) // max(1, len(sub_idxs)))]["torso_jpg"]
                std_t_jpgs.append(tb)
                has_torso_std = True
            else:
                std_t_jpgs.append(b"")

        std_h_sl, std_t_sl = _append_dual_frames(std_h_jpgs, std_t_jpgs)
        if fx4_frames:
            fx4_h_sl, fx4_t_sl = _append_dual_frames(
                [x["hand_jpg"] for x in fx4_frames],
                [x["torso_jpg"] for x in fx4_frames],
            )
            if src_r == "human":
                n_human_dual += 1
            else:
                n_prior_teacher_dual += 1
        else:
            fx4_h_sl, fx4_t_sl = [std_h_sl[1], std_h_sl[1]], [std_t_sl[1], std_t_sl[1]]

        w_row = (
            3.0 * (1.25 if str(r.get("origin")) == "cloud_active_v2" else 1.0)
            if src_r == "human"
            else 0.85 * float(r.get("w", 1.0))
        )
        meta_rows.append({
            "burst_id": str(r["burst_id"]),
            "match_id": mid,
            "venue": stream_id,
            "arm": arm,
            "t0": t0_b,
            "t1": t1_b,
            "label": lbl,
            "hand": _normalize_hand(r.get("hand")),
            "src": src_r,
            "origin": str(r.get("origin", f"{src_r}_v3")),
            "w": w_row,
            "std_slice": std_h_sl,
            "std_torso_slice": std_t_sl,
            "has_torso_std": has_torso_std,
            "fx4_slice": fx4_h_sl,
            "fx4_torso_slice": fx4_t_sl,
            "has_torso_fx4": bool(fx4_frames),
        })
        covered_times[mid].append(0.5 * (t0_b + t1_b))
        if src_r == "human":
            n_human += 1
        else:
            n_prior_teacher += 1

    # -------------------------------------------------------------------------
    # SOURCE 2: Clean Step 4 8fps Blind Micro-VAR Verified Train-322 Events ONLY!
    # -------------------------------------------------------------------------
    n_step4_pts = 0
    n_step4_nonpts = 0
    pts_to_lbl = {2: "two", 3: "three", 4: "four"}
    if step4_cache_dir.is_dir():
        for fp in sorted(step4_cache_dir.glob("*.json")):
            mid = fp.stem
            if mid not in train_ids:
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            assert str(d.get("split_v2") or "") == "train_322", f"Non-train Step4 file: {fp}"
            stream_id = _stream_of_match_id(mid, vid_by_mid)
            _assert_no_leak(mid, stream_id, forbidden_train_mids, forbidden_train_streams, "step4_micro_var")
            cpool = pools_by_mid.get(mid, [])
            if not cpool:
                continue

            # 2A: Confirmed points events with wristband_hand labels
            for ei, ev in enumerate(d.get("events") or []):
                if not bool(ev.get("referee_confirmed", False)):
                    continue
                pts = int(ev.get("points", 0))
                conf = float(ev.get("confidence", 0.0))
                if pts not in pts_to_lbl or conf < 0.78:
                    continue
                t_ev = float(ev.get("timestamp_sec", -1.0))
                if t_ev < 0.0:
                    continue
                if any(abs(t_ev - ct) <= 2.2 for ct in covered_times[mid]):
                    continue
                arm = str(ev.get("ref_arm", "")).lower()
                if arm not in ("left", "right"):
                    arm = ""
                frames = _pick_window_frames(cpool, t_ev - 0.8, t_ev + 1.5, arm=arm or None, pad=0.35, k=K_FRAMES_V4)
                if len(frames) < 2:
                    continue
                h_sl, t_sl = _append_dual_frames([x["hand_jpg"] for x in frames], [x["torso_jpg"] for x in frames])
                meta_rows.append({
                    "burst_id": f"step4_ev_{mid}_{ei}",
                    "match_id": mid,
                    "venue": stream_id,
                    "arm": frames[0]["arm"],
                    "t0": frames[0]["t"],
                    "t1": frames[-1]["t"],
                    "label": pts_to_lbl[pts],
                    "hand": _normalize_hand(ev.get("wristband_hand")),
                    "src": "step4_micro_var",
                    "origin": "step4_8fps_points",
                    "w": 1.40,
                    "std_slice": h_sl,
                    "std_torso_slice": t_sl,
                    "has_torso_std": True,
                    "fx4_slice": h_sl,
                    "fx4_torso_slice": t_sl,
                    "has_torso_fx4": True,
                })
                covered_times[mid].append(t_ev)
                n_step4_pts += 1

            # 2B: Rejected advantage / penalty / non-signal clip verdicts (cleanly separates flat-palm vs points!)
            clips_by_id = {int(c["clip_id"]): c for c in (d.get("clips") or []) if "clip_id" in c}
            for vi, vd in enumerate(d.get("clip_verdicts") or []):
                verdict = str(vd.get("verdict") or "").strip().lower()
                cid = int(vd.get("clip_id", -1))
                cinfo = clips_by_id.get(cid)
                if cinfo is None or verdict == "confirmed_points":
                    continue
                w0, w1 = float(cinfo["w0"]), float(cinfo["w1"])
                t_mid = 0.5 * (w0 + w1)
                if any(abs(t_mid - ct) <= 2.2 for ct in covered_times[mid]):
                    continue
                note = str(vd.get("brief_note") or "").lower()
                if verdict == "rejected_advantage":
                    lbl, w_v = "advantage", 1.45
                elif verdict == "rejected_penalty_or_reset":
                    lbl, w_v = ("penalty", 1.25) if ("penalt" in note or "stalling" in note) else ("procedural", 1.05)
                elif verdict in ("rejected_neighbor_or_non_signal", "no_signal"):
                    lbl, w_v = "not_signal", 1.00
                else:
                    continue
                frames = _pick_window_frames(cpool, w0, w1, arm=None, pad=0.15, k=K_FRAMES_V4)
                if len(frames) < 2:
                    continue
                h_sl, t_sl = _append_dual_frames([x["hand_jpg"] for x in frames], [x["torso_jpg"] for x in frames])
                meta_rows.append({
                    "burst_id": f"step4_vd_{mid}_{vi}",
                    "match_id": mid,
                    "venue": stream_id,
                    "arm": frames[0]["arm"],
                    "t0": frames[0]["t"],
                    "t1": frames[-1]["t"],
                    "label": lbl,
                    "hand": _normalize_hand(vd.get("wristband_hand")),
                    "src": "step4_micro_var",
                    "origin": f"step4_8fps_{verdict}",
                    "w": w_v,
                    "std_slice": h_sl,
                    "std_torso_slice": t_sl,
                    "has_torso_std": True,
                    "fx4_slice": h_sl,
                    "fx4_torso_slice": t_sl,
                    "has_torso_fx4": True,
                })
                covered_times[mid].append(t_mid)
                n_step4_nonpts += 1

    # -------------------------------------------------------------------------
    # SOURCE 3: Gold-Aligned Train-322 scoring_moments (points, advantage, penalty)
    # -------------------------------------------------------------------------
    n_gold = Counter()
    for mid in sorted(train_ids):
        row = gold_by_mid[mid]
        stream_id = _stream_of_match_id(mid, vid_by_mid)
        _assert_no_leak(mid, stream_id, forbidden_train_mids, forbidden_train_streams, "gold_moment")
        cpool = pools_by_mid.get(mid, [])
        if not cpool:
            continue
        eps = _group_crop_episodes(cpool, gap_sec=1.2)
        if not eps:
            continue
        lag = float(row.get("mean_ref_to_hud_lag_sec") or 3.8)
        lag = float(np.clip(lag, 1.5, 7.0))

        all_mom_ts = sorted(float(x["t_sec"]) for x in (row.get("scoring_moments") or []) if "t_sec" in x)
        for mi, m in enumerate(row.get("scoring_moments") or []):
            kind = str(m.get("kind") or "").lower()
            val = int(m.get("value", 0))
            t_mom = float(m["t_sec"])
            if kind == "points":
                if val not in pts_to_lbl or bool(m.get("merged", False)):
                    continue
                # Only align isolated gold point moments (>= 6.0s from adjacent moments) to avoid 2-vs-3 label collision!
                if any(abs(t_mom - ot) < 6.0 and abs(t_mom - ot) > 1e-3 for ot in all_mom_ts):
                    continue
                lbl, w_g = pts_to_lbl[val], 0.65
            elif kind == "advantage":
                lbl, w_g = "advantage", 1.15
            elif kind == "penalty":
                lbl, w_g = "penalty", 1.60
            else:
                continue

            t_ref = max(0.0, t_mom - lag)
            if any(abs(t_ref - ct) <= 3.0 for ct in covered_times[mid]):
                continue
            # Pick best episode within [t_ref - 3.0, t_ref + 2.5]
            cands = [
                ep for ep in eps
                if (t_ref - 3.0) <= 0.5 * (ep[0]["t"] + ep[-1]["t"]) <= (t_ref + 2.5) and len(ep) >= 2
            ]
            if not cands:
                continue
            best_ep = min(cands, key=lambda ep: abs(0.5 * (ep[0]["t"] + ep[-1]["t"]) - t_ref))
            frames = _subsample_k(best_ep, k=K_FRAMES_V4)
            h_sl, t_sl = _append_dual_frames([x["hand_jpg"] for x in frames], [x["torso_jpg"] for x in frames])
            meta_rows.append({
                "burst_id": f"gold_{kind}_{mid}_{mi}",
                "match_id": mid,
                "venue": stream_id,
                "arm": frames[0]["arm"],
                "t0": frames[0]["t"],
                "t1": frames[-1]["t"],
                "label": lbl,
                "hand": "unknown",
                "src": "gold_moment",
                "origin": f"gold_{kind}",
                "w": w_g,
                "std_slice": h_sl,
                "std_torso_slice": t_sl,
                "has_torso_std": True,
                "fx4_slice": h_sl,
                "fx4_torso_slice": t_sl,
                "has_torso_fx4": True,
            })
            covered_times[mid].append(0.5 * (frames[0]["t"] + frames[-1]["t"]))
            n_gold[kind] += 1

    # -------------------------------------------------------------------------
    # SOURCE 4: Guaranteed-Negative 0-0 Train-322 Match Bursts (0 pts, 0 adv, 0 pen)
    # -------------------------------------------------------------------------
    n_zero_neg = 0
    rng_neg = random.Random(202605)
    for mid in sorted(train_ids):
        row = gold_by_mid[mid]
        if (
            int(row.get("final_points_a", 0)) != 0
            or int(row.get("final_points_b", 0)) != 0
            or int(row.get("final_adv_a", 0)) != 0
            or int(row.get("final_adv_b", 0)) != 0
            or int(row.get("final_pen_a", 0)) != 0
            or int(row.get("final_pen_b", 0)) != 0
        ):
            continue
        stream_id = _stream_of_match_id(mid, vid_by_mid)
        _assert_no_leak(mid, stream_id, forbidden_train_mids, forbidden_train_streams, "zero_neg")
        cpool = pools_by_mid.get(mid, [])
        if not cpool:
            continue
        eps = [ep for ep in _group_crop_episodes(cpool, gap_sec=1.2) if len(ep) >= 2]
        if not eps:
            continue
        # Sample up to 3 guaranteed-negative episodes per 0-0-0-0 match (avoid final 8s winner raise!)
        dur = float(row.get("duration_sec") or 300.0)
        mid_eps = [ep for ep in eps if ep[-1]["t"] < dur - 8.0]
        rng_neg.shuffle(mid_eps)
        for ni, ep in enumerate(mid_eps[:3]):
            t_c = 0.5 * (ep[0]["t"] + ep[-1]["t"])
            if any(abs(t_c - ct) <= 2.5 for ct in covered_times[mid]):
                continue
            frames = _subsample_k(ep, k=K_FRAMES_V4)
            h_sl, t_sl = _append_dual_frames([x["hand_jpg"] for x in frames], [x["torso_jpg"] for x in frames])
            meta_rows.append({
                "burst_id": f"zero00_{mid}_{ni}",
                "match_id": mid,
                "venue": stream_id,
                "arm": frames[0]["arm"],
                "t0": frames[0]["t"],
                "t1": frames[-1]["t"],
                "label": "not_signal",
                "hand": "unknown",
                "src": "zero_zero_neg",
                "origin": "zero_zero_match_neg",
                "w": 0.75,
                "std_slice": h_sl,
                "std_torso_slice": t_sl,
                "has_torso_std": True,
                "fx4_slice": h_sl,
                "fx4_torso_slice": t_sl,
                "has_torso_fx4": True,
            })
            covered_times[mid].append(t_c)
            n_zero_neg += 1

    # Hard zero-leak verification on packed Train-322 dataset
    tr_mids_packed = {r["match_id"] for r in meta_rows}
    tr_streams_packed = {r["venue"] for r in meta_rows}
    assert not (tr_mids_packed & dev_ids), "TRAIN DATASET LEAKED DEV-VAL MATCH_ID!"
    assert not (tr_mids_packed & held_ids), "TRAIN DATASET LEAKED HELDOUT MATCH_ID!"
    assert not (tr_streams_packed & dev_streams), "TRAIN DATASET LEAKED DEV-VAL STREAM!"
    assert not (tr_streams_packed & held_streams), "TRAIN DATASET LEAKED HELDOUT STREAM!"

    out_train_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_train_npz,
        hand_blob=np.frombuffer(b"".join(hand_chunks), dtype=np.uint8),
        hand_offsets=np.asarray(hand_offs, dtype=np.int64),
        torso_blob=np.frombuffer(b"".join(torso_chunks), dtype=np.uint8),
        torso_offsets=np.asarray(torso_offs, dtype=np.int64),
        meta_json=np.frombuffer(json.dumps(meta_rows).encode("utf-8"), dtype=np.uint8),
    )

    # -------------------------------------------------------------------------
    # COLD DEV-VAL-87 HUMAN EVAL PACK (12 non-skip bursts, EVAL-ONLY!)
    # -------------------------------------------------------------------------
    dv_h_chunks: list[bytes] = []
    dv_h_offs: list[int] = [0]
    dv_h_byte = 0
    dv_t_chunks: list[bytes] = []
    dv_t_offs: list[int] = [0]
    dv_t_byte = 0
    dv_meta: list[dict[str, Any]] = []
    dv_torso_matched = 0

    for r in dv_v3_rows:
        mid = str(r["match_id"])
        assert mid in dev_ids and mid not in train_ids and mid not in held_ids
        arm = str(r.get("arm", "right")).lower()
        t0_b = float(r.get("t0", 0.0))
        t1_b = float(r.get("t1", t0_b + 1.2))
        cpool = pools_by_mid.get(mid, [])
        fx4_frames = _pick_window_frames(cpool, t0_b, t1_b, arm=arm, pad=0.65, k=K_FRAMES_V4) if cpool else []

        s0, s1 = int(r["std_slice"][0]), int(r["std_slice"][1])
        hs0 = len(dv_h_offs) - 1
        ts0 = len(dv_t_offs) - 1
        idxs = _subsample_k(list(range(s0, s1)), k=K_FRAMES_V4)
        for idx_local, fi in enumerate(idxs):
            raw_b = dv_v3_blob[int(dv_v3_off[fi]) : int(dv_v3_off[fi + 1])].tobytes()
            im336 = _recover_glare_336(_decode_jpeg(raw_b, 224))
            hb = _encode_jpeg(im336, quality=92)
            tb = (
                fx4_frames[min(len(fx4_frames) - 1, idx_local * len(fx4_frames) // max(1, len(idxs)))]["torso_jpg"]
                if fx4_frames
                else b""
            )
            dv_h_chunks.append(hb)
            dv_h_byte += len(hb)
            dv_h_offs.append(dv_h_byte)
            dv_t_chunks.append(tb)
            dv_t_byte += len(tb)
            dv_t_offs.append(dv_t_byte)
        if fx4_frames:
            dv_torso_matched += 1
        dv_meta.append({
            "burst_id": str(r["burst_id"]),
            "match_id": mid,
            "venue": str(r["venue"]),
            "arm": arm,
            "t0": t0_b,
            "t1": t1_b,
            "label": str(r["label"]).lower(),
            "hand": _normalize_hand(r.get("hand")),
            "src": "human",
            "origin": "dev_val_cold_dual",
            "w": 1.0,
            "std_slice": [hs0, len(dv_h_offs) - 1],
            "std_torso_slice": [ts0, len(dv_t_offs) - 1],
            "has_torso_std": bool(fx4_frames),
            "fx4_slice": [hs0, len(dv_h_offs) - 1],
            "fx4_torso_slice": [ts0, len(dv_t_offs) - 1],
            "has_torso_fx4": bool(fx4_frames),
        })

    np.savez(
        out_dev_npz,
        hand_blob=np.frombuffer(b"".join(dv_h_chunks), dtype=np.uint8),
        hand_offsets=np.asarray(dv_h_offs, dtype=np.int64),
        torso_blob=np.frombuffer(b"".join(dv_t_chunks), dtype=np.uint8),
        torso_offsets=np.asarray(dv_t_offs, dtype=np.int64),
        meta_json=np.frombuffer(json.dumps(dv_meta).encode("utf-8"), dtype=np.uint8),
    )

    stats = {
        "train_total_bursts": len(meta_rows),
        "human_bursts": n_human,
        "human_with_fx4_dual": n_human_dual,
        "prior_teacher_bursts": n_prior_teacher,
        "prior_teacher_with_fx4_dual": n_prior_teacher_dual,
        "step4_points_bursts": n_step4_pts,
        "step4_nonpoints_bursts": n_step4_nonpts,
        "gold_moment_bursts": dict(n_gold),
        "zero_zero_neg_bursts": n_zero_neg,
        "train_label_counts": dict(Counter(r["label"] for r in meta_rows)),
        "train_hand_counts": dict(Counter(r["hand"] for r in meta_rows)),
        "cold_dev_val_n": len(dv_meta),
        "cold_dev_val_torso_matched": dv_torso_matched,
        "train_npz_mb": round(out_train_npz.stat().st_size / 1e6, 2),
        "dev_npz_mb": round(out_dev_npz.stat().st_size / 1e6, 2),
        "zero_leakage_verified": True,
    }
    print(f"[pack_v4] DONE: {json.dumps(stats, indent=2)}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# Dual-Crop Packed Dataset & Paired Burst Augmentation
# ---------------------------------------------------------------------------
class DualCropBurstDataset:
    def __init__(self, npz_path: Path) -> None:
        with np.load(str(npz_path), allow_pickle=False) as z:
            self.hand_blob: np.ndarray = z["hand_blob"]
            self.hand_offsets: np.ndarray = z["hand_offsets"]
            self.torso_blob: np.ndarray = z["torso_blob"]
            self.torso_offsets: np.ndarray = z["torso_offsets"]
            self.rows: list[dict[str, Any]] = json.loads(bytes(z["meta_json"]).decode("utf-8"))

    def decode_pair(self, fidx: int) -> tuple[np.ndarray, np.ndarray, bool]:
        hs0, hs1 = int(self.hand_offsets[fidx]), int(self.hand_offsets[fidx + 1])
        ts0, ts1 = int(self.torso_offsets[fidx]), int(self.torso_offsets[fidx + 1])
        h_img = _decode_jpeg(self.hand_blob[hs0:hs1].tobytes(), HAND_SIZE_V4)
        has_t = ts1 > ts0
        t_img = _decode_jpeg(self.torso_blob[ts0:ts1].tobytes(), TORSO_SIZE_V4) if has_t else np.zeros((TORSO_SIZE_V4, TORSO_SIZE_V4, 3), dtype=np.uint8)
        return h_img, t_img, has_t

    def sample_indices(self, row_idx: int, k_frames: int, rng: random.Random, *, is_eval: bool = False) -> list[int]:
        r = self.rows[row_idx]
        s0, s1 = int(r["std_slice"][0]), int(r["std_slice"][1])
        f0, f1 = int(r["fx4_slice"][0]), int(r["fx4_slice"][1])
        std_idx = list(range(s0, s1))
        fx4_idx = list(range(f0, f1))
        if is_eval:
            pool = std_idx if std_idx else fx4_idx
            return _subsample_k(pool, k=k_frames)
        if fx4_idx and std_idx and fx4_idx != std_idx:
            pool = fx4_idx if rng.random() < 0.55 else std_idx
        else:
            pool = fx4_idx or std_idx
        if not pool:
            return []
        p_len = rng.random()
        if p_len < 0.08:
            target_k = 1
        elif p_len < 0.25 and k_frames >= 3:
            target_k = rng.randint(2, k_frames - 1)
        else:
            target_k = k_frames
        if len(pool) <= target_k:
            return pool
        chosen = sorted(rng.sample(range(len(pool)), target_k))
        return [pool[i] for i in chosen]


def augment_dual_burst_v4(
    hands: list[np.ndarray],
    torsos: list[np.ndarray],
    has_torso: bool,
    rng: random.Random,
    *,
    glare_prob: float = 0.45,
    torso_drop_prob: float = 0.12,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Burst-consistent dual augmentation: glare/blur/scale on 336px hand + paired 224px torso."""
    aug_h = augment_burst_v2(hands, rng, size=HAND_SIZE_V4, crop_scale_aug=True)
    if aug_h and rng.random() < glare_prob:
        mode = "recover" if rng.random() < 0.50 else "bloom"
        aug_h = [apply_glare_recovery_or_bloom(im, rng, mode=mode) for im in aug_h]

    if (not has_torso) or (rng.random() < torso_drop_prob):
        aug_t = [np.zeros((TORSO_SIZE_V4, TORSO_SIZE_V4, 3), dtype=np.uint8) for _ in aug_h]
    else:
        aug_t = augment_burst_v2(torsos, rng, size=TORSO_SIZE_V4, crop_scale_aug=False)
        if aug_t and rng.random() < 0.30:
            mode_t = "recover" if rng.random() < 0.50 else "bloom"
            aug_t = [apply_glare_recovery_or_bloom(im, rng, mode=mode_t) for im in aug_t]
    return aug_h, aug_t


# ---------------------------------------------------------------------------
# Dual-Branch High-Res Hand Student v4 (DINOv2-B/14, 336px Hand + 224px Torso)
# ---------------------------------------------------------------------------
class DualCropHandStudentV4(nn.Module):
    """Shared DINOv2-B/14 encoder processing 336x336 hand (576 tokens) + 224x224 torso/armband (256 tokens)."""

    def __init__(
        self,
        *,
        backbone_name: str = "dinov2_vitb14",
        unfreeze_blocks: int = 6,
        dropout: float = 0.18,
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

        self.raw_dim = raw_dim  # 1536 for ViT-B/14
        self.hand_proj = nn.Sequential(nn.Linear(raw_dim, EMBED_DIM), nn.LayerNorm(EMBED_DIM))
        self.torso_proj = nn.Sequential(nn.Linear(raw_dim, 384), nn.LayerNorm(384))

        # Gated residual fusion: preserves hand-only strength when torso is absent/noisy
        self.fusion_gate = nn.Sequential(
            nn.Linear(EMBED_DIM + 384, 384),
            nn.GELU(),
            nn.Linear(384, EMBED_DIM),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(EMBED_DIM + 384, EMBED_DIM),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(EMBED_DIM, EMBED_DIM),
        )
        self.fused_norm = nn.LayerNorm(EMBED_DIM)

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

    def _encode_single(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        return torch.cat([feats["x_norm_clstoken"], feats["x_norm_patchtokens"].mean(dim=1)], dim=1)

    def extract_dual_embedding(self, hand_x: torch.Tensor, torso_x: torch.Tensor) -> torch.Tensor:
        zh = self.hand_proj(self._encode_single(hand_x))
        zt = self.torso_proj(self._encode_single(torso_x))
        # Soft presence mask: spatial variance is 0.0 for constant/blank images, > 1e-3 for real torso crops
        t_diff = torso_x - torso_x.mean(dim=(2, 3), keepdim=True)
        t_var = (t_diff * t_diff).mean(dim=(1, 2, 3))
        t_present = (t_var > 1e-3).to(dtype=zt.dtype).unsqueeze(-1)
        zt = zt * t_present
        cat = torch.cat([zh, zt], dim=1)
        gate = torch.sigmoid(self.fusion_gate(cat)) * t_present
        return self.fused_norm(zh + gate * self.fusion_mlp(cat))

    def encode_frames(
        self, hand_x: torch.Tensor, torso_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.extract_dual_embedding(hand_x, torso_x)
        zh = self.frame_drop(z)
        return (
            self.frame_value(zh),
            self.frame_signal(zh),
            self.frame_hand(zh),
            z,
            self.pooler.score_frame_attention(z),
        )

    def forward_burst(
        self, hand_seq: torch.Tensor, torso_seq: torch.Tensor, mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        bsz, k_len, c, hh, hw = hand_seq.shape
        _, _, _, th, tw = torso_seq.shape
        f_lv, f_ls, f_lh, flat_z, _ = self.encode_frames(
            hand_seq.reshape(bsz * k_len, c, hh, hw),
            torso_seq.reshape(bsz * k_len, c, th, tw),
        )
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


class _V4DualEmbWrapper(nn.Module):
    def __init__(self, model: DualCropHandStudentV4) -> None:
        super().__init__()
        self.m = model

    def forward(
        self, hand_pixels: torch.Tensor, torso_pixels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.m.encode_frames(hand_pixels, torso_pixels)


class _V4BurstPoolerWrapper(nn.Module):
    def __init__(self, pooler: MultiFrameAttentionPoolerV3) -> None:
        super().__init__()
        self.p = pooler

    def forward(
        self, embeddings: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.p(embeddings, mask)


def _frames_to_tensor(frames_bgr: list[np.ndarray], size: int) -> torch.Tensor:
    rgb = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in frames_bgr], axis=0)
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def _make_stream_folds(rows: list[dict[str, Any]], folds: int = 5, seed: int = 42) -> dict[str, int]:
    counts = Counter(str(r["venue"]) for r in rows if r["src"] == "human")
    all_streams = sorted({str(r["venue"]) for r in rows})
    random.Random(seed).shuffle(all_streams)
    all_streams.sort(key=lambda s: -counts[s])
    fold_totals = [0] * folds
    fold_of: dict[str, int] = {}
    for s in all_streams:
        f = min(range(folds), key=lambda k: fold_totals[k])
        fold_of[s] = f
        fold_totals[f] += max(1, counts[s])
    return fold_of


def train_one_v4_model(
    ds: DualCropBurstDataset,
    train_indices: list[int],
    *,
    weights_dir: Path,
    device: str,
    epochs: int = 12,
    batch_bursts: int = 8,
    grad_accum: int = 2,
    k_frames: int = K_FRAMES_V4,
    seed: int = 42,
) -> DualCropHandStudentV4:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    vitb_p = weights_dir / "dinov2_vitb14_pretrain.pth"
    model = DualCropHandStudentV4(
        backbone_name="dinov2_vitb14",
        unfreeze_blocks=6,
        dropout=0.18,
        pretrained=True,
        backbone_weights=vitb_p if vitb_p.is_file() else None,
    ).to(device)

    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    hd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": 2.5e-5, "weight_decay": 0.02}, {"params": hd_params, "lr": 2.5e-4, "weight_decay": 0.01}]
    )
    # Build weighted sampling pool so 3x upweighted human bursts + clean dual-crop sources stay well-balanced
    epoch_pool: list[int] = []
    for ri in train_indices:
        r = ds.rows[ri]
        reps = 3 if r["src"] == "human" else 1
        epoch_pool.extend([ri] * reps)

    steps_per_ep = max(1, math.ceil(len(epoch_pool) / max(1, batch_bursts * grad_accum)))
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, steps_per_ep)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    sig_to_id = {s: i for i, s in enumerate(SIGNAL_CLASSES)}
    rng = random.Random(seed)
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    # Mild class boost on rare signals (penalty, unusable) so other negatives never swamp them
    sig_class_w = torch.tensor([1.0, 1.15, 2.0, 0.90, 1.50], dtype=torch.float32, device=device)
    prep_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    def _prep_one_item(task_p: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, float, int, int, int, float]:
        ri, item_seed = task_p
        local_rng = random.Random(item_seed)
        row = ds.rows[ri]
        fidxs = ds.sample_indices(ri, k_frames, local_rng, is_eval=False)
        ht = torch.zeros((k_frames, 3, HAND_SIZE_V4, HAND_SIZE_V4), dtype=torch.float32)
        tt = torch.zeros((k_frames, 3, TORSO_SIZE_V4, TORSO_SIZE_V4), dtype=torch.float32)
        k_i = 0
        if fidxs:
            pairs = [ds.decode_pair(fi) for fi in fidxs]
            has_t = any(p[2] for p in pairs)
            aug_h, aug_t = augment_dual_burst_v4([p[0] for p in pairs], [p[1] for p in pairs], has_t, local_rng)
            k_i = min(k_frames, len(aug_h))
            ht[:k_i] = _frames_to_tensor(aug_h[:k_i], HAND_SIZE_V4)
            tt[:k_i] = _frames_to_tensor(aug_t[:k_i], TORSO_SIZE_V4)
        lbl = str(row["label"]).lower()
        ys = sig_to_id[SIG_OF_LABEL[lbl]]
        yv = VALUE_MAP.get(lbl, -1)
        h_lbl = str(row.get("hand", "unknown")).lower()
        yh = HAND_MAP.get(h_lbl, -1)
        w_base = 1.0 if row["src"] == "human" else float(row.get("w", 1.0))
        if lbl in HARD_BOUNDARY_LABELS:
            w_base *= 1.25
        return ht, tt, float(k_i), ys, yv, yh, w_base

    try:
        for ep in range(epochs):
            t_ep = time.perf_counter()
            model.train()
            order = list(epoch_pool)
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_batches = 0

            batches = [order[s : s + batch_bursts] for s in range(0, len(order), batch_bursts)]
            for step_i, batch_r in enumerate(batches):
                bsz = len(batch_r)
                prepped = list(prep_pool.map(_prep_one_item, [(ri, rng.randrange(1 << 30)) for ri in batch_r]))
                h_tensor = torch.stack([p[0] for p in prepped], dim=0).to(device, non_blocking=True)
                t_tensor = torch.stack([p[1] for p in prepped], dim=0).to(device, non_blocking=True)
                mask = torch.zeros((bsz, k_frames), dtype=torch.float32)
                for bi, p in enumerate(prepped):
                    mask[bi, : int(p[2])] = 1.0
                mask = mask.to(device, non_blocking=True)
                y_sig = torch.tensor([p[3] for p in prepped], dtype=torch.long, device=device)
                y_val = torch.tensor([p[4] for p in prepped], dtype=torch.long, device=device)
                y_hnd = torch.tensor([p[5] for p in prepped], dtype=torch.long, device=device)
                w_vec = torch.tensor([p[6] for p in prepped], dtype=torch.float32, device=device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model.forward_burst(h_tensor, t_tensor, mask)
                    l_sig_b = F.cross_entropy(
                        out["burst_signal_logits"], y_sig, weight=sig_class_w, reduction="none", label_smoothing=0.03
                    )
                    loss = (l_sig_b * w_vec).sum() / w_vec.sum().clamp(min=1e-6)

                    f_ls = out["frame_signal_logits"]
                    y_sig_exp = y_sig.unsqueeze(1).expand_as(mask).long()
                    l_sig_f = F.cross_entropy(
                        f_ls.reshape(-1, len(SIGNAL_CLASSES)), y_sig_exp.reshape(-1), weight=sig_class_w, reduction="none"
                    )
                    w_f = (mask * w_vec.unsqueeze(1)).reshape(-1)
                    loss = loss + 0.30 * (l_sig_f * w_f).sum() / w_f.sum().clamp(min=1e-6)

                    vm = y_val >= 0
                    if torch.any(vm):
                        l_val_b = F.cross_entropy(
                            out["burst_value_logits"][vm], y_val[vm], reduction="none", label_smoothing=0.03
                        )
                        loss = loss + 1.45 * (l_val_b * w_vec[vm]).sum() / w_vec[vm].sum().clamp(min=1e-6)
                        f_lv = out["frame_value_logits"][vm]
                        y_val_exp = y_val[vm].unsqueeze(1).expand(-1, k_frames).long()
                        l_val_f = F.cross_entropy(f_lv.reshape(-1, 3), y_val_exp.reshape(-1), reduction="none")
                        wf_v = (mask[vm] * w_vec[vm].unsqueeze(1)).reshape(-1)
                        loss = loss + 0.35 * (l_val_f * wf_v).sum() / wf_v.sum().clamp(min=1e-6)

                    hm = y_hnd >= 0
                    if torch.any(hm):
                        l_hnd_b = F.cross_entropy(
                            out["burst_hand_logits"][hm], y_hnd[hm], reduction="none", label_smoothing=0.03
                        )
                        loss = loss + 0.70 * (l_hnd_b * w_vec[hm]).sum() / w_vec[hm].sum().clamp(min=1e-6)

                    loss_scaled = loss / float(grad_accum)

                loss_scaled.backward()
                loss_sum += float(loss.detach().cpu())
                n_batches += 1
                if ((step_i + 1) % grad_accum == 0) or (step_i + 1 == len(batches)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()

            print(
                f"[v4_train] ep {ep + 1:02d}/{epochs:02d} | loss={loss_sum / max(1, n_batches):.4f} | "
                f"lr_hd={opt.param_groups[1]['lr']:.2e} | {time.perf_counter() - t_ep:.1f}s",
                flush=True,
            )
    finally:
        prep_pool.shutdown(wait=True)

    model.eval()
    return model


@torch.no_grad()
def predict_dataset_v4(
    model: DualCropHandStudentV4,
    ds: DualCropBurstDataset,
    indices: list[int],
    *,
    device: str,
    k_frames: int = K_FRAMES_V4,
    batch_bursts: int = 12,
) -> list[dict[str, Any]]:
    model.eval()
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    preds: list[dict[str, Any]] = []
    rng = random.Random(0)
    for s in range(0, len(indices), batch_bursts):
        sub = indices[s : s + batch_bursts]
        bsz = len(sub)
        h_t = torch.zeros((bsz, k_frames, 3, HAND_SIZE_V4, HAND_SIZE_V4), dtype=torch.float32)
        t_t = torch.zeros((bsz, k_frames, 3, TORSO_SIZE_V4, TORSO_SIZE_V4), dtype=torch.float32)
        m_t = torch.zeros((bsz, k_frames), dtype=torch.float32)
        for bi, ri in enumerate(sub):
            fidxs = ds.sample_indices(ri, k_frames, rng, is_eval=True)
            if not fidxs:
                continue
            pairs = [ds.decode_pair(fi) for fi in fidxs]
            k_i = min(k_frames, len(pairs))
            h_t[bi, :k_i] = _frames_to_tensor([p[0] for p in pairs[:k_i]], HAND_SIZE_V4)
            t_t[bi, :k_i] = _frames_to_tensor([p[1] for p in pairs[:k_i]], TORSO_SIZE_V4)
            m_t[bi, :k_i] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model.forward_burst(h_t.to(device), t_t.to(device), m_t.to(device))
        pv = _softmax(out["burst_value_logits"].float().cpu().numpy())
        ps = _softmax(out["burst_signal_logits"].float().cpu().numpy())
        ph = _softmax(out["burst_hand_logits"].float().cpu().numpy())
        for bi, ri in enumerate(sub):
            r = ds.rows[ri]
            preds.append({
                "burst_id": r["burst_id"],
                "match_id": r["match_id"],
                "venue": r["venue"],
                "label": r["label"],
                "hand": r.get("hand", "unknown"),
                "src": r["src"],
                "origin": r.get("origin", ""),
                "pv": pv[bi].tolist(),
                "ps": ps[bi].tolist(),
                "phand": ph[bi].tolist(),
            })
    return preds


class _StaticPosDINOv2Wrapper(nn.Module):
    """Exports DualCropHandStudentV4 with static pre-interpolated 336x336 & 224x224 pos_embeds (ZERO Resize/Memcpy)."""

    def __init__(self, model: DualCropHandStudentV4) -> None:
        super().__init__()
        self.m = model
        bb = model.backbone
        # Pre-compute exact static pos_embed for 336x336 (24x24) and 224x224 (16x16) once!
        with torch.no_grad():
            dummy_h = bb.patch_embed(torch.zeros(1, 3, HAND_SIZE_V4, HAND_SIZE_V4))
            dummy_h = torch.cat((bb.cls_token.expand(1, -1, -1), dummy_h), dim=1)
            pos_336 = bb.interpolate_pos_encoding(dummy_h, HAND_SIZE_V4, HAND_SIZE_V4).detach().clone()

            dummy_t = bb.patch_embed(torch.zeros(1, 3, TORSO_SIZE_V4, TORSO_SIZE_V4))
            dummy_t = torch.cat((bb.cls_token.expand(1, -1, -1), dummy_t), dim=1)
            pos_224 = bb.interpolate_pos_encoding(dummy_t, TORSO_SIZE_V4, TORSO_SIZE_V4).detach().clone()
        self.register_buffer("pos_336", pos_336)
        self.register_buffer("pos_224", pos_224)

    def _encode_static(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        bb = self.m.backbone
        tok = bb.patch_embed(x)
        cls_tok = bb.cls_token.expand(tok.shape[0], -1, -1)
        tok = torch.cat((cls_tok, tok), dim=1) + pos
        for blk in bb.blocks:
            tok = blk(tok)
        tok = bb.norm(tok)
        return torch.cat([tok[:, 0], tok[:, 1:].mean(dim=1)], dim=1)

    def forward(
        self, hand_pixels: torch.Tensor, torso_pixels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zh = self.m.hand_proj(self._encode_static(hand_pixels, self.pos_336))
        zt = self.m.torso_proj(self._encode_static(torso_pixels, self.pos_224))
        t_diff = torso_pixels - torso_pixels.mean(dim=(2, 3), keepdim=True)
        t_var = (t_diff * t_diff).mean(dim=(1, 2, 3))
        t_present = (t_var > 1e-3).to(dtype=zt.dtype).unsqueeze(-1)
        zt = zt * t_present
        cat = torch.cat([zh, zt], dim=1)
        gate = torch.sigmoid(self.m.fusion_gate(cat)) * t_present
        z = self.m.fused_norm(zh + gate * self.m.fusion_mlp(cat))
        z_head = self.m.frame_drop(z)
        return (
            self.m.frame_value(z_head),
            self.m.frame_signal(z_head),
            self.m.frame_hand(z_head),
            z,
            self.m.pooler.score_frame_attention(z),
        )


def export_student_v4_fp16_onnx(
    model: DualCropHandStudentV4,
    out_dir: Path,
    *,
    device: str = "cuda:0",
    max_parity_err: float = 1e-3,
) -> dict[str, Any]:
    """Exports Dual-Crop Hand Student v4 to zero-Memcpy FP16 ONNX and verifies CUDA parity + throughput."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.transformers import float16 as ort_fp16

    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").float().eval()
    emb_fp32 = out_dir / "student_v4_emb.onnx"
    burst_fp32 = out_dir / "student_v4_burst.onnx"
    emb_fp16 = out_dir / "student_v4_emb_fp16.onnx"
    burst_fp16 = out_dir / "student_v4_burst_fp16.onnx"

    torch.manual_seed(0)
    sx_h = torch.randn(2, 3, HAND_SIZE_V4, HAND_SIZE_V4)
    sx_t = torch.randn(2, 3, TORSO_SIZE_V4, TORSO_SIZE_V4)
    sz = torch.randn(2, 5, EMBED_DIM)
    sm = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    onnx_extra: dict[str, Any] = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        onnx_extra["dynamo"] = False

    static_wrap = _StaticPosDINOv2Wrapper(cpu_model).eval()
    torch.onnx.export(
        static_wrap,
        (sx_h, sx_t),
        str(emb_fp32),
        input_names=["hand_pixels", "torso_pixels"],
        output_names=["value_logits", "signal_logits", "hand_logits", "embedding", "attn_logit"],
        dynamic_axes={
            "hand_pixels": {0: "batch"},
            "torso_pixels": {0: "batch"},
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
        _V4BurstPoolerWrapper(cpu_model.pooler).eval(),
        (sz, sm),
        str(burst_fp32),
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

    providers: list[Any] = (
        [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        if (device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers())
        else ["CPUExecutionProvider"]
    )
    torch.manual_seed(7)
    cx_h = torch.randn(3, 3, HAND_SIZE_V4, HAND_SIZE_V4)
    cx_t = torch.randn(3, 3, TORSO_SIZE_V4, TORSO_SIZE_V4)
    cz = torch.randn(3, K_FRAMES_V4, EMBED_DIM)
    cm = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        tv, ts, th, te, ta = cpu_model.encode_frames(cx_h, cx_t)
        bv, bs, bh, be, bw = cpu_model.pooler(cz, cm)

    # Try cleanest pure-GPU FP16 block lists in order until parity < 1e-3 (zero Memcpy, all CUDA-native ops!)
    block_candidates = [
        ["Softmax"],
        ["Softmax", "LayerNormalization"],
        ["Softmax", "LayerNormalization", "ReduceMean", "Pow", "Sqrt"],
    ]
    selected_block_list = block_candidates[-1]
    max_prob_err = float("inf")
    max_logit_err = float("inf")
    s_emb16 = None
    for blist in block_candidates:
        m_emb = onnx.load(str(emb_fp32))
        m_emb_16 = ort_fp16.convert_float_to_float16(m_emb, keep_io_types=True, op_block_list=blist)
        onnx.save(m_emb_16, str(emb_fp16))

        m_burst = onnx.load(str(burst_fp32))
        m_burst_16 = ort_fp16.convert_float_to_float16(m_burst, keep_io_types=True, op_block_list=blist)
        onnx.save(m_burst_16, str(burst_fp16))

        sess_e = ort.InferenceSession(str(emb_fp16), providers=providers)
        ev, es, eh, ee, ea = sess_e.run(None, {"hand_pixels": cx_h.numpy(), "torso_pixels": cx_t.numpy()})
        err_ep = max(
            float(np.abs(_softmax(ev) - _softmax(tv.numpy())).max()),
            float(np.abs(_softmax(es) - _softmax(ts.numpy())).max()),
            float(np.abs(_softmax(eh) - _softmax(th.numpy())).max()),
        )
        err_el = max(
            float(np.abs(ev - tv.numpy()).max()),
            float(np.abs(es - ts.numpy()).max()),
            float(np.abs(eh - th.numpy()).max()),
            float(np.abs(ee - te.numpy()).max()),
            float(np.abs(ea - ta.numpy()).max()),
        )

        sess_b = ort.InferenceSession(str(burst_fp16), providers=providers)
        obv, obs, obh, obe, obw = sess_b.run(None, {"embeddings": cz.numpy(), "mask": cm.numpy()})
        err_bp = max(
            float(np.abs(_softmax(obv) - _softmax(bv.numpy())).max()),
            float(np.abs(_softmax(obs) - _softmax(bs.numpy())).max()),
            float(np.abs(_softmax(obh) - _softmax(bh.numpy())).max()),
            float(np.abs(obw - bw.numpy()).max()),
        )
        err_bl = max(
            float(np.abs(obv - bv.numpy()).max()),
            float(np.abs(obs - bs.numpy()).max()),
            float(np.abs(obh - bh.numpy()).max()),
            float(np.abs(obe - be.numpy()).max()),
        )
        cand_prob = max(err_ep, err_bp)
        cand_logit = max(err_el, err_bl)
        print(
            f"[v4_onnx] block_list={blist} -> prob_err={cand_prob:.6f}, logit_err={cand_logit:.6f}",
            flush=True,
        )
        s_emb16 = sess_e
        selected_block_list = blist
        max_prob_err = cand_prob
        max_logit_err = cand_logit
        if np.isfinite(cand_prob) and cand_prob < max_parity_err:
            break

    assert s_emb16 is not None
    # Benchmark L4 throughput (batch=32) with CUDA IOBinding if available
    if s_emb16.get_providers()[0] == "CUDAExecutionProvider" and torch.cuda.is_available():
        bh_g = torch.zeros((32, 3, HAND_SIZE_V4, HAND_SIZE_V4), dtype=torch.float32, device="cuda:0")
        bt_g = torch.zeros((32, 3, TORSO_SIZE_V4, TORSO_SIZE_V4), dtype=torch.float32, device="cuda:0")
        o_names = [o.name for o in s_emb16.get_outputs()]
        outs_g = [
            torch.empty((32, 3), dtype=torch.float32, device="cuda:0"),
            torch.empty((32, 5), dtype=torch.float32, device="cuda:0"),
            torch.empty((32, 3), dtype=torch.float32, device="cuda:0"),
            torch.empty((32, EMBED_DIM), dtype=torch.float32, device="cuda:0"),
            torch.empty((32, 1), dtype=torch.float32, device="cuda:0"),
        ]
        io_b = s_emb16.io_binding()
        io_b.bind_input("hand_pixels", "cuda", 0, np.float32, tuple(bh_g.shape), int(bh_g.data_ptr()))
        io_b.bind_input("torso_pixels", "cuda", 0, np.float32, tuple(bt_g.shape), int(bt_g.data_ptr()))
        for nm, ten in zip(o_names, outs_g, strict=True):
            io_b.bind_output(nm, "cuda", 0, np.float32, tuple(ten.shape), int(ten.data_ptr()))
        for _ in range(2):
            s_emb16.run_with_iobinding(io_b)
        io_b.synchronize_outputs()
        t_b0 = time.perf_counter()
        for _ in range(6):
            s_emb16.run_with_iobinding(io_b)
        io_b.synchronize_outputs()
        dt_b = time.perf_counter() - t_b0
        dual_fps = (6 * 32) / max(1e-6, dt_b)
    else:
        bx_h = np.zeros((32, 3, HAND_SIZE_V4, HAND_SIZE_V4), dtype=np.float32)
        bx_t = np.zeros((32, 3, TORSO_SIZE_V4, TORSO_SIZE_V4), dtype=np.float32)
        for _ in range(2):
            s_emb16.run(None, {"hand_pixels": bx_h, "torso_pixels": bx_t})
        t_b0 = time.perf_counter()
        for _ in range(5):
            s_emb16.run(None, {"hand_pixels": bx_h, "torso_pixels": bx_t})
        dt_b = time.perf_counter() - t_b0
        dual_fps = (5 * 32) / max(1e-6, dt_b)

    return {
        "emb_fp16_onnx": emb_fp16.name,
        "burst_fp16_onnx": burst_fp16.name,
        "emb_fp32_onnx": emb_fp32.name,
        "burst_fp32_onnx": burst_fp32.name,
        "fp16_provider": s_emb16.get_providers()[0],
        "fp16_op_block_list": selected_block_list,
        "parity_err_prob_max": round(max_prob_err, 6),
        "parity_err_logit_max": round(max_logit_err, 6),
        "parity_ok_prob_lt_1e3": bool(max_prob_err < max_parity_err),
        "parity_ok_logit_lt_1e2": bool(max_logit_err < 1e-2),
        "fp16_dual_crops_per_sec_b32": round(dual_fps, 1),
        "emb_fp16_mb": round(emb_fp16.stat().st_size / 1e6, 2),
        "burst_fp16_mb": round(burst_fp16.stat().st_size / 1e6, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pack", "train-fold", "train-final", "aggregate-cv", "reexport-fp16"), required=True)
    ap.add_argument("--ckpt-pt", type=Path, default=None)
    ap.add_argument("--split-manifest", type=Path, default=UNIFORM_DIR / "split_manifest_v2.json")
    ap.add_argument("--gold-jsonl", type=Path, default=REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl")
    ap.add_argument("--prior-v3-npz", type=Path, default=UNIFORM_DIR / "dataset_v3_train322.npz")
    ap.add_argument("--dev-cold-v3-npz", type=Path, default=UNIFORM_DIR / "dev_val_cold_hand_eval.npz")
    ap.add_argument("--step4-cache-dir", type=Path, default=UNIFORM_DIR / "step4_micro_var/cache")
    ap.add_argument("--gcs-fx4-prefix", type=str, default="gs://rollmetrics-model-vault/models/fast_cv_v4_train322/fx4_raw_409")
    ap.add_argument("--train-npz", type=Path, default=STEP5_DIR / "dataset_v4_train322_dual.npz")
    ap.add_argument("--dev-npz", type=Path, default=STEP5_DIR / "dev_val_cold_dual_eval.npz")
    ap.add_argument("--weights-dir", type=Path, default=Path("/tmp/p5c/weights"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/p5c/out"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-idx", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-bursts", type=int, default=8)
    ap.add_argument("--upload-prefix", type=str, default="")
    args = ap.parse_args()

    if args.mode == "pack":
        stats = pack_dual_datasets_v4(
            split_manifest=args.split_manifest,
            gold_jsonl=args.gold_jsonl,
            prior_v3_npz=args.prior_v3_npz,
            dev_cold_v3_npz=args.dev_cold_v3_npz,
            step4_cache_dir=args.step4_cache_dir,
            gcs_fx4_prefix=args.gcs_fx4_prefix,
            out_train_npz=args.train_npz,
            out_dev_npz=args.dev_npz,
        )
        stat_p = args.train_npz.with_suffix(".stats.json")
        stat_p.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        if args.upload_prefix:
            pref = args.upload_prefix.rstrip("/")
            for fp in (args.train_npz, args.dev_npz, stat_p):
                subprocess.run(["gcloud", "storage", "cp", str(fp), f"{pref}/{fp.name}"], check=True)
        return 0

    if args.mode == "reexport-fp16":
        assert args.ckpt_pt is not None and args.ckpt_pt.is_file(), f"Missing --ckpt-pt: {args.ckpt_pt}"
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(str(args.ckpt_pt), map_location="cpu", weights_only=False)
        model = DualCropHandStudentV4(backbone_name="dinov2_vitb14", unfreeze_blocks=6, pretrained=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        onnx_info = export_student_v4_fp16_onnx(model, args.out_dir, device=device)
        print(f"[v4 reexport-fp16] {json.dumps(onnx_info, indent=2)}", flush=True)
        info_p = args.out_dir / "student_v4_onnx_reexport.json"
        info_p.write_text(json.dumps(onnx_info, indent=2) + "\n", encoding="utf-8")
        if args.upload_prefix:
            pref = args.upload_prefix.rstrip("/")
            for fname in (
                "student_v4_emb_fp16.onnx",
                "student_v4_burst_fp16.onnx",
                "student_v4_emb.onnx",
                "student_v4_burst.onnx",
                "student_v4_onnx_reexport.json",
            ):
                fp = args.out_dir / fname
                if fp.is_file():
                    subprocess.run(["gcloud", "storage", "cp", str(fp), f"{pref}/{fname}"], check=True)
        return 0

    if args.mode == "aggregate-cv":
        all_oof: list[dict[str, Any]] = []
        for fi in range(args.folds):
            fp = args.out_dir / f"oof_fold_{fi}.json"
            if fp.is_file():
                all_oof.extend(json.loads(fp.read_text(encoding="utf-8")))
        cv_metrics = evaluate_hand_predictions(all_oof)
        cal = calibrate_v2_thresholds(all_oof)
        cloud_oof = [r for r in all_oof if r.get("origin") == "cloud_active_v2"]
        cloud_metrics = evaluate_hand_predictions(cloud_oof) if cloud_oof else {}
        out = {"cv_5fold_train322_human": cv_metrics, "cv_5fold_cloud_hard": cloud_metrics, "calibrated_gates": cal}
        (args.out_dir / "cv_5fold_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[v4 5-fold Train-322 CV] {json.dumps(out, indent=2)}", flush=True)
        return 0

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ds = DualCropBurstDataset(args.train_npz)
    fold_of = _make_stream_folds(ds.rows, folds=args.folds, seed=42)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "train-fold":
        fi = int(args.fold_idx)
        tr_idx = [i for i, r in enumerate(ds.rows) if fold_of[str(r["venue"])] != fi]
        va_idx = [i for i, r in enumerate(ds.rows) if fold_of[str(r["venue"])] == fi and r["src"] == "human"]
        print(f"[v4 fold {fi}/{args.folds}] train_bursts={len(tr_idx)}, val_human={len(va_idx)}", flush=True)
        model = train_one_v4_model(
            ds, tr_idx, weights_dir=args.weights_dir, device=device,
            epochs=args.epochs, batch_bursts=args.batch_bursts, seed=42 + fi,
        )
        preds = predict_dataset_v4(model, ds, va_idx, device=device)
        out_p = args.out_dir / f"oof_fold_{fi}.json"
        out_p.write_text(json.dumps(preds, indent=2) + "\n", encoding="utf-8")
        if args.upload_prefix:
            subprocess.run(
                ["gcloud", "storage", "cp", str(out_p), f"{args.upload_prefix.rstrip('/')}/cv/{out_p.name}"],
                check=True,
            )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return 0

    if args.mode == "train-final":
        all_idx = list(range(len(ds.rows)))
        print(f"[v4 final] training Dual-Crop Hand Student v4 on ALL {len(all_idx)} Train-322 bursts...", flush=True)
        t0 = time.perf_counter()
        model = train_one_v4_model(
            ds, all_idx, weights_dir=args.weights_dir, device=device,
            epochs=args.epochs, batch_bursts=args.batch_bursts, seed=2026,
        )
        train_sec = time.perf_counter() - t0

        # Cold aggregate evaluation on untouched Dev-Val-87 human bursts (n = 12, aggregate metrics ONLY!)
        dv_ds = DualCropBurstDataset(args.dev_npz)
        dv_preds = predict_dataset_v4(model, dv_ds, list(range(len(dv_ds.rows))), device=device)
        cold_metrics = evaluate_hand_predictions(dv_preds)
        print(
            f"[v4 COLD DEV-VAL-87 HUMAN BURSTS (n={len(dv_preds)}, aggregate ONLY)] "
            f"val_acc={cold_metrics.get('value_acc')}, sig_acc={cold_metrics.get('signal_acc')}, "
            f"pts_f1={cold_metrics.get('points_vs_nonpoints_f1')}, hand={cold_metrics.get('hand_metrics')}",
            flush=True,
        )

        # Save & immediately upload PyTorch checkpoint BEFORE ONNX export so weights are never lost
        pt_p = args.out_dir / "student_v4_best.pt"
        torch.save({"state_dict": model.state_dict(), "backbone": "dinov2_vitb14"}, str(pt_p))
        if args.upload_prefix:
            subprocess.run(["gcloud", "storage", "cp", str(pt_p), f"{args.upload_prefix.rstrip('/')}/{pt_p.name}"], check=True)
        onnx_info = export_student_v4_fp16_onnx(model, args.out_dir, device=device)
        print(f"[v4 ONNX export] {json.dumps(onnx_info, indent=2)}", flush=True)

        meta = {
            "model": "hand_student_v4_dual_train322",
            "backbone": "dinov2_vitb14",
            "unfreeze_blocks": 6,
            "hand_size": HAND_SIZE_V4,
            "torso_size": TORSO_SIZE_V4,
            "k_frames": K_FRAMES_V4,
            "train_bursts": len(all_idx),
            "epochs": args.epochs,
            "train_wall_sec": round(train_sec, 1),
            "cold_dev_val_hand_eval": cold_metrics,
            "onnx_export": onnx_info,
            "invariants": {
                "train_322_only": True,
                "zero_dev_val_in_training": True,
                "zero_dev_val_per_match_inspection": True,
                "heldout_103_locked": True,
            },
        }
        meta_p = args.out_dir / "student_v4_meta.json"
        meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        if args.upload_prefix:
            pref = args.upload_prefix.rstrip("/")
            for fname in (
                "student_v4_best.pt",
                "student_v4_emb_fp16.onnx",
                "student_v4_burst_fp16.onnx",
                "student_v4_emb.onnx",
                "student_v4_burst.onnx",
                "student_v4_meta.json",
            ):
                fp = args.out_dir / fname
                if fp.is_file():
                    subprocess.run(["gcloud", "storage", "cp", str(fp), f"{pref}/{fname}"], check=True)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
