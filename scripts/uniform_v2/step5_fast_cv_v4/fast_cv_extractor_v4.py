#!/usr/bin/env python3
"""Phase 5B: Fast-CV v4 Single-Pass FP16 L4 GPU Extractor (10x+ speedup over fx2).

Zero-waste 2-stage architecture:
  - ZERO SAM 2.1, ZERO yolo26s-seg masks, ZERO RTMPose-17, ZERO mask_opponent_pixels,
    ZERO dark_suit_ratio, ZERO MediaPipe, ZERO cap.set() random H.264 seeks!
  - Single sequential forward decode pass via multi-threaded ffmpeg piping native yuv420p
    at 15 fps (half bandwidth vs BGR24, zero swscale on non-raised frames, audio stripped -an).
  - Stage 1 (6.0 fps, batch=32): Fine-tuned 2-class (mat_athlete vs center_referee) FP16
    YOLO11s-pose ONNX (imgsz=640) + FastMatTracker (pure IoU + mat-centroid continuity, zero GMC).
  - Stage 2 (15.0 fps raised-wrist gated ~5-12% frames): Pulls surrounding 15 fps frames directly
    from the in-memory yuv420p ring buffer, runs batched CUDA RTMW ONLY on active raised frames
    for sub-pixel wrist/hand centering, and extracts:
      1) Glare-recovered 336x336 hand crop
      2) Glare-recovered 224x224 referee upper-body / torso + armband context crop
    plus optional inline Hand Student v4 FP16 ONNX inference.

Hard Invariants:
  - Reads ONLY gcs_masked_uri ("masked" in uri and "raw.mp4" not in uri).
  - Strips audio (-an) and deletes every temporary MP4 file inside finally:.
  - Refuses any Heldout-103 or quarantined match_id.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
import math
import queue
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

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
    Path("/tmp/p5b/code/backend"),
    Path("/tmp/p5b/code/data/runtime/score_cycles/uniform_v2/step5_fast_cv_v4"),
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rollmetrics.video.cv_referee_cascade import crop_referee_for_wholebody
from rollmetrics.video.feature_cache import CACHE_SCHEMA_VERSION, BoutFeatures
from rollmetrics.video.feature_extractor import RTMW_URLS, BatchedTopDownPose, candidate_raise_arms
from rollmetrics.video.hand_student import MIN_HAND_SIDE, StudentHandVote, crop_pad

EXTRACTOR_VERSION_V4 = "fx4-fast-cv-v4-fp16-15fps"
HAND_CROP_SIZE = 336
TORSO_CROP_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_TL_CLAHE_HAND = threading.local()
_TL_CLAHE_GLARE = threading.local()


def _get_hand_clahe() -> cv2.CLAHE:
    c = getattr(_TL_CLAHE_HAND, "clahe", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(3, 3))
        _TL_CLAHE_HAND.clahe = c
    return c


def _get_glare_clahe() -> cv2.CLAHE:
    c = getattr(_TL_CLAHE_GLARE, "clahe", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(10, 10))
        _TL_CLAHE_GLARE.clahe = c
    return c


def assert_masked_uri(uri: str) -> None:
    if not uri or "masked" not in uri or "raw.mp4" in uri:
        raise AssertionError(f"NON-MASKED VIDEO BLOCKED: {uri}")


def recover_window_glare_crop(bgr: np.ndarray) -> np.ndarray:
    """Selective CIE L*a*b* highlight compression + local CLAHE on backlit upper-mat crops."""
    if bgr is None or bgr.size == 0:
        return bgr
    h, _w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    up_h = max(1, int(0.60 * h))
    non_black = np.max(bgr[:up_h], axis=2) > 8
    up_vals = l_ch[:up_h][non_black]
    if up_vals.size < 64:
        return bgr
    med_up = float(np.median(up_vals))
    p80 = float(np.percentile(up_vals, 80))
    p92 = float(np.percentile(up_vals, 92))
    if med_up < 126.0 and p80 < 172.0:
        return bgr
    s1 = float(np.clip((p80 - 166.0) / 34.0, 0.0, 1.0))
    s2 = float(np.clip((p92 - 208.0) / 32.0, 0.0, 1.0)) if med_up >= 128.0 else 0.0
    s3 = float(np.clip((med_up - 138.0) / 38.0, 0.0, 1.0))
    strength = max(s1, s2, s3)
    if strength <= 0.04:
        return bgr

    norm_hi = np.clip((l_ch - 120.0) / 135.0, 0.0, 1.0)
    l_sh = l_ch - (strength * 38.0) * (norm_hi**1.20)
    l_sh_u8 = np.clip(np.round(l_sh), 0, 255).astype(np.uint8)
    l_clahe = _get_glare_clahe().apply(l_sh_u8).astype(np.float32)
    blur = cv2.GaussianBlur(l_clahe, (0, 0), sigmaX=1.1)
    l_crisp = l_clahe + (0.50 * strength) * (l_clahe - blur)

    vy = np.ones((h, 1), dtype=np.float32)
    taper_start = int(0.58 * h)
    if h > taper_start:
        vy[taper_start:, 0] = np.linspace(1.0, 0.10, h - taper_start, dtype=np.float32)
    luma_gate = np.clip((l_ch - 75.0) / 80.0, 0.20, 1.0)
    full_non_mask = (np.max(bgr, axis=2) > 8).astype(np.float32)
    w_map = (strength * 0.88) * vy * luma_gate * full_non_mask

    l_out = np.clip(np.round((1.0 - w_map) * l_ch + w_map * l_crisp), 0, 255).astype(np.uint8)
    lab_out = lab.copy()
    lab_out[:, :, 0] = l_out
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)


def build_glare_hand_crop_336(frame_bgr: np.ndarray, center: tuple[float, float], side: float) -> np.ndarray:
    """Tight glare-recovered 336x336 BGR hand crop (24x24 DINOv2-B/14 patch tokens)."""
    side_i = max(MIN_HAND_SIDE, round(float(side)))
    raw = crop_pad(frame_bgr, float(center[0]), float(center[1]), side_i)
    rec = recover_window_glare_crop(raw)
    interp = cv2.INTER_CUBIC if side_i < HAND_CROP_SIZE else cv2.INTER_AREA
    tile = cv2.resize(rec, (HAND_CROP_SIZE, HAND_CROP_SIZE), interpolation=interp)
    lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _get_hand_clahe().apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def build_torso_armband_crop_224(
    frame_bgr: np.ndarray,
    ref_box: np.ndarray,
    kp_full: np.ndarray,
    sc: np.ndarray,
    arm: str,
) -> np.ndarray:
    """224x224 glare-recovered referee upper-body / torso + wristband + raised-arm context crop."""
    fh, fw = frame_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = [float(v) for v in ref_box[:4]]
    bw = max(20.0, rx2 - rx1)
    bh = max(40.0, ry2 - ry1)
    rcx = 0.5 * (rx1 + rx2)

    wi = 10 if arm == "right" else 9
    has_wr = wi < len(sc) and float(sc[wi]) >= 0.20 and np.all(np.isfinite(kp_full[wi, :2]))
    wr_x = float(kp_full[wi, 0]) if has_wr else rcx
    wr_y = float(kp_full[wi, 1]) if has_wr else (ry1 + 0.10 * bh)

    has_hips = len(sc) > 12 and float(sc[11]) >= 0.22 and float(sc[12]) >= 0.22
    hip_y = max(float(kp_full[11, 1]), float(kp_full[12, 1])) if has_hips else (ry1 + 0.62 * bh)

    top_y = min(ry1 - 0.12 * bh, wr_y - 0.18 * bh)
    bot_y = max(hip_y + 0.08 * bh, ry1 + 0.62 * bh)
    tcx = 0.65 * rcx + 0.35 * wr_x
    tcy = 0.5 * (top_y + bot_y)
    span_x = 2.0 * abs(wr_x - rcx) + 0.35 * bw
    tside = min(float(min(fw, fh)) * 0.85, max(bot_y - top_y, 1.20 * bw, span_x, 96.0))
    raw = crop_pad(frame_bgr, tcx, tcy, max(64, round(tside)))
    interp = cv2.INTER_CUBIC if raw.shape[0] < TORSO_CROP_SIZE else cv2.INTER_AREA
    resized = cv2.resize(raw, (TORSO_CROP_SIZE, TORSO_CROP_SIZE), interpolation=interp)
    return recover_window_glare_crop(resized)


def _encode_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


class GCSHttpHelper:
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
    def _split_uri(uri: str) -> tuple[str, str]:
        assert uri.startswith("gs://"), f"Not gs:// URI: {uri}"
        bkt, _, obj = uri[5:].partition("/")
        return bkt, obj

    def download_to_file(self, uri: str, dest: Path) -> None:
        bkt, obj = self._split_uri(uri)
        url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{urllib.parse.quote(obj, safe='')}?alt=media"
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                tok = self._token(force=(attempt > 0))
                with self._client.stream("GET", url, headers={"Authorization": f"Bearer {tok}"}) as resp:
                    if resp.status_code == 401 and attempt < 2:
                        continue
                    resp.raise_for_status()
                    with dest.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1 << 20):
                            fh.write(chunk)
                return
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

    def list_existing_matches(self, gcs_prefix: str) -> set[str]:
        bkt, prefix = self._split_uri(gcs_prefix.rstrip("/") + "/")
        done: set[str] = set()
        page_token = ""
        while True:
            params: dict[str, str] = {"prefix": prefix, "maxResults": "1000"}
            if page_token:
                params["pageToken"] = page_token
            url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o"
            tok = self._token()
            resp = self._client.get(url, params=params, headers={"Authorization": f"Bearer {tok}"})
            if resp.status_code == 404:
                return done
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("items") or []:
                name = str(item.get("name") or "")
                if name.endswith("/meta.json"):
                    rel = name[len(prefix) :]
                    mid = rel.split("/")[0]
                    if mid:
                        done.add(mid)
            page_token = str(data.get("nextPageToken") or "")
            if not page_token:
                break
        return done

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------------------
# Fast Single-Pass FFmpeg YUV420p 15fps Pipe + 6fps Subsampler (ZERO seeks!)
# ---------------------------------------------------------------------------
def _probe_video_wh_fps_dur(video_path: Path) -> tuple[int, int, float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_fr = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        dur = n_fr / max(1.0, fps) if n_fr > 0 else 0.0
        return w, h, fps, dur
    finally:
        cap.release()


def _decode_yuv420_roi_to_bgr(
    raw: bytes, fw: int, fh: int, x1: int, y1: int, x2: int, y2: int
) -> tuple[np.ndarray, int, int]:
    """Converts ONLY an even-aligned ROI crop from YUV420p -> BGR24 (6-10x faster than full 1080p cvtColor)."""
    rx1 = max(0, (x1 // 2) * 2)
    ry1 = max(0, (y1 // 2) * 2)
    rx2 = min(fw, ((x2 + 1) // 2) * 2)
    ry2 = min(fh, ((y2 + 1) // 2) * 2)
    rw = max(2, rx2 - rx1)
    rh = max(2, ry2 - ry1)
    rx2 = min(fw, rx1 + rw)
    ry2 = min(fh, ry1 + rh)
    rw = ((rx2 - rx1) // 2) * 2
    rh = ((ry2 - ry1) // 2) * 2
    rx2 = rx1 + rw
    ry2 = ry1 + rh

    y_len = fw * fh
    uv_len = (fw // 2) * (fh // 2)
    y_p = np.frombuffer(raw, dtype=np.uint8, count=y_len).reshape((fh, fw))
    u_p = np.frombuffer(raw, dtype=np.uint8, count=uv_len, offset=y_len).reshape((fh // 2, fw // 2))
    v_p = np.frombuffer(raw, dtype=np.uint8, count=uv_len, offset=y_len + uv_len).reshape((fh // 2, fw // 2))

    y_sub = np.ascontiguousarray(y_p[ry1:ry2, rx1:rx2])
    u_sub = np.ascontiguousarray(u_p[ry1 // 2 : ry2 // 2, rx1 // 2 : rx2 // 2])
    v_sub = np.ascontiguousarray(v_p[ry1 // 2 : ry2 // 2, rx1 // 2 : rx2 // 2])

    yuv_sub = np.empty((rh * 3 // 2, rw), dtype=np.uint8)
    yuv_sub[:rh, :] = y_sub
    uv_flat = yuv_sub[rh:, :].ravel()
    uv_n = (rw // 2) * (rh // 2)
    uv_flat[:uv_n] = u_sub.ravel()
    uv_flat[uv_n:] = v_sub.ravel()
    return cv2.cvtColor(yuv_sub, cv2.COLOR_YUV2BGR_I420), rx1, ry1


def _letterbox_yuv420_to_640(
    raw: bytes, w: int, h: int, imgsz: int = 640
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """Fast 9x-fewer-pixel letterbox directly from YUV420p (skips 1080p YUV->BGR on non-raised frames)."""
    scale = min(imgsz / float(w), imgsz / float(h))
    nw = max(2, (round(w * scale) // 2) * 2)
    nh = max(2, (round(h * scale) // 2) * 2)
    dw = (imgsz - nw) // 2
    dh = (imgsz - nh) // 2

    y_len = w * h
    uv_len = (w // 2) * (h // 2)
    y_p = np.frombuffer(raw, dtype=np.uint8, count=y_len).reshape((h, w))
    u_p = np.frombuffer(raw, dtype=np.uint8, count=uv_len, offset=y_len).reshape((h // 2, w // 2))
    v_p = np.frombuffer(raw, dtype=np.uint8, count=uv_len, offset=y_len + uv_len).reshape((h // 2, w // 2))

    ys = cv2.resize(y_p, (nw, nh), interpolation=cv2.INTER_LINEAR)
    us = cv2.resize(u_p, (nw // 2, nh // 2), interpolation=cv2.INTER_NEAREST)
    vs = cv2.resize(v_p, (nw // 2, nh // 2), interpolation=cv2.INTER_NEAREST)
    yuv_s = np.empty((nh * 3 // 2, nw), dtype=np.uint8)
    yuv_s[:nh, :] = ys
    uv_flat = yuv_s[nh:, :].ravel()
    uv_n = (nw // 2) * (nh // 2)
    uv_flat[:uv_n] = us.ravel()
    uv_flat[uv_n:] = vs.ravel()
    bgr_s = cv2.cvtColor(yuv_s, cv2.COLOR_YUV2BGR_I420)

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[dh : dh + nh, dw : dw + nw] = bgr_s
    thumb = cv2.resize(bgr_s, (32, 18), interpolation=cv2.INTER_AREA)
    return canvas, thumb, nw / float(w), dw, dh


class _FFmpegSegmentWorker(threading.Thread):
    """Single sequential ffmpeg yuv420p segment decoder (zero random seeks, audio stripped)."""

    def __init__(
        self,
        video_path: Path,
        w: int,
        h: int,
        *,
        start_sec: float,
        dur_sec: float | None,
        i15_offset: int,
        imgsz: int,
        batch_6fps: int,
        ffmpeg_threads: int,
        max_queue: int,
    ) -> None:
        super().__init__(daemon=True)
        self.video_path = video_path
        self.w = w
        self.h = h
        self.start_sec = start_sec
        self.dur_sec = dur_sec
        self.i15_offset = i15_offset
        self.imgsz = imgsz
        self.batch_6fps = batch_6fps
        self.ffmpeg_threads = ffmpeg_threads
        self.q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self.decode_sec = 0.0
        self.error: Exception | None = None

    def run(self) -> None:
        w, h = self.w, self.h
        frame_bytes = w * h * 3 // 2
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-flags2", "fast", "-threads", str(self.ffmpeg_threads)]
        if self.start_sec > 0.0:
            cmd.extend(["-ss", f"{self.start_sec:.3f}"])
        cmd.extend(["-i", str(self.video_path)])
        if self.dur_sec is not None:
            cmd.extend(["-t", f"{self.dur_sec:.3f}"])
        cmd.extend(["-an", "-vf", "fps=15", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=max(frame_bytes * 2, 1 << 22))
        assert proc.stdout is not None
        try:
            k6 = 0
            next_i15_for_6 = 0
            local_i15 = 0
            prev_thumb: np.ndarray | None = None
            batch_6: list[dict[str, Any]] = []
            ring_15: dict[int, bytes] = {}
            trailing_keep = 3

            while True:
                t0 = time.perf_counter()
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    self.decode_sec += time.perf_counter() - t0
                    break
                g_i15 = self.i15_offset + local_i15
                ring_15[g_i15] = raw
                if local_i15 == next_i15_for_6:
                    lb_bgr, thumb, scale, dw, dh = _letterbox_yuv420_to_640(raw, w, h, self.imgsz)
                    cut = (
                        0.0
                        if prev_thumb is None
                        else float(np.abs(thumb.astype(np.int16) - prev_thumb).mean() / 255.0)
                    )
                    prev_thumb = thumb.astype(np.int16)
                    batch_6.append({
                        "i15": g_i15,
                        "t": g_i15 / 15.0,
                        "lb_bgr": lb_bgr,
                        "scale": scale,
                        "dw": dw,
                        "dh": dh,
                        "thumb": thumb,
                        "cut": cut,
                    })
                    k6 += 1
                    next_i15_for_6 = round(k6 * 2.5)
                self.decode_sec += time.perf_counter() - t0

                if len(batch_6) >= self.batch_6fps and g_i15 >= batch_6[self.batch_6fps - 1]["i15"] + 1:
                    emit_6 = batch_6[: self.batch_6fps]
                    batch_6 = batch_6[self.batch_6fps :]
                    chunk_min = max(self.i15_offset, emit_6[0]["i15"] - trailing_keep)
                    chunk_ring = {idx: ring_15[idx] for idx in range(chunk_min, g_i15 + 1) if idx in ring_15}
                    self.q.put({"batch_6": emit_6, "ring_15": chunk_ring})
                    keep_from = max(self.i15_offset, (batch_6[0]["i15"] if batch_6 else g_i15) - trailing_keep)
                    ring_15 = {idx: ring_15[idx] for idx in ring_15 if idx >= keep_from}
                local_i15 += 1

            if batch_6:
                g_end = self.i15_offset + local_i15
                chunk_min = max(self.i15_offset, batch_6[0]["i15"] - trailing_keep)
                chunk_ring = {idx: ring_15[idx] for idx in range(chunk_min, g_end) if idx in ring_15}
                self.q.put({"batch_6": batch_6, "ring_15": chunk_ring})
        except Exception as exc:  # noqa: BLE001
            self.error = exc
        finally:
            with contextlib.suppress(OSError):
                proc.stdout.close()
            proc.wait()
            self.q.put(None)


class DualRateFFmpegChunkReader:
    """2-segment parallel sequential 15fps ffmpeg yuv420p decoder utilizing all 8 vCPUs cleanly."""

    def __init__(
        self,
        video_path: Path,
        *,
        imgsz: int = 640,
        batch_6fps: int = 32,
        ffmpeg_threads: int = 4,
    ) -> None:
        self.w, self.h, self.native_fps, self.duration = _probe_video_wh_fps_dur(video_path)
        self.workers: list[_FFmpegSegmentWorker] = []
        if self.duration >= 90.0:
            # Exact clean 2-half split aligned to 6fps/15fps grid (multiple of 1.0s)
            mid_sec = float(round(0.5 * self.duration))
            self.workers.append(
                _FFmpegSegmentWorker(
                    video_path, self.w, self.h,
                    start_sec=0.0, dur_sec=mid_sec, i15_offset=0,
                    imgsz=imgsz, batch_6fps=batch_6fps, ffmpeg_threads=ffmpeg_threads, max_queue=4,
                )
            )
            self.workers.append(
                _FFmpegSegmentWorker(
                    video_path, self.w, self.h,
                    start_sec=mid_sec, dur_sec=None, i15_offset=round(mid_sec * 15.0),
                    imgsz=imgsz, batch_6fps=batch_6fps, ffmpeg_threads=ffmpeg_threads, max_queue=16,
                )
            )
        else:
            self.workers.append(
                _FFmpegSegmentWorker(
                    video_path, self.w, self.h,
                    start_sec=0.0, dur_sec=None, i15_offset=0,
                    imgsz=imgsz, batch_6fps=batch_6fps, ffmpeg_threads=max(4, ffmpeg_threads), max_queue=4,
                )
            )

    def start(self) -> None:
        for w in self.workers:
            w.start()

    def iter_chunks(self):
        for w in self.workers:
            while True:
                chunk = w.q.get()
                if chunk is None:
                    break
                yield chunk

    def join(self, timeout: float = 10.0) -> None:
        for w in self.workers:
            w.join(timeout=timeout)

    @property
    def decode_sec(self) -> float:
        return max((w.decode_sec for w in self.workers), default=0.0)

    @property
    def error(self) -> Exception | None:
        for w in self.workers:
            if w.error is not None:
                return w.error
        return None


# ---------------------------------------------------------------------------
# Stage 1: Batched FP16 2-Class YOLO11s-Pose ONNX Runner (CUDA L4)
# ---------------------------------------------------------------------------
def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.50) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thr]
    return keep


class FP16YoloPoseRunner:
    """Runs exported 2-class ref_yolo11s_pose_fp16.onnx on CUDA L4 with zero-copy GPU IOBinding + GPU NMS."""

    def __init__(self, onnx_path: Path, device: str = "cuda:0", imgsz: int = 640, conf_thr: float = 0.20) -> None:
        import onnxruntime as ort
        import torch

        self.imgsz = imgsz
        self.conf_thr = conf_thr
        providers: list[Any] = (
            [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
            if (device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers())
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        in_meta = self.session.get_inputs()[0]
        self.input_name = in_meta.name
        self.output_name = self.session.get_outputs()[0].name
        self.is_fp16 = "float16" in in_meta.type
        self.provider = self.session.get_providers()[0]
        self.use_cuda_io = self.provider == "CUDAExecutionProvider" and torch.cuda.is_available()
        self._host_u8 = torch.empty((32, imgsz, imgsz, 3), dtype=torch.uint8, pin_memory=self.use_cuda_io)

    def run_batch(
        self,
        items: list[dict[str, Any]],
        fw: int,
        fh: int,
    ) -> list[list[dict[str, Any]]]:
        """Returns per-frame list of detections: {cls, conf, box[4], kp[17,2], sc[17]} in native px."""
        import torch
        import torchvision

        bsz = len(items)
        if bsz == 0:
            return []

        if self.use_cuda_io and bsz <= 32:
            # Copy uint8 (4x smaller than FP32) -> GPU, run BGR->RGB/NCHW/FP16 + ORT IOBinding + GPU NMS!
            for bi, it in enumerate(items):
                self._host_u8[bi].copy_(torch.from_numpy(it["lb_bgr"]))
            x_u8 = self._host_u8[:bsz].to("cuda:0", non_blocking=True)
            x_gpu = x_u8.flip(-1).permute(0, 3, 1, 2).contiguous()
            x_gpu = (x_gpu.half() if self.is_fp16 else x_gpu.float()).mul_(1.0 / 255.0)
            out_dtype = torch.float16 if self.is_fp16 else torch.float32
            out_gpu = torch.empty((bsz, 57, 8400), dtype=out_dtype, device="cuda:0")
            io_b = self.session.io_binding()
            np_dt = np.float16 if self.is_fp16 else np.float32
            io_b.bind_input(
                name=self.input_name,
                device_type="cuda",
                device_id=0,
                element_type=np_dt,
                shape=tuple(x_gpu.shape),
                buffer_ptr=int(x_gpu.data_ptr()),
            )
            io_b.bind_output(
                name=self.output_name,
                device_type="cuda",
                device_id=0,
                element_type=np_dt,
                shape=tuple(out_gpu.shape),
                buffer_ptr=int(out_gpu.data_ptr()),
            )
            torch.cuda.synchronize()
            self.session.run_with_iobinding(io_b)
            io_b.synchronize_outputs()

            preds = out_gpu.float().transpose(1, 2)  # [B, 8400, 57] on GPU
            # Single vectorized GPU threshold + single batched_nms across all B frames (zero per-frame CUDA syncs!)
            confs_all, cls_all = preds[:, :, 4:6].max(dim=2)  # [B, 8400]
            mask_all = confs_all >= self.conf_thr
            b_idx, a_idx = torch.nonzero(mask_all, as_tuple=True)
            all_dets: list[list[dict[str, Any]]] = [[] for _ in range(bsz)]
            if b_idx.numel() == 0:
                return all_dets
            p_m = preds[b_idx, a_idx]  # [M, 57]
            confs_m = confs_all[b_idx, a_idx]
            cls_m = cls_all[b_idx, a_idx]
            cx, cy, bw, bh = p_m[:, 0], p_m[:, 1], p_m[:, 2], p_m[:, 3]
            boxes = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=1)
            nms_cats = b_idx * 2 + cls_m
            keep = torchvision.ops.batched_nms(boxes, confs_m, nms_cats, 0.50)

            k_b = b_idx[keep].cpu().numpy()
            k_boxes = boxes[keep].cpu().numpy()
            k_confs = confs_m[keep].cpu().numpy()
            k_cls = cls_m[keep].cpu().numpy()
            k_kps = p_m[keep, 6:57].reshape(-1, 17, 3).cpu().numpy()

            for idx_k in range(len(k_b)):
                bi = int(k_b[idx_k])
                inv_s = 1.0 / max(1e-6, float(items[bi]["scale"]))
                dw = float(items[bi]["dw"])
                dh = float(items[bi]["dh"])
                b = k_boxes[idx_k].copy()
                b[0::2] = np.clip((b[0::2] - dw) * inv_s, 0.0, fw - 1.0)
                b[1::2] = np.clip((b[1::2] - dh) * inv_s, 0.0, fh - 1.0)
                kp_xy = np.empty((17, 2), dtype=np.float32)
                kp_xy[:, 0] = np.clip((k_kps[idx_k, :, 0] - dw) * inv_s, 0.0, fw - 1.0)
                kp_xy[:, 1] = np.clip((k_kps[idx_k, :, 1] - dh) * inv_s, 0.0, fh - 1.0)
                kp_sc = np.clip(k_kps[idx_k, :, 2], 0.0, 1.0).astype(np.float32)
                all_dets[bi].append({
                    "cls": int(k_cls[idx_k]),
                    "conf": float(k_confs[idx_k]),
                    "box": b.astype(np.float32),
                    "kp": kp_xy,
                    "sc": kp_sc,
                })
            return all_dets

        # CPU fallback
        imgs = np.stack([it["lb_bgr"][:, :, ::-1] for it in items], axis=0)
        x = np.ascontiguousarray(imgs.transpose(0, 3, 1, 2), dtype=np.float32) * (1.0 / 255.0)
        if self.is_fp16:
            x = x.astype(np.float16)
        raw_out = self.session.run(None, {self.input_name: x})[0]
        preds_np = np.transpose(np.asarray(raw_out, dtype=np.float32), (0, 2, 1))
        all_dets = []
        for bi in range(bsz):
            p = preds_np[bi]
            cls_scores = p[:, 4:6]
            cls_ids = np.argmax(cls_scores, axis=1)
            confs = cls_scores[np.arange(len(p)), cls_ids]
            mask = confs >= self.conf_thr
            if not np.any(mask):
                all_dets.append([])
                continue
            p, cls_ids, confs = p[mask], cls_ids[mask], confs[mask]
            cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
            boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)
            inv_s = 1.0 / max(1e-6, float(items[bi]["scale"]))
            dw, dh = float(items[bi]["dw"]), float(items[bi]["dh"])
            frame_dets = []
            for c_id in (0, 1):
                c_idx = np.where(cls_ids == c_id)[0]
                if len(c_idx) == 0:
                    continue
                for ki in _nms_numpy(boxes[c_idx], confs[c_idx], iou_thr=0.50):
                    idx = int(c_idx[ki])
                    b = boxes[idx].copy()
                    b[0::2] = np.clip((b[0::2] - dw) * inv_s, 0.0, fw - 1.0)
                    b[1::2] = np.clip((b[1::2] - dh) * inv_s, 0.0, fh - 1.0)
                    kps_raw = p[idx, 6:57].reshape(17, 3)
                    kp_xy = np.empty((17, 2), dtype=np.float32)
                    kp_xy[:, 0] = np.clip((kps_raw[:, 0] - dw) * inv_s, 0.0, fw - 1.0)
                    kp_xy[:, 1] = np.clip((kps_raw[:, 1] - dh) * inv_s, 0.0, fh - 1.0)
                    frame_dets.append({
                        "cls": c_id,
                        "conf": float(confs[idx]),
                        "box": b.astype(np.float32),
                        "kp": kp_xy,
                        "sc": np.clip(kps_raw[:, 2], 0.0, 1.0).astype(np.float32),
                    })
            all_dets.append(frame_dets)
        return all_dets


# ---------------------------------------------------------------------------
# Fast Pure-IoU + Mat-Proximity Role Association (ZERO GMC, ZERO dark_suit!)
# ---------------------------------------------------------------------------
def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ab = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, aa + ab - inter)


class FastMatTracker:
    """Zero-GMC, zero-dark-suit IoU + active-mat-centroid tracker driven by 2-class YOLO11s-pose."""

    def __init__(self, fw: int, fh: int) -> None:
        self.fw = float(max(1, fw))
        self.fh = float(max(1, fh))
        self.next_tid = 1
        self.mat_cx = 0.50 * self.fw
        self.mat_cy = 0.56 * self.fh
        self.has_mat = False
        self.ath_tracks: dict[int, tuple[int, np.ndarray]] = {}  # slot 0/1 -> (tid, box)
        self.ref_track: tuple[int, np.ndarray] | None = None
        self.ref_miss = 0
        self.ref_h_ema = 0.0

    def step(
        self,
        dets: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, int, dict[int, tuple[int, dict[str, Any]]], list[int]]:
        """Associates center_referee and 2 mat_athletes in < 0.1ms/frame."""
        ath_cands = [d for d in dets if d["cls"] == 0]
        ref_cands = [d for d in dets if d["cls"] == 1]

        # 1. Pick up to 2 foreground mat_athletes (prefer continuity + proximity to mat centroid)
        scored_ath: list[tuple[float, dict[str, Any]]] = []
        for d in ath_cands:
            b = d["box"]
            cx = 0.5 * (float(b[0]) + float(b[2]))
            cy = 0.5 * (float(b[1]) + float(b[3]))
            area = ((float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))) / (self.fw * self.fh)
            dist = math.hypot((cx - self.mat_cx) / self.fw, (cy - self.mat_cy) / self.fh)
            prox = math.exp(-(dist**2) / (2.0 * 0.32**2)) if self.has_mat else (1.0 - 0.5 * abs(cx / self.fw - 0.5))
            cont = max((_box_iou(b, prev_b) for _, prev_b in self.ath_tracks.values()), default=0.0)
            sc = float(d["conf"]) * (0.45 + 0.55 * prox) * (1.0 + 0.40 * cont) * (0.75 + 0.25 * min(1.0, area / 0.015))
            scored_ath.append((sc, d))
        scored_ath.sort(key=lambda x: -x[0])
        chosen_ath = [d for _, d in scored_ath[:2]]

        # Optimal 2x2 slot assignment to minimize identity flips between athlete_a (0) and athlete_b (1)
        assigned_ath: dict[int, tuple[int, dict[str, Any]]] = {}
        if len(chosen_ath) == 2 and 0 in self.ath_tracks and 1 in self.ath_tracks:
            s_direct = _box_iou(chosen_ath[0]["box"], self.ath_tracks[0][1]) + _box_iou(
                chosen_ath[1]["box"], self.ath_tracks[1][1]
            )
            s_swap = _box_iou(chosen_ath[0]["box"], self.ath_tracks[1][1]) + _box_iou(
                chosen_ath[1]["box"], self.ath_tracks[0][1]
            )
            order = (0, 1) if s_direct >= s_swap else (1, 0)
            for d, slot in zip(chosen_ath, order, strict=True):
                tid = self.ath_tracks[slot][0]
                assigned_ath[slot] = (tid, d)
                self.ath_tracks[slot] = (tid, d["box"])
        else:
            used_slots: set[int] = set()
            for d in chosen_ath:
                best_slot = None
                best_iou = 0.15
                for slot, (_, prev_b) in self.ath_tracks.items():
                    if slot in used_slots:
                        continue
                    iou = _box_iou(d["box"], prev_b)
                    if iou > best_iou:
                        best_iou = iou
                        best_slot = slot
                if best_slot is None:
                    best_slot = 0 if 0 not in used_slots else 1
                    tid = self.ath_tracks[best_slot][0] if best_slot in self.ath_tracks else self.next_tid
                    if best_slot not in self.ath_tracks:
                        self.next_tid += 1
                else:
                    tid = self.ath_tracks[best_slot][0]
                used_slots.add(best_slot)
                assigned_ath[best_slot] = (tid, d)
                self.ath_tracks[best_slot] = (tid, d["box"])

        if assigned_ath:
            cxs = [0.5 * (float(d["box"][0]) + float(d["box"][2])) for _, d in assigned_ath.values()]
            cys = [0.5 * (float(d["box"][1]) + float(d["box"][3])) for _, d in assigned_ath.values()]
            alpha = 0.18 if self.has_mat else 0.60
            self.mat_cx = (1.0 - alpha) * self.mat_cx + alpha * float(np.mean(cxs))
            self.mat_cy = (1.0 - alpha) * self.mat_cy + alpha * float(np.mean(cys))
            self.has_mat = True

        # 2. Pick single foreground center_referee (trained class 1 + active-mat proximity + continuity)
        best_ref: dict[str, Any] | None = None
        best_ref_sc = 0.0
        for d in ref_cands:
            b = d["box"]
            cx = 0.5 * (float(b[0]) + float(b[2]))
            cy = 0.5 * (float(b[1]) + float(b[3]))
            bh = max(1.0, float(b[3]) - float(b[1]))
            dist_mat = math.hypot((cx - self.mat_cx) / self.fw, 0.70 * (cy - self.mat_cy) / self.fh)
            prox = 1.0 if dist_mat <= 0.14 else max(0.22, math.exp(-((dist_mat - 0.14) / 0.30) ** 2))
            cont = 1.0
            if self.ref_track is not None and self.ref_miss <= 18:
                iou = _box_iou(b, self.ref_track[1])
                prev_b = self.ref_track[1]
                prev_cx = 0.5 * (float(prev_b[0]) + float(prev_b[2]))
                prev_cy = 0.5 * (float(prev_b[1]) + float(prev_b[3]))
                d_prev = math.hypot(cx - prev_cx, cy - prev_cy) / max(40.0, bh)
                cont = 1.0 + 0.35 * iou + (0.20 if d_prev <= 0.85 else 0.0)
            scale_ok = 1.0
            if self.ref_h_ema > 40.0 and bh < 0.52 * self.ref_h_ema and dist_mat > 0.22:
                scale_ok = 0.45
            sc = float(d["conf"]) * prox * cont * scale_ok
            if sc > best_ref_sc:
                best_ref_sc = sc
                best_ref = d

        ref_tid = -1
        if best_ref is not None and float(best_ref["conf"]) >= 0.22:
            rb = best_ref["box"]
            rbh = max(1.0, float(rb[3]) - float(rb[1]))
            if self.ref_track is not None and self.ref_miss <= 24:
                iou = _box_iou(rb, self.ref_track[1])
                pcx = 0.5 * (float(self.ref_track[1][0]) + float(self.ref_track[1][2]))
                pcy = 0.5 * (float(self.ref_track[1][1]) + float(self.ref_track[1][3]))
                rcx = 0.5 * (float(rb[0]) + float(rb[2]))
                rcy = 0.5 * (float(rb[1]) + float(rb[3]))
                if iou >= 0.15 or math.hypot(rcx - pcx, rcy - pcy) <= 1.2 * max(rbh, 60.0):
                    ref_tid = self.ref_track[0]
            if ref_tid < 0:
                ref_tid = self.next_tid
                self.next_tid += 1
            self.ref_track = (ref_tid, rb)
            self.ref_miss = 0
            self.ref_h_ema = rbh if self.ref_h_ema <= 0.0 else (0.90 * self.ref_h_ema + 0.10 * rbh)
        else:
            best_ref = None
            self.ref_miss += 1

        # Assign tids to all detections for det_tid array
        det_tids: list[int] = []
        ath_obj_to_tid = {id(d): tid for tid, d in assigned_ath.values()}
        for d in dets:
            if best_ref is not None and id(d) == id(best_ref):
                det_tids.append(ref_tid)
            elif id(d) in ath_obj_to_tid:
                det_tids.append(ath_obj_to_tid[id(d)])
            else:
                det_tids.append(9000 + len(det_tids))

        return best_ref, ref_tid, assigned_ath, det_tids


def fast_raised_wrist_gate(
    kp17: np.ndarray,
    sc17: np.ndarray,
    ref_box: np.ndarray,
    fw: int,
    fh: int,
) -> list[tuple[str, bool]]:
    """Generous raised-wrist gate using YOLO11s-pose 17 COCO keypoints (~5-12% of match frames)."""
    kp133 = np.zeros((133, 2), dtype=np.float32)
    sc133 = np.zeros(133, dtype=np.float32)
    kp133[:17] = kp17[:17]
    sc133[:17] = sc17[:17]

    base = dict(candidate_raise_arms(kp133, sc133, fw, fh))
    bh = max(30.0, float(ref_box[3]) - float(ref_box[1]))
    sh_ok = float(sc17[5]) >= 0.20 and float(sc17[6]) >= 0.20
    hip_ok = float(sc17[11]) >= 0.20 and float(sc17[12]) >= 0.20
    if sh_ok and hip_ok:
        th = max(
            18.0,
            float(np.linalg.norm(0.5 * (kp17[11] + kp17[12]) - 0.5 * (kp17[5] + kp17[6]))),
        )
    else:
        th = max(18.0, 0.38 * bh)

    for arm_name, (si, ei, wi) in (("left", (5, 7, 9)), ("right", (6, 8, 10))):
        if arm_name in base:
            continue
        if float(sc17[wi]) < 0.20 or float(sc17[si]) < 0.20:
            continue
        sh_y = float(kp17[si, 1])
        wr_y = float(kp17[wi, 1])
        el_y = float(kp17[ei, 1])
        el_ok = float(sc17[ei]) >= 0.20
        gate_sh = wr_y <= sh_y + 0.20 * th
        gate_el = el_ok and (wr_y <= el_y + 0.05 * th) and (wr_y <= sh_y + 0.35 * th)
        if gate_sh or gate_el:
            base[arm_name] = False

    return [(arm, bool(base[arm])) for arm in ("left", "right") if arm in base]


def _hand_geom_from_kp(
    vote: StudentHandVote,
    kp133: np.ndarray,
    sc133: np.ndarray,
    arm: str,
    t_sec: float,
    ref_box: np.ndarray,
) -> tuple[tuple[float, float], float] | None:
    geom = vote.hand_tile_geometry(kp133, sc133, arm, t_sec)
    if geom is not None:
        return geom
    si, ei, wi = (6, 8, 10) if arm == "right" else (5, 7, 9)
    if float(sc133[wi]) >= 0.20 and float(sc133[ei]) >= 0.20:
        wr = kp133[wi, :2]
        el = kp133[ei, :2]
        center = wr + 0.45 * (wr - el)
        forearm = float(np.linalg.norm(wr - el))
        side = max(float(MIN_HAND_SIDE), min(220.0, 1.35 * max(forearm, 0.18 * (float(ref_box[3]) - float(ref_box[1])))))
        return (float(center[0]), float(center[1])), side
    if float(sc133[wi]) >= 0.20 and float(sc133[si]) >= 0.20:
        wr = kp133[wi, :2]
        side = max(float(MIN_HAND_SIDE), min(200.0, 0.30 * (float(ref_box[3]) - float(ref_box[1]))))
        return (float(wr[0]), float(wr[1])), side
    return None


# ---------------------------------------------------------------------------
# Optional Inline Hand Student v4 FP16 ONNX Runner
# ---------------------------------------------------------------------------
def _softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / np.maximum(1e-9, e.sum(axis=-1, keepdims=True))


class OptionalHandStudentV4Runner:
    """Runs dual-crop (336x336 hand + 224x224 torso) FP16 Hand Student v4 ONNX if available."""

    def __init__(self, model_dir: Path, device: str = "cuda:0") -> None:
        import onnxruntime as ort

        providers: list[Any] = (
            [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
            if (device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers())
            else ["CPUExecutionProvider"]
        )
        emb_p = model_dir / "student_v4_emb_fp16.onnx"
        if not emb_p.is_file():
            emb_p = model_dir / "student_v4_emb.onnx"
        burst_p = model_dir / "student_v4_burst_fp16.onnx"
        if not burst_p.is_file():
            burst_p = model_dir / "student_v4_burst.onnx"
        self.emb_sess = ort.InferenceSession(str(emb_p), providers=providers)
        self.burst_sess = ort.InferenceSession(str(burst_p), providers=providers)
        self.is_fp16_emb = "float16" in self.emb_sess.get_inputs()[0].type
        self.is_fp16_burst = "float16" in self.burst_sess.get_inputs()[0].type

    @staticmethod
    def _prep_imgs(imgs_bgr: list[np.ndarray], is_fp16: bool) -> np.ndarray:
        rgb = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs_bgr], axis=0).astype(np.float32) / 255.0
        x = (rgb.transpose(0, 3, 1, 2) - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(x, dtype=np.float16 if is_fp16 else np.float32)

    def encode_dual_batch(
        self, hand_bgrs: list[np.ndarray], torso_bgrs: list[np.ndarray], batch_size: int = 32
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(hand_bgrs)
        if n == 0:
            return (
                np.zeros((0, 3), np.float32),
                np.zeros((0, 5), np.float32),
                np.zeros((0, 3), np.float32),
                np.zeros((0, 768), np.float32),
                np.zeros((0,), np.float32),
            )
        pvs, pss, phs, embs, atts = [], [], [], [], []
        for s in range(0, n, batch_size):
            xh = self._prep_imgs(hand_bgrs[s : s + batch_size], self.is_fp16_emb)
            xt = self._prep_imgs(torso_bgrs[s : s + batch_size], self.is_fp16_emb)
            lv, ls, lh, emb, att = self.emb_sess.run(None, {"hand_pixels": xh, "torso_pixels": xt})
            pvs.append(_softmax_np(np.asarray(lv, dtype=np.float32)))
            pss.append(_softmax_np(np.asarray(ls, dtype=np.float32)))
            phs.append(_softmax_np(np.asarray(lh, dtype=np.float32)))
            embs.append(np.asarray(emb, dtype=np.float32))
            atts.append(np.asarray(att, dtype=np.float32).reshape(-1))
        return (
            np.concatenate(pvs, axis=0),
            np.concatenate(pss, axis=0),
            np.concatenate(phs, axis=0),
            np.concatenate(embs, axis=0),
            np.concatenate(atts, axis=0),
        )


# ---------------------------------------------------------------------------
# Fast-CV v4 End-to-End Single-Bout Extractor
# ---------------------------------------------------------------------------
class FastCVModelsV4:
    def __init__(
        self,
        yolo_onnx: Path,
        *,
        device: str = "cuda:0",
        rtmw_mode: str = "performance",
        student_v4_dir: Path | None = None,
    ) -> None:
        from rtmlib.tools.file import download_checkpoint

        self.device = device
        self.yolo = FP16YoloPoseRunner(yolo_onnx, device=device, imgsz=640, conf_thr=0.20)
        # Warm up cuDNN / CUDA IOBinding once at process startup so Match #1 timing is clean
        _dummy = [{"lb_bgr": np.zeros((640, 640, 3), dtype=np.uint8), "scale": 1.0, "dw": 0, "dh": 0} for _ in range(32)]
        self.yolo.run_batch(_dummy, 1920, 1080)
        url, size = RTMW_URLS[rtmw_mode]
        rtmw_onnx = download_checkpoint(url)
        self.rtmw_mode = rtmw_mode
        self.rtmw = BatchedTopDownPose(rtmw_onnx, size, device=device, pad_buckets=True)
        self.student_v4 = (
            OptionalHandStudentV4Runner(student_v4_dir, device=device)
            if (student_v4_dir is not None and student_v4_dir.is_dir())
            else None
        )


def _pack_jpeg_list(jpegs: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    offs = np.zeros(len(jpegs) + 1, dtype=np.int64)
    pos = 0
    for i, b in enumerate(jpegs):
        pos += len(b)
        offs[i + 1] = pos
    blob = np.frombuffer(b"".join(jpegs), dtype=np.uint8) if pos > 0 else np.zeros(0, dtype=np.uint8)
    return offs, blob


def extract_bout_fast_v4(
    video_path: Path,
    models: FastCVModelsV4,
    *,
    match_id: str,
    mask_version: str = "hudmask_v2",
    batch_frames: int = 32,
    save_crops: bool = True,
) -> tuple[BoutFeatures, dict[str, np.ndarray] | None, dict[str, Any]]:
    """Runs Fast-CV v4 single-pass FP16 extraction and returns (BoutFeatures, crops_dict, timing)."""
    t_wall0 = time.perf_counter()
    reader = DualRateFFmpegChunkReader(video_path, imgsz=640, batch_6fps=batch_frames, ffmpeg_threads=4)
    fw, fh, native_fps = reader.w, reader.h, reader.native_fps
    reader.start()

    tracker = FastMatTracker(fw, fh)
    crop_votes = {"left": StudentHandVote(), "right": StudentHandVote()}
    crop_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    timers = {
        "wait_decode": 0.0,
        "yolo_fp16": 0.0,
        "track": 0.0,
        "rtmw_gated": 0.0,
        "dual_crop": 0.0,
        "student_v4": 0.0,
    }

    # Frame-level accumulators (6.0 fps)
    t_list: list[float] = []
    fi_list: list[int] = []
    cut_list: list[float] = []
    thumb_list: list[np.ndarray] = []
    det_off: list[int] = [0]
    det_xyxy: list[np.ndarray] = []
    det_tid: list[int] = []
    det_conf: list[float] = []
    det_dark: list[float] = []
    ref_tid_l: list[int] = []
    ath_tid_l: list[list[int]] = []
    ath_box_l: list[np.ndarray] = []
    ath_src_l: list[list[int]] = []
    ath_kp_l: list[np.ndarray] = []
    ath_sc_l: list[np.ndarray] = []
    ath_has_l: list[list[bool]] = []
    ref_box_l: list[np.ndarray] = []
    ref_crop_l: list[list[int]] = []
    ref_kp_l: list[np.ndarray] = []
    ref_sc_l: list[np.ndarray] = []
    ref_has_l: list[bool] = []

    # 6fps raise-level accumulators (r_*)
    r_frame_l: list[int] = []
    r_arm_l: list[int] = []
    r_strict_l: list[bool] = []
    r_tile_ok_l: list[bool] = []
    r_tile_center_l: list[list[float]] = []
    r_tile_side_l: list[float] = []
    r_pv_l: list[np.ndarray] = []
    r_ps_l: list[np.ndarray] = []
    r_phand_l: list[np.ndarray] = []
    r_emb_l: list[np.ndarray] = []
    r_attn_l: list[float] = []
    r_hand_jpegs: list[bytes] = []
    r_torso_jpegs: list[bytes] = []

    # 15fps dense raise-level accumulators (dr_*) pulled directly from sequential ring buffer!
    dr_t_l: list[float] = []
    dr_fi_l: list[int] = []
    dr_ep_l: list[int] = []
    dr_arm_l: list[int] = []
    dr_tile_ok_l: list[bool] = []
    dr_tile_center_l: list[list[float]] = []
    dr_tile_side_l: list[float] = []
    dr_pv_l: list[np.ndarray] = []
    dr_ps_l: list[np.ndarray] = []
    dr_phand_l: list[np.ndarray] = []
    dr_emb_l: list[np.ndarray] = []
    dr_attn_l: list[float] = []
    dr_hand_jpegs: list[bytes] = []
    dr_torso_jpegs: list[bytes] = []

    seen_dr_keys: set[tuple[int, int]] = set()  # (i15, arm_i)
    last_ep_t: dict[int, float] = {}
    last_ep_id: dict[int, int] = {}
    next_ep_id = 0

    n_raised_6fps = 0
    n_rtmw_calls = 0

    chunk_iter = reader.iter_chunks()
    while True:
        t0 = time.perf_counter()
        chunk = next(chunk_iter, None)
        timers["wait_decode"] += time.perf_counter() - t0
        if chunk is None:
            break
        batch_6: list[dict[str, Any]] = chunk["batch_6"]
        ring_15: dict[int, bytes] = chunk["ring_15"]
        if not batch_6:
            continue

        # 1. Batched FP16 2-class YOLO11s-pose on 6fps batch
        t0 = time.perf_counter()
        dets_batch = models.yolo.run_batch(batch_6, fw, fh)
        timers["yolo_fp16"] += time.perf_counter() - t0

        # 2. FastMatTracker + Raised-wrist gating
        t0 = time.perf_counter()
        chunk_base_fidx = len(t_list)
        chunk_ref_boxes: dict[int, np.ndarray] = {}  # i15 -> ref_box
        chunk_active_6: list[tuple[int, int, dict[str, Any], list[tuple[str, bool]]]] = []  # (local_j, global_fidx, ref_det, arms)

        for j, item in enumerate(batch_6):
            dets = dets_batch[j]
            ref_det, rtid, ath_map, dtids = tracker.step(dets)

            fidx = chunk_base_fidx + j
            t_list.append(float(item["t"]))
            fi_list.append(int(item["i15"]))
            cut_list.append(float(item["cut"]))
            thumb_list.append(item["thumb"])

            for d, tid in zip(dets, dtids, strict=True):
                det_xyxy.append(d["box"])
                det_tid.append(int(tid))
                det_conf.append(float(d["conf"]))
                det_dark.append(float(d["conf"]) if int(d["cls"]) == 1 else 0.0)
            det_off.append(len(det_tid))

            ab = np.full((2, 4), np.nan, dtype=np.float32)
            akp = np.zeros((2, 17, 2), dtype=np.float32)
            asc = np.zeros((2, 17), dtype=np.float32)
            ahas = [False, False]
            atid = [-1, -1]
            asrc = [0, 0]
            for slot in (0, 1):
                if slot in ath_map:
                    tid_a, da = ath_map[slot]
                    atid[slot] = int(tid_a)
                    ab[slot] = da["box"]
                    akp[slot] = da["kp"]
                    asc[slot] = da["sc"]
                    ahas[slot] = True
                    asrc[slot] = 1
            ath_tid_l.append(atid)
            ath_box_l.append(ab)
            ath_src_l.append(asrc)
            ath_kp_l.append(akp)
            ath_sc_l.append(asc)
            ath_has_l.append(ahas)

            ref_tid_l.append(int(rtid))
            rkp_full = np.zeros((133, 2), dtype=np.float32)
            rsc_full = np.zeros(133, dtype=np.float32)
            if ref_det is not None:
                rb = ref_det["box"].astype(np.float32)
                rkp_full[:17] = ref_det["kp"]
                rsc_full[:17] = ref_det["sc"]
                ref_box_l.append(rb)
                ref_crop_l.append([0, 0, fw, fh])
                ref_kp_l.append(rkp_full)
                ref_sc_l.append(rsc_full)
                ref_has_l.append(True)
                chunk_ref_boxes[int(item["i15"])] = rb

                arms = fast_raised_wrist_gate(ref_det["kp"], ref_det["sc"], rb, fw, fh)
                if arms:
                    n_raised_6fps += 1
                    chunk_active_6.append((j, fidx, ref_det, arms))
            else:
                ref_box_l.append(np.full(4, np.nan, dtype=np.float32))
                ref_crop_l.append([0, 0, 0, 0])
                ref_kp_l.append(rkp_full)
                ref_sc_l.append(rsc_full)
                ref_has_l.append(False)
        timers["track"] += time.perf_counter() - t0

        if not chunk_active_6:
            continue

        # 3. Run gated RTMW strictly on the 6fps raised frames (NOT redundantly on intermediate 15fps frames!)
        #    and linearly carry/interpolate sub-pixel hand center onto adjacent +/-1 (67ms) 15fps ring frames!
        t0 = time.perf_counter()
        rtmw_prep: list[Any] = []
        rtmw_meta: list[dict[str, Any]] = []
        seen_6_i15: set[int] = {int(batch_6[lj]["i15"]) for lj, _, _, _ in chunk_active_6}

        for local_j, global_fidx, ref_det, arms in chunk_active_6:
            item = batch_6[local_j]
            i15_c = int(item["i15"])
            rb_c = ref_det["box"]
            raw_yuv = ring_15.get(i15_c)
            if raw_yuv is None:
                continue
            # ROI-only YUV420p -> BGR conversion around referee box (6-10x faster than full 1080p cvtColor!)
            rx1, ry1, rx2, ry2 = [float(v) for v in rb_c[:4]]
            rbw, rbh = max(40.0, rx2 - rx1), max(80.0, ry2 - ry1)
            pad_x, pad_y = max(140.0, 1.35 * rbw), max(160.0, 0.85 * rbh)
            roi_bgr, ox, oy = _decode_yuv420_roi_to_bgr(
                raw_yuv, fw, fh,
                round(rx1 - pad_x), round(ry1 - pad_y), round(rx2 + pad_x), round(ry2 + 0.45 * rbh),
            )
            local_rb = np.array([rx1 - ox, ry1 - oy, rx2 - ox, ry2 - oy], dtype=np.float32)
            rcrop, roff_local, lbox = crop_referee_for_wholebody(roi_bgr, local_rb)
            roff = (roff_local[0] + ox, roff_local[1] + oy, roff_local[2] + ox, roff_local[3] + oy)
            rtmw_prep.append(models.rtmw.preprocess(rcrop, lbox))
            rtmw_meta.append({
                "fidx": global_fidx,
                "i15": i15_c,
                "t": float(item["t"]),
                "roi_bgr": roi_bgr,
                "roi_off": (ox, oy),
                "ref_box": rb_c,
                "roff": roff,
                "rcrop_hw": rcrop.shape[:2],
                "gate_arms": arms,
            })

        rtmw_out: list[tuple[np.ndarray, np.ndarray]] = []
        for s_r in range(0, len(rtmw_prep), 32):
            rtmw_out.extend(models.rtmw.run_prepared(rtmw_prep[s_r : s_r + 32]))
        n_rtmw_calls += len(rtmw_prep)
        timers["rtmw_gated"] += time.perf_counter() - t0

        # 4. Build glare-recovered 336x336 hand + 224x224 torso/armband crops in parallel across 4 CPU threads
        t0 = time.perf_counter()
        crop_jobs: list[tuple[str, int, np.ndarray, tuple[float, float], float, np.ndarray, np.ndarray, np.ndarray, str]] = []
        solved_6_by_arm: dict[str, dict[int, tuple[tuple[float, float], float, np.ndarray, np.ndarray, np.ndarray]]] = {
            "left": {},
            "right": {},
        }

        for meta_r, (kp_loc, sc_loc) in zip(rtmw_meta, rtmw_out, strict=True):
            kp133_loc = np.asarray(kp_loc, dtype=np.float32)
            sc133 = np.asarray(sc_loc, dtype=np.float32)
            roff = meta_r["roff"]
            kp133_full = kp133_loc[:, :2] + np.array([roff[0], roff[1]], dtype=np.float32)[None, :]
            ch_r, cw_r = meta_r["rcrop_hw"]
            rtmw_arms = dict(candidate_raise_arms(kp133_loc, sc133, cw_r, ch_r))
            gate_arms = dict(meta_r["gate_arms"])

            final_arms: list[tuple[str, bool]] = []
            for arm_name in ("left", "right"):
                if arm_name in rtmw_arms:
                    final_arms.append((arm_name, bool(rtmw_arms[arm_name])))
                elif arm_name in gate_arms:
                    final_arms.append((arm_name, False))

            fidx = int(meta_r["fidx"])
            i15_c = int(meta_r["i15"])
            ref_kp_l[fidx] = kp133_full
            ref_sc_l[fidx] = sc133
            for arm_name, is_strict in final_arms:
                arm_i = 1 if arm_name == "right" else 0
                geom = _hand_geom_from_kp(
                    crop_votes[arm_name], kp133_full, sc133, arm_name, float(meta_r["t"]), meta_r["ref_box"]
                )
                r_idx = len(r_frame_l)
                r_frame_l.append(fidx)
                r_arm_l.append(arm_i)
                r_strict_l.append(bool(is_strict))
                r_pv_l.append(np.full(3, np.nan, dtype=np.float32))
                r_ps_l.append(np.full(5, np.nan, dtype=np.float32))
                r_phand_l.append(np.full(3, np.nan, dtype=np.float32))
                r_emb_l.append(np.zeros(768, dtype=np.float16))
                r_attn_l.append(0.0)
                if geom is not None:
                    (hcx, hcy), hside = geom
                    r_tile_ok_l.append(True)
                    r_tile_center_l.append([float(hcx), float(hcy)])
                    r_tile_side_l.append(float(hside))
                    r_hand_jpegs.append(b"")
                    r_torso_jpegs.append(b"")
                    solved_6_by_arm[arm_name][i15_c] = ((float(hcx), float(hcy)), float(hside), meta_r["ref_box"], kp133_full, sc133)
                    ox_r, oy_r = meta_r["roi_off"]
                    rb_loc = meta_r["ref_box"] - np.array([ox_r, oy_r, ox_r, oy_r], dtype=np.float32)
                    kp_loc_roi = kp133_full - np.array([ox_r, oy_r], dtype=np.float32)[None, :]
                    crop_jobs.append(("r6", r_idx, meta_r["roi_bgr"], (float(hcx) - ox_r, float(hcy) - oy_r), float(hside), rb_loc, kp_loc_roi, sc133, arm_name))
                else:
                    r_tile_ok_l.append(False)
                    r_tile_center_l.append([float("nan"), float("nan")])
                    r_tile_side_l.append(float("nan"))
                    r_hand_jpegs.append(b"")
                    r_torso_jpegs.append(b"")

        # Pull surrounding +/-1 (67ms) 15fps ring frames with linearly interpolated RTMW hand center (ZERO extra RTMW calls!)
        for arm_name in ("left", "right"):
            arm_i = 1 if arm_name == "right" else 0
            solved_map = solved_6_by_arm[arm_name]
            if not solved_map:
                continue
            s_keys = sorted(solved_map.keys())
            for i15_c in s_keys:
                (cx0, cy0), sd0, rb0, kp0, sc0 = solved_map[i15_c]
                for delta in (-1, 1):
                    i15_n = i15_c + delta
                    if i15_n < 0 or i15_n in seen_6_i15 or i15_n not in ring_15:
                        continue
                    if (i15_n, arm_i) in seen_dr_keys:
                        continue
                    seen_dr_keys.add((i15_n, arm_i))
                    raw_yuv_n = ring_15.get(i15_n)
                    if raw_yuv_n is None:
                        continue
                    # Linearly interpolate hand center + ref_box if bounded by another solved 6fps frame within 3 ticks
                    prev_k = max((k for k in s_keys if k < i15_n), default=None)
                    next_k = min((k for k in s_keys if k > i15_n), default=None)
                    if prev_k is not None and next_k is not None and (next_k - prev_k) <= 4:
                        a = float(i15_n - prev_k) / float(next_k - prev_k)
                        (cx_p, cy_p), sd_p, rb_p, kp_p, sc_p = solved_map[prev_k]
                        (cx_q, cy_q), sd_q, rb_q, kp_q, sc_q = solved_map[next_k]
                        hcx_n = (1.0 - a) * cx_p + a * cx_q
                        hcy_n = (1.0 - a) * cy_p + a * cy_q
                        hsd_n = (1.0 - a) * sd_p + a * sd_q
                        rb_n = ((1.0 - a) * rb_p + a * rb_q).astype(np.float32)
                        kp_n, sc_n = (kp_p, sc_p) if a <= 0.5 else (kp_q, sc_q)
                    else:
                        hcx_n, hcy_n, hsd_n, rb_n, kp_n, sc_n = cx0, cy0, sd0, rb0, kp0, sc0

                    # ROI-only YUV420p -> BGR conversion around interpolated ref_box + hand center!
                    rx1n, ry1n, rx2n, ry2n = [float(v) for v in rb_n[:4]]
                    rbwn, rbhn = max(40.0, rx2n - rx1n), max(80.0, ry2n - ry1n)
                    pad_xn, pad_yn = max(140.0, 1.35 * rbwn), max(160.0, 0.85 * rbhn)
                    roi_n, oxn, oyn = _decode_yuv420_roi_to_bgr(
                        raw_yuv_n, fw, fh,
                        round(min(rx1n - pad_xn, hcx_n - hsd_n)),
                        round(min(ry1n - pad_yn, hcy_n - hsd_n)),
                        round(max(rx2n + pad_xn, hcx_n + hsd_n)),
                        round(max(ry2n + 0.45 * rbhn, hcy_n + hsd_n)),
                    )
                    rb_n_loc = rb_n - np.array([oxn, oyn, oxn, oyn], dtype=np.float32)
                    kp_n_loc = kp_n - np.array([oxn, oyn], dtype=np.float32)[None, :]

                    t_val = i15_n / 15.0
                    if arm_i in last_ep_t and (t_val - last_ep_t[arm_i]) <= 1.2:
                        ep_id = last_ep_id[arm_i]
                    else:
                        ep_id = next_ep_id
                        next_ep_id += 1
                        last_ep_id[arm_i] = ep_id
                    last_ep_t[arm_i] = t_val

                    dr_idx = len(dr_t_l)
                    dr_t_l.append(t_val)
                    dr_fi_l.append(int(i15_n))
                    dr_ep_l.append(int(ep_id))
                    dr_arm_l.append(arm_i)
                    dr_tile_ok_l.append(True)
                    dr_tile_center_l.append([float(hcx_n), float(hcy_n)])
                    dr_tile_side_l.append(float(hsd_n))
                    dr_pv_l.append(np.full(3, np.nan, dtype=np.float32))
                    dr_ps_l.append(np.full(5, np.nan, dtype=np.float32))
                    dr_phand_l.append(np.full(3, np.nan, dtype=np.float32))
                    dr_emb_l.append(np.zeros(768, dtype=np.float16))
                    dr_attn_l.append(0.0)
                    dr_hand_jpegs.append(b"")
                    dr_torso_jpegs.append(b"")
                    crop_jobs.append(("dr15", dr_idx, roi_n, (float(hcx_n) - oxn, float(hcy_n) - oyn), float(hsd_n), rb_n_loc, kp_n_loc, sc_n, arm_name))

        def _do_dual_crop(
            job: tuple[str, int, np.ndarray, tuple[float, float], float, np.ndarray, np.ndarray, np.ndarray, str],
            do_save: bool = save_crops,
            need_imgs: bool = (models.student_v4 is not None),
        ) -> tuple[str, int, bytes, bytes, np.ndarray | None, np.ndarray | None]:
            kind_j, idx_j, bgr_j, ctr_j, side_j, rb_j, kp_j, sc_j, arm_j = job
            h_im = build_glare_hand_crop_336(bgr_j, ctr_j, side_j)
            t_im = build_torso_armband_crop_224(bgr_j, rb_j, kp_j, sc_j, arm_j)
            hj = _encode_jpeg(h_im, quality=90) if do_save else b""
            tj = _encode_jpeg(t_im, quality=88) if do_save else b""
            return kind_j, idx_j, hj, tj, (h_im if need_imgs else None), (t_im if need_imgs else None)

        chunk_hand_imgs: list[np.ndarray] = []
        chunk_torso_imgs: list[np.ndarray] = []
        chunk_crop_targets: list[tuple[str, int]] = []
        if crop_jobs:
            for kind_c, slot_c, hj, tj, h_im, t_im in crop_pool.map(_do_dual_crop, crop_jobs):
                if kind_c == "r6":
                    r_hand_jpegs[slot_c] = hj
                    r_torso_jpegs[slot_c] = tj
                else:
                    dr_hand_jpegs[slot_c] = hj
                    dr_torso_jpegs[slot_c] = tj
                if h_im is not None and t_im is not None:
                    chunk_hand_imgs.append(h_im)
                    chunk_torso_imgs.append(t_im)
                    chunk_crop_targets.append((kind_c, slot_c))
        timers["dual_crop"] += time.perf_counter() - t0

        # 5. Optional inline Dual-Crop Hand Student v4 FP16 ONNX inference
        if models.student_v4 is not None and chunk_hand_imgs:
            t0 = time.perf_counter()
            pvs, pss, phs, embs, atts = models.student_v4.encode_dual_batch(
                chunk_hand_imgs, chunk_torso_imgs, batch_size=32
            )
            for idx_c, (kind_c, slot_c) in enumerate(chunk_crop_targets):
                if kind_c == "r6":
                    r_pv_l[slot_c] = pvs[idx_c]
                    r_ps_l[slot_c] = pss[idx_c]
                    r_phand_l[slot_c] = phs[idx_c]
                    r_emb_l[slot_c] = embs[idx_c].astype(np.float16)
                    r_attn_l[slot_c] = float(atts[idx_c])
                else:
                    dr_pv_l[slot_c] = pvs[idx_c]
                    dr_ps_l[slot_c] = pss[idx_c]
                    dr_phand_l[slot_c] = phs[idx_c]
                    dr_emb_l[slot_c] = embs[idx_c].astype(np.float16)
                    dr_attn_l[slot_c] = float(atts[idx_c])
            timers["student_v4"] += time.perf_counter() - t0

    crop_pool.shutdown(wait=True)
    reader.join(timeout=10)
    if reader.error is not None:
        raise reader.error

    wall = time.perf_counter() - t_wall0
    n_f = len(t_list)
    n_r = len(r_frame_l)
    n_dr = len(dr_t_l)
    n_d = len(det_tid)

    timing = {
        "wall_sec": round(wall, 3),
        "frames": n_f,
        "fps_processed": round(n_f / max(wall, 1e-6), 2),
        "decode_sec": round(reader.decode_sec, 3),
        "raised_6fps_frames": n_raised_6fps,
        "raised_gate_pct": round(100.0 * n_raised_6fps / max(1, n_f), 2),
        "rtmw_calls": n_rtmw_calls,
        "r_count": n_r,
        "dr_count": n_dr,
        "sam2_calls": 0,
        "mediapipe_calls": 0,
        "cap_set_seeks": 0,
        **{f"{k}_sec": round(v, 3) for k, v in timers.items()},
    }

    meta = {
        "schema": CACHE_SCHEMA_VERSION,
        "extractor_version": EXTRACTOR_VERSION_V4,
        "match_id": match_id,
        "mask_version": mask_version,
        "fps": 6.0,
        "dense_fps": 15.0,
        "native_fps": native_fps,
        "frame_hw": [fh, fw],
        "n_frames": n_f,
        "n_detections": n_d,
        "n_raise_frames": n_r,
        "n_dense_raise_frames": n_dr,
        "timing": timing,
        "models": {
            "yolo_pose": "ref_yolo11s_pose_fp16.onnx (2-class mat_athlete/center_referee, imgsz=640)",
            "tracker": "FastMatTracker (pure IoU + mat proximity, zero GMC, zero dark_suit)",
            "sam2": None,
            "rtmpose_17": None,
            "mediapipe": None,
            "rtmw_gated": f"rtmw-dw-x-l ({models.rtmw_mode}, raised-wrist gated only)",
            "student_v4_inline": models.student_v4 is not None,
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    arrays: dict[str, np.ndarray] = {
        "t": np.asarray(t_list, dtype=np.float64),
        "fi": np.asarray(fi_list, dtype=np.int32),
        "cut_score": np.asarray(cut_list, dtype=np.float32),
        "thumb": np.stack(thumb_list, axis=0) if n_f else np.zeros((0, 18, 32, 3), dtype=np.uint8),
        "det_off": np.asarray(det_off, dtype=np.int32),
        "det_xyxy": np.stack(det_xyxy, axis=0).astype(np.float32) if n_d else np.zeros((0, 4), dtype=np.float32),
        "det_tid": np.asarray(det_tid, dtype=np.int32),
        "det_conf": np.asarray(det_conf, dtype=np.float32),
        "det_dark": np.asarray(det_dark, dtype=np.float32),
        "ref_tid": np.asarray(ref_tid_l, dtype=np.int32),
        "ath_tid": np.asarray(ath_tid_l, dtype=np.int32) if n_f else np.zeros((0, 2), dtype=np.int32),
        "ath_box": np.stack(ath_box_l, axis=0) if n_f else np.zeros((0, 2, 4), dtype=np.float32),
        "ath_src": np.asarray(ath_src_l, dtype=np.int8) if n_f else np.zeros((0, 2), dtype=np.int8),
        "sam_used": np.zeros(n_f, dtype=bool),
        "ath_kp": np.stack(ath_kp_l, axis=0) if n_f else np.zeros((0, 2, 17, 2), dtype=np.float32),
        "ath_sc": np.stack(ath_sc_l, axis=0) if n_f else np.zeros((0, 2, 17), dtype=np.float32),
        "ath_has_pose": np.asarray(ath_has_l, dtype=bool) if n_f else np.zeros((0, 2), dtype=bool),
        "ref_box": np.stack(ref_box_l, axis=0) if n_f else np.zeros((0, 4), dtype=np.float32),
        "ref_crop": np.asarray(ref_crop_l, dtype=np.int32) if n_f else np.zeros((0, 4), dtype=np.int32),
        "ref_kp": np.stack(ref_kp_l, axis=0) if n_f else np.zeros((0, 133, 2), dtype=np.float32),
        "ref_sc": np.stack(ref_sc_l, axis=0) if n_f else np.zeros((0, 133), dtype=np.float32),
        "ref_has_kp": np.asarray(ref_has_l, dtype=bool),
        # 6fps raise arrays
        "r_frame": np.asarray(r_frame_l, dtype=np.int32),
        "r_arm": np.asarray(r_arm_l, dtype=np.int8),
        "r_strict": np.asarray(r_strict_l, dtype=bool),
        "r_mp_found": np.zeros(n_r, dtype=bool),
        "r_mp_lms": np.full((n_r, 21, 3), np.nan, dtype=np.float32),
        "r_tile_ok": np.asarray(r_tile_ok_l, dtype=bool),
        "r_tile_center": np.asarray(r_tile_center_l, dtype=np.float32) if n_r else np.zeros((0, 2), dtype=np.float32),
        "r_tile_side": np.asarray(r_tile_side_l, dtype=np.float32),
        "r_pv": np.stack(r_pv_l, axis=0) if n_r else np.zeros((0, 3), dtype=np.float32),
        "r_ps": np.stack(r_ps_l, axis=0) if n_r else np.zeros((0, 5), dtype=np.float32),
        "r_phand": np.stack(r_phand_l, axis=0) if n_r else np.zeros((0, 3), dtype=np.float32),
        "r_emb": np.stack(r_emb_l, axis=0) if n_r else np.zeros((0, 768), dtype=np.float16),
        "r_attn_logit": np.asarray(r_attn_l, dtype=np.float32),
        # 15fps dense raise arrays
        "dr_t": np.asarray(dr_t_l, dtype=np.float64),
        "dr_fi": np.asarray(dr_fi_l, dtype=np.int32),
        "dr_episode": np.asarray(dr_ep_l, dtype=np.int32),
        "dr_arm": np.asarray(dr_arm_l, dtype=np.int8),
        "dr_mp_lms": np.full((n_dr, 21, 3), np.nan, dtype=np.float32),
        "dr_tile_ok": np.asarray(dr_tile_ok_l, dtype=bool),
        "dr_tile_center": np.asarray(dr_tile_center_l, dtype=np.float32) if n_dr else np.zeros((0, 2), dtype=np.float32),
        "dr_tile_side": np.asarray(dr_tile_side_l, dtype=np.float32),
        "dr_pv": np.stack(dr_pv_l, axis=0) if n_dr else np.zeros((0, 3), dtype=np.float32),
        "dr_ps": np.stack(dr_ps_l, axis=0) if n_dr else np.zeros((0, 5), dtype=np.float32),
        "dr_phand": np.stack(dr_phand_l, axis=0) if n_dr else np.zeros((0, 3), dtype=np.float32),
        "dr_emb": np.stack(dr_emb_l, axis=0) if n_dr else np.zeros((0, 768), dtype=np.float16),
        "dr_attn_logit": np.asarray(dr_attn_l, dtype=np.float32),
        "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    }

    crops_dict: dict[str, np.ndarray] | None = None
    if save_crops:
        rh_off, rh_blob = _pack_jpeg_list(r_hand_jpegs)
        rt_off, rt_blob = _pack_jpeg_list(r_torso_jpegs)
        drh_off, drh_blob = _pack_jpeg_list(dr_hand_jpegs)
        drt_off, drt_blob = _pack_jpeg_list(dr_torso_jpegs)
        crops_dict = {
            "r_t": (arrays["t"][arrays["r_frame"]] if n_r else np.zeros(0, dtype=np.float64)),
            "r_arm": arrays["r_arm"],
            "r_tile_ok": arrays["r_tile_ok"],
            "r_hand336_off": rh_off,
            "r_hand336_jpeg": rh_blob,
            "r_torso224_off": rt_off,
            "r_torso224_jpeg": rt_blob,
            "dr_t": arrays["dr_t"],
            "dr_episode": arrays["dr_episode"],
            "dr_arm": arrays["dr_arm"],
            "dr_tile_ok": arrays["dr_tile_ok"],
            "dr_hand336_off": drh_off,
            "dr_hand336_jpeg": drh_blob,
            "dr_torso224_off": drt_off,
            "dr_torso224_jpeg": drt_blob,
        }

    return BoutFeatures(arrays=arrays, meta=meta), crops_dict, timing


def _serialize_npz_uncompressed(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _serialize_npz_compressed(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def run_batch_extraction(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sp = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    allowed_ids = set(sp["train_match_ids"]) | set(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    quarantined = set(sp.get("quarantined_corrupt_ids") or [])
    assert len(allowed_ids) == 409

    # Strict filter + shard split
    rows: list[dict[str, Any]] = []
    for r in manifest:
        mid = str(r["match_id"])
        assert mid not in held_ids, f"HELDOUT BLOCKED: {mid}"
        assert mid not in quarantined, f"QUARANTINED BLOCKED: {mid}"
        assert mid in allowed_ids, f"UNKNOWN MATCH BLOCKED: {mid}"
        assert_masked_uri(str(r["gcs_masked_uri"]))
        rows.append(r)

    rows.sort(key=lambda x: str(x["match_id"]))
    if args.limit > 0:
        rows = rows[: args.limit]
    shard_rows = [r for i, r in enumerate(rows) if (i % args.num_shards) == args.shard_idx]

    gcs = GCSHttpHelper()
    existing = gcs.list_existing_matches(args.gcs_output_prefix) if (args.gcs_output_prefix and not args.overwrite) else set()
    todo = [r for r in shard_rows if str(r["match_id"]) not in existing]
    print(
        f"[fx4 shard {args.shard_idx}/{args.num_shards}] total_shard={len(shard_rows)}, "
        f"already_done={len(shard_rows) - len(todo)}, todo={len(todo)}",
        flush=True,
    )

    models = FastCVModelsV4(
        args.yolo_onnx,
        device=args.device,
        rtmw_mode=args.rtmw_mode,
        student_v4_dir=args.student_v4_dir,
    )

    # Async download prefetch queue (1 ahead) + async upload pool so GPU never stalls on GCS I/O
    dl_q: queue.Queue[tuple[dict[str, Any], Path | None] | None] = queue.Queue(maxsize=2)
    up_pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    up_futs: list[concurrent.futures.Future[Any]] = []

    def _downloader() -> None:
        for r in todo:
            mid = str(r["match_id"])
            tmp_mp4 = Path(tempfile.mktemp(prefix=f"rm_fx4_{mid}_", suffix=".mp4"))
            try:
                gcs.download_to_file(str(r["gcs_masked_uri"]), tmp_mp4)
                dl_q.put((r, tmp_mp4))
            except Exception as exc:  # noqa: BLE001
                print(f"[fx4] download failed {mid}: {exc}", flush=True)
                with contextlib.suppress(OSError):
                    if tmp_mp4.exists():
                        tmp_mp4.unlink()
                dl_q.put((r, None))
        dl_q.put(None)

    dl_thr = threading.Thread(target=_downloader, daemon=True)
    dl_thr.start()

    def _upload_match(mid: str, feat_bytes: bytes, crops_bytes: bytes | None, meta_bytes: bytes) -> None:
        base = f"{args.gcs_output_prefix.rstrip('/')}/{mid}"
        gcs.upload_bytes(f"{base}/features.npz", feat_bytes)
        if crops_bytes is not None:
            gcs.upload_bytes(f"{base}/crops.npz", crops_bytes)
        gcs.upload_bytes(f"{base}/meta.json", meta_bytes)

    timings: list[dict[str, Any]] = []
    t_job0 = time.perf_counter()
    try:
        idx_done = 0
        while True:
            item = dl_q.get()
            if item is None:
                break
            row, tmp_mp4 = item
            mid = str(row["match_id"])
            if tmp_mp4 is None:
                continue
            try:
                bf, crops_dict, timing = extract_bout_fast_v4(
                    tmp_mp4,
                    models,
                    match_id=mid,
                    mask_version=str(row.get("mask_version") or "hudmask_v2"),
                    batch_frames=args.batch_frames,
                    save_crops=not args.no_save_crops,
                )
            finally:
                with contextlib.suppress(OSError):
                    if tmp_mp4.exists():
                        tmp_mp4.unlink()

            rec_t = {"match_id": mid, "split": str(row.get("split", "")), **timing}
            timings.append(rec_t)
            idx_done += 1

            feat_bytes = _serialize_npz_compressed(bf.arrays)
            crops_bytes = _serialize_npz_uncompressed(crops_dict) if crops_dict is not None else None
            meta_bytes = (json.dumps(bf.meta, indent=2) + "\n").encode("utf-8")

            if args.local_out_dir is not None:
                mdir = args.local_out_dir / mid
                mdir.mkdir(parents=True, exist_ok=True)
                (mdir / "features.npz").write_bytes(feat_bytes)
                if crops_bytes is not None:
                    (mdir / "crops.npz").write_bytes(crops_bytes)
                (mdir / "meta.json").write_bytes(meta_bytes)

            if args.gcs_output_prefix:
                up_futs.append(up_pool.submit(_upload_match, mid, feat_bytes, crops_bytes, meta_bytes))
                # Drain completed futures to bound RAM
                if len(up_futs) >= 6:
                    up_futs[0].result()
                    up_futs.pop(0)

            if idx_done % 5 == 0 or idx_done == len(todo) or len(todo) <= 10:
                mean_w = float(np.mean([x["wall_sec"] for x in timings]))
                mean_fps = float(np.mean([x["fps_processed"] for x in timings]))
                print(
                    f"[fx4 s{args.shard_idx}] {idx_done}/{len(todo)} | last={timing['wall_sec']:.1f}s "
                    f"({timing['fps_processed']:.1f}fps, gate={timing['raised_gate_pct']:.1f}%, "
                    f"yolo={timing['yolo_fp16_sec']:.1f}s, rtmw={timing['rtmw_gated_sec']:.1f}s, "
                    f"wait_dec={timing['wait_decode_sec']:.1f}s, crop={timing['dual_crop_sec']:.1f}s) | "
                    f"mean={mean_w:.2f}s ({mean_fps:.1f}fps) | elapsed={time.perf_counter()-t_job0:.1f}s",
                    flush=True,
                )

        for f in up_futs:
            f.result()
        dl_thr.join(timeout=10)

        if timings and args.gcs_output_prefix:
            summary_payload = (
                json.dumps(
                    {
                        "shard_idx": args.shard_idx,
                        "num_shards": args.num_shards,
                        "n_extracted": len(timings),
                        "mean_wall_sec": round(float(np.mean([x["wall_sec"] for x in timings])), 3),
                        "p50_wall_sec": round(float(np.percentile([x["wall_sec"] for x in timings], 50)), 3),
                        "p90_wall_sec": round(float(np.percentile([x["wall_sec"] for x in timings], 90)), 3),
                        "mean_fps": round(float(np.mean([x["fps_processed"] for x in timings])), 2),
                        "timings": timings,
                    },
                    indent=2,
                )
                + "\n"
            ).encode("utf-8")
            gcs.upload_bytes(
                f"{args.gcs_output_prefix.rstrip('/')}/_shard_timings/shard_{args.shard_idx:02d}.json",
                summary_payload,
            )
    finally:
        up_pool.shutdown(wait=True)
        gcs.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split-manifest", type=Path, required=True)
    ap.add_argument("--yolo-onnx", type=Path, required=True)
    ap.add_argument("--student-v4-dir", type=Path, default=None)
    ap.add_argument("--gcs-output-prefix", type=str, default="")
    ap.add_argument("--local-out-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--rtmw-mode", choices=("balanced", "performance"), default="performance")
    ap.add_argument("--batch-frames", type=int, default=32)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-save-crops", action="store_true")
    args = ap.parse_args()
    return run_batch_extraction(args)


if __name__ == "__main__":
    raise SystemExit(main())
