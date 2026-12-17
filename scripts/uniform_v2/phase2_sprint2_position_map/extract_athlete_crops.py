#!/usr/bin/env python3
"""Ref-Blind Athlete-Pair Cropper for Phase 2 Sprint 2 (True BJJ Position Mapping).

Extracts chronological athlete-pair crops from 100% masked GCS MP4s using a single
streaming ffmpeg pipe (-an, yuv420p, zero temporary MP4 files on disk; falls back
cleanly to temp download deleted in finally: only if HTTP pipe fails).

Ref-Blind Hygiene:
  - Crops tightly around the temporally smoothed union of the two foreground
    `mat_athlete` boxes from fx4 (`ath_box` + `det_xyxy` fallback), square 1:1 aspect.
  - Whenever `ref_box` enters the crop window, black-masks the referee's upper body,
    head, and outstretched/raised arms (using `ref_box` + `ref_kp` wrists/elbows)
    without occluding the foreground athletes, and tracks exact `ref_masked_pct`.
"""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from common_sprint2 import (
    FX4_LOCAL_DIR,
    GCSHelper,
    assert_masked_uri,
)


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ba = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, aa + ba - inter)


def _is_valid_box(box: np.ndarray) -> bool:
    return (
        box.shape == (4,)
        and bool(np.all(np.isfinite(box)))
        and float(box[2] - box[0]) > 5.0
        and float(box[3] - box[1]) > 5.0
    )


def _smooth_1d(arr: np.ndarray, sigma_frames: float = 3.5) -> np.ndarray:
    """Fast reflective Gaussian smoothing without scipy dependency."""
    n = len(arr)
    if n < 3 or sigma_frames <= 0.0:
        return arr.copy()
    rad = max(1, round(3.0 * sigma_frames))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (x / sigma_frames) ** 2)
    ker /= ker.sum()
    padded = np.pad(arr.astype(np.float64), rad, mode="edge")
    return np.convolve(padded, ker, mode="valid")


def build_athlete_pair_tracks(fx4: Any) -> dict[str, Any]:
    """Computes clean, smooth athlete-pair crop boxes and raw boxes across all fx4 frames."""
    meta = json.loads(bytes(fx4["meta_json"]).decode("utf-8"))
    fh, fw = int(meta["frame_hw"][0]), int(meta["frame_hw"][1])
    t = np.asarray(fx4["t"], dtype=np.float64)
    ab = np.asarray(fx4["ath_box"], dtype=np.float32)  # (T, 2, 4)
    rb = np.asarray(fx4["ref_box"], dtype=np.float32)  # (T, 4)
    rkp = np.asarray(fx4["ref_kp"], dtype=np.float32)  # (T, 133, 2)
    rsc = np.asarray(fx4["ref_sc"], dtype=np.float32)  # (T, 133)
    doff = np.asarray(fx4["det_off"], dtype=np.int32)
    dxy = np.asarray(fx4["det_xyxy"], dtype=np.float32)

    n_t = len(t)
    raw_union = np.full((n_t, 4), np.nan, dtype=np.float64)
    n_ath = np.zeros(n_t, dtype=np.int8)
    valid_ref = np.zeros(n_t, dtype=bool)

    last_cx, last_cy = 0.5 * fw, 0.56 * fh

    # First pass: collect raw pair unions per 6fps frame
    two_ath_ws: list[float] = []
    two_ath_hs: list[float] = []

    for i in range(n_t):
        r_ok = _is_valid_box(rb[i])
        valid_ref[i] = r_ok
        b0 = ab[i, 0]
        b1 = ab[i, 1]
        v0 = _is_valid_box(b0)
        v1 = _is_valid_box(b1)

        if v0 and v1:
            c0x, c0y = 0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3])
            c1x, c1y = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
            dist = math.hypot(c1x - c0x, c1y - c0y)
            if dist <= 0.58 * fw:
                u = np.array(
                    [min(b0[0], b1[0]), min(b0[1], b1[1]), max(b0[2], b1[2]), max(b0[3], b1[3])],
                    dtype=np.float64,
                )
                raw_union[i] = u
                n_ath[i] = 2
                two_ath_ws.append(float(u[2] - u[0]))
                two_ath_hs.append(float(u[3] - u[1]))
                last_cx, last_cy = 0.5 * (u[0] + u[2]), 0.5 * (u[1] + u[3])
                continue
            # Tracks jumped to an adjacent mat: keep the one closest to previous pair center
            d0 = math.hypot(c0x - last_cx, c0y - last_cy)
            d1 = math.hypot(c1x - last_cx, c1y - last_cy)
            b_keep = b0 if d0 <= d1 else b1
            v0, v1 = True, False
            b0 = b_keep

        if v0 or v1:
            b = b0 if v0 else b1
            bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            # Try to pair with a nearby non-referee detection in det_xyxy
            s0, s1 = int(doff[i]), int(doff[i + 1])
            best_other: np.ndarray | None = None
            best_d = 0.34 * fw
            for j in range(s0, s1):
                cand = dxy[j]
                if not _is_valid_box(cand):
                    continue
                if _box_iou(cand, b) > 0.55:
                    continue
                if r_ok and _box_iou(cand, rb[i]) > 0.35:
                    continue
                ccx, ccy = 0.5 * (cand[0] + cand[2]), 0.5 * (cand[1] + cand[3])
                d_c = math.hypot(ccx - bcx, ccy - bcy)
                if d_c < best_d:
                    best_d = d_c
                    best_other = cand
            if best_other is not None:
                u = np.array(
                    [
                        min(b[0], best_other[0]),
                        min(b[1], best_other[1]),
                        max(b[2], best_other[2]),
                        max(b[3], best_other[3]),
                    ],
                    dtype=np.float64,
                )
                raw_union[i] = u
                n_ath[i] = 2
                two_ath_ws.append(float(u[2] - u[0]))
                two_ath_hs.append(float(u[3] - u[1]))
            else:
                raw_union[i] = b.astype(np.float64)
                n_ath[i] = 1
            last_cx = 0.5 * (raw_union[i, 0] + raw_union[i, 2])
            last_cy = 0.5 * (raw_union[i, 1] + raw_union[i, 3])
            continue

        # Zero ath_box valid: check non-referee detections close to last known pair centroid
        s0, s1 = int(doff[i]), int(doff[i + 1])
        cands: list[np.ndarray] = []
        for j in range(s0, s1):
            cand = dxy[j]
            if not _is_valid_box(cand):
                continue
            if r_ok and _box_iou(cand, rb[i]) > 0.35:
                continue
            ccx, ccy = 0.5 * (cand[0] + cand[2]), 0.5 * (cand[1] + cand[3])
            if math.hypot(ccx - last_cx, ccy - last_cy) < 0.28 * fw:
                cands.append(cand)
        if cands:
            arr_c = np.stack(cands, axis=0)
            u = np.array(
                [arr_c[:, 0].min(), arr_c[:, 1].min(), arr_c[:, 2].max(), arr_c[:, 3].max()],
                dtype=np.float64,
            )
            raw_union[i] = u
            n_ath[i] = min(2, len(cands))
            last_cx, last_cy = 0.5 * (u[0] + u[2]), 0.5 * (u[1] + u[3])

    med_w = float(np.median(two_ath_ws)) if two_ath_ws else 0.28 * fw
    med_h = float(np.median(two_ath_hs)) if two_ath_hs else 0.30 * fh
    med_w = float(np.clip(med_w, 0.16 * fw, 0.55 * fw))
    med_h = float(np.clip(med_h, 0.18 * fh, 0.60 * fh))

    # Build continuous (cx, cy, w, h) series with temporal interpolation across missing gaps
    valid_idx = np.where(n_ath > 0)[0]
    if len(valid_idx) == 0:
        cx = np.full(n_t, 0.5 * fw, dtype=np.float64)
        cy = np.full(n_t, 0.55 * fh, dtype=np.float64)
        bw = np.full(n_t, 0.50 * fw, dtype=np.float64)
        bh = np.full(n_t, 0.55 * fh, dtype=np.float64)
        gap_sec = np.full(n_t, 10.0, dtype=np.float64)
    else:
        v_cx = 0.5 * (raw_union[valid_idx, 0] + raw_union[valid_idx, 2])
        v_cy = 0.5 * (raw_union[valid_idx, 1] + raw_union[valid_idx, 3])
        v_w = raw_union[valid_idx, 2] - raw_union[valid_idx, 0]
        v_h = raw_union[valid_idx, 3] - raw_union[valid_idx, 1]
        # When only 1 athlete was detected, ensure width/height reaches at least 85% of match 2-athlete median
        one_mask = n_ath[valid_idx] == 1
        v_w = np.where(one_mask, np.maximum(v_w * 1.25, 0.90 * med_w), v_w)
        v_h = np.where(one_mask, np.maximum(v_h * 1.20, 0.85 * med_h), v_h)

        all_idx = np.arange(n_t, dtype=np.float64)
        cx = np.interp(all_idx, valid_idx.astype(np.float64), v_cx)
        cy = np.interp(all_idx, valid_idx.astype(np.float64), v_cy)
        bw = np.interp(all_idx, valid_idx.astype(np.float64), v_w)
        bh = np.interp(all_idx, valid_idx.astype(np.float64), v_h)

        # Distance in seconds to nearest valid athlete detection (widen crop gently on long gaps)
        pos = np.searchsorted(valid_idx, np.arange(n_t))
        d_left = np.where(pos > 0, np.abs(t - t[valid_idx[np.clip(pos - 1, 0, len(valid_idx) - 1)]]), 999.0)
        d_right = np.where(
            pos < len(valid_idx),
            np.abs(t[valid_idx[np.clip(pos, 0, len(valid_idx) - 1)]] - t),
            999.0,
        )
        gap_sec = np.minimum(d_left, d_right)
        gap_pad = 1.0 + np.clip(gap_sec / 6.0, 0.0, 0.45)
        bw = bw * gap_pad
        bh = bh * gap_pad

    # Smooth temporally (~0.6s sigma at 6 fps) to avoid bounding-box jitter
    cx_s = _smooth_1d(cx, sigma_frames=3.5)
    cy_s = _smooth_1d(cy, sigma_frames=3.5)
    bw_s = _smooth_1d(bw, sigma_frames=4.5)
    bh_s = _smooth_1d(bh, sigma_frames=4.5)

    smooth_union = np.stack(
        [
            cx_s - 0.5 * bw_s,
            cy_s - 0.5 * bh_s,
            cx_s + 0.5 * bw_s,
            cy_s + 0.5 * bh_s,
        ],
        axis=-1,
    )

    return {
        "frame_hw": (fh, fw),
        "t": t,
        "raw_union": raw_union,
        "smooth_union": smooth_union,
        "n_ath": n_ath,
        "gap_sec": gap_sec,
        "ref_box": rb,
        "ref_kp": rkp,
        "ref_sc": rsc,
        "valid_ref": valid_ref,
        "med_w": med_w,
        "med_h": med_h,
    }


def select_sample_timestamps(tracks: dict[str, Any], max_frames: int = 108) -> list[float]:
    """Selects ~60-105 timestamps per match: uniform base grid + dense high-velocity & final-15s."""
    t = tracks["t"]
    if len(t) == 0:
        return []
    dur = float(t[-1])
    if dur <= 3.0:
        return [round(float(t[len(t) // 2]), 2)]

    # Base step scales gently so 5-min matches sample every 3.0s (~90-100 frames)
    if dur <= 260.0:
        base_step = 3.0
    elif dur <= 340.0:
        base_step = 3.5
    elif dur <= 460.0:
        base_step = 4.5
    else:
        base_step = max(5.0, dur / 82.0)

    # Start slightly after t=0 (1.0s) and cover up to dur - 0.5s
    grid = list(np.arange(1.0, max(1.5, dur - 0.5), base_step))
    if not grid or (dur - 0.8) - grid[-1] > 1.2:
        grid.append(max(1.0, dur - 0.8))

    # Compute athlete-box velocity + aspect-ratio shift score across 1.5s windows
    su = tracks["smooth_union"]
    cx = 0.5 * (su[:, 0] + su[:, 2])
    cy = 0.5 * (su[:, 1] + su[:, 3])
    w = np.maximum(20.0, su[:, 2] - su[:, 0])
    h = np.maximum(20.0, su[:, 3] - su[:, 1])
    diag = np.hypot(w, h)
    ar = w / h

    step_idx = 9  # ~1.5s at 6fps
    if len(t) > step_idx + 2:
        dc = np.hypot(cx[step_idx:] - cx[:-step_idx], cy[step_idx:] - cy[:-step_idx]) / np.maximum(
            40.0, diag[:-step_idx]
        )
        dar = np.abs(np.log((ar[step_idx:] + 0.05) / (ar[:-step_idx] + 0.05)))
        dy = np.abs(cy[step_idx:] - cy[:-step_idx]) / np.maximum(30.0, h[:-step_idx])
        vel = dc + 0.75 * dar + 0.60 * dy
        t_vel = 0.5 * (t[step_idx:] + t[:-step_idx])

        # Select up to 12 top local velocity peaks separated by >= 8s and add 1.5s dense samples
        order = np.argsort(-vel)
        peak_ts: list[float] = []
        vel_thr = float(np.percentile(vel, 80)) if len(vel) > 10 else 0.0
        for idx in order:
            if float(vel[idx]) < vel_thr:
                break
            tv = float(t_vel[idx])
            if all(abs(tv - p) >= 8.0 for p in peak_ts):
                peak_ts.append(tv)
                if len(peak_ts) >= 10:
                    break
        for pt in peak_ts:
            for offset in (-1.5, 0.0, 1.5):
                cand = float(np.clip(pt + offset, 1.0, max(1.0, dur - 0.5)))
                grid.append(cand)

    # Dense 1.5s samples in the final 24s (catches submissions even with post-match wrap-up!)
    fin_start = max(1.0, dur - 24.0)
    for ft in np.arange(fin_start, max(fin_start + 0.1, dur - 0.4), 1.5):
        grid.append(float(ft))

    # Quantize to 1.5s grid (matches exact 2/3 fps VideoToolbox pipe with 3x less pipe I/O)
    q_sorted = sorted({round(val / 1.5) * 1.5 for val in grid if val >= 0.5})
    dedup: list[float] = []
    for ts in q_sorted:
        if not dedup or (ts - dedup[-1]) >= 1.4:
            dedup.append(ts)

    # Cap gently if needed while preserving start, velocity, and final-24s density
    if len(dedup) > max_frames:
        # Keep all final-24s timestamps, uniformly subsample earlier ones
        tail = [x for x in dedup if x >= dur - 24.5]
        head = [x for x in dedup if x < dur - 24.5]
        budget = max(10, max_frames - len(tail))
        if len(head) > budget:
            keep_i = np.linspace(0, len(head) - 1, budget).round().astype(int)
            head = [head[i] for i in sorted(set(keep_i.tolist()))]
        dedup = head + tail

    return [round(float(x), 2) for x in dedup]


def crop_ref_blind_athlete_pair(
    frame_bgr: np.ndarray,
    tracks: dict[str, Any],
    fx4_idx: int,
    *,
    crop_size: int = 320,
    ref_iou_thr: float = 0.35,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Crops square athlete-pair frame and black-masks referee upper torso/arms when present."""
    fh, fw = frame_bgr.shape[:2]
    tfh, tfw = tracks["frame_hw"]
    sx = float(fw) / float(tfw)
    sy = float(fh) / float(tfh)

    su = tracks["smooth_union"][fx4_idx].copy()
    su[[0, 2]] *= sx
    su[[1, 3]] *= sy
    ru = tracks["raw_union"][fx4_idx].copy()
    has_raw_ath = bool(np.all(np.isfinite(ru)))
    if has_raw_ath:
        ru[[0, 2]] *= sx
        ru[[1, 3]] *= sy
    else:
        ru = su.copy()

    ux1, uy1, ux2, uy2 = [float(v) for v in su]
    uw = max(20.0, ux2 - ux1)
    uh = max(20.0, uy2 - uy1)
    ucx = 0.5 * (ux1 + ux2)
    ucy = 0.5 * (uy1 + uy2)

    # +22% context pad (+30% when only 1 athlete was tracked) -> square side clamped inside frame
    pad_frac = 0.22 if int(tracks["n_ath"][fx4_idx]) >= 2 else 0.30
    side = max(uw * (1.0 + 2.0 * pad_frac), uh * (1.0 + 2.0 * pad_frac))
    side = float(np.clip(side, 0.24 * fh, float(min(fw, fh))))
    side_i = max(64, round(side))

    cx1 = round(ucx - 0.5 * side_i)
    cy1 = round(ucy - 0.5 * side_i)
    cx1 = max(0, min(fw - side_i, cx1))
    cy1 = max(0, min(fh - side_i, cy1))
    cx2 = min(fw, cx1 + side_i)
    cy2 = min(fh, cy1 + side_i)

    crop = frame_bgr[cy1:cy2, cx1:cx2].copy()
    ch, cw = crop.shape[:2]

    # Ref-blind black masking inside the crop
    ref_in_crop = False
    ref_masked = False
    ref_iou = 0.0
    masked_px = 0

    # Look up referee box at fx4_idx (or within +/-2 frames = +/-0.33s if briefly dropped)
    r_idx = -1
    if bool(tracks["valid_ref"][fx4_idx]):
        r_idx = fx4_idx
    else:
        for delta in (1, -1, 2, -2):
            cand_i = fx4_idx + delta
            if 0 <= cand_i < len(tracks["valid_ref"]) and bool(tracks["valid_ref"][cand_i]):
                r_idx = cand_i
                break

    if r_idx >= 0:
        rb = tracks["ref_box"][r_idx].copy().astype(np.float64)
        rb[[0, 2]] *= sx
        rb[[1, 3]] *= sy
        rx1, ry1, rx2, ry2 = [float(v) for v in rb]
        rw = max(12.0, rx2 - rx1)
        rh = max(24.0, ry2 - ry1)

        ref_iou = _box_iou(rb, ru)

        # Build referee upper-body + raised-arm mask rect (head, shoulders, raised hands, flat palm)
        mx1 = rx1 - 0.18 * rw
        my1 = ry1 - 0.32 * rh
        mx2 = rx2 + 0.18 * rw
        # When clearly separate from athletes (IoU < 0.15), mask full referee body;
        # otherwise mask upper 72% (head, torso, arms, hands).
        my2 = ry2 if ref_iou < 0.15 else (ry1 + 0.72 * rh)

        # Check if referee mask intersects crop window
        ix1 = max(cx1, math.floor(mx1))
        iy1 = max(cy1, math.floor(my1))
        ix2 = min(cx2, math.ceil(mx2))
        iy2 = min(cy2, math.ceil(my2))

        if ix2 > ix1 and iy2 > iy1:
            ref_in_crop = True
            mask = np.zeros((ch, cw), dtype=np.uint8)

            if ref_iou < ref_iou_thr:
                # Mask referee upper body & raised arm zone
                mask[iy1 - cy1 : iy2 - cy1, ix1 - cx1 : ix2 - cx1] = 255

                # Also mask ref wrist/elbow keypoints (COCO indices 5..10) if available
                rkp = tracks["ref_kp"][r_idx]
                rsc = tracks["ref_sc"][r_idx]
                arm_rad = max(10, round(0.13 * rh))
                for ki in (5, 6, 7, 8, 9, 10):
                    if ki < len(rsc) and float(rsc[ki]) >= 0.22 and np.all(np.isfinite(rkp[ki])):
                        kx = round(float(rkp[ki, 0]) * sx) - cx1
                        ky = round(float(rkp[ki, 1]) * sy) - cy1
                        if -arm_rad <= kx < cw + arm_rad and -arm_rad <= ky < ch + arm_rad:
                            cv2.circle(mask, (kx, ky), arm_rad, 255, thickness=-1)

                # If referee slightly touches athlete box (0.15 <= IoU < 0.35), protect inner athlete core
                if ref_iou >= 0.15 and has_raw_ath:
                    aw = ru[2] - ru[0]
                    ah = ru[3] - ru[1]
                    px1 = max(0, round(ru[0] + 0.08 * aw) - cx1)
                    py1 = max(0, round(ru[1] + 0.08 * ah) - cy1)
                    px2 = min(cw, round(ru[2] - 0.08 * aw) - cx1)
                    py2 = min(ch, round(ru[3] - 0.08 * ah) - cy1)
                    if px2 > px1 and py2 > py1:
                        mask[py1:py2, px1:px2] = 0
            else:
                # Referee overlaps athletes heavily in perspective (standing directly behind):
                # still black-mask any raised referee upper body/arms strictly ABOVE the athletes!
                ath_top_y = round(ru[1] + 0.06 * max(20.0, ru[3] - ru[1]))
                top_iy2 = min(iy2, ath_top_y)
                if top_iy2 > iy1:
                    mask[iy1 - cy1 : top_iy2 - cy1, ix1 - cx1 : ix2 - cx1] = 255

            masked_px = int(np.count_nonzero(mask))
            if masked_px >= 100:
                crop[mask > 0] = 0
                ref_masked = True

    interp = cv2.INTER_AREA if min(ch, cw) >= crop_size else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (crop_size, crop_size), interpolation=interp)

    info = {
        "crop_xyxy": [cx1, cy1, cx2, cy2],
        "n_ath": int(tracks["n_ath"][fx4_idx]),
        "ref_in_crop": ref_in_crop,
        "ref_masked": ref_masked,
        "ref_iou": round(float(ref_iou), 3),
        "ref_masked_frac": round(float(masked_px) / float(max(1, ch * cw)), 4),
    }
    return resized, info


def _decode_frames_ffmpeg_pipe(
    src_input: str,
    *,
    fw: int,
    fh: int,
    target_ts: list[float],
    headers: str | None = None,
    pipe_fps_expr: str = "2/3",
    pipe_fps_val: float = 2.0 / 3.0,
    threads: int = 2,
    use_hwaccel: bool = True,
) -> dict[int, np.ndarray]:
    """Single-pass yuv420p ffmpeg pipe (Apple VideoToolbox hwaccel + noref) decoding target frames."""
    target_fidx: dict[int, list[int]] = {}
    for ti, ts in enumerate(target_ts):
        fi = max(0, round(ts * pipe_fps_val))
        target_fidx.setdefault(fi, []).append(ti)
    max_fi = max(target_fidx.keys()) if target_fidx else 0

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if headers:
        cmd.extend(
            [
                "-headers",
                headers,
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "2",
                "-rw_timeout",
                "30000000",
            ]
        )
    if use_hwaccel:
        cmd.extend(["-hwaccel", "videotoolbox", "-skip_frame", "noref"])
    else:
        cmd.extend(["-threads", str(threads), "-skip_frame", "noref"])
    cmd.extend(
        [
            "-i",
            src_input,
            "-an",
            "-vf",
            f"fps={pipe_fps_expr}:start_time=0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ]
    )

    y_frame_bytes = fw * fh * 3 // 2
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=max(y_frame_bytes * 2, 1 << 22),
    )
    assert proc.stdout is not None
    decoded: dict[int, np.ndarray] = {}
    fi = 0
    try:
        while fi <= max_fi:
            raw = proc.stdout.read(y_frame_bytes)
            if len(raw) < y_frame_bytes:
                break
            if fi in target_fidx:
                yuv = np.frombuffer(raw, dtype=np.uint8).reshape((fh * 3 // 2, fw))
                bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                for ti in target_fidx[fi]:
                    decoded[ti] = bgr
            fi += 1
    finally:
        with contextlib.suppress(OSError):
            proc.stdout.close()
        with contextlib.suppress(OSError):
            proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=5.0)
    return decoded


def extract_match_athlete_crops(
    match_id: str,
    masked_uri: str,
    gcs: GCSHelper,
    *,
    crop_size: int = 320,
    max_frames: int = 108,
    threads: int = 2,
) -> dict[str, Any]:
    """Extracts ref-blind athlete-pair crops for one match from its 100% masked GCS MP4."""
    assert_masked_uri(masked_uri)
    t0 = time.perf_counter()

    fx4_path = FX4_LOCAL_DIR / match_id / "features.npz"
    with np.load(fx4_path, allow_pickle=False) as fz:
        tracks = build_athlete_pair_tracks(fz)

    fh, fw = tracks["frame_hw"]
    target_ts = select_sample_timestamps(tracks, max_frames=max_frames)
    if not target_ts:
        raise RuntimeError(f"No sample timestamps generated for {match_id}")

    # Primary fast path: direct authenticated HTTPS VideoToolbox hwaccel pipe (zero temp disk MP4)
    decoded: dict[int, np.ndarray] = {}
    io_mode = "http_vt_pipe"
    url = gcs.https_url(masked_uri)
    for attempt in range(2):
        tok = gcs.token(force=(attempt > 0))
        decoded = _decode_frames_ffmpeg_pipe(
            url,
            fw=fw,
            fh=fh,
            target_ts=target_ts,
            headers=f"Authorization: Bearer {tok}\r\n",
            pipe_fps_expr="2/3",
            pipe_fps_val=2.0 / 3.0,
            threads=threads,
            use_hwaccel=(attempt == 0),
        )
        if len(decoded) >= max(5, int(0.85 * len(target_ts))):
            if attempt > 0:
                io_mode = "http_cpu_pipe"
            break

    # Safe fallback: stream masked MP4 to temp file, decode, and ALWAYS unlink in finally:
    if len(decoded) < max(5, int(0.85 * len(target_ts))):
        io_mode = "temp_mp4_fallback"
        tmp_dir = Path(tempfile.mkdtemp(prefix="s2_crop_"))
        tmp_mp4 = tmp_dir / "masked.mp4"
        try:
            gcs.download_to_file(masked_uri, tmp_mp4)
            decoded = _decode_frames_ffmpeg_pipe(
                str(tmp_mp4),
                fw=fw,
                fh=fh,
                target_ts=target_ts,
                headers=None,
                pipe_fps_expr="2/3",
                pipe_fps_val=2.0 / 3.0,
                threads=threads,
                use_hwaccel=False,
            )
        finally:
            with contextlib.suppress(OSError):
                if tmp_mp4.exists():
                    tmp_mp4.unlink()
            with contextlib.suppress(OSError):
                if tmp_dir.exists():
                    tmp_dir.rmdir()

    fx4_t = tracks["t"]
    crops: list[np.ndarray] = []
    frames_meta: list[dict[str, Any]] = []
    n_ref_in_crop = 0
    n_ref_masked = 0

    for ti, ts in enumerate(target_ts):
        bgr = decoded.get(ti)
        if bgr is None:
            continue
        fx4_idx = int(np.argmin(np.abs(fx4_t - ts)))
        crop_img, cinfo = crop_ref_blind_athlete_pair(
            bgr, tracks, fx4_idx, crop_size=crop_size
        )
        crops.append(crop_img)
        if cinfo["ref_in_crop"]:
            n_ref_in_crop += 1
        if cinfo["ref_masked"]:
            n_ref_masked += 1
        frames_meta.append(
            {
                "frame_idx": len(crops) - 1,
                "t_sec": round(float(ts), 2),
                "fx4_idx": fx4_idx,
                **cinfo,
            }
        )

    elapsed_sec = time.perf_counter() - t0
    n_ok = len(crops)
    return {
        "match_id": match_id,
        "duration_sec": round(float(fx4_t[-1]), 2),
        "frame_hw": [fh, fw],
        "crop_size": crop_size,
        "io_mode": io_mode,
        "extract_sec": round(elapsed_sec, 2),
        "n_requested": len(target_ts),
        "n_extracted": n_ok,
        "ref_in_crop_pct": round(100.0 * n_ref_in_crop / max(1, n_ok), 2),
        "ref_masked_pct": round(100.0 * n_ref_masked / max(1, n_ok), 2),
        "ref_masked_given_in_crop_pct": round(
            100.0 * n_ref_masked / max(1, n_ref_in_crop), 2
        ),
        "crops": crops,
        "frames_meta": frames_meta,
    }


def render_contact_sheet(
    crops: list[np.ndarray],
    frames_meta: list[dict[str, Any]],
    *,
    title: str,
    predictions: list[dict[str, Any]] | None = None,
    gold_moments: list[dict[str, Any]] | None = None,
    cols: int = 6,
    max_tiles: int = 24,
    tile_size: int = 240,
) -> np.ndarray:
    """Renders a visual QA contact sheet for Train-322 smoke inspection ONLY."""
    n = len(crops)
    if n == 0:
        raise ValueError("Empty crops list")
    if n > max_tiles:
        idxs = np.linspace(0, n - 1, max_tiles).round().astype(int).tolist()
    else:
        idxs = list(range(n))

    rows = math.ceil(len(idxs) / cols)
    gap = 8
    header_h = 44
    footer_h = 48
    cell_h = tile_size + footer_h
    w_tot = cols * tile_size + (cols + 1) * gap
    h_tot = header_h + rows * cell_h + (rows + 1) * gap

    canvas = np.full((h_tot, w_tot, 3), (14, 17, 23), dtype=np.uint8)
    cv2.putText(
        canvas,
        title,
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (244, 247, 252),
        1,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (0, header_h - 1), (w_tot, header_h - 1), (45, 55, 72), 1)

    for slot, idx in enumerate(idxs):
        r = slot // cols
        c = slot % cols
        x0 = gap + c * (tile_size + gap)
        y0 = header_h + gap + r * (cell_h + gap)
        tile = cv2.resize(crops[idx], (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        canvas[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile

        fm = frames_meta[idx]
        t_sec = float(fm["t_sec"])
        rm = "REF-MASK" if fm.get("ref_masked") else ("REF-IN" if fm.get("ref_in_crop") else "CLEAN")
        line1 = f"t={t_sec:.1f}s | {rm} | ath={fm.get('n_ath', 0)}"
        cv2.putText(
            canvas,
            line1,
            (x0 + 4, y0 + tile_size + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (180, 195, 215),
            1,
            cv2.LINE_AA,
        )

        line2 = ""
        col2 = (120, 220, 160)
        if predictions and idx < len(predictions):
            pr = predictions[idx]
            pos = str(pr.get("position_choice") or "?")
            conf = float(pr.get("position_confidence", 0.0))
            dom = str(pr.get("dominant_choice") or "?")
            dom_s = "DARK" if "dark" in dom else ("LIGHT" if "light" in dom else "EQ")
            line2 = f"{pos} ({conf:.2f}) [{dom_s}]"
        if gold_moments:
            near = [
                m
                for m in gold_moments
                if m.get("kind") == "points" and abs(float(m.get("t_sec", -999)) - t_sec) <= 8.0
            ]
            if near:
                pts_txt = ",".join(f"+{m['value']}{m['side']}" for m in near[:2])
                line2 = f"{line2} HUD:{pts_txt}".strip()
                col2 = (80, 200, 255)
        if line2:
            cv2.putText(
                canvas,
                line2[:34],
                (x0 + 4, y0 + tile_size + 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                col2,
                1,
                cv2.LINE_AA,
            )

    return canvas
