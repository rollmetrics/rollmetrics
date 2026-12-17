#!/usr/bin/env python3
"""Dual-crop 3-frame burst strip builder for Step 6B (gemini-decision-2).

Builds crisp, 100% masked 3-frame side-by-side dual-crop strips:
  - Top row: 3 glare-recovered 336x336 hand crops [START | PEAK | END]
  - Bottom row: 3 glare-recovered 224x224 referee torso/armband crops centered
    underneath each hand crop (preserving strict 1:1 aspect ratio, zero distortion).
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HAND_SIZE = 336
TORSO_SIZE = 224
GAP = 6
HEADER_H = 30
SUBHEADER_H = 20
BG_COLOR = (14, 16, 20)
DIVIDER_COLOR = (55, 62, 74)
TEXT_COLOR = (242, 245, 250)
MUTED_TEXT = (176, 184, 198)


def load_gemini_api_key(repo_root: Path) -> str:
    """Loads GEMINI_API_KEY from env or repo .env without ever logging it."""
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ROLLMETRICS_GEMINI_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    for env_path in (repo_root / ".env", repo_root / "backend" / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ROLLMETRICS_GEMINI_API_KEY"):
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    raise RuntimeError("GEMINI_API_KEY not found in environment or .env")


def decode_jpeg_bytes(raw: bytes, target_size: int) -> np.ndarray | None:
    if not raw:
        return None
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    if img.shape[0] != target_size or img.shape[1] != target_size:
        interp = cv2.INTER_CUBIC if min(img.shape[:2]) < target_size else cv2.INTER_AREA
        img = cv2.resize(img, (target_size, target_size), interpolation=interp)
    return img


def pick_three_indices(n: int, scores: np.ndarray | None = None) -> tuple[int, int, int]:
    """Selects (start_idx, peak_idx, end_idx) from a chronological burst of length n."""
    if n <= 0:
        raise ValueError("Cannot pick frames from empty burst")
    if n == 1:
        return (0, 0, 0)
    if n == 2:
        return (0, 1, 1)
    if n == 3:
        return (0, 1, 2)

    i_start = 0 if n <= 7 else max(0, round(0.10 * (n - 1)))
    i_end = n - 1 if n <= 7 else min(n - 1, round(0.90 * (n - 1)))
    if i_end <= i_start + 1:
        i_start, i_end = 0, n - 1

    if scores is not None and len(scores) == n:
        mid_lo = i_start + 1
        mid_hi = i_end
        if mid_hi > mid_lo:
            sub = np.asarray(scores[mid_lo:mid_hi], dtype=np.float64)
            if np.any(np.isfinite(sub)):
                best_rel = int(np.nanargmax(sub))
                i_peak = mid_lo + best_rel
                return (i_start, i_peak, i_end)
    i_peak = (i_start + i_end) // 2
    return (i_start, i_peak, i_end)


def compose_dual_crop_strip(
    hand_imgs: list[np.ndarray],
    torso_imgs: list[np.ndarray | None] | None = None,
    *,
    header_text: str = "START  |  PEAK  |  END",
    frame_labels: tuple[str, str, str] = ("START", "PEAK", "END"),
    hand_size: int = HAND_SIZE,
    torso_size: int = TORSO_SIZE,
) -> np.ndarray:
    """Renders a 3-frame side-by-side dual-crop strip with 1:1 aspect ratio."""
    assert len(hand_imgs) == 3
    has_torso = torso_imgs is not None and any(im is not None for im in torso_imgs)

    col_w = hand_size
    total_w = 3 * col_w + 4 * GAP
    top_y = HEADER_H + SUBHEADER_H
    hand_h = hand_size
    if has_torso:
        torso_hdr_y = top_y + hand_h + GAP
        torso_y = torso_hdr_y + SUBHEADER_H
        total_h = torso_y + torso_size + GAP
    else:
        torso_hdr_y = 0
        torso_y = 0
        total_h = top_y + hand_h + GAP

    canvas = np.full((total_h, total_w, 3), BG_COLOR, dtype=np.uint8)

    # Top header banner
    cv2.putText(
        canvas,
        header_text,
        (GAP + 4, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (0, HEADER_H - 1), (total_w, HEADER_H - 1), DIVIDER_COLOR, 1)

    # Column labels & 336x336 hand crops
    for idx in range(3):
        x0 = GAP + idx * (col_w + GAP)
        lbl = f"HAND: {frame_labels[idx]}"
        cv2.putText(
            canvas,
            lbl,
            (x0 + 4, HEADER_H + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            MUTED_TEXT,
            1,
            cv2.LINE_AA,
        )
        im_h = hand_imgs[idx]
        if im_h.shape[0] != hand_size or im_h.shape[1] != hand_size:
            interp = cv2.INTER_CUBIC if min(im_h.shape[:2]) < hand_size else cv2.INTER_AREA
            im_h = cv2.resize(im_h, (hand_size, hand_size), interpolation=interp)
        canvas[top_y : top_y + hand_size, x0 : x0 + hand_size] = im_h

    if has_torso and torso_imgs is not None:
        cv2.line(canvas, (0, torso_hdr_y - 2), (total_w, torso_hdr_y - 2), DIVIDER_COLOR, 1)
        pad_x = (col_w - torso_size) // 2
        for idx in range(3):
            x0 = GAP + idx * (col_w + GAP)
            lbl = f"TORSO/ARMBAND: {frame_labels[idx]}"
            cv2.putText(
                canvas,
                lbl,
                (x0 + 4, torso_hdr_y + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                MUTED_TEXT,
                1,
                cv2.LINE_AA,
            )
            im_t = torso_imgs[idx]
            if im_t is not None:
                if im_t.shape[0] != torso_size or im_t.shape[1] != torso_size:
                    interp = cv2.INTER_CUBIC if min(im_t.shape[:2]) < torso_size else cv2.INTER_AREA
                    im_t = cv2.resize(im_t, (torso_size, torso_size), interpolation=interp)
                tx0 = x0 + pad_x
                canvas[torso_y : torso_y + torso_size, tx0 : tx0 + torso_size] = im_t

    return canvas


def encode_strip_jpeg(strip_bgr: np.ndarray, quality: int = 88) -> tuple[bytes, str]:
    ok, enc = cv2.imencode(".jpg", strip_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG strip")
    raw = enc.tobytes()
    return raw, base64.b64encode(raw).decode("ascii")


def build_strip_from_dual_dataset(
    npz_obj: Any,
    rec: dict[str, Any],
    *,
    header_override: str | None = None,
) -> tuple[np.ndarray, bool]:
    """Builds a 3-frame dual-crop strip for one burst in dataset_v4_train322_dual / dev_val_cold_dual_eval."""
    hb, ho = npz_obj["hand_blob"], npz_obj["hand_offsets"]
    tb, to = npz_obj["torso_blob"], npz_obj["torso_offsets"]

    f0, f1 = int(rec["fx4_slice"][0]), int(rec["fx4_slice"][1])
    s0, s1 = int(rec["std_slice"][0]), int(rec["std_slice"][1])
    use_fx4 = (f1 > f0) and bool(rec.get("has_torso_fx4", False))
    if use_fx4:
        h0, h1 = f0, f1
        t0, t1 = int(rec["fx4_torso_slice"][0]), int(rec["fx4_torso_slice"][1])
        has_torso = bool(rec.get("has_torso_fx4", False)) and (t1 - t0 == h1 - h0)
    else:
        h0, h1 = s0, s1
        t0, t1 = int(rec["std_torso_slice"][0]), int(rec["std_torso_slice"][1])
        has_torso = bool(rec.get("has_torso_std", False)) and (t1 - t0 == h1 - h0)

    n = h1 - h0
    if n <= 0:
        raise ValueError(f"Empty slice for burst {rec.get('burst_id')}")

    i0, i1, i2 = pick_three_indices(n)
    hands: list[np.ndarray] = []
    torsos: list[np.ndarray | None] = []
    for k in (i0, i1, i2):
        raw_h = hb[int(ho[h0 + k]) : int(ho[h0 + k + 1])].tobytes()
        im_h = decode_jpeg_bytes(raw_h, HAND_SIZE)
        if im_h is None:
            im_h = np.zeros((HAND_SIZE, HAND_SIZE, 3), dtype=np.uint8)
        hands.append(im_h)
        if has_torso:
            raw_t = tb[int(to[t0 + k]) : int(to[t0 + k + 1])].tobytes()
            im_t = decode_jpeg_bytes(raw_t, TORSO_SIZE)
            torsos.append(im_t)
        else:
            torsos.append(None)

    arm_str = str(rec.get("arm") or "unknown").upper()
    dur = max(0.0, float(rec.get("t1", 0.0)) - float(rec.get("t0", 0.0)))
    header = header_override or (
        f"REFEREE RAISED {arm_str} ARM ({dur:.1f}s) | 3-FRAME BURST [START | PEAK | END]"
    )
    strip = compose_dual_crop_strip(
        hands,
        torsos if has_torso else None,
        header_text=header,
    )
    return strip, has_torso


def build_episode_strip_from_crops_npz(
    crops_bytes_or_npz: bytes | Any,
    feat_arrays: dict[str, np.ndarray],
    *,
    strip_idx: int,
    t0: float,
    t1: float,
    arm: str,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Extracts a 3-frame dual-crop strip for one candidate episode from fx4_raw_409/<mid>/crops.npz."""
    arm_i = 1 if str(arm).lower() == "right" else 0
    if isinstance(crops_bytes_or_npz, (bytes, bytearray)):
        zc_ctx = np.load(io.BytesIO(crops_bytes_or_npz), allow_pickle=False)
        close_after = True
    else:
        zc_ctx = crops_bytes_or_npz
        close_after = False

    try:
        # Prefer dense 15fps (dr_*) frames inside [t0 - 0.15, t1 + 0.15], fall back to 6fps (r_*)
        dr_t = zc_ctx["dr_t"]
        dr_arm = zc_ctx["dr_arm"]
        dr_ok = zc_ctx["dr_tile_ok"].astype(bool)
        dr_mask = dr_ok & (dr_arm == arm_i) & (dr_t >= t0 - 0.15) & (dr_t <= t1 + 0.15)
        dr_idxs = np.where(dr_mask)[0]

        r_t = zc_ctx["r_t"]
        r_arm = zc_ctx["r_arm"]
        r_ok = zc_ctx["r_tile_ok"].astype(bool)
        r_mask = r_ok & (r_arm == arm_i) & (r_t >= t0 - 0.15) & (r_t <= t1 + 0.15)
        r_idxs = np.where(r_mask)[0]

        use_dr = len(dr_idxs) >= 3 or (len(dr_idxs) >= len(r_idxs) and len(dr_idxs) > 0)
        if use_dr:
            sel = dr_idxs[np.argsort(dr_t[dr_idxs])]
            ts_arr = dr_t[sel]
            h_off, h_buf = zc_ctx["dr_hand336_off"], zc_ctx["dr_hand336_jpeg"]
            t_off, t_buf = zc_ctx["dr_torso224_off"], zc_ctx["dr_torso224_jpeg"]
            # Score frames using Hand Student v4 attention + points prob for peak frame selection
            scores = None
            dr_ps = feat_arrays.get("dr_ps")
            dr_att = feat_arrays.get("dr_attn_logit")
            if dr_ps is not None and len(dr_ps) == len(dr_t):
                p_pts = np.nan_to_num(dr_ps[sel, 0], nan=0.0)
                if dr_att is not None and len(dr_att) == len(dr_t):
                    att = np.nan_to_num(dr_att[sel], nan=0.0)
                    att_sig = 1.0 / (1.0 + np.exp(-np.clip(att, -10.0, 10.0)))
                    scores = 0.65 * p_pts + 0.35 * att_sig
                else:
                    scores = p_pts
            source_stream = "dr15"
        elif len(r_idxs) > 0:
            sel = r_idxs[np.argsort(r_t[r_idxs])]
            ts_arr = r_t[sel]
            h_off, h_buf = zc_ctx["r_hand336_off"], zc_ctx["r_hand336_jpeg"]
            t_off, t_buf = zc_ctx["r_torso224_off"], zc_ctx["r_torso224_jpeg"]
            scores = None
            r_ps = feat_arrays.get("r_ps")
            r_att = feat_arrays.get("r_attn_logit")
            if r_ps is not None and len(r_ps) == len(r_t):
                p_pts = np.nan_to_num(r_ps[sel, 0], nan=0.0)
                if r_att is not None and len(r_att) == len(r_t):
                    att = np.nan_to_num(r_att[sel], nan=0.0)
                    att_sig = 1.0 / (1.0 + np.exp(-np.clip(att, -10.0, 10.0)))
                    scores = 0.65 * p_pts + 0.35 * att_sig
                else:
                    scores = p_pts
            source_stream = "r6"
        else:
            return None, {"n_avail": 0, "source": "none"}

        # Filter out indices whose hand jpeg is empty
        valid_pos = [
            pos
            for pos, orig_idx in enumerate(sel)
            if int(h_off[orig_idx + 1]) > int(h_off[orig_idx])
        ]
        if not valid_pos:
            return None, {"n_avail": 0, "source": source_stream}

        sel_v = sel[valid_pos]
        ts_v = ts_arr[valid_pos]
        sc_v = scores[valid_pos] if scores is not None else None
        i0, i1, i2 = pick_three_indices(len(sel_v), scores=sc_v)

        hands: list[np.ndarray] = []
        torsos: list[np.ndarray | None] = []
        chosen_ts: list[float] = []
        for pos in (i0, i1, i2):
            oi = int(sel_v[pos])
            chosen_ts.append(round(float(ts_v[pos]), 2))
            hb = h_buf[int(h_off[oi]) : int(h_off[oi + 1])].tobytes()
            im_h = decode_jpeg_bytes(hb, HAND_SIZE)
            if im_h is None:
                im_h = np.zeros((HAND_SIZE, HAND_SIZE, 3), dtype=np.uint8)
            hands.append(im_h)
            tb = t_buf[int(t_off[oi]) : int(t_off[oi + 1])].tobytes()
            im_t = decode_jpeg_bytes(tb, TORSO_SIZE) if tb else None
            torsos.append(im_t)

        dur = max(0.0, float(t1) - float(t0))
        header = (
            f"STRIP #{strip_idx} | t={t0:.1f}s-{t1:.1f}s ({dur:.1f}s) | "
            f"{str(arm).upper()} ARM"
        )
        flbls = (
            f"START {chosen_ts[0]:.1f}s",
            f"PEAK {chosen_ts[1]:.1f}s",
            f"END {chosen_ts[2]:.1f}s",
        )
        strip = compose_dual_crop_strip(
            hands,
            torsos,
            header_text=header,
            frame_labels=flbls,
        )
        return strip, {
            "n_avail": len(sel_v),
            "source": source_stream,
            "chosen_ts": chosen_ts,
            "has_torso": any(im is not None for im in torsos),
        }
    finally:
        if close_after:
            zc_ctx.close()
