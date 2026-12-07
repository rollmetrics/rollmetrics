#!/usr/bin/env python3
"""Renders a synchronized referee + hand GIF for every labeling burst (pure CV, $0.00).

For each burst (same ids as label_hand_bursts.py), plays the window [t0 - 0.6s, t1 + 0.6s] at 10 fps:
  top:    referee crop (estimated from the logged referee center/height and the hand position)
  bottom: hand crop expanded to 2.8x the hand span (vs 1.7x in the training crops) for context
GIFs land in <crops>/gifs/<safe_burst_id>.gif, rendered in labeling-queue order.

Usage:
  .venv/bin/python scripts/render_burst_gifs.py --crops data/runtime/hand_crops/hand_harvest_v2 [--workers 6]
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_hand_bursts as LB

DATASETS = [
    Path("knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"),
]
PAD_SEC, GIF_FPS, TILE = 0.6, 10.0, 240
HAND_SCALE = 2.8
VID_TILE, VID_GAP = 360, 6
VID_PRE, VID_POST = 1.0, 0.8  # seconds of context before / after the held arm (raise and drop)
POSE_EVERY = 3  # run body pose every 3rd native frame (10 Hz at 30 fps), interpolate between
_POSE: Any = None


def _pose_model() -> Any:
    global _POSE
    if _POSE is None:
        from ultralytics import YOLO
        _POSE = YOLO("yolo11n-pose.pt")
    return _POSE


def _pose_extend(bgrs: list[np.ndarray], track: np.ndarray, i_first: int, i_last: int, arm: str,
                 win: tuple[int, int, int], ref_h: float) -> None:
    """Fills track[] before i_first and after i_last with the referee's hand from COCO-17 pose (in place).

    Hand = wrist + 0.45 * (wrist - elbow), same fallback geometry as the harvester. Each step picks the person
    whose hand estimate is nearest the previous position (gate 0.6 x referee height); misses hold, then interp.
    """
    n = len(bgrs)
    wi, el = (9, 7) if arm == "left" else (10, 8)
    x0, y0, side = win
    gate = 0.6 * ref_h
    model = _pose_model()

    def hands_at(i: int) -> list[tuple[float, float]]:
        crop = bgrs[i][y0:y0 + side, x0:x0 + side]
        r = model.predict(crop, imgsz=320, verbose=False, device="cpu")[0]
        if r.keypoints is None or r.keypoints.conf is None:
            return []
        kp, cf = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()
        out = []
        for p, c in zip(kp, cf, strict=False):
            if c[wi] < 0.25:
                continue
            hx, hy = p[wi] + (0.45 * (p[wi] - p[el]) if c[el] >= 0.25 else 0.0)
            out.append((float(hx) + x0, float(hy) + y0))
        return out

    for start, step, stop in ((i_first, -1, -1), (i_last, 1, n)):
        cur = tuple(track[start])
        known = {start: cur}
        for i in range(start + step * POSE_EVERY, stop, step * POSE_EVERY):
            cands = hands_at(i)
            if cands:
                best = min(cands, key=lambda h: np.hypot(h[0] - cur[0], h[1] - cur[1]))
                if np.hypot(best[0] - cur[0], best[1] - cur[1]) <= gate:
                    cur = best
            known[i] = cur
        ks = sorted(known)
        idx = range(start, stop, step)
        for j in idx:
            track[j, 0] = np.interp(j, ks, [known[k][0] for k in ks])
            track[j, 1] = np.interp(j, ks, [known[k][1] for k in ks])


SEG_EVERY = 2  # person segmentation every 2nd frame (15 Hz); nearest mask in between
_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
_SEG: Any = None


def _seg_model() -> Any:
    global _SEG
    if _SEG is None:
        from ultralytics import YOLO
        _SEG = YOLO("yolo11n-seg.pt")
    return _SEG


def _referee_masks(bgrs: list[np.ndarray], hand_xy: np.ndarray, win: tuple[int, int, int],
                   ref_h: float) -> list[np.ndarray | None]:
    """Soft referee masks (window coords, float32 0..1) from YOLO person segmentation.

    Picks the person instance that contains (or is nearest to) the tracked hand, then dilates and feathers it so a
    fast-moving hand is never cut off. Frames between segmentation passes reuse the nearest mask.
    """
    x0, y0, side = win
    model = _seg_model()
    n = len(bgrs)
    keyed: dict[int, np.ndarray | None] = {}
    dil = max(3, int(0.035 * ref_h))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1))
    for i in range(0, n, SEG_EVERY):
        crop = bgrs[i][y0:y0 + side, x0:x0 + side]
        r = model.predict(crop, imgsz=416, classes=[0], retina_masks=True, verbose=False, device="cpu")[0]
        if r.masks is None or not len(r.masks):
            keyed[i] = None
            continue
        ms = r.masks.data.cpu().numpy() > 0.5  # (k, side, side)
        hx, hy = int(hand_xy[i, 0] - x0), int(hand_xy[i, 1] - y0)
        best, best_d = None, 1e9
        for m in ms:
            ys, xs = np.nonzero(m)
            if not len(xs):
                continue
            d = float(np.min(np.hypot(xs - hx, ys - hy)))
            if d < best_d:
                best, best_d = m, d
        if best is None or best_d > 0.5 * ref_h:
            keyed[i] = None
            continue
        m = cv2.dilate(best.astype(np.uint8) * 255, kern)
        keyed[i] = cv2.GaussianBlur(m, (0, 0), dil).astype(np.float32) / 255.0
    ks = sorted(keyed)
    return [keyed[min(ks, key=lambda k: abs(k - i))] for i in range(n)]


def _isolate(bgr: np.ndarray, mask: np.ndarray | None, win: tuple[int, int, int], hand: tuple[float, float],
             hand_side: int) -> np.ndarray:
    """Keeps the referee (and a soft disk around the tracked hand) in colour; dims and greys the background."""
    if mask is None:
        return bgr
    x0, y0, side = win
    H, W = bgr.shape[:2]
    r = max(6, int(0.22 * hand_side))
    hx, hy = int(hand[0]), int(hand[1])
    # Only the union of the referee window and the hand box is ever shown, so blend just that region
    ux0, uy0 = max(0, min(x0, hx - hand_side)), max(0, min(y0, hy - hand_side))
    ux1, uy1 = min(W, max(x0 + side, hx + hand_side)), min(H, max(y0 + side, hy + hand_side))
    full = np.zeros((uy1 - uy0, ux1 - ux0), np.float32)
    full[y0 - uy0:y0 - uy0 + side, x0 - ux0:x0 - ux0 + side] = mask
    disk = np.zeros_like(full, dtype=np.uint8)
    cv2.circle(disk, (hx - ux0, hy - uy0), r, 255, -1)
    disk_f = cv2.GaussianBlur(disk, (0, 0), max(2, hand_side // 10)).astype(np.float32) / 255.0
    a = np.maximum(full, disk_f)[..., None]
    reg = bgr[uy0:uy1, ux0:ux1]
    gray = cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)
    bg = 0.30 * cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32) + 10.0
    out = bgr.copy()
    out[uy0:uy1, ux0:ux1] = (a * reg.astype(np.float32) + (1.0 - a) * bg).astype(np.uint8)
    return out


def _ffmpeg_writer(path: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
         "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(path)],
        stdin=subprocess.PIPE,
    )


def render_burst_videos(cap: Any, nfps: float, W: int, H: int, b: dict[str, Any], crops: list[dict[str, Any]],
                        frames: list[dict[str, Any]], out_dir: Path, isolate: bool = True) -> bool:
    """Native-fps (30 fps) smooth referee + hand MP4s: <id>_stack.mp4 (phone) and <id>_side.mp4 (desktop)."""
    sid = safe_id(b["burst_id"])
    in_b = sorted((c for c in crops if c["arm"] == b["arm"] and b["t0"] - 0.01 <= c["t"] <= b["t1"] + 0.01),
                  key=lambda c: c["t"])
    if not in_b:
        return False
    t_start, t_end = max(0.0, b["t0"] - VID_PRE), b["t1"] + VID_POST
    f0, f1 = round(t_start * nfps), round(t_end * nfps)
    ts = np.arange(f0, f1 + 1) / nfps
    span_px = float(np.median([c["span_px"] for c in in_b]))
    crop_px = float(np.median([c.get("crop_px", 40) for c in in_b]))
    hand_side = int(max(56, HAND_SCALE * max(span_px, 0.45 * crop_px / 1.7)))
    # Fixed referee window for the whole clip (stable framing, no per-frame jitter)
    ref_h = float(np.median([c["ref_h_frac"] for c in in_b])) * H
    near_fr = [f for f in frames if t_start - 0.5 <= f["t"] <= t_end + 0.5]
    hx_med = float(np.median([c["hand_cx"] for c in in_b]))
    hy_med = float(np.median([c["hand_cy"] for c in in_b]))
    ref_cx = float(np.median([f["ref_cx"] for f in near_fr])) * W if near_fr else hx_med
    side = int(min(max(160, 1.35 * ref_h), H, W))
    x0 = int(np.clip(0.5 * (ref_cx + hx_med) - side / 2, 0, W - side))
    y0 = int(np.clip(hy_med + 0.42 * ref_h - side / 2, 0, H - side))
    # Pass 1: buffer the clip (BGR + half-res gray for flow)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    bgrs: list[np.ndarray] = []
    for _ in ts:
        ok, bgr = cap.read()
        if not ok:
            break
        bgrs.append(bgr)
    n = len(bgrs)
    if n < 5:
        return False
    ts = ts[:n]
    # Hand track: pose samples inside the held window (linear interp), optical flow outside it (arm raise / drop)
    s_t = np.array([c["t"] for c in in_b])
    i_first = int(np.clip(np.searchsorted(ts, s_t[0]), 0, n - 1))
    i_last = int(np.clip(np.searchsorted(ts, s_t[-1]), 0, n - 1))
    track = np.full((n, 2), np.nan)
    seg = slice(i_first, i_last + 1)
    track[seg, 0] = np.interp(ts[seg], s_t, [c["hand_cx"] for c in in_b])
    track[seg, 1] = np.interp(ts[seg], s_t, [c["hand_cy"] for c in in_b])
    # Outside the held window: sparse body pose on the fixed referee window (wrist + elbow -> hand), nearest-arm chain
    _pose_extend(bgrs, track, i_first, i_last, b["arm"], (x0, y0, side), ref_h)
    k = 5
    hand_xy = np.stack([np.convolve(np.pad(track[:, j], k // 2, mode="edge"), np.ones(k) / k, mode="valid") for j in (0, 1)], 1)
    masks = _referee_masks(bgrs, hand_xy, (x0, y0, side), ref_h) if isolate else None
    # Pass 2: render (written to .tmp then renamed, so the label server never serves a half-written file)
    T, G = VID_TILE, VID_GAP
    p_stack, p_side = out_dir / f"{sid}_stack.mp4", out_dir / f"{sid}_side.mp4"
    t_stack, t_side = p_stack.with_suffix(".tmp.mp4"), p_side.with_suffix(".tmp.mp4")
    w_stack = _ffmpeg_writer(t_stack, T, 2 * T + G, nfps)
    w_side = _ffmpeg_writer(t_side, 2 * T + G, T, nfps)
    for i, t in enumerate(ts):
        bgr = bgrs[i]
        hx, hy = hand_xy[i]
        if masks is not None:
            bgr = _isolate(bgr, masks[i], (x0, y0, side), (hx, hy), hand_side)
        ref_tile = cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (T, T), interpolation=cv2.INTER_AREA)
        hx0 = int(np.clip(hx - hand_side / 2, 0, W - hand_side))
        hy0 = int(np.clip(hy - hand_side / 2, 0, H - hand_side))
        hand_tile = cv2.resize(bgr[hy0:hy0 + hand_side, hx0:hx0 + hand_side], (T, T),
                               interpolation=cv2.INTER_CUBIC if hand_side < T else cv2.INTER_AREA)
        if masks is not None:
            lab = cv2.cvtColor(hand_tile, cv2.COLOR_BGR2LAB)
            lab[..., 0] = _CLAHE.apply(lab[..., 0])
            hand_tile = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        held = b["t0"] - 0.01 <= t <= b["t1"] + 0.01
        col = (60, 220, 90) if held else (110, 110, 110)
        cv2.rectangle(hand_tile, (0, 0), (T - 1, T - 1), col, 4)
        rx, ry = int((hx - x0) * T / side), int((hy - y0) * T / side)
        cv2.circle(ref_tile, (rx, ry), max(8, int(0.5 * hand_side * T / side)), col, 2)
        w_stack.stdin.write(np.vstack([ref_tile, np.full((G, T, 3), 11, np.uint8), hand_tile]).tobytes())
        w_side.stdin.write(np.hstack([ref_tile, np.full((T, G, 3), 11, np.uint8), hand_tile]).tobytes())
    for w in (w_stack, w_side):
        w.stdin.close()
        w.wait()
    t_stack.replace(p_stack)
    t_side.replace(p_side)
    return True


def safe_id(burst_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", burst_id)


def _video_uri_map(extra: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    paths = [*DATASETS, *([extra] if extra else [])]
    for p in paths:
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[r["match_id"]] = r.get("gcs_masked_uri") or r.get("gcs_video_uri")
    return out


def render_match(mid: str, uri: str, bursts: list[dict[str, Any]], crops: list[dict[str, Any]],
                 frames: list[dict[str, Any]], gif_dir: Path, cache_dir: Path, fmt: str = "mp4",
                 redo_before: float = 0.0, isolate: bool = True, video_dir: str = "") -> int:
    vid_dir = Path(video_dir) if video_dir else gif_dir.parent / "videos"
    vid_dir.mkdir(exist_ok=True)
    if fmt == "mp4":
        def _need(b: dict[str, Any]) -> bool:
            p = vid_dir / f"{safe_id(b['burst_id'])}_side.mp4"
            return not p.exists() or p.stat().st_mtime < redo_before
        todo = [b for b in bursts if _need(b)]
    else:
        todo = [b for b in bursts if not (gif_dir / f"{safe_id(b['burst_id'])}.gif").exists()]
    if not todo:
        return 0
    mp4 = cache_dir / f"{mid}.mp4"
    if not mp4.exists():
        subprocess.run(["gcloud", "storage", "cp", uri, str(mp4)], check=True, capture_output=True, timeout=900)
    cap = cv2.VideoCapture(str(mp4))
    nfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fmt == "mp4":
        made = sum(1 for b in todo if render_burst_videos(cap, nfps, W, H, b, crops, frames, vid_dir, isolate))
        cap.release()
        return made
    f_ts = [f["t"] for f in frames]
    made = 0
    for b in todo:
        arm_crops = sorted((c for c in crops if c["arm"] == b["arm"] and b["t0"] - 0.01 <= c["t"] <= b["t1"] + 0.01), key=lambda c: c["t"])
        if not arm_crops:
            continue
        c_ts = [c["t"] for c in arm_crops]

        def _nearest(ts: list[float], items: list[dict[str, Any]], t: float) -> dict[str, Any]:
            i = bisect.bisect_left(ts, t)
            cand = [items[j] for j in (i - 1, i) if 0 <= j < len(items)]
            return min(cand, key=lambda it: abs(it["t"] - t))

        span_px = float(np.median([c["span_px"] for c in arm_crops]))
        crop_px = float(np.median([c.get("crop_px", 40) for c in arm_crops]))
        hand_side = int(max(48, HAND_SCALE * max(span_px, 0.45 * crop_px / 1.7)))
        tiles: list[Image.Image] = []
        t = max(0.0, b["t0"] - PAD_SEC)
        t_end = b["t1"] + PAD_SEC
        while t <= t_end:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * nfps))
            ok, bgr = cap.read()
            if not ok:
                break
            hc = _nearest(c_ts, arm_crops, t)
            hx, hy = hc["hand_cx"], hc["hand_cy"]
            fr = _nearest(f_ts, frames, t) if frames else None
            ref_h = (fr["ref_h_frac"] if fr else hc["ref_h_frac"]) * H
            ref_cx = fr["ref_cx"] * W if (fr and abs(fr["t"] - t) < 1.0) else hx
            side = int(max(120, 1.30 * ref_h))
            cy = min(hy + 0.42 * ref_h, H - side / 2)
            x0 = int(np.clip(0.5 * (ref_cx + hx) - side / 2, 0, max(0, W - side)))
            y0 = int(np.clip(cy - side / 2, 0, max(0, H - side)))
            ref_tile = cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (TILE, TILE), interpolation=cv2.INTER_AREA)
            hx0 = int(np.clip(hx - hand_side / 2, 0, max(0, W - hand_side)))
            hy0 = int(np.clip(hy - hand_side / 2, 0, max(0, H - hand_side)))
            hand = bgr[hy0:hy0 + hand_side, hx0:hx0 + hand_side]
            hand_tile = cv2.resize(hand, (TILE, TILE), interpolation=cv2.INTER_CUBIC if hand_side < TILE else cv2.INTER_AREA)
            in_burst = b["t0"] - 0.01 <= t <= b["t1"] + 0.01
            col = (60, 220, 90) if in_burst else (90, 90, 90)
            cv2.rectangle(hand_tile, (0, 0), (TILE - 1, TILE - 1), col, 3)
            rx, ry = int((hx - x0) * TILE / side), int((hy - y0) * TILE / side)
            cv2.circle(ref_tile, (rx, ry), max(6, int(0.5 * hand_side * TILE / side)), col, 2)
            stacked = np.vstack([ref_tile, np.full((6, TILE, 3), 11, np.uint8), hand_tile])
            tiles.append(Image.fromarray(cv2.cvtColor(stacked, cv2.COLOR_BGR2RGB)))
            t += 1.0 / GIF_FPS
        if len(tiles) >= 3:
            tiles[0].save(gif_dir / f"{safe_id(b['burst_id'])}.gif", save_all=True, append_images=tiles[1:],
                          duration=int(1000 / GIF_FPS), loop=0, optimize=True)
            made += 1
    cap.release()
    return made


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=None, help="Extra dataset jsonl with gcs uris (e.g. venue scan)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--keep-videos", action="store_true")
    ap.add_argument("--format", choices=["mp4", "gif"], default="mp4")
    ap.add_argument("--redo-before", type=float, default=0.0, help="Re-render MP4s older than this unix time")
    ap.add_argument("--no-isolate", action="store_true", help="Skip referee/background separation")
    ap.add_argument("--video-dir", default="", help="Override output dir for MP4s (default <crops>/videos)")
    ap.add_argument("--only", default="", help="Render a single burst id (debug)")
    args = ap.parse_args()
    gif_dir = args.crops / "gifs"
    cache_dir = args.crops / "video_cache"
    gif_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)
    bursts = LB.build_bursts(args.crops, 7)
    if args.only:
        bursts = [b for b in bursts if b["burst_id"] == args.only]
    meta = [json.loads(x) for x in (args.crops / "crops_meta.jsonl").read_text().splitlines() if x.strip()]
    crops_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    frames_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in meta:
        (frames_by if m.get("kind") == "frame" else crops_by)[m["match_id"]].append(m)
    for v in frames_by.values():
        v.sort(key=lambda f: f["t"])
    uris = _video_uri_map(args.dataset)
    order: list[str] = []
    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bursts:  # keep labeling-queue order across matches
        if b["match_id"] not in by_match:
            order.append(b["match_id"])
        by_match[b["match_id"]].append(b)
    total = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(render_match, mid, uris[mid], by_match[mid], crops_by[mid], frames_by[mid], gif_dir, cache_dir,
                            args.format, args.redo_before, not args.no_isolate, args.video_dir): mid
                for mid in order if mid in uris}
        for i, fut in enumerate(as_completed(futs), 1):
            mid = futs[fut]
            try:
                total += fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[gif] {mid} failed: {exc}", flush=True)
            if not args.keep_videos:
                (cache_dir / f"{mid}.mp4").unlink(missing_ok=True)
            if i % 10 == 0:
                print(f"[gif] {i}/{len(futs)} matches, {total} gifs", flush=True)
    print(f"[gif] done: {total} gifs -> {gif_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
