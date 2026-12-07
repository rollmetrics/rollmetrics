#!/usr/bin/env python3
"""Renders a synchronized referee + hand GIF for every labeling burst (pure CV, $0.00).

For each burst (same ids as label_hand_bursts.py), plays the window [t0 - 0.6s, t1 + 0.6s] at 10 fps:
  top:    referee crop (estimated from the logged referee center/height and the hand position)
  bottom: hand crop expanded to 2.8x the hand span (vs 1.7x in the training crops) for context
GIFs land in <crops>/gifs/<safe_burst_id>.gif, rendered in labeling-queue order.

Usage:
  .venv/bin/python scripts/render_burst_gifs.py --crops data/runtime/hand_crops/hand_harvest_v2 [--workers 6]

Cloud Run (see scripts/run_burst_render_cloud.sh): matches are split across tasks with --shard-index / --shard-count
(defaulting to CLOUD_RUN_TASK_INDEX / CLOUD_RUN_TASK_COUNT), and --upload-gcs copies each burst's _stack.mp4,
_side.mp4 and _track.json to a GCS prefix as soon as its match finishes. Bursts whose _track.json already exists
under that prefix are skipped, so a retried task resumes instead of starting over.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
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
import burst_tracker_v2 as BT
import label_hand_bursts as LB

DATASETS = [
    Path("knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"),
]
LB_LABELS = Path("knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl")
PAD_SEC, GIF_FPS, TILE = 0.6, 10.0, 240
HAND_SCALE = 2.8
VID_TILE, VID_GAP = 360, 6
VID_PRE, VID_POST = 1.0, 0.8  # seconds of context before / after the held arm (raise and drop)
_CLAHE = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(3, 3))  # gentle; strong CLAHE haloes small hands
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
    # Hand track: Issue #5 stack (YOLO26s-seg + BoT-SORT referee ID, RTMW-x-l 133-kp hand keypoints), harvest
    # samples fill held frames where RTMW misses
    s_t = np.array([c["t"] for c in in_b])
    samples = {int(np.clip(np.searchsorted(ts, c["t"]), 0, n - 1)): (c["hand_cx"], c["hand_cy"]) for c in in_b}
    tr = BT.track_burst(bgrs, (x0, y0, side), b["arm"], ref_h, samples, want_masks=isolate)
    if tr.get("hand_xy") is None:
        return False
    hand_xy = tr["hand_xy"]
    if tr["spans"]:
        hand_side = int(max(56, 2.6 * float(np.median(tr["spans"]))))
    masks = tr["masks"] if isolate else None
    oof = np.array([BT.frac_outside(x, y, hand_side, W, H) for x, y in hand_xy])
    held_mask = (ts >= b["t0"] - 0.01) & (ts <= b["t1"] + 0.01)
    flags = {"hand_out_of_frame": round(float((oof[held_mask] > 0.3).mean()) if held_mask.any() else 0.0, 3),
             "ref_track_cover": round(float(tr["ref_cover"]), 3), "hand_kp_frac": round(float(tr["kp_frac"]), 3),
             "models": BT.MODELS_USED, "t_first_sample": float(s_t[0])}
    # Pass 2: render (written to .tmp then renamed, so the label server never serves a half-written file)
    T, G = VID_TILE, VID_GAP
    p_stack, p_side = out_dir / f"{sid}_stack.mp4", out_dir / f"{sid}_side.mp4"
    t_stack, t_side = p_stack.with_suffix(".tmp.mp4"), p_side.with_suffix(".tmp.mp4")
    w_stack = _ffmpeg_writer(t_stack, T, 2 * T + G, nfps)
    w_side = _ffmpeg_writer(t_side, 2 * T + G, T, nfps)
    for i, t in enumerate(ts):
        raw = bgr = bgrs[i]
        hx, hy = hand_xy[i]
        if masks is not None:
            bgr = _isolate(bgr, masks[i], (x0, y0, side), (hx, hy), hand_side)
        ref_tile = cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (T, T), interpolation=cv2.INTER_AREA)
        # Hand tile always uses raw pixels: background dimming only applies to the referee tile, so a hand at the
        # edge of the person mask never turns grey and ghosty
        hand_tile = cv2.resize(BT.crop_pad(raw, hx, hy, hand_side), (T, T),
                               interpolation=cv2.INTER_CUBIC if hand_side < T else cv2.INTER_AREA)
        if masks is not None:
            lab = cv2.cvtColor(hand_tile, cv2.COLOR_BGR2LAB)
            lab[..., 0] = _CLAHE.apply(lab[..., 0])
            hand_tile = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        held = b["t0"] - 0.01 <= t <= b["t1"] + 0.01
        col = (60, 220, 90) if held else (110, 110, 110)
        cv2.rectangle(hand_tile, (0, 0), (T - 1, T - 1), col, 4)
        if oof[i] > 0.3:
            cv2.putText(hand_tile, "HAND LEAVES FRAME", (12, T - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(hand_tile, "HAND LEAVES FRAME", (12, T - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (11, 158, 245), 2, cv2.LINE_AA)
        rx, ry = int((hx - x0) * T / side), int((hy - y0) * T / side)
        cv2.circle(ref_tile, (rx, ry), max(8, int(0.5 * hand_side * T / side)), col, 2)
        w_stack.stdin.write(np.vstack([ref_tile, np.full((G, T, 3), 11, np.uint8), hand_tile]).tobytes())
        w_side.stdin.write(np.hstack([ref_tile, np.full((T, G, 3), 11, np.uint8), hand_tile]).tobytes())
    for w in (w_stack, w_side):
        w.stdin.close()
        w.wait()
    t_stack.replace(p_stack)
    t_side.replace(p_side)
    (out_dir / f"{sid}_track.json").write_text(json.dumps(flags))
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
                    if r.get("split") == "heldout":  # labeling clips are calibration-only
                        continue
                    out[r["match_id"]] = r.get("gcs_masked_uri") or r.get("gcs_video_uri")
    return out


def shard_matches(by_match: dict[str, list[dict[str, Any]]], index: int, count: int) -> set[str]:
    """Deterministic burst-balanced split of matches across shards (greedy largest-first bin packing)."""
    if count <= 1:
        return set(by_match)
    load = [0] * count
    mine: set[str] = set()
    for mid in sorted(by_match, key=lambda m: (-len(by_match[m]), m)):
        k = min(range(count), key=lambda i: (load[i], i))
        load[k] += len(by_match[mid])
        if k == index:
            mine.add(mid)
    return mine


def _gcs_done(prefix: str) -> set[str]:
    """Safe burst ids whose _track.json (written last) already sits under the GCS prefix."""
    r = subprocess.run(["gcloud", "storage", "ls", f"{prefix.rstrip('/')}/*_track.json"], check=False,
                       capture_output=True, text=True)
    return {Path(x.strip()).name[: -len("_track.json")] for x in r.stdout.splitlines() if x.strip().endswith("_track.json")}


def _upload(vid_dir: Path, bursts: list[dict[str, Any]], prefix: str) -> None:
    """Uploads each rendered burst's MP4s, then its _track.json, so a present track file means a complete burst."""
    dst = prefix.rstrip("/") + "/"
    mp4s, tracks = [], []
    for b in bursts:
        sid = safe_id(b["burst_id"])
        trio = [vid_dir / f"{sid}_stack.mp4", vid_dir / f"{sid}_side.mp4", vid_dir / f"{sid}_track.json"]
        if all(p.exists() for p in trio):
            mp4s += [str(p) for p in trio[:2]]
            tracks.append(str(trio[2]))
    for group in (mp4s, tracks):
        if group:
            subprocess.run(["gcloud", "storage", "cp", "--quiet", *group, dst], check=True, capture_output=True,
                           timeout=600)


def render_match(mid: str, uri: str, bursts: list[dict[str, Any]], crops: list[dict[str, Any]],
                 frames: list[dict[str, Any]], gif_dir: Path, cache_dir: Path, fmt: str = "mp4",
                 redo_before: float = 0.0, isolate: bool = True, video_dir: str = "", upload_gcs: str = "") -> int:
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
        made = 0
        for b in todo:
            try:
                ok = render_burst_videos(cap, nfps, W, H, b, crops, frames, vid_dir, isolate)
            except Exception as exc:  # noqa: BLE001
                print(f"[gif] burst error {b['burst_id']}: {exc}", flush=True)
                ok = False
            if ok:
                made += 1
            else:
                print(f"[gif] burst skipped {b['burst_id']}", flush=True)
        cap.release()
        if upload_gcs:
            _upload(vid_dir, todo, upload_gcs)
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
    ap.add_argument("--skip-labeled", action="store_true", help="Skip bursts already in the human labels file")
    ap.add_argument("--shard-index", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0")))
    ap.add_argument("--shard-count", type=int, default=int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1")))
    ap.add_argument("--upload-gcs", default="", help="gs:// prefix to upload each burst's 3 output files to")
    ap.add_argument("--limit", type=int, default=0, help="Render at most N bursts (smoke tests)")
    args = ap.parse_args()
    gif_dir = args.crops / "gifs"
    cache_dir = args.crops / "video_cache"
    gif_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)
    bursts = LB.build_bursts(args.crops, 7)
    if args.only:
        bursts = [b for b in bursts if b["burst_id"] == args.only]
    if args.skip_labeled and LB_LABELS.exists():
        done = {json.loads(x)["burst_id"] for x in LB_LABELS.read_text().splitlines() if x.strip()}
        bursts = [b for b in bursts if b["burst_id"] not in done]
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
    if args.limit:
        bursts = bursts[: args.limit]
    for b in bursts:  # keep labeling-queue order across matches
        if b["match_id"] not in by_match:
            order.append(b["match_id"])
        by_match[b["match_id"]].append(b)
    # Shard on the full burst list first: tasks start at different times (parallelism < tasks), so filtering by
    # what is already uploaded before sharding would give each task a different split and drop bursts.
    mine = shard_matches(by_match, args.shard_index, args.shard_count)
    order = [m for m in order if m in mine]
    if args.upload_gcs and args.redo_before <= 0:
        done_gcs = _gcs_done(args.upload_gcs)
        for m in order:
            by_match[m] = [b for b in by_match[m] if safe_id(b["burst_id"]) not in done_gcs]
        order = [m for m in order if by_match[m]]
    print(f"[gif] shard {args.shard_index}/{args.shard_count}: {len(order)} matches, "
          f"{sum(len(by_match[m]) for m in order)} bursts", flush=True)
    total = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(render_match, mid, uris[mid], by_match[mid], crops_by[mid], frames_by[mid], gif_dir, cache_dir,
                            args.format, args.redo_before, not args.no_isolate, args.video_dir, args.upload_gcs): mid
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
