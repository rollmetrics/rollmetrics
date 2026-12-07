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
import label_hand_bursts as LB  # noqa: E402

DATASETS = [
    Path("knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"),
]
PAD_SEC, GIF_FPS, TILE = 0.6, 10.0, 240
HAND_SCALE = 2.8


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
                 frames: list[dict[str, Any]], gif_dir: Path, cache_dir: Path) -> int:
    todo = [b for b in bursts if not (gif_dir / f"{safe_id(b['burst_id'])}.gif").exists()]
    if not todo:
        return 0
    mp4 = cache_dir / f"{mid}.mp4"
    if not mp4.exists():
        subprocess.run(["gcloud", "storage", "cp", uri, str(mp4)], check=True, capture_output=True, timeout=900)
    cap = cv2.VideoCapture(str(mp4))
    nfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
    args = ap.parse_args()
    gif_dir = args.crops / "gifs"
    cache_dir = args.crops / "video_cache"
    gif_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)
    bursts = LB.build_bursts(args.crops, 7)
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
        futs = {pool.submit(render_match, mid, uris[mid], by_match[mid], crops_by[mid], frames_by[mid], gif_dir, cache_dir): mid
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
