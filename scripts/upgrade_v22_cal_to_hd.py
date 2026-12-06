#!/usr/bin/env python3
"""Parallel 3x HD (1080p/720p) Stream Upgrader for all 268 v2.2 Calibration Bouts.

Key speedups:
  1. Runs 3 streams concurrently (`--stream-workers 3`), each with an isolated copy of
     `youtube_cookies.txt` so concurrent `yt-dlp` processes never contend on cookie writes.
  2. Uses native `yt-dlp --concurrent-fragments 8` full-DASH download (30-50 MB/s) instead of
     single-connection ffmpeg `--download-sections` (0.3 MB/s) on multi-bout streams, then
     slices + HUD-masks from local SSD and deletes each raw stream immediately.
  3. Idempotent per-bout GCS check (`gs://rollmetrics-ibjjf-vault/factory_clips_hd/{mid}/masked.mp4`)
     and thread-safe incremental updates to `dataset_hd_cal.jsonl`.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.evals.scoreboard_bench.masking import create_masked_video_clip
from rollmetrics.evals.scoreboard_bench.schema import (
    OVERLAY_PRESETS,
    NormalizedBox,
    OverlayPreset,
)

V22_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "snapshots" / "v2.2"
DATASET_PATH = V22_DIR / "dataset.jsonl"
SPLITS_PATH = V22_DIR / "splits.json"
TEMPLATES_PATH = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "factory_staging" / "hud_templates.json"
OUT_DATASET_PATH = V22_DIR / "dataset_hd_cal.jsonl"
COOKIES_PATH = REPO_ROOT / "data" / "runtime" / "youtube_cookies.txt"
GCS_HD_PREFIX = "gs://rollmetrics-ibjjf-vault/factory_clips_hd"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = (
        f"/opt/homebrew/bin:/opt/homebrew/share/google-cloud-sdk/bin:"
        f"{Path.home() / 'google-cloud-sdk/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    )
    return env


def _register_all_v22_presets() -> None:
    raw = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))["templates"]
    for name, cfg in raw.items():
        hb = cfg["hud_bbox"]
        hud_pad = NormalizedBox(
            x0=max(0.0, hb[0] - 0.015),
            y0=max(0.0, hb[1] - 0.015),
            x1=min(1.0, hb[2] + 0.015),
            y1=min(1.0, hb[3] + 0.015),
        )
        mboxes = [hud_pad] + [
            NormalizedBox(x0=float(b[0]), y0=float(b[1]), x1=float(b[2]), y1=float(b[3]))
            for b in cfg.get("mask_boxes", [])
        ]
        OVERLAY_PRESETS[name] = OverlayPreset(
            name=name,
            description=f"v2.2 {name} zero-leakage mask",
            scoreboard_crop=NormalizedBox(x0=float(hb[0]), y0=float(hb[1]), x1=float(hb[2]), y1=float(hb[3])),
            mask_boxes=mboxes,
        )


def _list_existing_gcs_hd() -> set[str]:
    proc = subprocess.run(
        ["gcloud", "storage", "ls", f"{GCS_HD_PREFIX}/**/masked.mp4"],
        env=_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    done: set[str] = set()
    if proc.returncode == 0:
        for line in (proc.stdout or "").splitlines():
            parts = line.strip().split("/")
            if len(parts) >= 2 and parts[-1] == "masked.mp4":
                done.add(parts[-2])
    return done


def _gcs_upload(src: Path, uri: str) -> bool:
    proc = subprocess.run(["gcloud", "storage", "cp", str(src), uri], env=_env(), capture_output=True, check=False)
    return proc.returncode == 0


def _probe_height(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    cap.release()
    return 1080 if h >= 960 else (720 if h >= 640 else 480)


def _slice_and_upload_one(
    row: dict[str, Any],
    src_mp4: Path,
    start_sec: float,
    end_sec: float,
    target_h: int,
    work_dir: Path,
) -> tuple[str, str | None, int]:
    mid = str(row["match_id"])
    gcs_uri = f"{GCS_HD_PREFIX}/{mid}/masked.mp4"
    dst_mp4 = work_dir / f"{mid}_hd_masked.mp4"
    try:
        create_masked_video_clip(
            src_video=src_mp4,
            start_sec=start_sec,
            end_sec=end_sec,
            dst_video=dst_mp4,
            preset_name=str(row["hud_template"]),
            target_height=target_h,
        )
        ok = _gcs_upload(dst_mp4, gcs_uri)
        return mid, (gcs_uri if ok else None), target_h
    except Exception as exc:
        print(f"  [WARN] {mid} mask/upload failed: {exc}", flush=True)
        return mid, None, 0
    finally:
        dst_mp4.unlink(missing_ok=True)


def main() -> int:
    _register_all_v22_presets()
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    cal_ids = set(splits["calibration_match_ids"])
    all_rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    cal_rows = [r for r in all_rows if r["match_id"] in cal_ids]

    existing_mids = _list_existing_gcs_hd()
    upgraded_uris: dict[str, tuple[str, int]] = {
        mid: (f"{GCS_HD_PREFIX}/{mid}/masked.mp4", 1080) for mid in existing_mids
    }
    lock = threading.Lock()

    def _flush_manifest() -> None:
        with lock:
            out_lines: list[str] = []
            for r in cal_rows:
                rc = dict(r)
                mid = str(rc["match_id"])
                if mid in upgraded_uris:
                    rc["gcs_masked_uri_480p"] = rc.get("gcs_masked_uri")
                    rc["gcs_masked_uri"] = upgraded_uris[mid][0]
                    rc["hd_height"] = upgraded_uris[mid][1]
                out_lines.append(json.dumps(rc))
            OUT_DATASET_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cal_rows:
        by_vid[str(r["video_id"])].append(r)

    ordered_vids = sorted(by_vid.keys(), key=lambda v: len(by_vid[v]))
    print(
        f"[hd_upgrade_3x] {len(existing_mids)}/{len(cal_rows)} already in GCS HD; "
        f"launching 3x parallel stream workers across {len(ordered_vids)} streams...",
        flush=True,
    )
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="rm_hd_3x_") as tmp_s:
        tmp_root = Path(tmp_s)

        def _process_stream(vid: str) -> int:
            bouts = sorted(by_vid[vid], key=lambda r: float(r["start_sec"]))
            todo = [r for r in bouts if str(r["match_id"]) not in existing_mids]
            if not todo:
                print(f"  [SKIP] {vid}: all {len(bouts)}/{len(bouts)} already in GCS HD", flush=True)
                return len(bouts)

            s_dir = tmp_root / vid
            s_dir.mkdir(parents=True, exist_ok=True)
            cookie_copy = s_dir / "cookies.txt"
            yt_base = [
                "yt-dlp",
                "-f",
                "137/299/136/298/bestvideo[height<=1080][ext=mp4]/best[height<=1080]",
                "--concurrent-fragments",
                "8",
            ]
            if COOKIES_PATH.is_file():
                shutil.copy(COOKIES_PATH, cookie_copy)
                yt_base.extend(["--cookies", str(cookie_copy)])

            ts0 = time.perf_counter()
            raw_stream = s_dir / f"stream_{vid}.mp4"
            print(f"  [DL START] {vid} ({len(todo)} bouts)...", flush=True)
            proc = subprocess.run(
                [*yt_base, "-o", str(raw_stream), f"https://www.youtube.com/watch?v={vid}"],
                env=_env(),
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0 or not raw_stream.is_file():
                err_tail = (proc.stderr or b"").decode("utf-8", errors="ignore")[-240:]
                print(f"  [WARN] {vid} download failed: {err_tail}", flush=True)
                shutil.rmtree(s_dir, ignore_errors=True)
                return 0

            dl_sec = round(time.perf_counter() - ts0, 1)
            th = _probe_height(raw_stream)
            print(f"  [DL DONE] {vid} ({th}p in {dl_sec}s) -> slicing {len(todo)} bouts...", flush=True)

            done_here = 0
            with ThreadPoolExecutor(max_workers=2) as slice_pool:
                futs = [
                    slice_pool.submit(
                        _slice_and_upload_one,
                        r,
                        raw_stream,
                        float(r["start_sec"]),
                        float(r["end_sec"]),
                        th,
                        s_dir,
                    )
                    for r in todo
                ]
                for fut in as_completed(futs):
                    mid, g_uri, h_used = fut.result()
                    if g_uri:
                        with lock:
                            upgraded_uris[mid] = (g_uri, h_used)
                        done_here += 1

            shutil.rmtree(s_dir, ignore_errors=True)
            _flush_manifest()
            with lock:
                tot_now = len(upgraded_uris)
            print(
                f"  [STREAM DONE] {vid}: +{done_here}/{len(todo)} uploaded at {th}p "
                f"(total {tot_now}/{len(cal_rows)} in GCS HD)",
                flush=True,
            )
            return done_here

        with ThreadPoolExecutor(max_workers=3) as stream_pool:
            list(stream_pool.map(_process_stream, ordered_vids))

    _flush_manifest()
    dt_min = round((time.perf_counter() - t0) / 60.0, 1)
    print(f"[hd_upgrade_3x] COMPLETE: {len(upgraded_uris)}/{len(cal_rows)} HD bouts in {dt_min}m!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
