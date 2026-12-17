#!/usr/bin/env python3
"""Phase 5D Bonus I/O Micro-Benchmark (5 Train-322 matches ONLY, $0.00 API).

Benchmarks:
  1. Legacy triple-transcode (`step3_adaptive_zoom_v3.py`): full GCS download -> ffmpeg 6fps libx264
     intermediate MP4 -> cv2.VideoCapture decode -> composite render -> ffmpeg libx264 encode.
  2. New Single-Pass FFmpeg Pipe (zero intermediate MP4 transcode): direct GCS HTTP stream ->
     ffmpeg -an -vf fps=6 rawvideo pipe -> composite render -> single ffmpeg libx264 encode.
  3. New HTTP Range Clip Seek (for 5.2s Micro-VAR burst windows): direct GCS authenticated HTTP
     Range seek (`ffmpeg -ss <t0> -i <https_gcs_url> -t 5.2 -an`) with zero full-file download.

Hard Invariants:
  - Uses strictly 5 Train-322 matches (machine-asserts 0 Dev-Val-87 and 0 Heldout-103 overlap).
  - Reads ONLY gcs_masked_uri ("masked" in uri and "raw.mp4" not in uri), strips audio (-an),
    and deletes all temporary MP4 files inside finally:.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
SPLIT_MANIFEST = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"


def _assert_masked_uri(uri: str) -> None:
    if not uri or "masked" not in uri or "raw.mp4" in uri:
        raise AssertionError(f"NON-MASKED VIDEO BLOCKED: {uri}")


def _gcs_https_url(uri: str) -> str:
    assert uri.startswith("gs://")
    bkt, _, obj = uri[5:].partition("/")
    return f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{urllib.parse.quote(obj, safe='')}?alt=media"


def _get_token() -> str:
    return subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()


def _probe_wh_http(url: str, token: str) -> tuple[int, int]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-headers",
            f"Authorization: Bearer {token}\r\n",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            url,
        ],
        text=True,
    ).strip()
    w_s, h_s = out.split("x")
    return int(w_s), int(h_s)


def _render_composite_frame(bgr: np.ndarray, left_size: int = 512, right_w: int = 768) -> np.ndarray:
    fh, fw = bgr.shape[:2]
    side = min(fw, fh)
    x0 = max(0, (fw - side) // 2)
    y0 = max(0, (fh - side) // 2)
    left = cv2.resize(bgr[y0 : y0 + side, x0 : x0 + side], (left_size, left_size), interpolation=cv2.INTER_LINEAR)
    right = cv2.resize(bgr, (right_w, left_size), interpolation=cv2.INTER_AREA)
    return np.hstack([left, right])


def _bench_legacy_triple_transcode(uri: str, dur_sec: float, work_dir: Path) -> dict[str, Any]:
    src_mp4 = work_dir / "legacy_src.mp4"
    resamp_mp4 = work_dir / "legacy_resampled_6fps.mp4"
    out_mp4 = work_dir / "legacy_out.mp4"
    t0 = time.perf_counter()
    try:
        # 1. Full GCS download
        t_dl0 = time.perf_counter()
        subprocess.run(["gcloud", "storage", "cp", uri, str(src_mp4)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dl_sec = time.perf_counter() - t_dl0

        # 2. First transcode: ffmpeg 6fps libx264 intermediate MP4
        t_r0 = time.perf_counter()
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", "0.00", "-i", str(src_mp4), "-t", f"{dur_sec:.2f}",
                "-an", "-vf", "fps=6",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                str(resamp_mp4),
            ],
            check=True,
        )
        resamp_sec = time.perf_counter() - t_r0

        # 3. OpenCV decode + composite + second libx264 transcode (subsampled 2fps composite like Adaptive Zoom)
        t_c0 = time.perf_counter()
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x512", "-r", "3", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        cap = cv2.VideoCapture(str(resamp_mp4))
        n_frames = 0
        try:
            idx = 0
            while True:
                ok, frm = cap.read()
                if not ok:
                    break
                if idx % 3 == 0:
                    comp = _render_composite_frame(frm)
                    proc.stdin.write(comp.tobytes())
                    n_frames += 1
                idx += 1
        finally:
            cap.release()
            proc.stdin.close()
            proc.wait()
        comp_sec = time.perf_counter() - t_c0
        total_sec = time.perf_counter() - t0
        return {
            "total_sec": round(total_sec, 2),
            "download_sec": round(dl_sec, 2),
            "resample_transcode_sec": round(resamp_sec, 2),
            "composite_encode_sec": round(comp_sec, 2),
            "n_frames": n_frames,
        }
    finally:
        for p in (src_mp4, resamp_mp4, out_mp4):
            with contextlib.suppress(OSError):
                if p.exists():
                    p.unlink()


def _bench_single_pass_ffmpeg_pipe(uri: str, dur_sec: float, token: str, work_dir: Path) -> dict[str, Any]:
    out_mp4 = work_dir / "pipe_out.mp4"
    url = _gcs_https_url(uri)
    t0 = time.perf_counter()
    try:
        fw, fh = _probe_wh_http(url, token)
        frame_bytes = fw * fh * 3
        dec = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-headers", f"Authorization: Bearer {token}\r\n",
                "-threads", "4",
                "-ss", "0.00", "-i", url, "-t", f"{dur_sec:.2f}",
                "-an", "-vf", "fps=2",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ],
            stdout=subprocess.PIPE,
            bufsize=max(frame_bytes * 2, 1 << 22),
        )
        enc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x512", "-r", "3", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
            ],
            stdin=subprocess.PIPE,
        )
        assert dec.stdout is not None and enc.stdin is not None
        n_frames = 0
        try:
            while True:
                raw = dec.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frm = np.frombuffer(raw, dtype=np.uint8).reshape((fh, fw, 3))
                comp = _render_composite_frame(frm)
                enc.stdin.write(comp.tobytes())
                n_frames += 1
        finally:
            dec.stdout.close()
            dec.wait()
            enc.stdin.close()
            enc.wait()
        total_sec = time.perf_counter() - t0
        return {"total_sec": round(total_sec, 2), "n_frames": n_frames}
    finally:
        with contextlib.suppress(OSError):
            if out_mp4.exists():
                out_mp4.unlink()


def _bench_http_range_clip_seek(uri: str, clip_starts: list[float], token: str) -> dict[str, Any]:
    url = _gcs_https_url(uri)
    t0 = time.perf_counter()
    fw, fh = _probe_wh_http(url, token)
    frame_bytes = fw * fh * 3
    total_frames = 0
    for st in clip_starts:
        dec = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-headers", f"Authorization: Bearer {token}\r\n",
                "-ss", f"{st:.2f}", "-i", url, "-t", "5.20",
                "-an", "-vf", "fps=8",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ],
            stdout=subprocess.PIPE,
            bufsize=max(frame_bytes * 2, 1 << 22),
        )
        assert dec.stdout is not None
        try:
            while True:
                raw = dec.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                total_frames += 1
        finally:
            dec.stdout.close()
            dec.wait()
    total_sec = time.perf_counter() - t0
    return {
        "total_sec": round(total_sec, 2),
        "n_clips": len(clip_starts),
        "sec_per_clip": round(total_sec / max(1, len(clip_starts)), 2),
        "n_frames_8fps": total_frames,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-matches", type=int, default=5)
    ap.add_argument("--out-json", type=Path, default=STEP5_DIR / "io_micro_benchmark.json")
    args = ap.parse_args()

    sp = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_ids = set(sp["train_match_ids"])
    dev_ids = set(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    dev_streams = set(sp["dev_val_streams"])

    gold = [json.loads(ln) for ln in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tr_rows = [
        r for r in gold
        if str(r["match_id"]) in train_ids and 150.0 <= float(r.get("duration_sec") or 0.0) <= 340.0
    ]
    # Pick 5 matches from 5 distinct Train-322 streams
    picked: list[dict[str, Any]] = []
    seen_vids: set[str] = set()
    for r in sorted(tr_rows, key=lambda x: str(x["match_id"])):
        vid = str(r["video_id"])
        mid = str(r["match_id"])
        assert mid not in dev_ids and mid not in held_ids and vid not in dev_streams
        _assert_masked_uri(str(r["gcs_masked_uri"]))
        if vid not in seen_vids:
            picked.append(r)
            seen_vids.add(vid)
            if len(picked) >= args.n_matches:
                break

    token = _get_token()
    per_match: list[dict[str, Any]] = []
    work_dir = Path(tempfile.mkdtemp(prefix="rm_io_bench_"))
    try:
        for r in picked:
            mid = str(r["match_id"])
            uri = str(r["gcs_masked_uri"])
            dur = float(r.get("duration_sec") or 240.0)
            clip_starts = [max(5.0, 0.25 * dur), max(15.0, 0.60 * dur), max(25.0, 0.85 * dur)]
            print(f"[io_bench] {mid} (dur={dur:.1f}s)...", flush=True)
            leg = _bench_legacy_triple_transcode(uri, dur, work_dir)
            pipe = _bench_single_pass_ffmpeg_pipe(uri, dur, token, work_dir)
            rng_seek = _bench_http_range_clip_seek(uri, clip_starts, token)
            sp_pipe = leg["total_sec"] / max(0.01, pipe["total_sec"])
            sp_clip = leg["total_sec"] / max(0.01, rng_seek["total_sec"])
            rec = {
                "match_id": mid,
                "video_id": str(r["video_id"]),
                "duration_sec": round(dur, 1),
                "legacy_triple_transcode": leg,
                "single_pass_ffmpeg_pipe": pipe,
                "http_range_clip_seek_3clips": rng_seek,
                "speedup_single_pass_pipe_x": round(sp_pipe, 2),
                "speedup_http_range_clip_x": round(sp_clip, 2),
            }
            per_match.append(rec)
            print(
                f"  legacy={leg['total_sec']:.2f}s | pipe={pipe['total_sec']:.2f}s ({sp_pipe:.2f}x) | "
                f"range_3clips={rng_seek['total_sec']:.2f}s ({sp_clip:.2f}x)",
                flush=True,
            )
    finally:
        subprocess.run(["rm", "-rf", str(work_dir)], check=False)

    mean_leg = float(np.mean([x["legacy_triple_transcode"]["total_sec"] for x in per_match]))
    mean_pipe = float(np.mean([x["single_pass_ffmpeg_pipe"]["total_sec"] for x in per_match]))
    mean_clip = float(np.mean([x["http_range_clip_seek_3clips"]["total_sec"] for x in per_match]))
    out = {
        "version": "fast_cv_v4_io_micro_benchmark",
        "n_matches_train322": len(per_match),
        "reference_step3a_triple_transcode_mean_sec": 90.9,
        "measured_legacy_triple_transcode_mean_sec": round(mean_leg, 2),
        "measured_single_pass_ffmpeg_pipe_mean_sec": round(mean_pipe, 2),
        "measured_http_range_3clip_seek_mean_sec": round(mean_clip, 2),
        "speedup_pipe_vs_measured_legacy_x": round(mean_leg / max(0.01, mean_pipe), 2),
        "speedup_range_clip_vs_measured_legacy_x": round(mean_leg / max(0.01, mean_clip), 2),
        "speedup_pipe_vs_step3a_90p9s_x": round(90.9 / max(0.01, mean_pipe), 2),
        "speedup_range_clip_vs_step3a_90p9s_x": round(90.9 / max(0.01, mean_clip), 2),
        "per_match": per_match,
        "invariants": {
            "train_322_only": True,
            "zero_dev_val_or_heldout": True,
            "masked_videos_only": True,
            "audio_stripped": True,
            "temp_files_deleted": True,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[io_bench] saved -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
