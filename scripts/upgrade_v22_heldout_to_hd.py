#!/usr/bin/env python3
"""Idempotent, resumable HD (1080p/720p) upgrader for the 11 v2.2 heldout streams (252 bouts).

Key guarantees:
  1. Copies `--cookies` (default `data/runtime/youtube_cookies_master.txt`, chmod 400) to an
     isolated writable temp file per stream worker so the master cookie file is never modified.
  2. Checks `gs://rollmetrics-ibjjf-vault/factory_clips_hd/{match_id}/masked_v2.mp4` idempotently
     so completed matches are skipped cleanly on resume.
  3. Downloads each stream in best HD (<= 1080p, >= 720p) into `/tmp/rm_hd_heldout/{video_id}/`
     and probes exact native height via `ffprobe`:
       - If native height < 720p: records `hd_available=False`, `hd_height=<h>`,
         `exclude_reason="sub_720p_native"`, skips uploading 480p clips, and cleans up immediately.
       - If native height >= 720p: slices each match (`start_sec` to `end_sec`), applies `mask_v2`
         (via `hud_masks.register_presets`), verifies 0-pixel leakage across `--verify-frames`
         sampled frames, uploads `masked_v2.mp4` + `hud_card.jpg` to
         `gs://rollmetrics-ibjjf-vault/factory_clips_hd/{match_id}/`, and deletes local clip and
         stream files immediately to keep Mac SSD usage minimal (< 3 GB peak).
  4. Writes `knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_heldout.jsonl` and
     `knowledge_base/evals/scoreboard_v2/snapshots/v2.4/heldout_hd_upgrade_report.json`
     atomically after each stream.
  5. Supports `--dry-run` to validate all 11 streams, templates, presets, cookies, and binaries
     without calling `yt-dlp` or modifying files/GCS.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rollmetrics.evals.scoreboard_bench.hud_masks import (
    graphic_regions,
    hud_box_of,
    register_presets,
    uncovered_graphics,
    versioned_preset_name,
)
from rollmetrics.evals.scoreboard_bench.masking import (
    assert_frame_leakage_free,
    assert_regions_black,
    create_masked_video_clip,
)
from rollmetrics.evals.scoreboard_bench.schema import ScoreboardLeakageError

SNAP_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "snapshots"
DEFAULT_SRC = SNAP_DIR / "v2.2" / "dataset_heldout.jsonl"
DEFAULT_OUT = SNAP_DIR / "v2.4" / "dataset_hd_heldout.jsonl"
DEFAULT_REPORT = SNAP_DIR / "v2.4" / "heldout_hd_upgrade_report.json"
DEFAULT_TEMPLATES = (
    REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "factory_staging" / "hud_templates.json"
)
DEFAULT_COOKIES = REPO_ROOT / "data" / "runtime" / "youtube_cookies_master.txt"
DEFAULT_GCS_PREFIX = "gs://rollmetrics-ibjjf-vault/factory_clips_hd"
DEFAULT_WORK_ROOT = Path("/tmp/rm_hd_heldout")

YT_HD_FORMAT = (
    "137/299/136/298/"
    "bestvideo[height<=1080][height>=720][ext=mp4]/"
    "bestvideo[height<=1080][ext=mp4]/"
    "best[height<=1080]"
)
MIN_HD_HEIGHT = 720


def _env() -> dict[str, str]:
    env = dict(os.environ)
    extra_paths = [
        str(REPO_ROOT / ".venv" / "bin"),
        "/opt/homebrew/bin",
        "/opt/homebrew/share/google-cloud-sdk/bin",
        str(Path.home() / "google-cloud-sdk" / "bin"),
        "/usr/local/bin",
    ]
    env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")
    return env


def _find_binary(name: str, env: dict[str, str]) -> str | None:
    return shutil.which(name, path=env.get("PATH"))


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path)


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _gcs(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["gcloud", "storage", *args], env=env, capture_output=True, check=False)


def _list_existing_gcs_masked_v2(gcs_prefix: str, env: dict[str, str]) -> set[str]:
    proc = _gcs(["ls", f"{gcs_prefix.rstrip('/')}/**/masked_v2.mp4"], env)
    done: set[str] = set()
    if proc.returncode == 0:
        for line in (proc.stdout or b"").decode("utf-8", errors="ignore").splitlines():
            parts = line.strip().split("/")
            if len(parts) >= 2 and parts[-1] == "masked_v2.mp4":
                done.add(parts[-2])
    return done


def probe_video_ffprobe(path: Path, env: dict[str, str]) -> dict[str, Any]:
    """Probes video width, height, fps, and duration using ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {(proc.stderr or '').strip()[-300:]}")
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"ffprobe returned no video stream for {path}")
    s0 = streams[0]
    width = int(s0.get("width") or 0)
    height = int(s0.get("height") or 0)
    rate_str = str(s0.get("r_frame_rate") or "30/1")
    fps = 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        if float(den) > 0:
            fps = float(num) / float(den)
    else:
        fps = float(rate_str)
    dur_raw = s0.get("duration") or (payload.get("format") or {}).get("duration") or 0.0
    duration_sec = float(dur_raw) if dur_raw else 0.0
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_sec": round(duration_sec, 2),
    }


def verify_rendered_clip(
    mp4: Path,
    preset_key: str,
    graphics: list[Any],
    n_frames: int,
) -> dict[str, Any]:
    """Verifies zero-pixel HUD leakage across `n_frames` evenly sampled frames."""
    cap = cv2.VideoCapture(str(mp4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    checked = 0
    failures: list[dict[str, Any]] = []
    if total <= 0:
        cap.release()
        return {
            "frames_checked": 0,
            "failures": [{"frame": 0, "error": "zero frames in rendered clip"}],
            "width": width,
            "height": height,
            "n_frames": total,
            "fps": round(fps, 3),
            "duration_sec": 0.0,
        }
    for k in range(n_frames):
        fi = min(total - 1, max(0, int(total * (k + 0.5) / n_frames)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            failures.append({"frame": fi, "error": "decode failed"})
            continue
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        try:
            assert_frame_leakage_free(img, preset_name=preset_key)
            assert_regions_black(img, graphics)
        except ScoreboardLeakageError as exc:
            failures.append({"frame": fi, "t": round(fi / fps, 2), "error": str(exc)[:240]})
        checked += 1
    cap.release()
    return {
        "frames_checked": checked,
        "failures": failures,
        "width": width,
        "height": height,
        "n_frames": total,
        "fps": round(fps, 3),
        "duration_sec": round(total / fps, 2) if fps else 0.0,
    }


def _extract_frame_ffmpeg(video_path: Path, timestamp_sec: float, env: dict[str, str]) -> Image.Image | None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "3",
            "pipe:1",
        ],
        env=env,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        return Image.open(io.BytesIO(proc.stdout)).convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def render_hud_card(
    match_id: str,
    hud_template: str,
    tmpl_cfg: dict[str, Any],
    stream_mp4: Path,
    start_sec: float,
    end_sec: float,
    stream_dur: float,
    out_jpg: Path,
    env: dict[str, str],
) -> bool:
    """Renders a crisp 1380x500 4-panel HD HUD verification card (start/end/post + HUD crop)."""
    t_open = start_sec + min(2.0, max(0.0, (end_sec - start_sec) * 0.1))
    t_end = max(start_sec, end_sec - min(2.0, max(0.0, (end_sec - start_sec) * 0.1)))
    t_post = min(stream_dur - 1.0, end_sec + 2.0) if stream_dur > 2.0 else end_sec

    open_img = _extract_frame_ffmpeg(stream_mp4, t_open, env)
    end_img = _extract_frame_ffmpeg(stream_mp4, t_end, env)
    post_img = _extract_frame_ffmpeg(stream_mp4, t_post, env) or end_img
    if open_img is None or end_img is None or post_img is None:
        return False

    card_w, card_h = 1380, 500
    hdr_h, top_w, top_h, bot_h = 28, 460, 260, 212
    canvas = Image.new("RGB", (card_w, card_h), (11, 14, 19))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (10, 6),
        f"{match_id} [{hud_template}] | HD START / END / POST + TIGHT HUD CROP",
        fill=(248, 250, 252),
    )

    for idx, (label, img) in enumerate(
        [("1. Bout Start", open_img), ("2. End of Bout", end_img), ("3. Post Bout", post_img)]
    ):
        x0 = idx * top_w
        canvas.paste(img.resize((top_w, top_h), Image.Resampling.LANCZOS), (x0, hdr_h))
        draw.rectangle((x0 + 6, hdr_h + 6, x0 + 160, hdr_h + 24), fill=(11, 14, 19))
        draw.text((x0 + 10, hdr_h + 9), label, fill=(248, 250, 252))

    hud_box = hud_box_of(tmpl_cfg)
    w, h = end_img.size
    px0, py0, px1, py1 = hud_box.to_pixel_rect(w, h)
    hud_crop = end_img.crop((px0, py0, px1, py1))
    canvas.paste(hud_crop.resize((card_w, bot_h), Image.Resampling.LANCZOS), (0, hdr_h + top_h))
    draw.rectangle((6, hdr_h + top_h + 6, 260, hdr_h + top_h + 24), fill=(11, 14, 19))
    draw.text((10, hdr_h + top_h + 9), "TIGHT HD HUD CROP (End)", fill=(245, 158, 11))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format="JPEG", quality=90)
    return out_jpg.is_file()


def copy_cookies_writable(src_cookies: Path, dst_cookies: Path) -> Path:
    """Copies read-only master cookies to an isolated writable worker file (chmod 600)."""
    dst_cookies.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_cookies, dst_cookies)
    os.chmod(dst_cookies, 0o600)
    return dst_cookies


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_config_and_streams(
    src_path: Path,
    templates_path: Path,
    cookies_path: Path | None,
    only_videos: set[str],
    env: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], list[str]]:
    """Validates source manifest, templates, v2 presets, cookies, and binaries."""
    errors: list[str] = []
    if not src_path.is_file():
        raise FileNotFoundError(f"Source manifest not found: {src_path}")
    if not templates_path.is_file():
        raise FileNotFoundError(f"HUD templates file not found: {templates_path}")

    rows = load_jsonl(src_path)
    if not rows:
        errors.append(f"Source manifest is empty: {src_path}")

    non_heldout = [r.get("match_id") for r in rows if r.get("split") != "heldout"]
    if non_heldout:
        errors.append(f"Source manifest contains {len(non_heldout)} non-heldout rows")

    templates = json.loads(templates_path.read_text(encoding="utf-8"))["templates"]
    register_presets(templates, "v1")
    register_presets(templates, "v2", suffix_version=True)

    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_mids: set[str] = set()
    for r in rows:
        mid = str(r.get("match_id") or "")
        vid = str(r.get("video_id") or "")
        fam = str(r.get("hud_template") or "")
        if not mid or not vid:
            errors.append(f"Row missing match_id or video_id: {r}")
            continue
        if mid in seen_mids:
            errors.append(f"Duplicate match_id in source manifest: {mid}")
        seen_mids.add(mid)
        if only_videos and vid not in only_videos:
            continue
        if fam not in templates:
            errors.append(f"Unknown hud_template '{fam}' on {mid}")
        else:
            uncovered = uncovered_graphics(templates[fam], "v2")
            if uncovered:
                errors.append(f"Template '{fam}' v2 mask leaves graphics uncovered: {uncovered}")
        start_s = float(r.get("start_sec", 0.0))
        end_s = float(r.get("end_sec", 0.0))
        if end_s <= start_s:
            errors.append(f"Invalid clip bounds on {mid}: start={start_s}, end={end_s}")
        by_vid[vid].append(r)

    if cookies_path is not None:
        if not cookies_path.is_file():
            errors.append(f"Cookies file not found: {cookies_path}")
        elif not os.access(cookies_path, os.R_OK):
            errors.append(f"Cookies file is not readable: {cookies_path}")

    for tool_name in ("yt-dlp", "ffmpeg", "ffprobe", "gcloud"):
        if _find_binary(tool_name, env) is None:
            errors.append(f"Required binary not found in PATH: {tool_name}")

    return rows, templates, by_vid, errors


def _build_manifest_row(
    orig: dict[str, Any],
    rec: dict[str, Any] | None,
) -> dict[str, Any]:
    rc = dict(orig)
    rc["dataset_snapshot"] = "v2.4"
    if rec is None:
        return rc
    status = rec.get("status")
    if status == "uploaded":
        if "gcs_masked_uri_480p" not in rc and rc.get("gcs_masked_uri"):
            rc["gcs_masked_uri_480p"] = rc.get("gcs_masked_uri")
        rc["gcs_masked_uri"] = rec["gcs_masked_uri"]
        if rec.get("gcs_hud_card_uri"):
            rc["gcs_hud_card_uri"] = rec["gcs_hud_card_uri"]
        rc["hd_available"] = True
        rc["hd_height"] = int(rec["hd_height"])
        rc["hd_backfill_pending"] = False
        rc["exclude_reason"] = None
        rc["mask_version"] = "v2"
        rc["leakage_check_passed"] = True
        if rec.get("frames_checked") is not None:
            rc["verify_frames_checked"] = int(rec["frames_checked"])
    elif status == "sub_720p_native":
        rc["hd_available"] = False
        rc["hd_height"] = int(rec["hd_height"])
        rc["hd_backfill_pending"] = False
        rc["exclude_reason"] = "sub_720p_native"
    else:
        rc["hd_backfill_pending"] = True
        if rec.get("hd_height") is not None:
            rc["hd_height"] = int(rec["hd_height"])
        if rec.get("error"):
            rc["upgrade_error"] = str(rec["error"])[:300]
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upgrade v2.2 heldout streams to HD (720p/1080p) mask_v2.")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES)
    ap.add_argument("--cookies", type=Path, default=DEFAULT_COOKIES)
    ap.add_argument("--gcs-prefix", default=DEFAULT_GCS_PREFIX)
    ap.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    ap.add_argument("--stream-workers", type=int, default=2)
    ap.add_argument("--encode-workers", type=int, default=2)
    ap.add_argument("--verify-frames", type=int, default=12)
    ap.add_argument("--only-video", default="", help="Optional comma-separated video_ids")
    ap.add_argument("--force", action="store_true", help="Re-process even if already uploaded in GCS")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all streams, presets, cookies, and binaries without calling yt-dlp or GCS",
    )
    args = ap.parse_args(argv)

    env = _env()
    src_path = _resolve_path(args.src)
    out_path = _resolve_path(args.out)
    report_path = _resolve_path(args.report)
    templates_path = _resolve_path(args.templates)
    cookies_path = _resolve_path(args.cookies) if args.cookies else None
    only_videos = {v.strip() for v in args.only_video.split(",") if v.strip()}

    rows, templates, by_vid, errors = validate_config_and_streams(
        src_path=src_path,
        templates_path=templates_path,
        cookies_path=cookies_path,
        only_videos=only_videos,
        env=env,
    )

    if args.dry_run:
        print(
            f"[heldout_hd_dry_run] validated {len(rows)} bouts across {len(by_vid)} streams "
            f"(src={src_path.name}, cookies={cookies_path})",
            flush=True,
        )
        for vid in sorted(by_vid):
            bouts = by_vid[vid]
            fam = bouts[0]["hud_template"]
            event = bouts[0].get("event_name", "")
            tot_dur = sum(float(b.get("duration_sec") or 0.0) for b in bouts)
            has_v2_boxes = bool(templates[fam].get("mask_boxes_v2"))
            print(
                f"  stream={vid} bouts={len(bouts):2d} tmpl={fam:<21s} "
                f"v2_tight={has_v2_boxes!s:<5s} dur_sum={tot_dur:6.0f}s event={event}",
                flush=True,
            )
        if cookies_path is not None and cookies_path.is_file():
            mode_oct = oct(cookies_path.stat().st_mode & 0o777)
            print(
                f"  cookies={cookies_path} mode={mode_oct} (will copy to temp chmod 600 per worker)",
                flush=True,
            )
        for tool_name in ("yt-dlp", "ffmpeg", "ffprobe", "gcloud"):
            print(f"  bin {tool_name}={_find_binary(tool_name, env)}", flush=True)
        if errors:
            print("[heldout_hd_dry_run] VALIDATION ERRORS:", flush=True)
            for err in errors:
                print(f"  - {err}", flush=True)
            return 1
        print("[heldout_hd_dry_run] OK: all 11 heldout streams and config validated cleanly.", flush=True)
        return 0

    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr, flush=True)
        return 1

    # Load any prior report state for clean resumability.
    bout_records: dict[str, dict[str, Any]] = {}
    stream_records: dict[str, dict[str, Any]] = {}
    if report_path.is_file() and not args.force:
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        for mid, rec in (prev.get("bouts") or {}).items():
            if rec.get("status") in {"uploaded", "sub_720p_native"}:
                bout_records[mid] = rec
        for vid, srec in (prev.get("streams") or {}).items():
            if srec.get("status") in {"completed", "sub_720p_native"}:
                stream_records[vid] = srec

    existing_gcs = set() if args.force else _list_existing_gcs_masked_v2(args.gcs_prefix, env)
    for r in rows:
        mid = str(r["match_id"])
        if mid in existing_gcs and mid not in bout_records:
            bout_records[mid] = {
                "match_id": mid,
                "video_id": r["video_id"],
                "hud_template": r["hud_template"],
                "status": "uploaded",
                "resumed_from_gcs": True,
                "hd_available": True,
                "hd_height": int(r.get("hd_height") or 1080),
                "mask_version": "v2",
                "gcs_masked_uri": f"{args.gcs_prefix.rstrip('/')}/{mid}/masked_v2.mp4",
                "gcs_hud_card_uri": r.get("gcs_hud_card_uri"),
            }

    lock = threading.Lock()
    t0 = time.perf_counter()

    def flush_outputs() -> None:
        with lock:
            manifest_lines = [json.dumps(_build_manifest_row(r, bout_records.get(str(r["match_id"])))) for r in rows]
            _atomic_write_text(out_path, "\n".join(manifest_lines) + "\n")

            uploaded_n = sum(1 for rec in bout_records.values() if rec.get("status") == "uploaded")
            sub720_n = sum(1 for rec in bout_records.values() if rec.get("status") == "sub_720p_native")
            failed_n = sum(
                1 for rec in bout_records.values() if rec.get("status") not in {"uploaded", "sub_720p_native"}
            )
            pending_n = len(rows) - uploaded_n - sub720_n - failed_n
            summary = {
                "schema_version": "1.0",
                "updated_at_utc": datetime.now(UTC).isoformat(),
                "source_manifest": _display_path(src_path),
                "output_manifest": _display_path(out_path),
                "gcs_prefix": args.gcs_prefix,
                "total_bouts": len(rows),
                "total_streams": len(by_vid),
                "uploaded_hd_bouts": uploaded_n,
                "sub_720p_excluded_bouts": sub720_n,
                "failed_bouts": failed_n,
                "pending_bouts": pending_n,
                "streams": dict(sorted(stream_records.items())),
                "bouts": dict(sorted(bout_records.items())),
            }
            _atomic_write_text(report_path, json.dumps(summary, indent=2) + "\n")

    print(
        f"[heldout_hd] {len(existing_gcs)}/{len(rows)} already in GCS masked_v2; "
        f"stream_workers={args.stream_workers}, encode_workers={args.encode_workers}, "
        f"work_root={args.work_root}",
        flush=True,
    )

    args.work_root.mkdir(parents=True, exist_ok=True)

    def process_bout(
        row: dict[str, Any],
        stream_mp4: Path,
        target_height: int,
        stream_dur: float,
        s_dir: Path,
    ) -> dict[str, Any]:
        mid = str(row["match_id"])
        fam = str(row["hud_template"])
        preset_key = versioned_preset_name(fam, "v2")
        dst_mp4 = s_dir / f"{mid}_masked_v2.mp4"
        card_jpg = s_dir / f"{mid}_hud_card.jpg"
        rec: dict[str, Any] = {
            "match_id": mid,
            "video_id": str(row["video_id"]),
            "hud_template": fam,
            "status": "failed",
            "hd_available": True,
            "hd_height": target_height,
            "mask_version": "v2",
        }
        try:
            create_masked_video_clip(
                src_video=stream_mp4,
                start_sec=float(row["start_sec"]),
                end_sec=float(row["end_sec"]),
                dst_video=dst_mp4,
                preset_name=preset_key,
                target_height=target_height,
            )
            ver = verify_rendered_clip(
                dst_mp4,
                preset_key=preset_key,
                graphics=list(graphic_regions(templates[fam]).values()),
                n_frames=args.verify_frames,
            )
            rec.update(ver)
            if ver["failures"] or ver["frames_checked"] < args.verify_frames:
                rec["error"] = f"leakage/verify gate failed: {ver['failures'][:1]}"
                return rec

            gcs_dir = f"{args.gcs_prefix.rstrip('/')}/{mid}"
            gcs_masked_uri = f"{gcs_dir}/masked_v2.mp4"
            cp_mp4 = _gcs(["cp", str(dst_mp4), gcs_masked_uri], env)
            if cp_mp4.returncode != 0:
                rec["error"] = (cp_mp4.stderr or b"").decode("utf-8", errors="ignore")[-240:]
                return rec

            gcs_card_uri: str | None = None
            if render_hud_card(
                match_id=mid,
                hud_template=fam,
                tmpl_cfg=templates[fam],
                stream_mp4=stream_mp4,
                start_sec=float(row["start_sec"]),
                end_sec=float(row["end_sec"]),
                stream_dur=stream_dur,
                out_jpg=card_jpg,
                env=env,
            ):
                cand_card_uri = f"{gcs_dir}/hud_card.jpg"
                if _gcs(["cp", str(card_jpg), cand_card_uri], env).returncode == 0:
                    gcs_card_uri = cand_card_uri

            rec["status"] = "uploaded"
            rec["hd_height"] = int(ver["height"] or target_height)
            rec["gcs_masked_uri"] = gcs_masked_uri
            rec["gcs_hud_card_uri"] = gcs_card_uri
            rec["bytes"] = dst_mp4.stat().st_size
            return rec
        except Exception as exc:  # noqa: BLE001
            rec["error"] = str(exc)[:300]
            return rec
        finally:
            dst_mp4.unlink(missing_ok=True)
            card_jpg.unlink(missing_ok=True)

    def process_stream(vid: str) -> None:
        bouts = sorted(by_vid[vid], key=lambda r: float(r["start_sec"]))
        todo = [
            r
            for r in bouts
            if args.force
            or (
                str(r["match_id"]) not in existing_gcs
                and bout_records.get(str(r["match_id"]), {}).get("status") not in {"uploaded", "sub_720p_native"}
            )
        ]
        if not todo:
            print(f"  [SKIP] {vid}: all {len(bouts)}/{len(bouts)} already handled", flush=True)
            return

        s_dir = args.work_root / vid
        shutil.rmtree(s_dir, ignore_errors=True)
        s_dir.mkdir(parents=True, exist_ok=True)
        stream_mp4 = s_dir / f"stream_{vid}.mp4"
        ts = time.perf_counter()

        try:
            yt_cmd = [
                "yt-dlp",
                "-f",
                YT_HD_FORMAT,
                "--concurrent-fragments",
                "8",
            ]
            if cookies_path is not None and cookies_path.is_file():
                worker_cookie = copy_cookies_writable(cookies_path, s_dir / "cookies.txt")
                yt_cmd.extend(["--cookies", str(worker_cookie)])

            print(f"  [DL START] {vid} ({len(todo)}/{len(bouts)} pending bouts)...", flush=True)
            dl = subprocess.run(
                [*yt_cmd, "-o", str(stream_mp4), f"https://www.youtube.com/watch?v={vid}"],
                env=env,
                capture_output=True,
                check=False,
            )
            if dl.returncode != 0 or not stream_mp4.is_file():
                err_tail = (dl.stderr or b"").decode("utf-8", errors="ignore")[-300:]
                print(f"  [WARN] {vid} download failed: {err_tail}", flush=True)
                with lock:
                    stream_records[vid] = {
                        "video_id": vid,
                        "status": "download_failed",
                        "bouts": len(bouts),
                        "error": err_tail,
                    }
                    for r in todo:
                        mid = str(r["match_id"])
                        bout_records[mid] = {
                            "match_id": mid,
                            "video_id": vid,
                            "hud_template": r["hud_template"],
                            "status": "download_failed",
                            "error": err_tail,
                        }
                flush_outputs()
                return

            probe = probe_video_ffprobe(stream_mp4, env)
            native_h = int(probe["height"])
            dl_sec = round(time.perf_counter() - ts, 1)
            size_gb = round(stream_mp4.stat().st_size / 1e9, 2)

            if native_h < MIN_HD_HEIGHT:
                print(
                    f"  [SUB_720P] {vid}: native {native_h}p (< 720p) in {dl_sec}s ({size_gb} GB); "
                    f"skipping upload for all {len(bouts)} bouts",
                    flush=True,
                )
                with lock:
                    stream_records[vid] = {
                        "video_id": vid,
                        "status": "sub_720p_native",
                        "native_height": native_h,
                        "native_width": probe["width"],
                        "bouts": len(bouts),
                        "exclude_reason": "sub_720p_native",
                    }
                    for r in bouts:
                        mid = str(r["match_id"])
                        bout_records[mid] = {
                            "match_id": mid,
                            "video_id": vid,
                            "hud_template": r["hud_template"],
                            "status": "sub_720p_native",
                            "hd_available": False,
                            "hd_height": native_h,
                            "exclude_reason": "sub_720p_native",
                        }
                flush_outputs()
                return

            target_h = 1080 if native_h >= 960 else 720
            print(
                f"  [DL DONE] {vid}: {native_h}p ({size_gb} GB in {dl_sec}s) -> "
                f"slicing {len(todo)} bouts at {target_h}p...",
                flush=True,
            )
            ok_here = 0
            with ThreadPoolExecutor(max_workers=args.encode_workers) as enc_pool:
                futs = [
                    enc_pool.submit(process_bout, r, stream_mp4, target_h, float(probe["duration_sec"]), s_dir)
                    for r in todo
                ]
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        bout_records[rec["match_id"]] = rec
                    if rec["status"] == "uploaded":
                        ok_here += 1
                    print(
                        f"    [{'OK' if rec['status'] == 'uploaded' else 'FAIL'}] {rec['match_id']} "
                        f"{rec.get('hd_height')}p frames={rec.get('frames_checked')} "
                        f"err={rec.get('error', '')}",
                        flush=True,
                    )

            with lock:
                stream_records[vid] = {
                    "video_id": vid,
                    "status": "completed" if ok_here == len(todo) else "partial",
                    "native_height": native_h,
                    "target_height": target_h,
                    "bouts": len(bouts),
                    "uploaded_this_run": ok_here,
                    "download_sec": dl_sec,
                    "stream_gb": size_gb,
                }
            flush_outputs()
            print(f"  [STREAM DONE] {vid}: +{ok_here}/{len(todo)} uploaded at {target_h}p", flush=True)
        finally:
            # Always remove the downloaded stream and temp cookies immediately after finishing.
            shutil.rmtree(s_dir, ignore_errors=True)

    ordered_vids = sorted(by_vid.keys(), key=lambda v: len(by_vid[v]))
    with ThreadPoolExecutor(max_workers=args.stream_workers) as stream_pool:
        list(stream_pool.map(process_stream, ordered_vids))

    flush_outputs()
    dt_min = round((time.perf_counter() - t0) / 60.0, 1)
    uploaded_total = sum(1 for rec in bout_records.values() if rec.get("status") == "uploaded")
    sub720_total = sum(1 for rec in bout_records.values() if rec.get("status") == "sub_720p_native")
    print(
        f"[heldout_hd] COMPLETE in {dt_min}m: uploaded_hd={uploaded_total}, "
        f"sub_720p_excluded={sub720_total}, total={len(rows)} -> {out_path}",
        flush=True,
    )
    return 0 if (uploaded_total + sub720_total) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
