#!/usr/bin/env python3
"""Wave 3 broadcast match ingestion, scoreboard detection, zero-pixel masking, and GCS upload.

Queries untapped FloGrappling and YouTube_ColoredBelt matches from
``data/runtime/encyclopedia/catalog.sqlite`` whose ``video_id`` is not already in
``knowledge_base/evals/scoreboard_v2/matches.jsonl``, skips compilations,
downloads 720p MP4 via ``yt-dlp``, detects broadcast scoreboard presence and
overlay preset, renders 100% zero-pixel leakage-verified masked MP4 clips via
``rollmetrics.evals.scoreboard_bench.masking``, uploads both raw and masked
clips to ``gs://rollmetrics-ibjjf-vault/clips/{match_id}/``, cleans local temp
files immediately, and writes ``knowledge_base/evals/scoreboard_v2/wave3_candidates.jsonl``.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
from google import genai
from rollmetrics.evals.scoreboard_bench.masking import create_masked_video_clip
from rollmetrics.evals.scoreboard_bench.schema import (
    OVERLAY_PRESETS,
    MatchManifestEntry,
    ScoreboardLeakageError,
)
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_CATALOG_DB = REPO_ROOT / "data" / "runtime" / "encyclopedia" / "catalog.sqlite"
DEFAULT_MATCHES_JSONL = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "matches.jsonl"
DEFAULT_OUTPUT_JSONL = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "wave3_candidates.jsonl"
DEFAULT_REPORT_JSON = REPO_ROOT / "data" / "runtime" / "wave3_ingest_report.json"
DEFAULT_TMP_DIR = REPO_ROOT / "data" / "runtime" / "wave3_tmp"
GCS_CLIPS_PREFIX = "gs://rollmetrics-ibjjf-vault/clips"
LICENSE_NOTE = (
    "Public YouTube reference metadata only; raw and masked clips stored privately in "
    "gs://rollmetrics-ibjjf-vault."
)

VALID_BELTS = ("white", "blue", "purple", "brown", "black")
VALID_UNIFORMS = ("gi", "nogi")
VALID_AGE_DIVS = ("juvenile", "adult", "master")


def _find_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"):
        cand = Path(prefix) / name
        if cand.exists():
            return str(cand)
    raise RuntimeError(f"Required binary '{name}' not found on PATH.")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:40] or "ibjjf-event"


def _clean_athlete_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", (name or "").strip())
    # Strip common broadcast title prefixes before colon
    cleaned = re.sub(
        r"^(?:Euros Throwback|Men's Absolute Final|Women's Absolute Final|"
        r"Men's Final|Women's Final|Absolute Final|FULL MATCH)\s*:\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip() or "Unknown"


def _normalize_belt(raw_belt: str, title: str, division: str) -> str:
    low = (raw_belt or "").strip().lower()
    if low in VALID_BELTS:
        return low
    blob = f"{title} {division}".lower()
    for belt in ("white", "blue", "purple", "brown", "black"):
        if f"{belt} belt" in blob or f" {belt} " in f" {blob} ":
            return belt
    return "black"


def _normalize_uniform(raw_uniform: str, title: str, event_name: str) -> str:
    low = (raw_uniform or "").strip().lower().replace("-", "").replace(" ", "")
    if low in VALID_UNIFORMS:
        return low
    blob = f"{title} {event_name}".lower()
    if "no-gi" in blob or "nogi" in blob or "no gi" in blob:
        return "nogi"
    return "gi"


def _normalize_age_division(raw_age: str, title: str, division: str) -> str:
    low = (raw_age or "").strip().lower()
    if low in VALID_AGE_DIVS:
        return low
    blob = f"{title} {division}".lower()
    if "master" in blob:
        return "master"
    if "juvenile" in blob:
        return "juvenile"
    return "adult"


def select_untapped_candidates(
    catalog_db: Path,
    matches_jsonl: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Returns (untapped_candidates, skipped_compilation_count)."""
    existing_vids: set[str] = set()
    if matches_jsonl.is_file():
        with matches_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    if row.get("video_id"):
                        existing_vids.add(str(row["video_id"]))

    conn = sqlite3.connect(str(catalog_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM matches WHERE source IN ('FloGrappling', 'YouTube_ColoredBelt') "
            "ORDER BY CASE WHEN source = 'FloGrappling' THEN 0 ELSE 1 END, match_id"
        ).fetchall()
    finally:
        conn.close()

    seen_vids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    skipped_comp = 0
    for r in rows:
        vid = str(r["video_id"] or "").strip()
        if not vid or vid in existing_vids or vid in seen_vids:
            continue
        a = str(r["athlete_a"] or "").strip()
        b = str(r["athlete_b"] or "").strip()
        title = f"{r['title_raw'] or ''} {r['event_name'] or ''}"
        dur = float(r["duration_sec"] or 0.0)
        if (a == "Unknown" and b == "Unknown") or ("every match from" in title.lower()) or (dur > 1500.0):
            skipped_comp += 1
            continue
        seen_vids.add(vid)
        candidates.append(dict(r))

    return candidates, skipped_comp


def _probe_duration(ffprobe_bin: str, video_path: Path) -> float:
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return round(float((proc.stdout or "0").strip()), 2)


def _extract_probe_frame(ffmpeg_bin: str, video_path: Path, ts_sec: float) -> bytes | None:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, ts_sec):.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=640:-2",
            "-q:v",
            "4",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ],
        check=False,
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    return proc.stdout


def _detect_scoreboard_preset(
    client: Any,
    ffmpeg_bin: str,
    video_path: Path,
    duration_sec: float,
    hint_preset: str,
    model_id: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    """Detects whether a broadcast scoreboard overlay exists and which preset covers 100% of it."""
    t1 = max(2.0, duration_sec * 0.35)
    t2 = max(4.0, duration_sec * 0.65)
    f1 = _extract_probe_frame(ffmpeg_bin, video_path, t1)
    f2 = _extract_probe_frame(ffmpeg_bin, video_path, t2)
    frames = [f for f in (f1, f2) if f]
    if not frames:
        return {"has_scoreboard": False, "overlay_preset": "none", "reason": "frame_extract_failed"}

    items: list[dict[str, Any]] = [
        {"type": "image", "data": base64.b64encode(fb).decode("ascii"), "mime_type": "image/jpeg"}
        for fb in frames
    ]
    prompt = (
        "Inspect these 2 frames from a Brazilian Jiu-Jitsu match video.\n"
        "Determine whether there is an on-screen DIGITAL BROADCAST SCOREBOARD OVERLAY "
        "(a graphic overlay showing athlete names, points/advantages/penalties, and match clock).\n"
        "Do NOT count physical TV scoreboards in the background of the gym, nor static channel logos/watermarks without live scores.\n\n"
        "If a digital broadcast scoreboard overlay IS present, classify its exact position into one of these presets:\n"
        "- \"flograppling_lower_bar\": wide horizontal scoreboard bar across the bottom (roughly x=0.05..0.95, y=0.79..0.99)\n"
        "- \"ibjjf_crown_bottom_left\": compact scoreboard box strictly in the bottom-left corner (roughly x=0.00..0.36, y=0.76..1.00)\n"
        "- \"ibjjf_top_left_bug\": compact scoreboard box strictly in the top-left corner (roughly x=0.00..0.56, y=0.00..0.26)\n"
        "- \"smoothcomp_lower_bar\": Smoothcomp full-width bottom scoreboard bar (roughly x=0.00..1.00, y=0.81..1.00)\n"
        "- \"other\": digital scoreboard exists but sits outside all 4 preset regions above (e.g. top-right or bottom-right)\n"
        "- \"none\": no digital broadcast scoreboard overlay is visible\n\n"
        f"Catalog hint preset: {hint_preset or 'none'}\n"
        "Return ONLY a JSON object with keys:\n"
        '{"has_scoreboard": true/false, "overlay_preset": "...", "reason": "<=60 char explanation"}'
    )
    items.append({"type": "text", "text": prompt})

    try:
        resp = client.interactions.create(
            model=model_id,
            input=items,
            generation_config={"thinking_level": "low", "temperature": 0.0},
        )
        txt = extract_interaction_text(resp)
        parsed = parse_json_lenient(txt)
        if not isinstance(parsed, dict):
            return {"has_scoreboard": False, "overlay_preset": "none", "reason": "detector_parse_error"}
        preset = str(parsed.get("overlay_preset") or "none").strip()
        has_sb = bool(parsed.get("has_scoreboard")) and preset in OVERLAY_PRESETS
        return {
            "has_scoreboard": has_sb,
            "overlay_preset": preset,
            "reason": str(parsed.get("reason") or "")[:80],
        }
    except Exception as exc:  # noqa: BLE001
        return {"has_scoreboard": False, "overlay_preset": "none", "reason": f"detector_err:{exc}"[:80]}


def _download_720p_mp4(yt_dlp_bin: str, url: str, dst_mp4: Path) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        yt_dlp_bin,
        "-f",
        "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]/best",
        "--merge-output-format",
        "mp4",
        "--no-playlist",
        "--no-part",
        "--socket-timeout",
        "30",
        "--retries",
        "3",
        "--quiet",
        "--no-warnings",
        "-o",
        str(dst_mp4),
        url,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=300)
    if not dst_mp4.is_file() or dst_mp4.stat().st_size < 10_000:
        raise RuntimeError(f"Downloaded file missing or empty: {dst_mp4}")


def _upload_to_gcs(gcloud_bin: str, local_path: Path, gcs_uri: str) -> None:
    subprocess.run(
        [gcloud_bin, "storage", "cp", str(local_path), gcs_uri, "--quiet"],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _process_one_match(
    row: dict[str, Any],
    *,
    client: Any,
    yt_dlp_bin: str,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    gcloud_bin: str,
    tmp_root: Path,
    detector_model: str,
) -> dict[str, Any]:
    mid = str(row["match_id"])
    vid = str(row["video_id"])
    url = str(row["url"] or f"https://www.youtube.com/watch?v={vid}")
    work_dir = tmp_root / mid
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = work_dir / "raw.mp4"
    masked_mp4 = work_dir / "masked.mp4"

    t0 = time.monotonic()
    try:
        # 1. Download 720p MP4
        try:
            _download_720p_mp4(yt_dlp_bin, url, raw_mp4)
        except Exception as exc:  # noqa: BLE001
            return {
                "match_id": mid,
                "status": "download_failed",
                "reason": str(exc)[:160],
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        # 2. Probe actual duration
        try:
            actual_dur = _probe_duration(ffprobe_bin, raw_mp4)
        except Exception as exc:  # noqa: BLE001
            return {
                "match_id": mid,
                "status": "probe_failed",
                "reason": str(exc)[:160],
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        if actual_dur <= 10.0 or actual_dur > 1500.0:
            return {
                "match_id": mid,
                "status": "skipped_duration",
                "reason": f"actual_duration_sec={actual_dur}",
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        # 3. Detect broadcast scoreboard & overlay preset
        det = _detect_scoreboard_preset(
            client=client,
            ffmpeg_bin=ffmpeg_bin,
            video_path=raw_mp4,
            duration_sec=actual_dur,
            hint_preset=str(row.get("overlay_preset") or ""),
            model_id=detector_model,
        )
        if not det.get("has_scoreboard") or det.get("overlay_preset") not in OVERLAY_PRESETS:
            return {
                "match_id": mid,
                "status": "skipped_no_scoreboard",
                "reason": f"preset={det.get('overlay_preset')} ({det.get('reason')})",
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
        preset_name = str(det["overlay_preset"])

        # 4. Render 100% zero-pixel scoreboard-masked MP4 clip
        try:
            mask_info = create_masked_video_clip(
                src_video=raw_mp4,
                start_sec=0.0,
                end_sec=actual_dur,
                dst_video=masked_mp4,
                preset_name=preset_name,
                target_height=480,
            )
            if not mask_info.get("leakage_free"):
                raise ScoreboardLeakageError("leakage_free flag not True")
        except Exception as exc:  # noqa: BLE001
            return {
                "match_id": mid,
                "status": "mask_failed",
                "reason": str(exc)[:160],
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        # 5. Upload raw.mp4 and masked.mp4 to GCS
        gcs_raw_uri = f"{GCS_CLIPS_PREFIX}/{mid}/raw.mp4"
        gcs_masked_uri = f"{GCS_CLIPS_PREFIX}/{mid}/masked.mp4"
        try:
            _upload_to_gcs(gcloud_bin, raw_mp4, gcs_raw_uri)
            _upload_to_gcs(gcloud_bin, masked_mp4, gcs_masked_uri)
        except Exception as exc:  # noqa: BLE001
            return {
                "match_id": mid,
                "status": "upload_failed",
                "reason": str(exc)[:160],
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        # 6. Build schema-validated candidate entry
        title_raw = str(row.get("title_raw") or "")
        event_name = str(row.get("event_name") or "IBJJF Tournament").strip()
        event_year = row.get("event_year")
        event_group = str(row.get("event_group") or "").strip()
        if not event_group:
            yr_prefix = f"{event_year}-" if event_year else ""
            event_group = f"{yr_prefix}{_slugify(event_name)}"

        division = str(row.get("division") or "unknown unknown").strip() or "unknown unknown"
        belt = _normalize_belt(str(row.get("belt") or ""), title_raw, division)
        uniform = _normalize_uniform(str(row.get("uniform") or ""), title_raw, event_name)
        age_div = _normalize_age_division(str(row.get("age_division") or ""), title_raw, division)
        athlete_a = _clean_athlete_name(str(row.get("athlete_a") or "Unknown"))
        athlete_b = _clean_athlete_name(str(row.get("athlete_b") or "Unknown"))

        manifest_entry = MatchManifestEntry(
            match_id=mid,
            video_id=vid,
            url=url,
            start_sec=0.0,
            end_sec=actual_dur,
            athlete_a=athlete_a,
            athlete_b=athlete_b,
            athlete_a_appearance="Blue Gi" if uniform == "gi" else "Rashguard A",
            athlete_b_appearance="White Gi" if uniform == "gi" else "Rashguard B",
            division=division,
            belt=belt,  # type: ignore[arg-type]
            uniform=uniform,  # type: ignore[arg-type]
            age_division=age_div,  # type: ignore[arg-type]
            source=str(row.get("source") or "FloGrappling"),
            event_name=event_name,
            event_group=event_group,
            overlay_preset=preset_name,
            license_note=LICENSE_NOTE,
        )
        entry_dict = manifest_entry.model_dump()
        entry_dict["gcs_raw_uri"] = gcs_raw_uri
        entry_dict["gcs_masked_uri"] = gcs_masked_uri
        entry_dict["duration_sec"] = actual_dur
        entry_dict["leakage_check_passed"] = True

        return {
            "match_id": mid,
            "status": "ok",
            "overlay_preset": preset_name,
            "duration_sec": actual_dur,
            "entry": entry_dict,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 3 broadcast match ingestion and zero-pixel masking.")
    parser.add_argument("--catalog-db", type=Path, default=DEFAULT_CATALOG_DB)
    parser.add_argument("--matches-jsonl", type=Path, default=DEFAULT_MATCHES_JSONL)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--detector-model", type=str, default="gemini-4-hydrogen")
    parser.add_argument("--limit", type=int, default=0, help="Optional max candidates to process (0 = all).")
    parser.add_argument("--resume", action="store_true", help="Skip match_ids already in output-jsonl.")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.getenv("ROLLMETRICS_GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY / ROLLMETRICS_GEMINI_API_KEY is required.")
    client = genai.Client(api_key=api_key)

    yt_dlp_bin = _find_binary("yt-dlp")
    ffmpeg_bin = _find_binary("ffmpeg")
    ffprobe_bin = _find_binary("ffprobe")
    gcloud_bin = _find_binary("gcloud")

    candidates, skipped_comp = select_untapped_candidates(args.catalog_db, args.matches_jsonl)

    existing_ok: dict[str, dict[str, Any]] = {}
    if args.resume and args.output_jsonl.is_file():
        with args.output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    existing_ok[str(d["match_id"])] = d

    pending = [c for c in candidates if str(c["match_id"]) not in existing_ok]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"[wave3_ingest] untapped={len(candidates)} skipped_compilations={skipped_comp} "
        f"already_done={len(existing_ok)} pending={len(pending)} workers={args.workers}",
        flush=True,
    )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    ok_entries: dict[str, dict[str, Any]] = dict(existing_ok)
    lock = threading.Lock()

    def _flush_jsonl() -> None:
        ordered = [ok_entries[k] for k in sorted(ok_entries)]
        tmp_out = args.output_jsonl.with_suffix(".jsonl.tmp")
        with tmp_out.open("w", encoding="utf-8") as fh:
            for item in ordered:
                fh.write(json.dumps(item, sort_keys=True) + "\n")
        tmp_out.replace(args.output_jsonl)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                _process_one_match,
                row,
                client=client,
                yt_dlp_bin=yt_dlp_bin,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                gcloud_bin=gcloud_bin,
                tmp_root=args.tmp_dir,
                detector_model=args.detector_model,
            ): row
            for row in pending
        }
        for done_count, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            with lock:
                results.append(res)
                if res["status"] == "ok":
                    ok_entries[res["match_id"]] = res["entry"]
                    _flush_jsonl()
                print(
                    f"  [{done_count}/{len(pending)}] {res['match_id']} -> {res['status']} "
                    f"({res.get('overlay_preset') or res.get('reason', '')}) [{res['elapsed_sec']}s]",
                    flush=True,
                )

    _flush_jsonl()
    shutil.rmtree(args.tmp_dir, ignore_errors=True)

    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    summary = {
        "untapped_candidates": len(candidates),
        "skipped_compilations": skipped_comp,
        "already_done_before_run": len(existing_ok),
        "processed_this_run": len(results),
        "total_wave3_candidates_written": len(ok_entries),
        "status_counts": counts,
        "results": [{k: v for k, v in r.items() if k != "entry"} for r in results],
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[wave3_ingest] DONE: {json.dumps(counts)} total_written={len(ok_entries)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
