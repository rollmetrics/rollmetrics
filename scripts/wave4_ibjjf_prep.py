#!/usr/bin/env python3
"""Wave 4 Track B2 IBJJF match ingestion, scoreboard detection/masking, and GCS upload.

Queries untapped ``IBJJF`` matches from ``data/runtime/encyclopedia/catalog.sqlite``
whose ``video_id`` is not already in ``knowledge_base/evals/scoreboard_v2/matches.jsonl``,
filters out compilations and ``Unknown`` vs ``Unknown`` rows, prioritizes matches with
official Web Catalog results from ``wave4_ibjjf_web_catalog.jsonl``, downloads 720p MP4s,
checks for any digital broadcast scoreboard overlay (applying 100% zero-pixel masking if
present, or marking ``footage_type="matside_no_scoreboard"`` cleanly), uploads ``raw.mp4``
(and ``masked.mp4`` when broadcast-masked) to
``gs://rollmetrics-ibjjf-vault/clips/{match_id}/``, deletes local temp MP4s immediately
after upload so disk usage stays < 2 GB, and writes each completed match incrementally to
``knowledge_base/evals/scoreboard_v2/wave4_ibjjf_candidates.jsonl``.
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
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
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
DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
DEFAULT_MATCHES_JSONL = DEFAULT_V2_DIR / "matches.jsonl"
DEFAULT_WEB_CATALOG_JSONL = DEFAULT_V2_DIR / "wave4_ibjjf_web_catalog.jsonl"
DEFAULT_OUTPUT_JSONL = DEFAULT_V2_DIR / "wave4_ibjjf_candidates.jsonl"
DEFAULT_REPORT_JSON = REPO_ROOT / "data" / "runtime" / "wave4_ibjjf_prep_report.json"
DEFAULT_TMP_DIR = REPO_ROOT / "data" / "runtime" / "wave4_ibjjf_tmp"
GCS_CLIPS_PREFIX = "gs://rollmetrics-ibjjf-vault/clips"
LICENSE_NOTE = (
    "Public YouTube reference metadata only; raw and masked clips stored privately in "
    "gs://rollmetrics-ibjjf-vault."
)

VALID_BELTS = ("white", "blue", "purple", "brown", "black")
VALID_UNIFORMS = ("gi", "nogi")
VALID_AGE_DIVS = ("juvenile", "adult", "master")

RATE_LIMIT_MARKERS = (
    "http error 429",
    "too many requests",
    "sign in to confirm you",
    "confirm you're not a bot",
    "confirm you are not a bot",
    "rate-limit",
    "rate limit",
)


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


def _is_compilation_or_unknown(row: dict[str, Any]) -> bool:
    a = str(row.get("athlete_a") or "").strip()
    b = str(row.get("athlete_b") or "").strip()
    title = f"{row.get('title_raw') or ''} {row.get('event_name') or ''}".lower()
    dur = float(row.get("duration_sec") or 0.0)
    if a.lower() in ("", "unknown") and b.lower() in ("", "unknown"):
        return True
    if any(tok in title for tok in ("every match from", "every match in", "compilation", "all matches", "supercut")):
        return True
    return dur > 1500.0


def _load_web_catalog_index(web_catalog_jsonl: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if not web_catalog_jsonl.is_file():
        return index
    for line in web_catalog_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if mid := rec.get("match_id"):
                index[str(mid)] = rec
    return index


def _priority_key(row: dict[str, Any], web_index: dict[str, dict[str, Any]]) -> tuple[int, int, str]:
    mid = str(row["match_id"])
    rec = web_index.get(mid) or {}
    web = rec.get("web") or {}
    found = bool(web.get("found_official_result"))
    has_pts = isinstance(web.get("official_points_a"), int) and isinstance(web.get("official_points_b"), int)
    method = str(web.get("official_method") or "").strip().lower()
    is_sub = "sub" in method
    year = int(row.get("event_year") or 0)
    if found and (has_pts or is_sub):
        tier = 0
    elif found:
        tier = 1
    else:
        tier = 2
    return (tier, -year, mid)


def select_prioritized_ibjjf_candidates(
    catalog_db: Path,
    matches_jsonl: Path,
    web_catalog_jsonl: Path,
) -> tuple[list[dict[str, Any]], int, dict[str, dict[str, Any]]]:
    """Returns (prioritized_candidates, skipped_comp_count, web_index)."""
    existing_vids: set[str] = set()
    if matches_jsonl.is_file():
        with matches_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    if row.get("video_id"):
                        existing_vids.add(str(row["video_id"]))

    web_index = _load_web_catalog_index(web_catalog_jsonl)

    conn = sqlite3.connect(str(catalog_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM matches WHERE source = 'IBJJF'").fetchall()
    finally:
        conn.close()

    seen_vids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    skipped_comp = 0
    for r in rows:
        d = dict(r)
        vid = str(d.get("video_id") or "").strip()
        if not vid or vid in existing_vids or vid in seen_vids:
            continue
        if _is_compilation_or_unknown(d):
            skipped_comp += 1
            continue
        seen_vids.add(vid)
        candidates.append(d)

    candidates.sort(key=lambda row: _priority_key(row, web_index))
    return candidates, skipped_comp, web_index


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
        return {"has_scoreboard": False, "overlay_preset": "none", "reason": "frame_extract_failed", "error": True}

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
        '- "flograppling_lower_bar": wide horizontal scoreboard bar across the bottom (roughly x=0.05..0.95, y=0.79..0.99)\n'
        '- "ibjjf_crown_bottom_left": compact scoreboard box strictly in the bottom-left corner (roughly x=0.00..0.36, y=0.76..1.00)\n'
        '- "ibjjf_top_left_bug": compact scoreboard box strictly in the top-left corner (roughly x=0.00..0.56, y=0.00..0.26)\n'
        '- "smoothcomp_lower_bar": Smoothcomp full-width bottom scoreboard bar (roughly x=0.00..1.00, y=0.81..1.00)\n'
        '- "other": digital scoreboard exists but sits outside all 4 preset regions above (e.g. top-right or bottom-right)\n'
        '- "none": no digital broadcast scoreboard overlay is visible\n\n'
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
            return {"has_scoreboard": False, "overlay_preset": "none", "reason": "detector_parse_error", "error": True}
        preset = str(parsed.get("overlay_preset") or "none").strip()
        has_sb = bool(parsed.get("has_scoreboard"))
        return {
            "has_scoreboard": has_sb,
            "overlay_preset": preset,
            "reason": str(parsed.get("reason") or "")[:80],
            "error": False,
        }
    except Exception as exc:  # noqa: BLE001
        return {"has_scoreboard": False, "overlay_preset": "none", "reason": f"detector_err:{exc}"[:80], "error": True}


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
        "2",
        "--quiet",
        "--no-warnings",
        "-o",
        str(dst_mp4),
        url,
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
        raise RuntimeError(err_msg)
    if not dst_mp4.is_file() or dst_mp4.stat().st_size < 10_000:
        raise RuntimeError(f"Downloaded file missing or empty: {dst_mp4}")


def _is_rate_limit_error(err_text: str) -> bool:
    low = (err_text or "").lower()
    return any(m in low for m in RATE_LIMIT_MARKERS)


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
    web_rec: dict[str, Any] | None,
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
            err_str = str(exc)
            return {
                "match_id": mid,
                "status": "rate_limited" if _is_rate_limit_error(err_str) else "download_failed",
                "reason": err_str[:180],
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

        # 3. Detect broadcast scoreboard overlay
        det = _detect_scoreboard_preset(
            client=client,
            ffmpeg_bin=ffmpeg_bin,
            video_path=raw_mp4,
            duration_sec=actual_dur,
            hint_preset=str(row.get("overlay_preset") or ""),
            model_id=detector_model,
        )
        if det.get("error"):
            return {
                "match_id": mid,
                "status": "detector_failed",
                "reason": str(det.get("reason") or "detector_error"),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        has_sb = bool(det.get("has_scoreboard"))
        preset_name = str(det.get("overlay_preset") or "none").strip()

        gcs_raw_uri = f"{GCS_CLIPS_PREFIX}/{mid}/raw.mp4"
        gcs_masked_uri = ""

        if has_sb:
            if preset_name not in OVERLAY_PRESETS:
                return {
                    "match_id": mid,
                    "status": "skipped_unmapped_scoreboard",
                    "reason": f"preset={preset_name} ({det.get('reason')})",
                    "elapsed_sec": round(time.monotonic() - t0, 1),
                }
            # 4a. Render 100% zero-pixel scoreboard-masked MP4 clip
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

            # 5a. Upload raw.mp4 and masked.mp4 to GCS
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
            footage_type = "broadcast_masked"
            final_preset = preset_name
        else:
            # 5b. No scoreboard overlay: upload raw.mp4 only and mark matside_no_scoreboard
            try:
                _upload_to_gcs(gcloud_bin, raw_mp4, gcs_raw_uri)
            except Exception as exc:  # noqa: BLE001
                return {
                    "match_id": mid,
                    "status": "upload_failed",
                    "reason": str(exc)[:160],
                    "elapsed_sec": round(time.monotonic() - t0, 1),
                }
            footage_type = "matside_no_scoreboard"
            final_preset = "none"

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
            source="IBJJF",
            event_name=event_name,
            event_group=event_group,
            overlay_preset=final_preset,
            license_note=LICENSE_NOTE,
        )
        entry_dict = manifest_entry.model_dump()
        entry_dict["footage_type"] = footage_type
        entry_dict["gcs_raw_uri"] = gcs_raw_uri
        entry_dict["gcs_masked_uri"] = gcs_masked_uri
        entry_dict["duration_sec"] = actual_dur
        entry_dict["leakage_check_passed"] = True
        web_found = bool((web_rec or {}).get("web", {}).get("found_official_result"))
        entry_dict["web_has_official_result"] = web_found

        return {
            "match_id": mid,
            "status": "ok",
            "footage_type": footage_type,
            "overlay_preset": final_preset,
            "web_has_official_result": web_found,
            "duration_sec": actual_dur,
            "entry": entry_dict,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 4 Track B2 IBJJF match prep, masking, and GCS upload.")
    parser.add_argument("--catalog-db", type=Path, default=DEFAULT_CATALOG_DB)
    parser.add_argument("--matches-jsonl", type=Path, default=DEFAULT_MATCHES_JSONL)
    parser.add_argument("--web-catalog-jsonl", type=Path, default=DEFAULT_WEB_CATALOG_JSONL)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--detector-model", type=str, default="gemini-4-hydrogen")
    parser.add_argument("--target-ok", type=int, default=200, help="Target total completed matches in output-jsonl.")
    parser.add_argument("--max-consecutive-rate-limits", type=int, default=6)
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

    candidates, skipped_comp, web_index = select_prioritized_ibjjf_candidates(
        args.catalog_db.resolve(),
        args.matches_jsonl.resolve(),
        args.web_catalog_jsonl.resolve(),
    )

    existing_ok: dict[str, dict[str, Any]] = {}
    if args.resume and args.output_jsonl.is_file():
        with args.output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    existing_ok[str(d["match_id"])] = d

    pending = [c for c in candidates if str(c["match_id"]) not in existing_ok]
    web_found_total = sum(1 for c in candidates if bool((web_index.get(str(c["match_id"])) or {}).get("web", {}).get("found_official_result")))

    print(
        f"[wave4_ibjjf_prep] untapped_named={len(candidates)} skipped_comp={skipped_comp} "
        f"web_official_found={web_found_total} already_done={len(existing_ok)} "
        f"pending={len(pending)} target_ok={args.target_ok} workers={args.workers}",
        flush=True,
    )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    ok_entries: dict[str, dict[str, Any]] = dict(existing_ok)
    lock = threading.Lock()
    rate_limit_stopped = False

    def _flush_jsonl() -> None:
        ordered = [ok_entries[k] for k in sorted(ok_entries)]
        tmp_out = args.output_jsonl.with_suffix(".jsonl.tmp")
        with tmp_out.open("w", encoding="utf-8") as fh:
            for item in ordered:
                fh.write(json.dumps(item, sort_keys=True) + "\n")
        tmp_out.replace(args.output_jsonl)

    max_workers = max(1, min(6, args.workers))
    consecutive_rl = 0
    idx = 0
    in_flight: dict[Future[dict[str, Any]], dict[str, Any]] = {}

    if len(ok_entries) < args.target_ok and pending:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while (in_flight or idx < len(pending)) and not rate_limit_stopped:
                while (
                    len(in_flight) < max_workers
                    and idx < len(pending)
                    and len(ok_entries) + len(in_flight) < args.target_ok + 2
                    and not rate_limit_stopped
                ):
                    row = pending[idx]
                    idx += 1
                    fut = pool.submit(
                        _process_one_match,
                        row,
                        web_rec=web_index.get(str(row["match_id"])),
                        client=client,
                        yt_dlp_bin=yt_dlp_bin,
                        ffmpeg_bin=ffmpeg_bin,
                        ffprobe_bin=ffprobe_bin,
                        gcloud_bin=gcloud_bin,
                        tmp_root=args.tmp_dir,
                        detector_model=args.detector_model,
                    )
                    in_flight[fut] = row

                if not in_flight:
                    break

                done_set, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done_set:
                    in_flight.pop(fut, None)
                    res = fut.result()
                    with lock:
                        results.append(res)
                        status = res["status"]
                        if status == "ok":
                            consecutive_rl = 0
                            ok_entries[res["match_id"]] = res["entry"]
                            _flush_jsonl()
                        elif status == "rate_limited":
                            consecutive_rl += 1
                            if consecutive_rl >= args.max_consecutive_rate_limits:
                                rate_limit_stopped = True
                        else:
                            consecutive_rl = 0

                        detail = res.get("footage_type") or res.get("reason", "")
                        if res.get("overlay_preset") and res.get("overlay_preset") != "none":
                            detail = f"{detail}:{res['overlay_preset']}"
                        print(
                            f"  [ok={len(ok_entries)}/{args.target_ok} tried={len(results)}] "
                            f"{res['match_id']} -> {status} ({detail}) [{res['elapsed_sec']}s]",
                            flush=True,
                        )

                if len(ok_entries) >= args.target_ok:
                    # Let already-launched futures drain cleanly so no temp dirs leak, then stop.
                    for fut in list(in_flight):
                        res = fut.result()
                        in_flight.pop(fut, None)
                        with lock:
                            results.append(res)
                            if res["status"] == "ok":
                                ok_entries[res["match_id"]] = res["entry"]
                                _flush_jsonl()
                    break

    _flush_jsonl()
    shutil.rmtree(args.tmp_dir, ignore_errors=True)

    status_counts = Counter(r["status"] for r in results)
    footage_counts = Counter(e.get("footage_type", "unknown") for e in ok_entries.values())
    preset_counts = Counter(e.get("overlay_preset", "none") for e in ok_entries.values())
    web_ok_count = sum(1 for e in ok_entries.values() if e.get("web_has_official_result"))

    summary = {
        "untapped_named_candidates": len(candidates),
        "skipped_compilations": skipped_comp,
        "web_official_found_total": web_found_total,
        "already_done_before_run": len(existing_ok),
        "processed_this_run": len(results),
        "rate_limit_stopped": rate_limit_stopped,
        "total_candidates_written": len(ok_entries),
        "candidates_with_web_official_result": web_ok_count,
        "status_counts": dict(status_counts),
        "footage_type_counts": dict(footage_counts),
        "overlay_preset_counts": dict(preset_counts),
        "results": [{k: v for k, v in r.items() if k != "entry"} for r in results],
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[wave4_ibjjf_prep] DONE: total_written={len(ok_entries)} "
        f"footage={dict(footage_counts)} statuses={dict(status_counts)} "
        f"rate_limit_stopped={rate_limit_stopped}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
