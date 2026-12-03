#!/usr/bin/env python3
"""Wave 4 Track B1: Migrate legacy scoreboard_v1-only broadcast bouts for scoreboard_v2.

Identifies all bouts in ``knowledge_base/evals/scoreboard_v1/matches.jsonl`` whose
``video_id`` is not already in ``knowledge_base/evals/scoreboard_v2/matches.jsonl``,
downloads 720p MP4s (falling back to local ``data/runtime/eval_media`` if needed),
slices each bout to its exact ``[start_sec, end_sec]`` window, verifies broadcast
scoreboard presence and overlay preset, renders 100% zero-pixel masked clips via
``masking.py``, uploads ``raw.mp4`` + ``masked.mp4`` to GCS, builds 1380x500 OCR
cards + 8s end-of-fight GIFs, runs Apple Vision backward clock scan + Gemini 4 Neon
scoreboard OCR, runs Gemini 4 Hydrogen Google Search Grounding Web Catalog lookup,
and writes all outputs to ``wave4_v1_*`` files without touching canonical v2 files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dotenv import load_dotenv
from google import genai
from rollmetrics.evals.scoreboard_bench.masking import create_masked_video_clip
from rollmetrics.evals.scoreboard_bench.schema import (
    OVERLAY_PRESETS,
    MatchManifestEntry,
    ScoreboardLeakageError,
)
from wave3_ingest_and_mask import (
    GCS_CLIPS_PREFIX,
    LICENSE_NOTE,
    _clean_athlete_name,
    _detect_scoreboard_preset,
    _download_720p_mp4,
    _find_binary,
    _normalize_age_division,
    _normalize_belt,
    _normalize_uniform,
    _probe_duration,
    _slugify,
    _upload_to_gcs,
)
from wave3_ocr_and_cards import (
    DEFAULT_BUCKET,
    _build_end_gif,
    _build_scoreboard_card,
    _gcs_upload,
    _locate_key_timestamps,
    _run_neon_scoreboard_ocr,
)
from wave3_ocr_and_cards import (
    DEFAULT_MODEL as DEFAULT_OCR_MODEL,
)
from wave3_web_search import _norm_method, _query_match_web

DEFAULT_V1_MATCHES = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v1" / "matches.jsonl"
DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
DEFAULT_EVAL_MEDIA_DIR = REPO_ROOT / "data" / "runtime" / "eval_media"
DEFAULT_TMP_DIR = REPO_ROOT / "data" / "runtime" / "wave4_v1_tmp"
DEFAULT_REPORT_JSON = REPO_ROOT / "data" / "runtime" / "wave4_v1_migrate_report.json"


def select_v1_only_bouts(v1_matches_path: Path, v2_matches_path: Path) -> list[dict[str, Any]]:
    """Returns all v1 bout rows whose video_id is not already in scoreboard_v2."""
    v2_vids: set[str] = set()
    if v2_matches_path.is_file():
        for line in v2_matches_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("video_id"):
                    v2_vids.add(str(row["video_id"]))

    bouts: list[dict[str, Any]] = []
    seen_mids: set[str] = set()
    for line in v1_matches_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        vid = str(row.get("video_id") or "").strip()
        mid = str(row.get("match_id") or "").strip()
        if not vid or not mid or vid in v2_vids or mid in seen_mids:
            continue
        seen_mids.add(mid)
        bouts.append(row)
    return bouts


def _slice_bout_mp4(
    ffmpeg_bin: str,
    src_video: Path,
    start_sec: float,
    end_sec: float,
    dst_mp4: Path,
) -> None:
    """Extracts a frame-accurate standalone MP4 clip for [start_sec, end_sec]."""
    dur = max(1.0, float(end_sec) - float(start_sec))
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-i",
        str(src_video),
        "-t",
        f"{dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
    if not dst_mp4.is_file() or dst_mp4.stat().st_size < 10_000:
        raise RuntimeError(f"Sliced bout clip missing or empty: {dst_mp4}")


def _acquire_source_video(
    vid: str,
    sample_url: str,
    *,
    yt_dlp_bin: str,
    ffmpeg_bin: str,
    eval_media_dir: Path,
    video_work_dir: Path,
) -> tuple[Path, str]:
    """Downloads 720p MP4 from YouTube, or uses pre-clipped/local fallback if needed.

    Returns (path_to_source_mp4, acquisition_source).
    """
    local_mp4 = eval_media_dir / f"{vid}.mp4"

    # Mastermind Cup clips are already pre-clipped from multi-hour YouTube livestreams
    if vid.startswith("mc9-"):
        if local_mp4.is_file():
            return local_mp4, "local_preclipped"
        raise RuntimeError(f"Missing local pre-clipped video: {local_mp4}")

    # Standard 11-char YouTube ID: download clean 720p MP4 into temp dir
    yt_url = f"https://www.youtube.com/watch?v={vid}"
    dst_src = video_work_dir / f"{vid}_src.mp4"
    try:
        _download_720p_mp4(yt_dlp_bin, yt_url, dst_src)
        return dst_src, "yt_dlp_720p"
    except Exception as dl_exc:
        # Fallback 1: local eval_media/{vid}.mp4
        if local_mp4.is_file() and local_mp4.stat().st_size > 10_000:
            return local_mp4, f"local_fallback_after_ytdlp_err:{str(dl_exc)[:60]}"
        # Fallback 2: mux split streams if present in eval_media (e.g., 3mf7jDcht_8)
        vid_parts = sorted(eval_media_dir.glob(f"{vid}.f*.mp4"))
        aud_parts = sorted(eval_media_dir.glob(f"{vid}.f*.m4a"))
        if vid_parts:
            cmd = [ffmpeg_bin, "-y", "-i", str(vid_parts[0])]
            if aud_parts:
                cmd += ["-i", str(aud_parts[0]), "-c:v", "copy", "-c:a", "copy"]
            else:
                cmd += ["-c:v", "copy", "-an"]
            cmd += ["-movflags", "+faststart", str(dst_src)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
            if dst_src.is_file() and dst_src.stat().st_size > 10_000:
                return dst_src, "local_mux_fallback"
        raise RuntimeError(f"YouTube download failed ({dl_exc}) and no local fallback for {vid}") from dl_exc


def _process_one_bout(
    row: dict[str, Any],
    src_video: Path,
    acq_source: str,
    *,
    client: Any,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    gcloud_bin: str,
    tmp_root: Path,
    local_cache_dir: Path,
    bucket: str,
    detector_model: str,
    ocr_model: str,
) -> dict[str, Any]:
    mid = str(row["match_id"])
    vid = str(row["video_id"])
    url = str(row.get("url") or f"https://www.youtube.com/watch?v={vid}")
    start_sec = float(row.get("start_sec") or 0.0)
    end_sec = float(row.get("end_sec") or 0.0)
    hint_preset = str(row.get("overlay_preset") or "flograppling_lower_bar")

    bout_dir = Path(tempfile.mkdtemp(prefix=f"w4v1_{mid}_", dir=str(tmp_root)))
    raw_mp4 = bout_dir / "raw.mp4"
    masked_mp4 = bout_dir / "masked.mp4"
    t0 = time.monotonic()

    try:
        # 1. Check source duration and clamp end_sec
        src_dur = _probe_duration(ffprobe_bin, src_video)
        if end_sec <= start_sec or end_sec > src_dur + 2.0:
            end_sec = min(end_sec, src_dur) if end_sec > start_sec else src_dur
        planned_dur = end_sec - start_sec
        if planned_dur <= 10.0 or planned_dur > 1500.0:
            return {
                "match_id": mid,
                "status": "skipped_duration",
                "reason": f"planned_dur={planned_dur:.1f}s (src_dur={src_dur:.1f}s)",
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        # 2. Slice standalone raw.mp4 for this bout
        _slice_bout_mp4(ffmpeg_bin, src_video, start_sec, end_sec, raw_mp4)
        actual_dur = _probe_duration(ffprobe_bin, raw_mp4)
        if actual_dur <= 10.0 or actual_dur > 1500.0:
            return {
                "match_id": mid,
                "status": "skipped_duration",
                "reason": f"actual_dur={actual_dur:.1f}s",
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }

        # 3. Verify broadcast scoreboard overlay & preset
        det = _detect_scoreboard_preset(
            client=client,
            ffmpeg_bin=ffmpeg_bin,
            video_path=raw_mp4,
            duration_sec=actual_dur,
            hint_preset=hint_preset,
            model_id=detector_model,
        )
        preset_name = str(det.get("overlay_preset") or "none")
        if not det.get("has_scoreboard") or preset_name not in OVERLAY_PRESETS:
            # Trust known v1 Smoothcomp/FloGrappling preset only if detector had a transient error
            if str(det.get("reason") or "").startswith("detector_") and hint_preset in OVERLAY_PRESETS:
                preset_name = hint_preset
            else:
                return {
                    "match_id": mid,
                    "status": "skipped_no_scoreboard",
                    "reason": f"preset={preset_name} ({det.get('reason')})",
                    "elapsed_sec": round(time.monotonic() - t0, 1),
                }

        # 4. Render 100% zero-pixel scoreboard-masked MP4 clip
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

        # 5. Upload raw.mp4 and masked.mp4 to GCS
        gcs_raw_uri = f"{GCS_CLIPS_PREFIX}/{mid}/raw.mp4"
        gcs_masked_uri = f"{GCS_CLIPS_PREFIX}/{mid}/masked.mp4"
        _upload_to_gcs(gcloud_bin, raw_mp4, gcs_raw_uri)
        _upload_to_gcs(gcloud_bin, masked_mp4, gcs_masked_uri)

        # 6. Build schema-validated candidate manifest entry
        event_name = str(row.get("event_name") or "IBJJF Championship").strip()
        event_group = str(row.get("event_group") or "").strip() or _slugify(event_name)
        division = str(row.get("division") or "unknown unknown").strip() or "unknown unknown"
        belt = _normalize_belt(str(row.get("belt") or ""), event_name, division)
        uniform = _normalize_uniform(str(row.get("uniform") or ""), division, event_name)
        age_div = _normalize_age_division(str(row.get("age_division") or ""), event_name, division)
        athlete_a = _clean_athlete_name(str(row.get("athlete_a") or "Unknown"))
        athlete_b = _clean_athlete_name(str(row.get("athlete_b") or "Unknown"))
        a_app = str(row.get("athlete_a_appearance") or ("Blue Gi" if uniform == "gi" else "Rashguard A")).strip()
        b_app = str(row.get("athlete_b_appearance") or ("White Gi" if uniform == "gi" else "Rashguard B")).strip()

        manifest_entry = MatchManifestEntry(
            match_id=mid,
            video_id=vid,
            url=url,
            start_sec=0.0,
            end_sec=actual_dur,
            athlete_a=athlete_a,
            athlete_b=athlete_b,
            athlete_a_appearance=a_app,
            athlete_b_appearance=b_app,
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
        entry_dict["v1_source_start_sec"] = start_sec
        entry_dict["v1_source_end_sec"] = end_sec
        entry_dict["acquisition_source"] = acq_source

        # 7. Apple Vision backward clock scan + 1380x500 card + 8s GIF + Gemini 4 Neon OCR
        open_ts, end_ts, hand_ts, open_img, end_img, hand_img = _locate_key_timestamps(
            ffmpeg_bin,
            raw_mp4,
            actual_dur,
            preset_name,
            bout_dir,
            hint_start_sec=0.0,
        )
        card_jpg = bout_dir / f"{mid}.jpg"
        end_gif = bout_dir / f"{mid}_end.gif"
        tight_crop_bytes = _build_scoreboard_card(
            mid, "wave4_v1", preset_name, open_img, end_img, hand_img, card_jpg
        )
        _build_end_gif(ffmpeg_bin, raw_mp4, end_ts, actual_dur, end_gif, bout_dir)

        ocr = _run_neon_scoreboard_ocr(client, card_jpg, tight_crop_bytes, entry_dict, model_id=ocr_model)

        local_cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(card_jpg, local_cache_dir / f"{mid}.jpg")
        shutil.copy2(end_gif, local_cache_dir / f"{mid}_end.gif")

        card_obj = f"ocr_cards/{mid}.jpg"
        gif_obj = f"ocr_cards/{mid}_end.gif"
        _gcs_upload(gcloud_bin, card_jpg, f"{bucket.rstrip('/')}/{card_obj}")
        _gcs_upload(gcloud_bin, end_gif, f"{bucket.rstrip('/')}/{gif_obj}")

        ocr_record = {
            "match_id": mid,
            "video_id": vid,
            "url": url,
            "source": str(entry_dict["source"]),
            "origin": "wave4_v1_candidates",
            "event_name": event_name,
            "event_group": event_group,
            "division": division,
            "split": "wave4_v1",
            "uniform": uniform,
            "belt": belt,
            "overlay_preset": preset_name,
            "duration_sec": round(actual_dur, 1),
            "active_bout_start_sec": 0.0,
            "active_bout_end_sec": round(end_ts, 1),
            "card_open_sec": open_ts,
            "card_hand_raise_sec": hand_ts,
            "scoreboard_visible": ocr["scoreboard_visible"],
            "athlete_a_name": ocr["athlete_a_name"],
            "athlete_b_name": ocr["athlete_b_name"],
            "clock_at_end": ocr["clock_at_end"],
            "athlete_a_appearance": ocr["athlete_a_appearance"],
            "athlete_b_appearance": ocr["athlete_b_appearance"],
            "draft_points_a": ocr["draft_points_a"],
            "draft_adv_a": ocr["draft_adv_a"],
            "draft_pen_a": ocr["draft_pen_a"],
            "draft_points_b": ocr["draft_points_b"],
            "draft_adv_b": ocr["draft_adv_b"],
            "draft_pen_b": ocr["draft_pen_b"],
            "draft_winner": ocr["draft_winner"],
            "draft_method": ocr["draft_method"],
            "ocr_confidence": ocr["ocr_confidence"],
            "ocr_notes": ocr["ocr_notes"],
            "gcs_card_object": card_obj,
            "gcs_gif_object": gif_obj,
            "gcs_raw_uri": gcs_raw_uri,
            "gcs_masked_uri": gcs_masked_uri,
        }

        return {
            "match_id": mid,
            "status": "ok",
            "overlay_preset": preset_name,
            "duration_sec": actual_dur,
            "acquisition_source": acq_source,
            "entry": entry_dict,
            "ocr_record": ocr_record,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "match_id": mid,
            "status": "error",
            "reason": str(exc)[:220],
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
    finally:
        shutil.rmtree(bout_dir, ignore_errors=True)


def _write_candidates_jsonl(out_path: Path, entries_by_id: dict[str, dict[str, Any]]) -> None:
    ordered = [entries_by_id[k] for k in sorted(entries_by_id)]
    tmp_out = out_path.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as fh:
        for item in ordered:
            fh.write(json.dumps(item, sort_keys=True) + "\n")
    tmp_out.replace(out_path)


def _write_ocr_drafts_json(
    out_path: Path,
    ocr_by_id: dict[str, dict[str, Any]],
    errors_by_id: dict[str, str],
) -> None:
    all_items = [ocr_by_id[k] for k in sorted(ocr_by_id)]
    visible_items = [it for it in all_items if it.get("scoreboard_visible", True)]
    no_sb_items = [it for it in all_items if not it.get("scoreboard_visible", True)]
    payload = {
        "version": "wave4_v1_ocr_drafts_v1",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "count": len(visible_items),
        "total_processed": len(all_items),
        "skipped_no_scoreboard_count": len(no_sb_items),
        "error_count": len(errors_by_id),
        "items": visible_items,
        "no_scoreboard_items": no_sb_items,
        "errors": errors_by_id,
    }
    tmp_out = out_path.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_out.replace(out_path)


def run_web_catalog_search(
    client: Any,
    bouts: list[dict[str, Any]],
    out_path: Path,
    *,
    model_id: str = "gemini-4-hydrogen",
    workers: int = 12,
) -> dict[str, Any]:
    """Runs Gemini 4 Hydrogen Google Search Grounding on all bouts."""
    cached: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := obj.get("match_id"):
                    cached[str(mid)] = obj

    todo = [b for b in bouts if str(b["match_id"]) not in cached]
    print(f"[wave4_v1_web] total={len(bouts)} cached={len(cached)} todo={len(todo)}", flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            fut_map = {ex.submit(_query_match_web, client, b, model_id=model_id): b for b in todo}
            for done, fut in enumerate(as_completed(fut_map), start=1):
                b = fut_map[fut]
                mid = str(b["match_id"])
                web = fut.result()
                cached[mid] = {
                    "match_id": mid,
                    "video_id": str(b.get("video_id") or ""),
                    "source": str(b.get("source") or ""),
                    "source_prefix": mid.split("-")[0],
                    "athlete_a": str(b.get("athlete_a") or ""),
                    "athlete_b": str(b.get("athlete_b") or ""),
                    "event_name": str(b.get("event_name") or ""),
                    "title_raw": f"{b.get('athlete_a', '')} vs {b.get('athlete_b', '')} - {b.get('event_name', '')}",
                    "web": web,
                    "queried_at": dt.datetime.now(dt.UTC).isoformat(),
                }
                if done % 10 == 0 or done == len(todo):
                    found_n = sum(1 for v in cached.values() if v.get("web", {}).get("found_official_result"))
                    print(f"  [web {done:2d}/{len(todo)}] found={found_n}/{len(cached)}", flush=True)

    ordered = [cached[str(b["match_id"])] for b in bouts if str(b["match_id"]) in cached]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".jsonl.tmp")
    tmp_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
        encoding="utf-8",
    )
    tmp_out.replace(out_path)

    counts = Counter()
    for r in ordered:
        web = r.get("web") or {}
        counts["total"] += 1
        if web.get("found_official_result"):
            counts["found"] += 1
            if _norm_method(str(web.get("official_method") or "")) == "submission":
                counts["submissions"] += 1
        if isinstance(web.get("official_points_a"), int) and isinstance(web.get("official_points_b"), int):
            counts["exact_points"] += 1
    print(f"[wave4_v1_web] DONE: {dict(counts)} -> {out_path}", flush=True)
    return dict(counts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 4 Track B1: Migrate scoreboard_v1-only broadcast bouts.")
    parser.add_argument("--v1-matches", type=Path, default=DEFAULT_V1_MATCHES)
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--eval-media-dir", type=Path, default=DEFAULT_EVAL_MEDIA_DIR)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--video-workers", type=int, default=3)
    parser.add_argument("--web-workers", type=int, default=12)
    parser.add_argument("--detector-model", default="gemini-4-hydrogen")
    parser.add_argument("--ocr-model", default=DEFAULT_OCR_MODEL)
    parser.add_argument("--skip-web", action="store_true")
    parser.add_argument("--skip-media", action="store_true")
    parser.add_argument("--limit-videos", type=int, default=0)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = (os.getenv("ROLLMETRICS_GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY / ROLLMETRICS_GEMINI_API_KEY is required.")
    client = genai.Client(api_key=api_key)

    yt_dlp_bin = _find_binary("yt-dlp")
    ffmpeg_bin = _find_binary("ffmpeg")
    ffprobe_bin = _find_binary("ffprobe")
    gcloud_bin = _find_binary("gcloud")

    v2_dir = args.v2_dir.resolve()
    candidates_out = v2_dir / "wave4_v1_candidates.jsonl"
    ocr_out = v2_dir / "wave4_v1_ocr_drafts.json"
    web_out = v2_dir / "wave4_v1_web_catalog.jsonl"
    local_cache_dir = REPO_ROOT / "data" / "runtime" / "encyclopedia" / "ocr_cards"

    bouts = select_v1_only_bouts(args.v1_matches.resolve(), v2_dir / "matches.jsonl")
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bouts:
        by_vid[str(b["video_id"])].append(b)
    vids_sorted = sorted(by_vid.keys())
    if args.limit_videos > 0:
        vids_sorted = vids_sorted[: args.limit_videos]
        bouts = [b for vid in vids_sorted for b in by_vid[vid]]

    print(
        f"[wave4_v1] Found {len(bouts)} v1-only bouts across {len(vids_sorted)} unique video_ids",
        flush=True,
    )

    web_summary: dict[str, Any] = {}
    if not args.skip_web:
        web_summary = run_web_catalog_search(
            client, bouts, web_out, model_id=args.detector_model, workers=args.web_workers
        )

    if args.skip_media:
        return 0

    # Resume existing candidate & OCR checkpoints
    entries_by_id: dict[str, dict[str, Any]] = {}
    if candidates_out.is_file():
        for ln in candidates_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                entries_by_id[str(d["match_id"])] = d

    ocr_by_id: dict[str, dict[str, Any]] = {}
    errors_by_id: dict[str, str] = {}
    if ocr_out.is_file():
        prev = json.loads(ocr_out.read_text(encoding="utf-8"))
        for it in list(prev.get("items") or []) + list(prev.get("no_scoreboard_items") or []):
            if mid_p := it.get("match_id"):
                ocr_by_id[str(mid_p)] = it

    pending_vids: list[str] = []
    for vid in vids_sorted:
        vid_pending = [
            b for b in by_vid[vid] if str(b["match_id"]) not in entries_by_id or str(b["match_id"]) not in ocr_by_id
        ]
        if vid_pending:
            pending_vids.append(vid)

    print(
        f"[wave4_v1_media] already_done_candidates={len(entries_by_id)} already_done_ocr={len(ocr_by_id)} "
        f"pending_videos={len(pending_vids)} workers={args.video_workers}",
        flush=True,
    )

    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    all_results: list[dict[str, Any]] = []

    def _process_video_group(vid: str) -> list[dict[str, Any]]:
        group_bouts = by_vid[vid]
        todo_bouts = [
            b for b in group_bouts if str(b["match_id"]) not in entries_by_id or str(b["match_id"]) not in ocr_by_id
        ]
        if not todo_bouts:
            return []

        vid_work_dir = Path(tempfile.mkdtemp(prefix=f"w4v1_src_{vid}_", dir=str(args.tmp_dir)))
        group_results: list[dict[str, Any]] = []
        try:
            try:
                src_video, acq_source = _acquire_source_video(
                    vid,
                    str(todo_bouts[0].get("url") or ""),
                    yt_dlp_bin=yt_dlp_bin,
                    ffmpeg_bin=ffmpeg_bin,
                    eval_media_dir=args.eval_media_dir.resolve(),
                    video_work_dir=vid_work_dir,
                )
            except Exception as exc:  # noqa: BLE001
                for b in todo_bouts:
                    mid = str(b["match_id"])
                    r = {"match_id": mid, "status": "download_failed", "reason": str(exc)[:200], "elapsed_sec": 0.0}
                    group_results.append(r)
                    with lock:
                        errors_by_id[mid] = r["reason"]
                        all_results.append(r)
                        _write_ocr_drafts_json(ocr_out, ocr_by_id, errors_by_id)
                print(f"  [VIDEO FAIL] {vid}: {exc}", flush=True)
                return group_results

            print(f"  [VIDEO READY] {vid} ({acq_source}) -> processing {len(todo_bouts)} bout(s)", flush=True)
            for b in todo_bouts:
                res = _process_one_bout(
                    b,
                    src_video,
                    acq_source,
                    client=client,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    gcloud_bin=gcloud_bin,
                    tmp_root=args.tmp_dir,
                    local_cache_dir=local_cache_dir,
                    bucket=args.bucket,
                    detector_model=args.detector_model,
                    ocr_model=args.ocr_model,
                )
                group_results.append(res)
                with lock:
                    all_results.append(res)
                    mid = res["match_id"]
                    if res["status"] == "ok":
                        entries_by_id[mid] = res["entry"]
                        ocr_by_id[mid] = res["ocr_record"]
                        errors_by_id.pop(mid, None)
                        _write_candidates_jsonl(candidates_out, entries_by_id)
                        _write_ocr_drafts_json(ocr_out, ocr_by_id, errors_by_id)
                        oc = res["ocr_record"]
                        print(
                            f"    [OK] {mid} ({res['overlay_preset']}, {res['duration_sec']:.0f}s) | "
                            f"{oc['athlete_a_name']} vs {oc['athlete_b_name']} "
                            f"pts={oc['draft_points_a']}-{oc['draft_points_b']} "
                            f"adv={oc['draft_adv_a']}-{oc['draft_adv_b']} "
                            f"pen={oc['draft_pen_a']}-{oc['draft_pen_b']} "
                            f"clk={oc['clock_at_end']} win={oc['draft_winner']}({oc['draft_method']}) "
                            f"[{res['elapsed_sec']}s]",
                            flush=True,
                        )
                    else:
                        errors_by_id[mid] = f"{res['status']}: {res.get('reason', '')}"
                        _write_ocr_drafts_json(ocr_out, ocr_by_id, errors_by_id)
                        print(
                            f"    [{res['status'].upper()}] {mid}: {res.get('reason', '')} [{res['elapsed_sec']}s]",
                            flush=True,
                        )
            return group_results
        finally:
            shutil.rmtree(vid_work_dir, ignore_errors=True)

    with ThreadPoolExecutor(max_workers=max(1, args.video_workers)) as pool:
        futs = {pool.submit(_process_video_group, vid): vid for vid in pending_vids}
        for fut in as_completed(futs):
            fut.result()

    _write_candidates_jsonl(candidates_out, entries_by_id)
    _write_ocr_drafts_json(ocr_out, ocr_by_id, errors_by_id)
    shutil.rmtree(args.tmp_dir, ignore_errors=True)

    status_counts = Counter(r["status"] for r in all_results)
    visible_ocr = sum(1 for v in ocr_by_id.values() if v.get("scoreboard_visible", True))
    summary = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "total_v1_only_bouts": len(bouts),
        "unique_video_ids": len(vids_sorted),
        "ingested_and_masked": len(entries_by_id),
        "ocr_total": len(ocr_by_id),
        "ocr_visible_scoreboard": visible_ocr,
        "error_or_skip_count": len(errors_by_id),
        "run_status_counts": dict(status_counts),
        "web_catalog_summary": web_summary,
        "errors": errors_by_id,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[wave4_v1] COMPLETE: {json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
