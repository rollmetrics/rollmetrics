#!/usr/bin/env python3
"""Track 1 Stream Scout: harvest deduplicated full-day live HUD mat streams and HUD templates.

Writes ONLY to knowledge_base/evals/scoreboard_v2/factory_staging/.
Never modifies canonical matches.jsonl, labels.jsonl, splits.json, or predictions_cache.jsonl.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCOREBOARD_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
STAGING_DIR = SCOREBOARD_V2_DIR / "factory_staging"
HUD_SAMPLES_DIR = STAGING_DIR / "hud_samples"
STREAM_QUEUE_PATH = STAGING_DIR / "stream_queue.jsonl"
HUD_TEMPLATES_PATH = STAGING_DIR / "hud_templates.json"

CORE_HUD_FAMILIES = (
    "ibjjf_hud",
    "cbjj_hud",
    "smoothcomp_pbjjf",
    "smoothcomp_sauevents",
)

PILOT_MIN_SEC = 3 * 3600  # 3h
PILOT_MAX_SEC = 9 * 3600  # 9h
SCALE_MIN_SEC = 3600      # 1h
PILOT_PER_FAMILY = 4
MIN_SCALE_STREAMS = 200
EST_BOUTS_PER_HOUR = 4.5

NON_MAT_TITLE_RE = re.compile(
    r"\b(podium|award|ceremony|weigh[\s-]?in|rules?\s+meeting|interview|podcast|promo|trailer|"
    r"press\s+conference|highlights?|recap|warm[\s-]?up|opening\s+ceremony|seminars?)\b",
    re.IGNORECASE,
)
MAT_RE = re.compile(r"\b(?:mat|area|tapete|tatame)\s*#?\s*(\d{1,2})\b", re.IGNORECASE)


@dataclass(frozen=True)
class ChannelSource:
    channel_handle: str
    channel_name: str
    tab_url: str
    hud_family: str
    is_core: bool
    playlist_cap: int = 80


CHANNEL_SOURCES: tuple[ChannelSource, ...] = (
    # Core HUD family 1: ibjjf_hud
    ChannelSource(
        channel_handle="@ibjjf.tv_03",
        channel_name="IBJJF TV 03",
        tab_url="https://www.youtube.com/@ibjjf.tv_03/streams",
        hud_family="ibjjf_hud",
        is_core=True,
        playlist_cap=80,
    ),
    ChannelSource(
        channel_handle="@ibjjf.tv_05",
        channel_name="IBJJF TV 05",
        tab_url="https://www.youtube.com/@ibjjf.tv_05/streams",
        hud_family="ibjjf_hud",
        is_core=True,
        playlist_cap=60,
    ),
    ChannelSource(
        channel_handle="@ibjjf.tv_07",
        channel_name="IBJJF TV 07",
        tab_url="https://www.youtube.com/@ibjjf.tv_07/streams",
        hud_family="ibjjf_hud",
        is_core=True,
        playlist_cap=60,
    ),
    # Core HUD family 2: cbjj_hud
    ChannelSource(
        channel_handle="@cbjj.tv_01",
        channel_name="CBJJ TV 01",
        tab_url="https://www.youtube.com/@cbjj.tv_01/streams",
        hud_family="cbjj_hud",
        is_core=True,
        playlist_cap=80,
    ),
    ChannelSource(
        channel_handle="@cbjj.tv_02",
        channel_name="CBJJ TV 02",
        tab_url="https://www.youtube.com/@cbjj.tv_02/streams",
        hud_family="cbjj_hud",
        is_core=True,
        playlist_cap=80,
    ),
    # Core HUD family 3: smoothcomp_pbjjf
    ChannelSource(
        channel_handle="@pbjjf",
        channel_name="PBJJF",
        tab_url="https://www.youtube.com/@pbjjf/streams",
        hud_family="smoothcomp_pbjjf",
        is_core=True,
        playlist_cap=100,
    ),
    # Core HUD family 4: smoothcomp_sauevents
    ChannelSource(
        channel_handle="UC-0zDyf0aTF_tqyW4KM9OQQ",
        channel_name="SauEvents Quebec",
        tab_url="https://www.youtube.com/channel/UC-0zDyf0aTF_tqyW4KM9OQQ/streams",
        hud_family="smoothcomp_sauevents",
        is_core=True,
        playlist_cap=100,
    ),
    # Scale channels (10x autonomous expansion)
    ChannelSource(
        channel_handle="@ajptour_",
        channel_name="AJP Tour",
        tab_url="https://www.youtube.com/@ajptour_/streams",
        hud_family="ajp_hud",
        is_core=False,
        playlist_cap=80,
    ),
    ChannelSource(
        channel_handle="UCMTRpX7RBDiuzwdUMLwTQ2w",
        channel_name="FIJJD",
        tab_url="https://www.youtube.com/channel/UCMTRpX7RBDiuzwdUMLwTQ2w/streams",
        hud_family="smoothcomp_fijjd",
        is_core=False,
        playlist_cap=60,
    ),
    ChannelSource(
        channel_handle="UCSRfS4c3A2x-oyU6fc5rJGA",
        channel_name="American Grappling Federation (AGF)",
        tab_url="https://www.youtube.com/channel/UCSRfS4c3A2x-oyU6fc5rJGA/videos",
        hud_family="smoothcomp_agf",
        is_core=False,
        playlist_cap=80,
    ),
    ChannelSource(
        channel_handle="UCSRfS4c3A2x-oyU6fc5rJGA",
        channel_name="American Grappling Federation (AGF)",
        tab_url="https://www.youtube.com/channel/UCSRfS4c3A2x-oyU6fc5rJGA/streams",
        hud_family="smoothcomp_agf",
        is_core=False,
        playlist_cap=40,
    ),
)


def _find_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"):
        candidate = Path(prefix) / name
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"Required binary not found on PATH: {name}")


def load_existing_video_ids() -> set[str]:
    """Collects all video IDs already present in canonical dataset files to avoid overlap."""
    existing: set[str] = set()
    for fname in ("matches.jsonl", "canonical_dataset.jsonl"):
        path = SCOREBOARD_V2_DIR / fname
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                vid = row.get("video_id")
                if isinstance(vid, str) and vid.strip():
                    existing.add(vid.strip())
    return existing


def infer_uniform_hint(title: str) -> str:
    lower = title.lower()
    if any(tok in lower for tok in ("no-gi", "no gi", "nogi", "sem kimono")):
        return "nogi"
    if any(tok in lower for tok in ("gi ", " gi", "kimono")):
        return "gi"
    return "mixed"


def infer_mat_hint(title: str) -> str:
    m = MAT_RE.search(title)
    if m:
        return f"Mat {m.group(1)}"
    return "unknown"


def infer_event_hint(title: str) -> str:
    cleaned = re.sub(r"\[[^\]]+\]", " ", title)
    cleaned = re.split(r"\s*[|]\s*|\s+-\s+Mat\b", cleaned, maxsplit=1)[0]
    cleaned = re.sub(r"\b(?:mat|area|tapete|tatame)\s*#?\s*\d{1,2}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|:/")
    return cleaned[:100] if cleaned else title[:100]


def fetch_channel_entries(source: ChannelSource, yt_dlp_bin: str) -> list[dict[str, Any]]:
    """Enumerates a YouTube channel tab with yt-dlp --flat-playlist --dump-json."""
    cmd = [
        yt_dlp_bin,
        "--flat-playlist",
        "--dump-json",
        "--no-warnings",
        "--ignore-errors",
        "--playlist-end",
        str(source.playlist_cap),
        source.tab_url,
    ]
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    items: list[dict[str, Any]] = []
    now_iso = datetime.now(UTC).isoformat()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        video_id = str(raw.get("id") or "").strip()
        if not video_id or len(video_id) != 11:
            continue
        duration = raw.get("duration")
        if not isinstance(duration, (int, float)) or duration < SCALE_MIN_SEC:
            continue
        live_status = str(raw.get("live_status") or "").lower()
        if live_status in ("is_live", "is_upcoming", "post_live"):
            continue
        availability = str(raw.get("availability") or "public").lower()
        if availability not in ("public", "unlisted", ""):
            continue
        title = str(raw.get("title") or "").strip()
        if not title or NON_MAT_TITLE_RE.search(title):
            continue
        url = f"https://www.youtube.com/watch?v={video_id}"
        items.append(
            {
                "video_id": video_id,
                "url": url,
                "title": title,
                "channel_handle": source.channel_handle,
                "channel_name": source.channel_name,
                "hud_family": source.hud_family,
                "is_core_family": source.is_core,
                "duration_sec": round(duration),
                "duration_hours": round(duration / 3600.0, 2),
                "uniform_hint": infer_uniform_hint(title),
                "event_hint": infer_event_hint(title),
                "mat_hint": infer_mat_hint(title),
                "estimated_bouts": round((duration / 3600.0) * EST_BOUTS_PER_HOUR),
                "availability": availability or "public",
                "discovered_at": now_iso,
            }
        )
    return items


def select_pilot_and_scale_queue(
    raw_items: list[dict[str, Any]],
    excluded_video_ids: set[str],
) -> list[dict[str, Any]]:
    """Deduplicates streams and selects 16 diverse pilot streams (4 per core HUD family) + scale queue."""
    deduped: list[dict[str, Any]] = []
    seen_ids: set[str] = set(excluded_video_ids)
    for item in raw_items:
        vid = item["video_id"]
        if vid in seen_ids:
            continue
        seen_ids.add(vid)
        deduped.append(item)

    by_family: dict[str, list[dict[str, Any]]] = {}
    for item in deduped:
        by_family.setdefault(item["hud_family"], []).append(item)

    pilot_by_family: dict[str, list[dict[str, Any]]] = {}
    selected_pilot_ids: set[str] = set()

    for fam in CORE_HUD_FAMILIES:
        candidates = [
            it
            for it in by_family.get(fam, [])
            if PILOT_MIN_SEC <= it["duration_sec"] <= PILOT_MAX_SEC
        ]
        # Prefer 4h-7h sweet spot, distinct events, distinct channels, and Gi/No-Gi variety
        chosen: list[dict[str, Any]] = []
        used_events: set[str] = set()
        used_channels: set[str] = set()

        pool = list(candidates)
        while len(chosen) < PILOT_PER_FAMILY and pool:
            pool.sort(
                key=lambda it, evs=used_events, chs=used_channels: (
                    0 if it["event_hint"].lower() not in evs else 1,
                    0 if it["channel_handle"].lower() not in chs else 1,
                    0 if it["mat_hint"] != "unknown" else 1,
                    abs(it["duration_hours"] - 5.5),
                )
            )
            pick = pool.pop(0)
            chosen.append(pick)
            selected_pilot_ids.add(pick["video_id"])
            used_events.add(pick["event_hint"].lower())
            used_channels.add(pick["channel_handle"].lower())

        pilot_by_family[fam] = chosen

    # Interleave pilot rows round-robin across the 4 core HUD families
    pilot_rows: list[dict[str, Any]] = []
    for idx in range(PILOT_PER_FAMILY):
        for fam in CORE_HUD_FAMILIES:
            fam_picks = pilot_by_family.get(fam, [])
            if idx < len(fam_picks):
                row = dict(fam_picks[idx])
                row["priority"] = 1
                pilot_rows.append(row)

    # Interleave remaining scale rows across all families for diverse autonomous scaling
    remaining_by_family: dict[str, list[dict[str, Any]]] = {}
    for fam, items in by_family.items():
        rem = [it for it in items if it["video_id"] not in selected_pilot_ids]
        # Sort scale rows so 3h-10h mat streams come first
        rem.sort(key=lambda x: (0 if PILOT_MIN_SEC <= x["duration_sec"] <= 36000 else 1, -x["duration_sec"]))
        if rem:
            remaining_by_family[fam] = rem

    scale_rows: list[dict[str, Any]] = []
    fam_order = list(CORE_HUD_FAMILIES) + sorted(
        f for f in remaining_by_family if f not in CORE_HUD_FAMILIES
    )
    max_len = max((len(v) for v in remaining_by_family.values()), default=0)
    for idx in range(max_len):
        for fam in fam_order:
            fam_items = remaining_by_family.get(fam, [])
            if idx < len(fam_items):
                row = dict(fam_items[idx])
                row["priority"] = 2
                scale_rows.append(row)

    return pilot_rows + scale_rows


def extract_sample_frame(
    video_id: str,
    duration_sec: int,
    out_path: Path,
    yt_dlp_bin: str,
    ffmpeg_bin: str,
    frac: float = 0.35,
) -> tuple[bool, int, int, int]:
    """Grabs a single 720p video frame at frac * duration_sec via yt-dlp + ffmpeg."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    fmt = "best[height<=720][ext=mp4]/bestvideo[height<=720]/best[height<=720]/best"
    proc = subprocess.run(
        [yt_dlp_bin, "-f", fmt, "-g", "--no-warnings", url],
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    stream_urls = [u.strip() for u in proc.stdout.splitlines() if u.strip()]
    if not stream_urls:
        return False, 0, 0, 0
    stream_url = stream_urls[0]
    seek_sec = max(600, int(duration_sec * frac))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff_proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(seek_sec),
            "-i",
            stream_url,
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if ff_proc.returncode != 0 or not out_path.exists():
        return False, seek_sec, 0, 0

    from PIL import Image

    with Image.open(out_path) as im:
        w, h = im.size
    return True, seek_sec, w, h


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest Track 1 full-day live HUD mat streams.")
    parser.add_argument("--grab-samples", action="store_true", help="Also grab 1 mid-stream frame per core HUD family.")
    parser.add_argument("--sample-frac", type=float, default=0.35, help="Fraction of stream duration for sample frame.")
    args = parser.parse_args()

    yt_dlp_bin = _find_binary("yt-dlp")
    ffmpeg_bin = _find_binary("ffmpeg")

    excluded_ids = load_existing_video_ids()
    print(f"Loaded {len(excluded_ids)} existing canonical video IDs for deduplication.")

    all_raw: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        future_map = {
            pool.submit(fetch_channel_entries, src, yt_dlp_bin): src for src in CHANNEL_SOURCES
        }
        for fut in concurrent.futures.as_completed(future_map):
            src = future_map[fut]
            try:
                entries = fut.result()
                print(f"  [{src.hud_family}] {src.channel_handle}: {len(entries)} full-day streams")
                all_raw.extend(entries)
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                print(f"  WARN [{src.hud_family}] {src.channel_handle} failed: {exc}")

    queue = select_pilot_and_scale_queue(all_raw, excluded_ids)
    write_jsonl(STREAM_QUEUE_PATH, queue)

    pilot_count = sum(1 for r in queue if r["priority"] == 1)
    scale_count = sum(1 for r in queue if r["priority"] == 2)
    fam_counts: dict[str, int] = {}
    pilot_fam_counts: dict[str, int] = {}
    for r in queue:
        fam_counts[r["hud_family"]] = fam_counts.get(r["hud_family"], 0) + 1
        if r["priority"] == 1:
            pilot_fam_counts[r["hud_family"]] = pilot_fam_counts.get(r["hud_family"], 0) + 1

    print(f"Wrote {len(queue)} streams to {STREAM_QUEUE_PATH} (pilot={pilot_count}, scale={scale_count})")
    print(f"Pilot per family: {pilot_fam_counts}")
    print(f"Total per family: {fam_counts}")

    if args.grab_samples:
        for fam in CORE_HUD_FAMILIES:
            fam_pilots = [r for r in queue if r["priority"] == 1 and r["hud_family"] == fam]
            if not fam_pilots:
                print(f"  WARN: no pilot stream found for {fam}")
                continue
            sample_row = fam_pilots[0]
            out_img = HUD_SAMPLES_DIR / f"{fam}_{sample_row['video_id']}.jpg"
            ok, seek_sec, w, h = extract_sample_frame(
                sample_row["video_id"],
                sample_row["duration_sec"],
                out_img,
                yt_dlp_bin,
                ffmpeg_bin,
                frac=args.sample_frac,
            )
            print(f"  Sample [{fam}] {sample_row['video_id']} @ {seek_sec}s -> ok={ok} ({w}x{h}) {out_img}")


if __name__ == "__main__":
    main()
