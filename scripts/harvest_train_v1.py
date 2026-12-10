#!/usr/bin/env python3
"""Tournament-disjoint 1080p OCR + v2 HUD-masked training corpus harvester (train_v1).

Zero-VLM-cost ($0.00 API) 3-stage pipelined factory (Downlink -> M3 CPU/ANE -> Async Uplink)
for building a large, venue-disjoint 1080p training split from stream_queue_wave5_fresh.jsonl:
  1. Reads ONLY video_id, event_id, and event_name metadata from v2.2/dataset.jsonl
     (never accesses heldout ground truth) and excludes every overlapping video_id and
     normalized tournament/venue stem, plus Kids/Youth streams and non-mat feeds.
  2. Copies data/runtime/youtube_cookies_master.txt to a fresh per-download temporary
     cookie file so yt-dlp never mutates the master cookie file, enforcing gentle
     concurrency (--concurrent-fragments 4, inter-stream pause) and an immediate
     anti-bot circuit breaker.
  3. Extracts 0.5 fps HUD crops in parallel time chunks across local CPU cores, runs
     batched Apple Vision OCR, segments clean 0-0-start bouts, extracts printed Athlete A
     and Athlete B names from the 1080p HUD row boxes, and refines every score-change
     transition at 8.0 fps for sub-second timestamps and atomic {2,3,4} splitting.
  4. Renders full 1920x1080 masked clips capped at <=30 fps (cutting 60fps CPU encode
     and upload size in half while preserving full 6fps/15fps feature_extractor fidelity),
     enforces a 12-frame zero-pixel leakage gate (assert_frame_leakage_free +
     assert_regions_black), unlinks the multi-GB raw stream MP4 immediately after local
     encoding, and streams verified clips asynchronously through a 5-worker GCS upload pool.
  5. Supports two-phase download-first harvesting via --download-only-dir <DIR> (stages
     bounded 50-minute afternoon slices while cookies are fresh) followed by offline
     --process-staged-dir <DIR> (zero YouTube cookies required; deletes each staged slice
     once its bouts are encoded and queued for GCS upload).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TypeVar

import cv2
from PIL import Image

T = TypeVar("T")

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (BACKEND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from factory_segment_and_label import (
    BoutSegment,
    HudFrameReading,
    TimelineExtraction,
    _coerce_box,
    _extract_frame,
    _find_tool,
    _probe_duration,
    _slugify,
    build_hud_composite_card,
    extract_score_timeline,
    format_clock,
    is_ibjjf_legal_score,
    load_hud_templates,
    parse_clock_seconds,
    parse_hud_ocr_tokens,
    run_vision_ocr_over_crops,
    segment_bouts_from_readings,
)
from rollmetrics.evals.scoreboard_bench.hud_masks import (
    graphic_regions,
    register_presets,
    versioned_preset_name,
)
from rollmetrics.evals.scoreboard_bench.labeler import _get_macos_vision_ocr_bin
from rollmetrics.evals.scoreboard_bench.masking import (
    assert_frame_leakage_free,
    assert_regions_black,
    resolve_preset,
    resolve_preset_name,
)
from rollmetrics.evals.scoreboard_bench.schema import (
    NormalizedBox,
    ScoreboardLeakageError,
)

CORE_FAMILIES: tuple[str, ...] = (
    "ibjjf_hud",
    "cbjj_hud",
    "smoothcomp_pbjjf",
    "smoothcomp_sauevents",
)
LEGAL_POINT_STEPS: tuple[int, ...] = (2, 3, 4)

STAGED_META_FILENAME = "meta.json"
GCS_STAGED_META_FILENAME = "stage_meta.json"
GCS_STAGED_SLICE_FILENAME = "slice.mp4"
DEFAULT_SHARDS_SUBDIR = "_shards"
DEFAULT_STAGE_SLICE_DURATION_SEC = 3000
DEFAULT_STAGE_MIN_FREE_DISK_GB = 25.0
DEFAULT_STAGE_INTER_STREAM_PAUSE_SEC = 4.0
DEFAULT_MAX_STAGED_STREAMS = 25

_OCR_THREAD_LOCAL = threading.local()

DEFAULT_QUEUE_PATH = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/factory_staging/stream_queue_wave5_fresh.jsonl"
)
DEFAULT_TEMPLATES_PATH = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json"
)
DEFAULT_CROSSVAL_CACHE_PATH = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/factory_staging/web_crossval_cache.jsonl"
)
DEFAULT_BENCHMARK_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset.jsonl"
)
DEFAULT_CANONICAL_DATASET = (
    REPO_ROOT / "knowledge_base/evals/scoreboard_v2/canonical_dataset.jsonl"
)
DEFAULT_MASTER_COOKIES = REPO_ROOT / "data/runtime/youtube_cookies_master.txt"
DEFAULT_OUT_DIR = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/train_v1"
DEFAULT_GCS_PREFIX = "gs://rollmetrics-ibjjf-vault/train_clips_hd"

# Prefer 1080p30 AVC1 (137) before 1080p60 (299), with >=720p HD fallback; reject <720p immediately.
YT_FORMAT_1080P = (
    "137/299/136/298/"
    "bestvideo[height>=960][height<=1080][fps<=35][vcodec^=avc1][ext=mp4]/"
    "bestvideo[height>=960][height<=1080][vcodec^=avc1][ext=mp4]/"
    "bestvideo[height>=720][height<=1080][fps<=35][vcodec^=avc1][ext=mp4]/"
    "bestvideo[height>=720][height<=1080][ext=mp4]/"
    "best[height>=720][height<=1080][ext=mp4]/"
    "best[height>=720][height<=1080]"
)

KIDS_STREAM_RE = re.compile(
    r"\b(kids?|youth|criancas?|infantil|infanto|mirim|enfants?|jeunesse|pee\s*wee|mighty\s*mite)\b",
    re.IGNORECASE,
)
KIDS_HUD_RE = re.compile(
    r"\b(kids?|youth|criancas?|infantil|infanto|mirim|pee\s*wee|mighty\s*mite|teen|junior\s*[123]?)\b",
    re.IGNORECASE,
)
BOT_AUTH_ERR_RE = re.compile(
    r"(sign in to confirm|not a bot|confirm you.?re not a bot|http error 429|"
    r"too many requests|cookies are no longer valid|account has been terminated|"
    r"captcha|recaptcha)",
    re.IGNORECASE,
)
FORMAT_UNAVAILABLE_RE = re.compile(
    r"(requested format is not available|no video formats found)",
    re.IGNORECASE,
)

BELT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("black", re.compile(r"\b(black|preta|faixa\s+preta)\b", re.IGNORECASE)),
    ("brown", re.compile(r"\b(brown|marrom|faixa\s+marrom)\b", re.IGNORECASE)),
    ("purple", re.compile(r"\b(purple|roxa|faixa\s+roxa)\b", re.IGNORECASE)),
    ("blue", re.compile(r"\b(blue|azul|faixa\s+azul)\b", re.IGNORECASE)),
    ("white", re.compile(r"\b(white|branca|faixa\s+branca)\b", re.IGNORECASE)),
)
NOGI_RE = re.compile(r"\b(no[\s-]*gi|nogi|sem\s+kimono)\b", re.IGNORECASE)
GI_RE = re.compile(r"\b(men\s+gi|women\s+gi|male\s+gi|female\s+gi|com\s+kimono|\bgi\b)\b", re.IGNORECASE)
AGE_MASTER_RE = re.compile(r"\b(master\s*\d*|masters)\b", re.IGNORECASE)
AGE_JUVENILE_RE = re.compile(r"\b(juvenile|juvenil)\b", re.IGNORECASE)

NAME_JUNK_RE = re.compile(
    r"^(winner|vencedor|vencedora|upcoming\s+match|smoothcomp|pts|adv|pen|ibjjf|cbjj|pbjjf)$",
    re.IGNORECASE,
)


class BotGateStopError(RuntimeError):
    """Raised immediately if yt-dlp reports an anti-bot or cookie/auth block."""


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = (
        f"/opt/homebrew/bin:/opt/homebrew/share/google-cloud-sdk/bin:"
        f"{Path.home() / 'google-cloud-sdk/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    )
    return env


def strip_accents_lower(text: str) -> str:
    normed = unicodedata.normalize("NFKD", text or "")
    return normed.encode("ascii", "ignore").decode("ascii").lower()


def normalize_token_str(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", strip_accents_lower(text)).strip()


def tournament_signatures(name: str) -> set[str]:
    """Builds canonical tournament signatures to catch multi-day / slash-combined venue overlaps."""
    clean_ascii = strip_accents_lower(name)
    clean_ascii = re.sub(r"^\s*\[[^\]]*\]\s*", "", clean_ascii)
    clean_ascii = clean_ascii.split("|")[0].strip()
    clean_ascii = re.sub(r"\(\s*day\s*\d+\s*\)", " ", clean_ascii)
    clean_ascii = re.sub(r"-\s*part\s*\d+\b", " ", clean_ascii)

    full_norm = re.sub(r"[^a-z0-9]+", " ", clean_ascii).strip()
    if not full_norm:
        return set()

    sigs: set[str] = {full_norm}
    years = re.findall(r"\b20\d{2}\b", full_norm)
    yr = years[0] if years else ""

    io_expanded = re.sub(r"\bio\b", "international open", full_norm)
    io_expanded_clean = re.sub(r"\s+", " ", io_expanded).strip()
    sigs.add(io_expanded_clean)

    for part in re.split(r"[/]", clean_ascii):
        pn = re.sub(r"[^a-z0-9]+", " ", part).strip()
        if len(pn) >= 6:
            sigs.add(pn)
            sigs.add(re.sub(r"\bio\b", "international open", pn))
            if yr and yr not in pn:
                sigs.add(f"{pn} {yr}")
                sigs.add(re.sub(r"\bio\b", "international open", f"{pn} {yr}"))

    if "quebec" in full_norm and ("provincial" in full_norm or "provinciaux" in full_norm):
        sigs.add(f"sau_quebec_provincial_{yr or 'any'}")
        sigs.add("sau_quebec_provincial")

    if "vaughan" in full_norm and ("sau" in full_norm or "lutando" in full_norm or "submission arts" in full_norm):
        sigs.add("sau_vaughan_venue")

    return {s for s in sigs if s}


def load_benchmark_exclusions(
    benchmark_dataset_path: Path,
    extra_dataset_paths: list[Path] | None = None,
) -> tuple[set[str], set[str]]:
    """Reads ONLY video_id, event_id, and event_name metadata (never ground_truth)."""
    banned_video_ids: set[str] = set()
    banned_event_sigs: set[str] = set()

    paths = [benchmark_dataset_path, *(extra_dataset_paths or [])]
    for path in paths:
        if not path or not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            raw_obj = json.loads(line)
            vid = str(raw_obj.get("video_id") or "").strip()
            eid = str(raw_obj.get("event_id") or "").strip()
            ename = str(raw_obj.get("event_name") or "").strip()
            if vid:
                banned_video_ids.add(vid)
            if eid:
                banned_video_ids.add(eid)
            if path == benchmark_dataset_path and ename:
                banned_event_sigs |= tournament_signatures(ename)

    return banned_video_ids, banned_event_sigs


def is_stream_eligible(
    stream: dict[str, Any],
    banned_video_ids: set[str],
    banned_event_sigs: set[str],
    *,
    allowed_families: set[str] | None = None,
    min_stream_duration_sec: float = 10800.0,
) -> tuple[bool, str]:
    """Checks stream eligibility against benchmark disjointness, adult-only, and single-mat filters."""
    fam = str(stream.get("hud_family") or "").strip()
    target_fams = allowed_families if allowed_families is not None else set(CORE_FAMILIES)
    if fam not in target_fams:
        return False, "unsupported_family"

    vid = str(stream.get("video_id") or "").strip()
    if not vid:
        return False, "missing_video_id"
    if vid in banned_video_ids:
        return False, "benchmark_video_overlap"

    title = str(stream.get("title") or "").strip()
    event_hint = str(stream.get("event_hint") or title).strip()
    combined = f"{event_hint} {title}"

    if KIDS_STREAM_RE.search(strip_accents_lower(combined)):
        return False, "kids_or_youth_stream"

    mat_hint = str(stream.get("mat_hint") or "").strip().lower()
    if not mat_hint or mat_hint == "unknown":
        return False, "non_mat_or_zone_stream"

    dur = float(stream.get("duration_sec") or 0.0)
    if dur < min_stream_duration_sec:
        return False, "too_short"

    sigs = tournament_signatures(event_hint) | tournament_signatures(title)
    if sigs & banned_event_sigs:
        return False, "benchmark_tournament_overlap"

    return True, "ok"


def rank_disjoint_candidates_by_family(
    queue_rows: list[dict[str, Any]],
    banned_video_ids: set[str],
    banned_event_sigs: set[str],
    *,
    families: tuple[str, ...] = CORE_FAMILIES,
    min_stream_duration_sec: float = 10800.0,
) -> dict[str, list[dict[str, Any]]]:
    """Orders eligible disjoint adult streams per family using tournament-round-robin diversity."""
    allowed = set(families)
    by_fam_event: dict[str, dict[str, list[dict[str, Any]]]] = {f: defaultdict(list) for f in families}

    for row in queue_rows:
        ok, _reason = is_stream_eligible(
            row,
            banned_video_ids,
            banned_event_sigs,
            allowed_families=allowed,
            min_stream_duration_sec=min_stream_duration_sec,
        )
        if not ok:
            continue
        fam = str(row["hud_family"])
        ev_key = normalize_token_str(str(row.get("event_hint") or row.get("title") or fam))
        by_fam_event[fam][ev_key].append(row)

    ranked: dict[str, list[dict[str, Any]]] = {}
    for fam in families:
        ev_groups = by_fam_event[fam]
        for ev_key in ev_groups:
            ev_groups[ev_key].sort(
                key=lambda r: (
                    0 if 19800 <= float(r.get("duration_sec") or 0) <= 37200 else 1,
                    -int(r.get("estimated_bouts") or 0),
                    str(r.get("video_id") or ""),
                )
            )
        ordered_keys = sorted(
            ev_groups.keys(),
            key=lambda k: (-int(ev_groups[k][0].get("estimated_bouts") or 0), k),
        )
        rr: list[dict[str, Any]] = []
        depth = max((len(ev_groups[k]) for k in ordered_keys), default=0)
        for d in range(depth):
            for k in ordered_keys:
                if d < len(ev_groups[k]):
                    rr.append(ev_groups[k][d])
        ranked[fam] = rr

    return ranked


def copy_isolated_cookies(master_cookies_path: Path, dst_dir: Path) -> Path:
    """Copies the read-only master cookie file into an isolated per-download temp file."""
    if not master_cookies_path.is_file():
        raise FileNotFoundError(f"Master YouTube cookies missing: {master_cookies_path}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    isolated = dst_dir / "cookies_tmp.txt"
    if master_cookies_path.resolve() == isolated.resolve():
        raise ValueError("Isolated cookie path must never equal master_cookies_path")
    shutil.copyfile(master_cookies_path, isolated)
    os.chmod(isolated, 0o600)
    return isolated


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_video_dimensions(video_path: Path) -> tuple[int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return w, h, fps


def compute_stream_slice(duration_sec: float, slice_duration_sec: int) -> tuple[int, int, str]:
    """Returns `(start_sec, end_sec, yt_dlp_section_spec)` targeting afternoon adult brackets."""
    if slice_duration_sec <= 0 or duration_sec <= slice_duration_sec + 900:
        return 0, int(max(0.0, duration_sec)), ""
    # Target ~55% into full-day streams to skip morning kids divisions and hit adult/master brackets
    max_start = max(0, int(duration_sec) - int(slice_duration_sec) - 300)
    start_sec = min(max_start, max(1800, int(duration_sec * 0.55)))
    end_sec = min(int(duration_sec), start_sec + int(slice_duration_sec))
    return start_sec, end_sec, f"*{start_sec}-{end_sec}"


def download_stream_1080p_safe(
    yt_dlp_bin: str,
    video_id: str,
    url: str,
    dst_mp4: Path,
    master_cookies_path: Path,
    *,
    concurrent_fragments: int = 4,
    section_spec: str = "",
    slice_offset_sec: int = 0,
) -> dict[str, Any]:
    """Downloads a native >=1080p MP4 using an isolated cookie copy with bot-gate circuit breaking."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    master_sha_before = sha256_path(master_cookies_path)
    tmp_cookie = copy_isolated_cookies(master_cookies_path, dst_mp4.parent)
    try:
        cmd = [
            yt_dlp_bin,
            "-f",
            YT_FORMAT_1080P,
            "--no-playlist",
            "--no-part",
            "--concurrent-fragments",
            str(max(1, min(6, concurrent_fragments))),
            "--socket-timeout",
            "30",
            "--retries",
            "2",
        ]
        if section_spec:
            cmd.extend(["--download-sections", section_spec])
        cmd.extend([
            "--cookies",
            str(tmp_cookie),
            "-o",
            str(dst_mp4),
            url,
        ])
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=2400,
        )
        wall = round(time.perf_counter() - t0, 1)
        combined_err = f"{proc.stderr or ''}\n{proc.stdout or ''}"
    finally:
        tmp_cookie.unlink(missing_ok=True)
        master_sha_after = sha256_path(master_cookies_path)
        if master_sha_after != master_sha_before:
            raise RuntimeError("CRITICAL: youtube_cookies_master.txt checksum changed!")

    if proc.returncode != 0:
        if BOT_AUTH_ERR_RE.search(combined_err):
            raise BotGateStopError(
                f"Bot/auth gate detected on {video_id}; halting all downloads immediately: "
                f"{combined_err[-320:].strip()}"
            )
        if FORMAT_UNAVAILABLE_RE.search(combined_err):
            return {"ok": False, "reason": "below_1080p_format", "error": combined_err[-240:].strip()}
        return {"ok": False, "reason": "download_error", "error": combined_err[-280:].strip()}

    if not dst_mp4.is_file() or dst_mp4.stat().st_size < 1_000_000:
        return {"ok": False, "reason": "empty_download", "error": "file missing or <1MB"}

    width, height, native_fps = probe_video_dimensions(dst_mp4)
    if height < 720:
        dst_mp4.unlink(missing_ok=True)
        return {"ok": False, "reason": f"probed_height_{height}p", "height": height, "width": width}

    return {
        "ok": True,
        "width": width,
        "height": 1080 if height >= 960 else 720,
        "raw_height": height,
        "native_fps": round(native_fps, 3),
        "bytes": dst_mp4.stat().st_size,
        "download_sec": wall,
        "slice_offset_sec": int(slice_offset_sec),
    }


def extract_hud_crops_parallel(
    ffmpeg_bin: str,
    video_path: Path,
    duration_sec: float,
    hud_box: NormalizedBox,
    crops_dir: Path,
    *,
    fps: float = 0.5,
    chunk_workers: int = 6,
) -> list[tuple[float, Path]]:
    """Extracts 0.5 fps HUD crops across parallel ffmpeg time slices for multi-core M3 throughput."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    dt_step = 1.0 / fps
    cw = hud_box.x1 - hud_box.x0
    ch = hud_box.y1 - hud_box.y0
    vf = (
        f"fps={fps:.4f},"
        f"crop=w='trunc(iw*{cw:.4f}/2)*2':h='trunc(ih*{ch:.4f}/2)*2':"
        f"x='trunc(iw*{hud_box.x0:.4f}/2)*2':y='trunc(ih*{hud_box.y0:.4f}/2)*2'"
    )

    n_chunks = 1 if duration_sec <= 900.0 else max(1, min(chunk_workers, int(duration_sec // 600)))
    raw_chunk_len = duration_sec / n_chunks
    aligned_step = max(dt_step, round(raw_chunk_len / dt_step) * dt_step)

    slices: list[tuple[int, float, float]] = []
    cur = 0.0
    idx = 0
    while cur < duration_sec - 0.5:
        nxt = duration_sec if idx == n_chunks - 1 else min(duration_sec, cur + aligned_step)
        if nxt > cur:
            slices.append((idx, round(cur, 3), round(nxt - cur, 3)))
        cur = nxt
        idx += 1

    def _run_slice(item: tuple[int, float, float]) -> list[tuple[float, Path]]:
        c_idx, c_start, c_dur = item
        sub_dir = crops_dir / f"c{c_idx:02d}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        pattern = sub_dir / "hud_%06d.jpg"
        base_tail = [
            "-ss",
            f"{c_start:.3f}",
            "-t",
            f"{c_dur:.3f}",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-q:v",
            "3",
            str(pattern),
        ]
        hw_prefixes: list[list[str]] = [["-hwaccel", "videotoolbox"], []] if sys.platform == "darwin" else [[]]
        last_exc: Exception | None = None
        for hw in hw_prefixes:
            try:
                subprocess.run(
                    [ffmpeg_bin, "-y", "-loglevel", "error", *hw, *base_tail],
                    env=_env(),
                    check=True,
                    capture_output=True,
                    timeout=1800,
                )
                last_exc = None
                break
            except subprocess.CalledProcessError as exc:
                last_exc = exc
                for p in sub_dir.glob("hud_*.jpg"):
                    p.unlink(missing_ok=True)
        if last_exc is not None:
            raise last_exc
        files = sorted(sub_dir.glob("hud_*.jpg"))
        out: list[tuple[float, Path]] = []
        for f_i, p in enumerate(files):
            t_val = round(c_start + f_i * dt_step, 2)
            if t_val < round(c_start + c_dur, 2) + 0.01:
                out.append((t_val, p))
        return out

    all_crops: list[tuple[float, Path]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(slices))) as pool:
        futs = [pool.submit(_run_slice, s) for s in slices]
        for fut in as_completed(futs):
            all_crops.extend(fut.result())

    by_ts: dict[float, Path] = {}
    for ts, path in sorted(all_crops, key=lambda x: x[0]):
        by_ts.setdefault(ts, path)
    return sorted(by_ts.items(), key=lambda x: x[0])


def clean_ocr_athlete_name(tokens: list[dict[str, Any]]) -> str:
    """Picks the primary athlete name line from an athlete_row_bbox Apple Vision OCR token list."""
    if not tokens:
        return ""
    candidates: list[tuple[float, float, str]] = []
    for tok in tokens:
        raw = str(tok.get("text") or "").strip()
        if not raw:
            continue
        # Strip leading/trailing score digits or pipes
        cleaned = re.sub(r"^[\d\s|:/.\-]+|[\d\s|:/.\-]+$", "", raw).strip()
        if len(cleaned) < 3 or NAME_JUNK_RE.match(cleaned):
            continue
        alpha_count = sum(1 for ch in cleaned if ch.isalpha())
        if alpha_count < 3:
            continue
        # Ignore standalone 2-3 letter uppercase country codes like BRA, USA, CAN
        if len(cleaned) <= 3 and cleaned.isupper() and " " not in cleaned:
            continue
        y = float(tok.get("y", 0.5))
        h = float(tok.get("h", 0.1))
        # Athlete name is typically the upper/larger line in the athlete row (academy sits below)
        score = 2.0 * h + 0.6 * y + min(0.4, len(cleaned) * 0.02)
        candidates.append((score, float(tok.get("x", 0.0)), cleaned))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][2][:64]


def _get_rapidocr_engine() -> Any:
    """Returns a thread-local RapidOCR ONNXRuntime engine for Linux CPU execution."""
    engine = getattr(_OCR_THREAD_LOCAL, "rapidocr", None)
    if engine is not None:
        return engine
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise RuntimeError(
            "Linux HUD OCR requires rapidocr-onnxruntime when Apple Vision is unavailable."
        ) from exc
    try:
        engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    except TypeError:
        engine = RapidOCR()
    _OCR_THREAD_LOCAL.rapidocr = engine
    return engine


def rapidocr_result_to_vision_tokens(
    result: Any,
    img_width: int,
    img_height: int,
) -> list[dict[str, Any]]:
    """Converts RapidOCR detections into Apple Vision bottom-left normalized tokens."""
    if not result or img_width <= 0 or img_height <= 0:
        return []
    tokens: list[dict[str, Any]] = []
    w_f = float(img_width)
    h_f = float(img_height)
    for item in result:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        box_pts = item[0]
        raw_text = str(item[1] or "").strip()
        if not raw_text or not box_pts:
            continue
        conf = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
        xs = [float(pt[0]) for pt in box_pts]
        ys = [float(pt[1]) for pt in box_pts]
        px0, px1 = min(xs), max(xs)
        py0, py1 = min(ys), max(ys)
        x = max(0.0, min(1.0, px0 / w_f))
        w = max(0.0, min(1.0 - x, (px1 - px0) / w_f))
        h = max(0.0, min(1.0, (py1 - py0) / h_f))
        y = max(0.0, min(1.0, 1.0 - (py1 / h_f)))

        parts = raw_text.split()
        if len(parts) > 1 and all(
            (p.isdigit() and len(p) <= 2 and int(p) <= 40) or (parse_clock_seconds(p) is not None)
            for p in parts
        ):
            total_chars = max(1, len(raw_text))
            cursor = 0
            for part in parts:
                pos = raw_text.find(part, cursor)
                if pos < 0:
                    pos = cursor
                cursor = pos + len(part)
                sub_x = max(0.0, min(1.0, x + w * (pos / total_chars)))
                sub_w = max(0.001, min(1.0 - sub_x, w * (len(part) / total_chars)))
                tokens.append(
                    {"text": part, "conf": conf, "x": sub_x, "y": y, "w": sub_w, "h": h}
                )
            continue

        tokens.append({"text": raw_text, "conf": conf, "x": x, "y": y, "w": w, "h": h})
        if len(parts) > 1:
            total_chars = max(1, len(raw_text))
            cursor = 0
            for part in parts:
                pos = raw_text.find(part, cursor)
                if pos < 0:
                    pos = cursor
                cursor = pos + len(part)
                if parse_clock_seconds(part) is not None:
                    sub_x = max(0.0, min(1.0, x + w * (pos / total_chars)))
                    sub_w = max(0.001, min(1.0 - sub_x, w * (len(part) / total_chars)))
                    tokens.append(
                        {"text": part, "conf": conf, "x": sub_x, "y": y, "w": sub_w, "h": h}
                    )
    return tokens


def _run_rapidocr_tokens_for_image(path: Path) -> list[dict[str, Any]]:
    img = cv2.imread(str(path))
    if img is None:
        return []
    h, w = img.shape[:2]
    engine = _get_rapidocr_engine()
    out = engine(img)
    result = out[0] if isinstance(out, tuple) else out
    return rapidocr_result_to_vision_tokens(result, w, h)


def run_hud_ocr_over_crops(
    crops: list[tuple[float, Path]],
    template_cfg: dict[str, Any],
    *,
    batch_size: int = 96,
    workers: int = 4,
) -> list[HudFrameReading]:
    """Runs Apple Vision OCR on macOS or RapidOCR ONNXRuntime on Linux over HUD crops."""
    if not crops:
        return []
    if _get_macos_vision_ocr_bin() is not None:
        return run_vision_ocr_over_crops(crops, template_cfg, batch_size=batch_size, workers=workers)

    def _run_chunk(chunk: list[tuple[float, Path]]) -> list[HudFrameReading]:
        out: list[HudFrameReading] = []
        for t_sec, p in chunk:
            toks = _run_rapidocr_tokens_for_image(p)
            out.append(parse_hud_ocr_tokens(toks, t_sec=t_sec, template_cfg=template_cfg))
        return out

    chunk_size = max(1, min(batch_size, (len(crops) + max(1, workers) - 1) // max(1, workers)))
    chunks = [crops[i : i + chunk_size] for i in range(0, len(crops), chunk_size)]
    readings: list[HudFrameReading] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(chunks)))) as pool:
        futs = [pool.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futs):
            readings.extend(fut.result())
    readings.sort(key=lambda r: r.t_sec)
    return readings


def extract_athlete_names_from_frames(
    raw_cfg: dict[str, Any],
    frames: list[Image.Image],
    work_dir: Path,
) -> tuple[str, str]:
    """Extracts Athlete A and Athlete B names directly from 1080p HUD row boxes via Vision or RapidOCR."""
    if not frames:
        return "Athlete A", "Athlete B"
    vision_bin = _get_macos_vision_ocr_bin()
    a_raw = raw_cfg.get("athlete_a_row_bbox")
    b_raw = raw_cfg.get("athlete_b_row_bbox")
    if not a_raw or not b_raw:
        return "Athlete A", "Athlete B"

    a_box = _coerce_box(a_raw, (0.0, 0.0, 0.25, 0.09))
    b_box = _coerce_box(b_raw, (0.0, 0.09, 0.25, 0.18))
    crop_paths: list[tuple[str, Path]] = []
    work_dir.mkdir(parents=True, exist_ok=True)
    for f_idx, img in enumerate(frames[:2]):
        w, h = img.size
        for side, box in (("A", a_box), ("B", b_box)):
            px0, py0, px1, py1 = box.to_pixel_rect(w, h)
            sub = img.convert("RGB").crop((px0, py0, px1, py1))
            sw, sh = sub.size
            if sw >= 8 and sh >= 8:
                sub = sub.resize((sw * 2, sh * 2), Image.Resampling.BICUBIC)
                p = work_dir / f"name_{side}_{f_idx}.jpg"
                sub.save(p, format="JPEG", quality=92)
                crop_paths.append((side, p))

    if not crop_paths:
        return "Athlete A", "Athlete B"

    by_path: dict[str, list[dict[str, Any]]] = {}
    try:
        if vision_bin is not None:
            proc = subprocess.run(
                [str(vision_bin), *[str(p) for _, p in crop_paths]],
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            )
            parsed = json.loads(proc.stdout or "[]") if proc.returncode == 0 else []
            by_path = {
                str(item.get("path", "")): item.get("tokens", [])
                for item in parsed
                if isinstance(item, dict)
            }
        else:
            for _, p in crop_paths:
                by_path[str(p)] = _run_rapidocr_tokens_for_image(p)
    except Exception:  # noqa: BLE001
        by_path = {}
    finally:
        for _, p in crop_paths:
            p.unlink(missing_ok=True)

    best_a = ""
    best_b = ""
    for side, p in crop_paths:
        cand = clean_ocr_athlete_name(by_path.get(str(p), []))
        if side == "A" and len(cand) > len(best_a):
            best_a = cand
        elif side == "B" and len(cand) > len(best_b):
            best_b = cand
    return (best_a or "Athlete A"), (best_b or "Athlete B")


def load_offline_crossval_index(cache_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Loads any pre-cached official bracket results keyed by normalized athlete pair ($0.00, 0ms)."""
    index: dict[tuple[str, str], dict[str, Any]] = {}
    if not cache_path.is_file():
        return index
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not rec.get("found_official_result"):
            continue
        summary = normalize_token_str(str(rec.get("source_summary") or ""))
        wname = normalize_token_str(str(rec.get("official_winner_name") or ""))
        if wname and summary:
            index[(wname, summary[:64])] = rec
    return index


def infer_bout_metadata_from_ocr(
    readings: list[HudFrameReading],
    start_sec: float,
    end_sec: float,
    stream: dict[str, Any],
) -> dict[str, Any]:
    """Extracts belt, uniform, age_division, and kids-division flag from HUD OCR tokens ($0.00)."""
    window_texts = [
        r.raw_text
        for r in readings
        if start_sec <= r.t_sec <= end_sec and r.raw_text and not r.is_winner_banner
    ]
    joined_hud = " | ".join(window_texts[:40])
    hud_ascii = strip_accents_lower(joined_hud)

    is_kids_bout = bool(KIDS_HUD_RE.search(hud_ascii))

    belt = "black"
    for b_name, pat in BELT_PATTERNS:
        if pat.search(hud_ascii):
            belt = b_name
            break

    stream_context = strip_accents_lower(
        f"{stream.get('uniform_hint') or ''} {stream.get('title') or ''} {stream.get('event_hint') or ''}"
    )
    if str(stream.get("uniform_hint") or "").lower() in ("gi", "nogi"):
        uniform = str(stream["uniform_hint"]).lower()
    elif NOGI_RE.search(hud_ascii) or (
        "no-gi" in stream_context or "nogi" in stream_context or "sem kimono" in stream_context
    ):
        uniform = "nogi"
    elif GI_RE.search(hud_ascii):
        uniform = "gi"
    else:
        uniform = "gi"

    if AGE_JUVENILE_RE.search(hud_ascii):
        age_division = "juvenile"
    elif AGE_MASTER_RE.search(hud_ascii) or "master" in stream_context:
        age_division = "master"
    else:
        age_division = "adult"

    return {
        "is_kids_bout": is_kids_bout,
        "belt": belt,
        "uniform": uniform,
        "age_division": age_division,
        "division": f"{age_division} {belt} {uniform}",
    }


def validate_clean_ocr_bout(
    readings: list[HudFrameReading],
    seg: BoutSegment,
    timeline: TimelineExtraction,
    *,
    min_valid_score_frames: int = 8,
    min_first_event_elapsed_sec: float = 3.0,
) -> tuple[bool, str]:
    """Strict $0.00 OCR quality gate ensuring clean 0-0 start and 100% consistent IBJJF scores."""
    if timeline.valid_score_frames < min_valid_score_frames:
        return False, f"low_valid_frames:{timeline.valid_score_frames}"

    fa = timeline.final_score_a
    fb = timeline.final_score_b
    if not is_ibjjf_legal_score(fa["points"], fa["advantages"], fa["penalties"]):
        return False, "illegal_final_score_a"
    if not is_ibjjf_legal_score(fb["points"], fb["advantages"], fb["penalties"]):
        return False, "illegal_final_score_b"
    if not timeline.timeline_sum_matches_final:
        return False, "timeline_sum_mismatch"

    in_window = [
        r
        for r in sorted(readings, key=lambda x: x.t_sec)
        if seg.start_sec <= r.t_sec <= min(seg.end_sec, seg.start_sec + 24.0)
        and not r.is_winner_banner
        and r.pts_a is not None
        and r.pts_b is not None
        and is_ibjjf_legal_score(r.pts_a, r.adv_a, r.pen_a)
        and is_ibjjf_legal_score(r.pts_b, r.adv_b, r.pen_b)
    ]
    if not in_window:
        return False, "missing_opening_hud"
    saw_zero_zero = any(
        (r.pts_a == 0 and r.adv_a == 0 and r.pen_a == 0 and r.pts_b == 0 and r.adv_b == 0 and r.pen_b == 0)
        for r in in_window[:4]
    )
    if not saw_zero_zero:
        return False, "nonzero_opening_score"

    for ev in timeline.events:
        if float(ev.get("match_elapsed_sec") or 0.0) < min_first_event_elapsed_sec:
            return False, "instant_t0_score_jump"

    return True, "ok"


def _stable_score_states(
    readings: list[HudFrameReading],
    pts_attr: str,
    min_run: int = 2,
) -> list[tuple[float, int, str]]:
    """Returns [(first_t_sec, pts_val, clock_str)] held for >= min_run consecutive valid frames."""
    vals = [
        (r.t_sec, int(getattr(r, pts_attr)), r.clock_str)
        for r in readings
        if getattr(r, pts_attr) is not None and is_ibjjf_legal_score(int(getattr(r, pts_attr)), 0, 0)
    ]
    out: list[tuple[float, int, str]] = []
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1][1] == vals[i][1]:
            j += 1
        if (j - i + 1) >= min_run and (not out or out[-1][1] != vals[i][1]):
            out.append((vals[i][0], vals[i][1], vals[i][2]))
        i = j + 1
    return out


def refine_bout_timeline_8fps(
    ffmpeg_bin: str,
    stream_mp4: Path,
    match_id: str,
    hud_family: str,
    template_cfg: dict[str, Any],
    seg: BoutSegment,
    coarse_events: list[dict[str, Any]],
    work_dir: Path,
    *,
    refine_fps: float = 8.0,
    ocr_workers: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Densifies coarse 0.5 fps score transitions at 8 fps directly from local 1080p stream.mp4."""
    if not coarse_events:
        return [], []

    hud_box: NormalizedBox = template_cfg["hud_box"]
    cw, ch = hud_box.x1 - hud_box.x0, hud_box.y1 - hud_box.y0
    vf = (
        f"fps={refine_fps:.3f},"
        f"crop=w='trunc(iw*{cw:.4f}/2)*2':h='trunc(ih*{ch:.4f}/2)*2':"
        f"x='trunc(iw*{hud_box.x0:.4f}/2)*2':y='trunc(ih*{hud_box.y0:.4f}/2)*2',"
        "scale=iw*2:ih*2"
    )

    refined_events: list[dict[str, Any]] = []
    atomic_labels: list[dict[str, Any]] = []

    for ei, ev in enumerate(coarse_events):
        t_video_coarse = float(ev["video_sec"])
        t_rel_coarse = round(max(0.0, t_video_coarse - seg.start_sec), 2)
        side = str(ev.get("athlete") or ev.get("side") or "A")
        pts_delta = int(ev.get("pts_delta") or 0)
        adv_delta = int(ev.get("adv_delta") or 0)
        pen_delta = int(ev.get("pen_delta") or 0)
        sa = dict(ev.get("score_after") or {})
        base_label = {
            "match_id": match_id,
            "hud_template": hud_family,
            "side": side,
            "hud_t_coarse": t_rel_coarse,
        }

        if pts_delta <= 0:
            refined_events.append(dict(ev))
            if adv_delta != 0:
                atomic_labels.append(
                    {**base_label, "kind": "advantage", "value": adv_delta, "hud_t": t_rel_coarse, "merged": False}
                )
            if pen_delta != 0:
                atomic_labels.append(
                    {**base_label, "kind": "penalty", "value": pen_delta, "hud_t": t_rel_coarse, "merged": False}
                )
            continue

        pts_key = "pts_a" if side == "A" else "pts_b"
        pts_after = int(sa.get(pts_key, pts_delta))
        pts_before = pts_after - pts_delta
        merged = pts_delta not in LEGAL_POINT_STEPS
        span = 12.0 if merged else 4.5
        w_t0 = max(seg.start_sec, t_video_coarse - span)
        w_t1 = min(seg.end_sec, t_video_coarse + 1.5)

        sub_dir = work_dir / f"ref8_{ei:02d}"
        readings_8: list[HudFrameReading] = []
        if w_t1 > w_t0 + 0.25:
            sub_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{w_t0:.3f}",
                    "-t",
                    f"{w_t1 - w_t0:.3f}",
                    "-i",
                    str(stream_mp4),
                    "-vf",
                    vf,
                    "-q:v",
                    "2",
                    str(sub_dir / "c_%05d.jpg"),
                ],
                env=_env(),
                check=False,
                capture_output=True,
                timeout=180,
            )
            if proc.returncode == 0:
                files = sorted(sub_dir.glob("c_*.jpg"))
                crops = [(round(w_t0 + idx / refine_fps, 3), p) for idx, p in enumerate(files)]
                if crops:
                    readings_8 = run_hud_ocr_over_crops(crops, template_cfg, workers=max(1, min(4, ocr_workers)))
            shutil.rmtree(sub_dir, ignore_errors=True)

        states = _stable_score_states(readings_8, pts_key, min_run=2 if merged else 3)
        after_hit = next(((t, clk) for t, v, clk in states if v == pts_after), None)
        inter = [(t, v, clk) for t, v, clk in states if pts_before < v < pts_after]

        if merged and inter:
            prev_v = pts_before
            chain = [
                *inter,
                (
                    after_hit[0] if after_hit else t_video_coarse,
                    pts_after,
                    after_hit[1] if after_hit else str(ev.get("match_clock_str") or ""),
                ),
            ]
            valid_chain = all(chain[k][1] > (pts_before if k == 0 else chain[k - 1][1]) for k in range(len(chain)))
            if valid_chain:
                for step_idx, (t_step, v_step, clk_step) in enumerate(chain):
                    step_delta = v_step - prev_v
                    t_rel = round(max(0.0, t_step - seg.start_sec), 2)
                    step_sa = dict(sa)
                    step_sa[pts_key] = v_step
                    is_last_step = step_idx == len(chain) - 1
                    refined_events.append(
                        {
                            "match_elapsed_sec": t_rel,
                            "video_sec": round(t_step, 2),
                            "match_clock_str": clk_step or str(ev.get("match_clock_str") or ""),
                            "athlete": side,
                            "side": side,
                            "pts_delta": step_delta,
                            "point_delta": step_delta,
                            "adv_delta": adv_delta if is_last_step else 0,
                            "pen_delta": pen_delta if is_last_step else 0,
                            "score_after": step_sa,
                        }
                    )
                    atomic_labels.append(
                        {
                            **base_label,
                            "kind": "points",
                            "value": step_delta,
                            "hud_t": t_rel,
                            "merged": step_delta not in LEGAL_POINT_STEPS,
                            "split_from": pts_delta,
                            "ocr_support": len(readings_8),
                            "refined": True,
                        }
                    )
                    prev_v = v_step
            else:
                t_vid = after_hit[0] if after_hit else t_video_coarse
                t_rel = round(max(0.0, t_vid - seg.start_sec), 2)
                ev_copy = dict(ev)
                ev_copy["video_sec"] = round(t_vid, 2)
                ev_copy["match_elapsed_sec"] = t_rel
                refined_events.append(ev_copy)
                atomic_labels.append(
                    {
                        **base_label,
                        "kind": "points",
                        "value": pts_delta,
                        "hud_t": t_rel,
                        "merged": merged,
                        "split_from": None,
                        "ocr_support": len(readings_8),
                        "refined": after_hit is not None,
                    }
                )
        else:
            t_vid = after_hit[0] if after_hit else t_video_coarse
            t_rel = round(max(0.0, t_vid - seg.start_sec), 2)
            ev_copy = dict(ev)
            ev_copy["video_sec"] = round(t_vid, 2)
            ev_copy["match_elapsed_sec"] = t_rel
            if after_hit and after_hit[1]:
                ev_copy["match_clock_str"] = after_hit[1]
            refined_events.append(ev_copy)
            atomic_labels.append(
                {
                    **base_label,
                    "kind": "points",
                    "value": pts_delta,
                    "hud_t": t_rel,
                    "merged": merged,
                    "split_from": None,
                    "ocr_support": len(readings_8),
                    "refined": after_hit is not None,
                }
            )

        if adv_delta != 0:
            atomic_labels.append(
                {**base_label, "kind": "advantage", "value": adv_delta, "hud_t": t_rel_coarse, "merged": False}
            )
        if pen_delta != 0:
            atomic_labels.append(
                {**base_label, "kind": "penalty", "value": pen_delta, "hud_t": t_rel_coarse, "merged": False}
            )

    refined_events.sort(key=lambda e: (float(e["video_sec"]), str(e["side"])))
    atomic_labels.sort(key=lambda e: (float(e["hud_t"]), str(e["side"])))
    return refined_events, atomic_labels


def render_masked_train_clip_1080p(
    ffmpeg_bin: str,
    src_video: Path,
    start_sec: float,
    end_sec: float,
    dst_video: Path,
    preset_name: str,
    *,
    source_fps: float = 30.0,
    max_fps: float = 30.0,
    target_height: int = 1080,
) -> None:
    """Renders a 1920x1080 solid-#000 HUD-masked MP4 capped at <=30 fps (train_v1 throughput path)."""
    resolved = resolve_preset_name(preset_name, None)
    preset = resolve_preset(resolved)
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, end_sec - start_sec)

    vf_parts: list[str] = []
    if max_fps > 0 and source_fps > max_fps + 1.0:
        vf_parts.append(f"fps={max_fps:g}")
    for box in preset.mask_boxes:
        if box.active_until_sec is not None:
            if start_sec >= box.active_until_sec:
                continue
            rem = max(0.5, box.active_until_sec - start_sec)
            vf_parts.append(
                f"drawbox=x='iw*{box.x0:.4f}':y='ih*{box.y0:.4f}':"
                f"w='iw*{(box.x1 - box.x0):.4f}':h='ih*{(box.y1 - box.y0):.4f}':"
                f"color=black@1.0:t=fill:enable='lte(t,{rem:.2f})'"
            )
        else:
            vf_parts.append(
                f"drawbox=x='iw*{box.x0:.4f}':y='ih*{box.y0:.4f}':"
                f"w='iw*{(box.x1 - box.x0):.4f}':h='ih*{(box.y1 - box.y0):.4f}':"
                "color=black@1.0:t=fill"
            )
    vf_parts.append(f"scale=-2:{target_height}")
    vf_chain = ",".join(vf_parts)

    encoder_attempts: list[tuple[list[str], list[str]]] = (
        [
            (["-hwaccel", "videotoolbox"], ["-c:v", "h264_videotoolbox", "-b:v", "4500k", "-allow_sw", "1"]),
            ([], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]),
        ]
        if sys.platform == "darwin"
        else [([], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"])]
    )
    last_exc: Exception | None = None
    for hw_in, enc_args in encoder_attempts:
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    *hw_in,
                    "-ss",
                    f"{max(0.0, start_sec):.2f}",
                    "-t",
                    f"{duration:.2f}",
                    "-i",
                    str(src_video),
                    "-vf",
                    vf_chain,
                    "-an",
                    *enc_args,
                    "-pix_fmt",
                    "yuv420p",
                    str(dst_video),
                ],
                env=_env(),
                check=True,
                capture_output=True,
                timeout=420,
            )
            last_exc = None
            break
        except subprocess.CalledProcessError as exc:
            last_exc = exc
            dst_video.unlink(missing_ok=True)
    if last_exc is not None:
        raise last_exc


def determine_winner_and_method(
    final_a: dict[str, int],
    final_b: dict[str, int],
    seg: BoutSegment,
) -> tuple[str, str]:
    """Determines IBJJF winner and method deterministically from final score and clock state."""
    if final_a["penalties"] >= 4 and final_b["penalties"] < 4:
        return "B", "dq"
    if final_b["penalties"] >= 4 and final_a["penalties"] < 4:
        return "A", "dq"

    early_stop = seg.end_reason == "clock_frozen_stoppage" or (
        seg.end_reason == "winner_banner" and seg.end_clock_sec >= 25
    )

    if final_a["points"] != final_b["points"]:
        winner = "A" if final_a["points"] > final_b["points"] else "B"
        return winner, ("submission" if early_stop else "points")
    if final_a["advantages"] != final_b["advantages"]:
        winner = "A" if final_a["advantages"] > final_b["advantages"] else "B"
        return winner, ("submission" if early_stop else "advantages")
    if final_a["penalties"] != final_b["penalties"]:
        winner = "A" if final_a["penalties"] < final_b["penalties"] else "B"
        return winner, ("submission" if early_stop else "penalties")
    if early_stop:
        return "unknown", "submission"
    return "unknown", "referee_decision"


def effective_mask_version(hud_family: str, raw_templates: dict[str, Any], requested: str = "v2") -> str:
    if requested == "v1":
        return "v1"
    cfg = raw_templates.get(hud_family) or {}
    return requested if cfg.get(f"mask_boxes_{requested}") else "v1"


def verify_rendered_clip_12frames(
    mp4_path: Path,
    preset_key: str,
    graphics: list[NormalizedBox],
    n_frames: int = 12,
) -> dict[str, Any]:
    """Verifies assert_frame_leakage_free + assert_regions_black on 12 frames sampled across the MP4."""
    cap = cv2.VideoCapture(str(mp4_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    checked = 0
    failures: list[dict[str, Any]] = []
    if total > 0:
        for k in range(n_frames):
            fi = int(total * (k + 0.5) / n_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                failures.append({"frame": fi, "error": "decode_failed"})
                continue
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            try:
                assert_frame_leakage_free(img, preset_name=preset_key)
                assert_regions_black(img, graphics)
            except ScoreboardLeakageError as exc:
                failures.append({"frame": fi, "t": round(fi / max(1.0, fps), 2), "error": str(exc)[:240]})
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


def _gcs_cp(gcloud_bin: str, local_path: Path, gcs_uri: str, *, timeout: int = 360) -> bool:
    for attempt in range(2):
        proc = subprocess.run(
            [gcloud_bin, "storage", "cp", str(local_path), gcs_uri, "--quiet"],
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True
        if attempt == 0:
            time.sleep(1.5)
    return False


def _gcs_download_file(gcloud_bin: str, gcs_uri: str, local_path: Path, *, timeout: int = 600) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        proc = subprocess.run(
            [gcloud_bin, "storage", "cp", gcs_uri, str(local_path), "--quiet"],
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        if proc.returncode == 0 and local_path.is_file():
            return True
        if attempt == 0:
            time.sleep(1.5)
    return False


def _gcs_ls(gcloud_bin: str, gcs_pattern: str, *, timeout: int = 120) -> list[str]:
    proc = subprocess.run(
        [gcloud_bin, "storage", "ls", gcs_pattern],
        env=_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = f"{proc.stderr or ''}\n{proc.stdout or ''}".lower()
        if "matched no objects" in err or "not found" in err or "does not exist" in err:
            return []
        raise RuntimeError(f"gcloud storage ls {gcs_pattern} failed: {err[-240:].strip()}")
    return sorted(line.strip() for line in (proc.stdout or "").splitlines() if line.strip().startswith("gs://"))


def _gcs_exists(gcloud_bin: str, gcs_uri: str, *, timeout: int = 60) -> bool:
    proc = subprocess.run(
        [gcloud_bin, "storage", "ls", gcs_uri],
        env=_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    return proc.returncode == 0


def _gcs_rm(gcloud_bin: str, gcs_uris: list[str], *, timeout: int = 120) -> bool:
    if not gcs_uris:
        return True
    for attempt in range(2):
        proc = subprocess.run(
            [gcloud_bin, "storage", "rm", "--quiet", *gcs_uris],
            env=_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True
        if attempt == 0:
            time.sleep(1.5)
    return False


def build_train_manifest_row(
    *,
    match_id: str,
    stream: dict[str, Any],
    hud_family: str,
    seg: BoutSegment,
    timeline: TimelineExtraction,
    refined_events: list[dict[str, Any]],
    bout_meta: dict[str, Any],
    athlete_a: str = "Athlete A",
    athlete_b: str = "Athlete B",
    mask_version: str,
    hd_height: int,
    clip_fps: float = 30.0,
    verify_frames: int,
    gcs_masked_uri: str,
    gcs_hud_card_uri: str | None,
    web_crossval: dict[str, Any] | None = None,
    ground_truth_source: str = "apple_vision_ocr_8fps_v1",
) -> dict[str, Any]:
    """Builds a dataset_train_v1.jsonl record compatible with feature_extractor and score_feature_cache."""
    vid = str(stream["video_id"])
    url = str(stream.get("url") or f"https://www.youtube.com/watch?v={vid}")
    fa = timeline.final_score_a
    fb = timeline.final_score_b
    winner, method = determine_winner_and_method(fa, fb, seg)

    return {
        "match_id": match_id,
        "split": "train",
        "video_id": vid,
        "video_url": url,
        "event_id": str(stream.get("event_id") or vid),
        "event_name": str(stream.get("event_hint") or stream.get("title") or hud_family),
        "source": str(stream.get("channel_name") or stream.get("channel_handle") or hud_family),
        "footage_type": "broadcast_masked",
        "hud_template": hud_family,
        "hud_family": hud_family,
        "mask_version": mask_version,
        "hd_height": hd_height,
        "clip_fps": round(clip_fps, 3),
        "start_sec": round(seg.start_sec, 2),
        "end_sec": round(seg.end_sec, 2),
        "duration_sec": seg.duration_sec,
        "end_reason": seg.end_reason,
        "clock_at_end": timeline.clock_at_end or format_clock(seg.end_clock_sec),
        "athlete_a": athlete_a or "Athlete A",
        "athlete_b": athlete_b or "Athlete B",
        "belt": bout_meta["belt"],
        "uniform": bout_meta["uniform"],
        "age_division": bout_meta["age_division"],
        "division": bout_meta["division"],
        "ground_truth": {
            "points_a": fa["points"],
            "adv_a": fa["advantages"],
            "pen_a": fa["penalties"],
            "points_b": fb["points"],
            "adv_b": fb["advantages"],
            "pen_b": fb["penalties"],
            "winner": winner,
            "method": method,
            "timeline_events": refined_events,
        },
        "ground_truth_source": ground_truth_source,
        "web_crossval": web_crossval,
        "vlm_cost_usd": 0.0,
        "leakage_check_passed": True,
        "verify_frames_checked": verify_frames,
        "gcs_masked_uri": gcs_masked_uri,
        "gcs_hud_card_uri": gcs_hud_card_uri,
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(),
    }


class TrainCorpusState:
    """Thread-safe incremental writer for dataset_train_v1, event_labels_train_v1, and splits_train_v1."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_path = out_dir / "dataset_train_v1.jsonl"
        self.events_path = out_dir / "event_labels_train_v1.jsonl"
        self.splits_path = out_dir / "splits_train_v1.json"
        self.streams_path = out_dir / "stream_manifest_train_v1.jsonl"
        self.lock = threading.Lock()

        self.match_ids: list[str] = []
        self.match_id_set: set[str] = set()
        self.video_ids_by_fam: dict[str, set[str]] = defaultdict(set)
        self.bouts_by_fam: dict[str, int] = defaultdict(int)
        self.finished_streams: dict[str, dict[str, Any]] = {}

        self._load_existing()

    def _load_existing(self) -> None:
        if self.dataset_path.is_file():
            for line in self.dataset_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                mid = str(rec["match_id"])
                fam = str(rec["hud_template"])
                vid = str(rec["video_id"])
                if mid not in self.match_id_set:
                    self.match_ids.append(mid)
                    self.match_id_set.add(mid)
                    self.bouts_by_fam[fam] += 1
                    self.video_ids_by_fam[fam].add(vid)
        if self.streams_path.is_file():
            for line in self.streams_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                srec = json.loads(line)
                vid = str(srec.get("video_id") or "")
                if vid:
                    self.finished_streams[vid] = srec
        self._write_splits_unlocked()

    def _write_splits_unlocked(self) -> None:
        all_vids = sorted({v for vs in self.video_ids_by_fam.values() for v in vs})
        payload = {
            "split_version": "train_v1",
            "train_match_ids": list(self.match_ids),
            "train_video_ids": all_vids,
            "counts": {
                "total_bouts": len(self.match_ids),
                "total_streams": len(all_vids),
                "by_family": dict(sorted(self.bouts_by_fam.items())),
            },
        }
        tmp = self.splits_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.splits_path)

    def has_match(self, match_id: str) -> bool:
        with self.lock:
            return match_id in self.match_id_set

    def record_bout(self, row: dict[str, Any], atomic_events: list[dict[str, Any]]) -> bool:
        mid = str(row["match_id"])
        fam = str(row["hud_template"])
        vid = str(row["video_id"])
        with self.lock:
            if mid in self.match_id_set:
                return False
            with self.dataset_path.open("a", encoding="utf-8") as dfh:
                dfh.write(json.dumps(row, ensure_ascii=True) + "\n")
                dfh.flush()
                os.fsync(dfh.fileno())
            if atomic_events:
                with self.events_path.open("a", encoding="utf-8") as efh:
                    for ev in atomic_events:
                        efh.write(json.dumps(ev, ensure_ascii=True) + "\n")
                    efh.flush()
                    os.fsync(efh.fileno())
            self.match_ids.append(mid)
            self.match_id_set.add(mid)
            self.bouts_by_fam[fam] += 1
            self.video_ids_by_fam[fam].add(vid)
            self._write_splits_unlocked()
            return True

    def record_stream(self, stream_rec: dict[str, Any]) -> None:
        with self.lock:
            self.finished_streams[str(stream_rec["video_id"])] = stream_rec
            with self.streams_path.open("a", encoding="utf-8") as sfh:
                sfh.write(json.dumps(stream_rec, ensure_ascii=True) + "\n")
                sfh.flush()


def process_downloaded_stream(
    *,
    stream: dict[str, Any],
    stream_mp4: Path,
    dl_info: dict[str, Any],
    work_dir: Path,
    upload_stage_root: Path,
    upload_pool: ThreadPoolExecutor,
    upload_slots: threading.Semaphore,
    raw_templates: dict[str, Any],
    parsed_templates: dict[str, dict[str, Any]],
    crossval_index: dict[tuple[str, str], dict[str, Any]],
    state: TrainCorpusState,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    gcloud_bin: str | None,
    gcs_prefix: str,
    fps: float = 0.5,
    refine_fps: float = 8.0,
    max_clip_fps: float = 30.0,
    verify_frames: int = 12,
    ocr_workers: int = 6,
    encode_workers: int = 4,
    max_bouts_this_stream: int = 30,
    upload: bool = True,
) -> tuple[dict[str, Any], list[Future[bool]]]:
    """Runs parallel 0.5fps OCR, 8fps refinement, 1080p<=30fps v2 masking, 12-frame gate, and enqueues async uploads."""
    vid = str(stream["video_id"])
    fam = str(stream["hud_family"])
    tmpl_cfg = parsed_templates[fam]
    raw_cfg = raw_templates[fam]
    mv = effective_mask_version(fam, raw_templates, "v2")
    preset_key = versioned_preset_name(fam, mv) if mv != "v1" else fam
    graphics = list(graphic_regions(raw_cfg).values())
    source_fps = float(dl_info.get("native_fps") or 30.0)

    t0 = time.perf_counter()
    local_dur = _probe_duration(ffprobe_bin, stream_mp4)
    crops_dir = work_dir / "hud_crops"
    crops = extract_hud_crops_parallel(
        ffmpeg_bin,
        stream_mp4,
        local_dur,
        tmpl_cfg["hud_box"],
        crops_dir,
        fps=fps,
        chunk_workers=min(6, ocr_workers),
    )
    readings = run_hud_ocr_over_crops(crops, tmpl_cfg, batch_size=96, workers=ocr_workers)
    shutil.rmtree(crops_dir, ignore_errors=True)

    segments = segment_bouts_from_readings(readings, min_duration_sec=60.0, max_duration_sec=700.0)
    t_ocr_done = time.perf_counter() - t0
    print(
        f"[OCR_DONE] {vid} ({fam}): dur={local_dur:.0f}s src_fps={source_fps:.1f} crops={len(crops)} "
        f"candidate_segments={len(segments)} in {t_ocr_done:.1f}s",
        flush=True,
    )

    accepted_jobs: list[tuple[int, BoutSegment, TimelineExtraction, dict[str, Any]]] = []
    skip_reasons: dict[str, int] = defaultdict(int)
    slice_offset = int(dl_info.get("slice_offset_sec") or 0)
    for seg_idx, seg in enumerate(segments):
        if len(accepted_jobs) >= max_bouts_this_stream:
            break
        match_id = f"trn_{_slugify(fam, 16)}_{vid}_{round(slice_offset + seg.start_sec):05d}"
        if state.has_match(match_id):
            skip_reasons["already_recorded"] += 1
            continue
        bout_meta = infer_bout_metadata_from_ocr(readings, seg.start_sec, seg.end_sec, stream)
        if bout_meta["is_kids_bout"]:
            skip_reasons["kids_division_hud"] += 1
            continue
        timeline = extract_score_timeline(readings, seg.start_sec, seg.end_sec)
        ok, reason = validate_clean_ocr_bout(readings, seg, timeline)
        if not ok:
            skip_reasons[reason] += 1
            continue
        accepted_jobs.append((seg_idx, seg, timeline, bout_meta))

    print(
        f"[CANDIDATES] {vid} ({fam}): {len(accepted_jobs)}/{len(segments)} passed OCR gates "
        f"(skips={dict(skip_reasons)})",
        flush=True,
    )

    encoded_ready = 0
    leak_failures = 0
    seen_pairs: set[tuple[str, str]] = set()
    upload_futures: list[Future[bool]] = []
    count_lock = threading.Lock()

    def _async_upload_and_record(
        staged_dir: Path,
        staged_mp4: Path,
        staged_card: Path | None,
        gcs_masked: str,
        gcs_card: str | None,
        row: dict[str, Any],
        atomic_events: list[dict[str, Any]],
    ) -> bool:
        mid = str(row["match_id"])
        try:
            if upload and gcloud_bin:
                if not _gcs_cp(gcloud_bin, staged_mp4, gcs_masked):
                    print(f"  [UPLOAD_ERR] {mid}: failed uploading {gcs_masked}", flush=True)
                    return False
                if staged_card is not None and gcs_card:
                    _gcs_cp(gcloud_bin, staged_card, gcs_card)
            if state.record_bout(row, atomic_events):
                gt = row["ground_truth"]
                print(
                    f"  [TRAIN_OK] {mid} ({row['mask_version']}, {row['hd_height']}p@{row['clip_fps']:.0f}fps): "
                    f"{row['athlete_a']} vs {row['athlete_b']} | "
                    f"{gt['points_a']}-{gt['points_b']} ({gt['method']}, ev={len(gt['timeline_events'])}, "
                    f"{row['duration_sec']:.0f}s)",
                    flush=True,
                )
                return True
            return False
        finally:
            shutil.rmtree(staged_dir, ignore_errors=True)
            upload_slots.release()

    def _encode_and_verify(job: tuple[int, BoutSegment, TimelineExtraction, dict[str, Any]]) -> None:
        nonlocal encoded_ready, leak_failures
        seg_idx, seg, timeline, bout_meta = job
        match_id = f"trn_{_slugify(fam, 16)}_{vid}_{round(slice_offset + seg.start_sec):05d}"
        bout_dir = work_dir / f"bout_{seg_idx:03d}"
        bout_dir.mkdir(parents=True, exist_ok=True)
        try:
            open_img = _extract_frame(ffmpeg_bin, stream_mp4, min(local_dur - 1.0, seg.start_sec + 4.0))
            end_img = _extract_frame(
                ffmpeg_bin,
                stream_mp4,
                min(local_dur - 1.0, max(seg.start_sec + 5.0, seg.hud_end_sec)),
            )
            name_frames = [im for im in (end_img, open_img) if im is not None]
            athlete_a, athlete_b = extract_athlete_names_from_frames(raw_cfg, name_frames, bout_dir / "names")

            na = normalize_token_str(athlete_a)
            nb = normalize_token_str(athlete_b)
            if na and nb and na != "athlete a" and nb != "athlete b":
                with count_lock:
                    if (na, nb) in seen_pairs or (nb, na) in seen_pairs:
                        return
                    seen_pairs.add((na, nb))

            refined_events, atomic_events = refine_bout_timeline_8fps(
                ffmpeg_bin=ffmpeg_bin,
                stream_mp4=stream_mp4,
                match_id=match_id,
                hud_family=fam,
                template_cfg=tmpl_cfg,
                seg=seg,
                coarse_events=timeline.events,
                work_dir=bout_dir,
                refine_fps=refine_fps,
                ocr_workers=2,
            )

            sum_pts_a = sum(int(e["pts_delta"]) for e in refined_events if e["side"] == "A")
            sum_pts_b = sum(int(e["pts_delta"]) for e in refined_events if e["side"] == "B")
            if sum_pts_a != timeline.final_score_a["points"] or sum_pts_b != timeline.final_score_b["points"]:
                return

            masked_mp4 = bout_dir / "masked_v2.mp4"
            target_h = int(dl_info.get("height") or 1080)
            render_masked_train_clip_1080p(
                ffmpeg_bin=ffmpeg_bin,
                src_video=stream_mp4,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                dst_video=masked_mp4,
                preset_name=preset_key,
                source_fps=source_fps,
                max_fps=max_clip_fps,
                target_height=target_h,
            )
            ver = verify_rendered_clip_12frames(masked_mp4, preset_key, graphics, n_frames=verify_frames)
            if ver["failures"] or ver["frames_checked"] < verify_frames or ver["height"] < 720:
                with count_lock:
                    leak_failures += 1
                print(
                    f"  [GATE_REJECT] {match_id}: height={ver['height']} checked={ver['frames_checked']} "
                    f"failures={ver['failures'][:1]}",
                    flush=True,
                )
                return

            card_jpg = bout_dir / "hud_card.jpg"
            has_card = False
            if open_img is not None and end_img is not None:
                banner_ts = seg.banner_sec if seg.banner_sec is not None else min(local_dur - 1.0, seg.end_sec + 2.0)
                banner_img = _extract_frame(ffmpeg_bin, stream_mp4, banner_ts) or end_img
                build_hud_composite_card(match_id, fam, tmpl_cfg["hud_box"], open_img, end_img, banner_img, card_jpg)
                has_card = card_jpg.is_file()

            # Check zero-latency offline bracket cache if available
            matched_crossval = None
            if crossval_index and na != "athlete a":
                for (wname, summary_prefix), cv_rec in crossval_index.items():
                    if (na in wname or wname in na or nb in wname or wname in nb) and (
                        na in summary_prefix and nb[:10] in summary_prefix
                    ):
                        matched_crossval = cv_rec
                        break

            gcs_dir = f"{gcs_prefix.rstrip('/')}/{match_id}"
            gcs_masked = f"{gcs_dir}/masked_v2.mp4"
            gcs_card: str | None = f"{gcs_dir}/hud_card.jpg" if has_card else None

            row = build_train_manifest_row(
                match_id=match_id,
                stream=stream,
                hud_family=fam,
                seg=seg,
                timeline=timeline,
                refined_events=refined_events,
                bout_meta=bout_meta,
                athlete_a=athlete_a,
                athlete_b=athlete_b,
                mask_version=mv,
                hd_height=int(ver["height"]),
                clip_fps=float(ver["fps"]),
                verify_frames=int(ver["frames_checked"]),
                gcs_masked_uri=gcs_masked,
                gcs_hud_card_uri=gcs_card,
                web_crossval=matched_crossval,
                ground_truth_source=(
                    "apple_vision_ocr_8fps_v1"
                    if _get_macos_vision_ocr_bin() is not None
                    else "rapidocr_onnx_8fps_v1"
                ),
            )

            # Stage verified files outside work_dir so stream_mp4 & work_dir can be unlinked immediately!
            upload_slots.acquire()
            staged_dir = upload_stage_root / match_id
            staged_dir.mkdir(parents=True, exist_ok=True)
            staged_mp4 = staged_dir / "masked_v2.mp4"
            shutil.move(str(masked_mp4), str(staged_mp4))
            staged_card: Path | None = None
            if has_card:
                staged_card = staged_dir / "hud_card.jpg"
                shutil.move(str(card_jpg), str(staged_card))

            fut = upload_pool.submit(
                _async_upload_and_record,
                staged_dir,
                staged_mp4,
                staged_card,
                gcs_masked,
                gcs_card,
                row,
                atomic_events,
            )
            with count_lock:
                encoded_ready += 1
                upload_futures.append(fut)
        except Exception as exc:  # noqa: BLE001
            print(f"  [BOUT_ERR] {match_id}: {exc}", file=sys.stderr, flush=True)
        finally:
            shutil.rmtree(bout_dir, ignore_errors=True)

    with ThreadPoolExecutor(max_workers=max(1, encode_workers)) as pool:
        futs = [pool.submit(_encode_and_verify, j) for j in accepted_jobs]
        for fut in as_completed(futs):
            fut.result()

    meta_summary = {
        "video_id": vid,
        "hud_family": fam,
        "event_hint": stream.get("event_hint") or stream.get("title"),
        "status": "completed",
        "height": dl_info.get("height", 1080),
        "native_fps": source_fps,
        "stream_bytes": dl_info.get("bytes", 0),
        "download_sec": dl_info.get("download_sec", 0.0),
        "encode_sec": round(time.perf_counter() - t0, 1),
        "candidate_segments": len(segments),
        "ocr_passed": len(accepted_jobs),
        "bouts_encoded": encoded_ready,
        "bouts_uploaded": 0,
        "leak_failures": leak_failures,
        "skip_reasons": dict(skip_reasons),
    }
    return meta_summary, upload_futures


def write_staged_meta(meta_path: Path, payload: dict[str, Any]) -> None:
    """Atomically writes staged stream metadata JSON."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(meta_path)


def build_staged_meta_payload(
    *,
    cand: dict[str, Any],
    dl_info: dict[str, Any],
    slice_offset_sec: int,
    slice_end_sec: int,
    section_spec: str,
    stream_filename: str,
) -> dict[str, Any]:
    """Builds the meta.json payload stored beside each staged stream MP4."""
    vid = str(cand["video_id"])
    fam = str(cand["hud_family"])
    dl_copy = dict(dl_info)
    dl_copy["slice_offset_sec"] = int(slice_offset_sec)
    return {
        "video_id": vid,
        "hud_family": fam,
        "slice_offset_sec": int(slice_offset_sec),
        "slice_start_sec": int(slice_offset_sec),
        "slice_end_sec": int(slice_end_sec),
        "section_spec": str(section_spec),
        "stream_filename": str(stream_filename),
        "staged_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "cand": dict(cand),
        "dl_info": dl_copy,
    }


def discover_staged_streams(staged_dir: Path) -> list[dict[str, Any]]:
    """Discovers valid staged <DIR>/<video_id>/meta.json + stream_<video_id>.mp4 entries."""
    if not staged_dir.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for sub in sorted(staged_dir.iterdir(), key=lambda p: p.name):
        if not sub.is_dir():
            continue
        meta_path = sub / STAGED_META_FILENAME
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict):
            continue
        cand = dict(meta.get("cand") or {})
        dl_info = dict(meta.get("dl_info") or {})
        vid = str(meta.get("video_id") or cand.get("video_id") or sub.name).strip()
        fam = str(meta.get("hud_family") or cand.get("hud_family") or "").strip()
        if not vid or not fam:
            continue
        raw_offset = meta.get("slice_offset_sec")
        slice_offset = int(raw_offset if raw_offset is not None else (dl_info.get("slice_offset_sec") or 0))
        cand.setdefault("video_id", vid)
        cand.setdefault("hud_family", fam)
        dl_info["slice_offset_sec"] = slice_offset

        stream_filename = str(meta.get("stream_filename") or f"stream_{vid}.mp4")
        stream_mp4 = sub / stream_filename
        if not stream_mp4.is_file():
            fallback_mp4 = sub / f"stream_{vid}.mp4"
            if not fallback_mp4.is_file():
                continue
            stream_mp4 = fallback_mp4

        found.append(
            {
                "video_id": vid,
                "hud_family": fam,
                "slice_offset_sec": slice_offset,
                "staged_at_utc": str(meta.get("staged_at_utc") or ""),
                "cand": cand,
                "dl_info": dl_info,
                "stage_dir": sub,
                "meta_path": meta_path,
                "stream_mp4": stream_mp4,
            }
        )
    found.sort(key=lambda item: (item["staged_at_utc"], item["video_id"]))
    return found


def _pick_next_balanced_candidate(
    ranked_by_family: dict[str, list[dict[str, Any]]],
    *,
    families: tuple[str, ...],
    cursors: dict[str, int],
    excluded_video_ids: set[str],
    family_counts: dict[str, int],
    bouts_by_fam: dict[str, int],
) -> dict[str, Any] | None:
    """Picks the next eligible candidate from the least-represented broadcast family."""
    fam_order = {f: idx for idx, f in enumerate(families)}
    ordered_fams = sorted(
        families,
        key=lambda f: (family_counts[f], bouts_by_fam[f], fam_order[f]),
    )
    for fam in ordered_fams:
        cands = ranked_by_family.get(fam) or []
        while cursors[fam] < len(cands):
            cand = cands[cursors[fam]]
            cursors[fam] += 1
            vid = str(cand.get("video_id") or "").strip()
            if not vid or vid in excluded_video_ids:
                continue
            excluded_video_ids.add(vid)
            return cand
    return None


def plan_staged_downloads(
    ranked_by_family: dict[str, list[dict[str, Any]]],
    *,
    families: tuple[str, ...] = CORE_FAMILIES,
    max_staged_streams: int = DEFAULT_MAX_STAGED_STREAMS,
    finished_streams: dict[str, dict[str, Any]] | None = None,
    staged_streams: list[dict[str, Any]] | None = None,
    productive_streams: dict[str, int] | None = None,
    bouts_by_fam: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Plans up to max_staged_streams balanced across families, skipping staged and finished streams."""
    existing_staged = list(staged_streams or [])
    remaining_slots = max(0, int(max_staged_streams) - len(existing_staged))
    if remaining_slots <= 0:
        return []

    excluded_ids: set[str] = {str(v) for v in (finished_streams or {})}
    staged_by_fam: dict[str, int] = defaultdict(int)
    for item in existing_staged:
        excluded_ids.add(str(item["video_id"]))
        staged_by_fam[str(item["hud_family"])] += 1

    family_counts: dict[str, int] = defaultdict(int)
    bouts: dict[str, int] = defaultdict(int)
    for fam in families:
        family_counts[fam] = int((productive_streams or {}).get(fam, 0)) + staged_by_fam[fam]
        bouts[fam] = int((bouts_by_fam or {}).get(fam, 0))

    cursors: dict[str, int] = {fam: 0 for fam in families}
    planned: list[dict[str, Any]] = []
    while len(planned) < remaining_slots:
        cand = _pick_next_balanced_candidate(
            ranked_by_family,
            families=families,
            cursors=cursors,
            excluded_video_ids=excluded_ids,
            family_counts=family_counts,
            bouts_by_fam=bouts,
        )
        if cand is None:
            break
        family_counts[str(cand["hud_family"])] += 1
        planned.append(cand)
    return planned


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def discover_gcs_staged_streams(gcloud_bin: str, stage_gcs_prefix: str) -> list[dict[str, Any]]:
    """Lists all staged <stage_gcs_prefix>/<video_id>/stage_meta.json sorted deterministically."""
    prefix = stage_gcs_prefix.rstrip("/")
    uris = _gcs_ls(gcloud_bin, f"{prefix}/*/{GCS_STAGED_META_FILENAME}")
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for meta_uri in uris:
        rel = meta_uri[len(prefix) :].lstrip("/")
        parts = rel.split("/")
        if len(parts) != 2 or parts[1] != GCS_STAGED_META_FILENAME:
            continue
        vid = parts[0].strip()
        if not vid or vid.startswith("_") or vid in seen:
            continue
        seen.add(vid)
        items.append(
            {
                "video_id": vid,
                "gcs_meta_uri": meta_uri,
                "gcs_slice_uri": f"{prefix}/{vid}/{GCS_STAGED_SLICE_FILENAME}",
            }
        )
    items.sort(key=lambda item: item["video_id"])
    return items


def load_gcs_staged_metadata(gcloud_bin: str, stage_gcs_prefix: str) -> list[dict[str, Any]]:
    """Reads stage_meta.json from GCS to recover video_id and hud_family for Phase 1 resume."""
    entries = discover_gcs_staged_streams(gcloud_bin, stage_gcs_prefix)
    if not entries:
        return []
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rm_gcs_meta_") as tmp_str:
        tmp_dir = Path(tmp_str)

        def _fetch(item: dict[str, Any]) -> dict[str, Any]:
            vid = item["video_id"]
            dst = tmp_dir / f"{vid}.json"
            fam = ""
            if _gcs_download_file(gcloud_bin, item["gcs_meta_uri"], dst, timeout=60):
                try:
                    raw = json.loads(dst.read_text(encoding="utf-8"))
                    fam = str(raw.get("hud_family") or (raw.get("cand") or {}).get("hud_family") or "")
                except (OSError, json.JSONDecodeError):
                    fam = ""
            return {**item, "hud_family": fam}

        with ThreadPoolExecutor(max_workers=min(8, len(entries))) as pool:
            out = list(pool.map(_fetch, entries))
    out.sort(key=lambda item: item["video_id"])
    return out


def shard_items_for_task(
    items: list[T],
    *,
    task_index: int,
    task_count: int,
) -> list[T]:
    """Deterministically partitions items across Cloud Run tasks via idx % task_count == task_index."""
    if task_count <= 0:
        raise ValueError(f"task_count must be >= 1, got {task_count}")
    if not (0 <= task_index < task_count):
        raise ValueError(f"task_index must satisfy 0 <= {task_index} < {task_count}")
    return [item for idx, item in enumerate(items) if idx % task_count == task_index]


def merge_shard_payloads_into_state(
    shards: list[dict[str, Any]],
    state: TrainCorpusState,
) -> dict[str, Any]:
    """Atomically merges Cloud Run shard manifests into all 4 train_v1 files with strict deduplication."""
    ordered_shards = sorted(
        shards,
        key=lambda s: (str(s.get("completed_at_utc") or ""), str(s.get("video_id") or "")),
    )
    with state.lock:
        dataset_lines = (
            [ln for ln in state.dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if state.dataset_path.is_file()
            else []
        )
        event_lines = (
            [ln for ln in state.events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if state.events_path.is_file()
            else []
        )
        stream_lines = (
            [ln for ln in state.streams_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if state.streams_path.is_file()
            else []
        )
        completed_stream_ids = {
            vid
            for vid, rec in state.finished_streams.items()
            if str(rec.get("status") or "") == "completed"
        }

        new_bouts = 0
        dup_bouts = 0
        new_events = 0
        new_streams = 0
        dup_streams = 0

        for shard in ordered_shards:
            added_mids: set[str] = set()
            for row in shard.get("dataset_rows") or []:
                if not isinstance(row, dict):
                    continue
                mid = str(row.get("match_id") or "").strip()
                if not mid:
                    continue
                if mid in state.match_id_set:
                    dup_bouts += 1
                    continue
                fam = str(row.get("hud_template") or row.get("hud_family") or "").strip()
                vid = str(row.get("video_id") or "").strip()
                dataset_lines.append(json.dumps(row, ensure_ascii=True))
                state.match_ids.append(mid)
                state.match_id_set.add(mid)
                if fam:
                    state.bouts_by_fam[fam] += 1
                    if vid:
                        state.video_ids_by_fam[fam].add(vid)
                added_mids.add(mid)
                new_bouts += 1

            for ev in shard.get("event_labels") or []:
                if not isinstance(ev, dict):
                    continue
                ev_mid = str(ev.get("match_id") or "").strip()
                if ev_mid and ev_mid not in added_mids:
                    continue
                event_lines.append(json.dumps(ev, ensure_ascii=True))
                new_events += 1

            srec = shard.get("stream_record")
            if isinstance(srec, dict) and str(srec.get("video_id") or "").strip():
                vid = str(srec["video_id"]).strip()
                if vid in completed_stream_ids:
                    dup_streams += 1
                else:
                    if str(srec.get("status") or "") == "completed":
                        completed_stream_ids.add(vid)
                    state.finished_streams[vid] = srec
                    stream_lines.append(json.dumps(srec, ensure_ascii=True))
                    new_streams += 1

        _atomic_write_text(
            state.dataset_path,
            ("\n".join(dataset_lines) + "\n") if dataset_lines else "",
        )
        _atomic_write_text(
            state.events_path,
            ("\n".join(event_lines) + "\n") if event_lines else "",
        )
        _atomic_write_text(
            state.streams_path,
            ("\n".join(stream_lines) + "\n") if stream_lines else "",
        )
        state._write_splits_unlocked()

        total_streams = len({v for vs in state.video_ids_by_fam.values() for v in vs})
        return {
            "shards_processed": len(ordered_shards),
            "new_bouts": new_bouts,
            "duplicate_bouts_skipped": dup_bouts,
            "new_events": new_events,
            "new_streams": new_streams,
            "duplicate_streams_skipped": dup_streams,
            "total_bouts": len(state.match_ids),
            "total_streams": total_streams,
            "by_family": dict(sorted(state.bouts_by_fam.items())),
        }


def run_download_only_phase(
    *,
    staged_dir: Path,
    ranked_by_family: dict[str, list[dict[str, Any]]],
    families: tuple[str, ...],
    state: TrainCorpusState,
    master_cookies_path: Path,
    max_staged_streams: int,
    slice_duration_sec: int,
    min_free_disk_gb: float,
    inter_stream_pause_sec: float,
    concurrent_fragments: int,
    min_productive_bouts: int,
    plan_only: bool = False,
    stage_gcs_prefix: str | None = None,
) -> int:
    """Phase 1: downloads bounded afternoon adult slices locally or streams directly to GCS."""
    norm_stage_gcs = stage_gcs_prefix.rstrip("/") if stage_gcs_prefix else None
    gcloud_bin: str | None = None
    if norm_stage_gcs:
        if plan_only:
            try:
                gcloud_bin = _find_tool("gcloud")
            except RuntimeError:
                gcloud_bin = None
        else:
            gcloud_bin = _find_tool("gcloud")

    existing_local = discover_staged_streams(staged_dir)
    existing_by_vid: dict[str, dict[str, Any]] = {str(item["video_id"]): item for item in existing_local}
    if norm_stage_gcs and gcloud_bin:
        for g_item in load_gcs_staged_metadata(gcloud_bin, norm_stage_gcs):
            existing_by_vid.setdefault(str(g_item["video_id"]), g_item)
    existing_staged = list(existing_by_vid.values())

    productive_streams: dict[str, int] = defaultdict(int)
    for srec in state.finished_streams.values():
        if int(srec.get("bouts_uploaded") or 0) >= min_productive_bouts:
            productive_streams[str(srec.get("hud_family") or "")] += 1

    planned = plan_staged_downloads(
        ranked_by_family,
        families=families,
        max_staged_streams=max_staged_streams,
        finished_streams=state.finished_streams,
        staged_streams=existing_staged,
        productive_streams=productive_streams,
        bouts_by_fam=state.bouts_by_fam,
    )
    gcs_note = f" stage_gcs={norm_stage_gcs}" if norm_stage_gcs else ""
    print(
        f"[STAGE_PLAN] dir={staged_dir}{gcs_note} already_staged={len(existing_staged)} "
        f"target={max_staged_streams} planned_new={len(planned)} "
        f"slice_sec={slice_duration_sec} min_free_gb={min_free_disk_gb:.1f}",
        flush=True,
    )
    for idx, cand in enumerate(planned, 1):
        s_start, s_end, s_spec = compute_stream_slice(float(cand.get("duration_sec") or 0.0), slice_duration_sec)
        slice_note = f"slice {s_start}s..{s_end}s" if s_spec else "full"
        print(
            f"  {idx:2d}. {cand['video_id']} ({cand['hud_family']}, {slice_note}) | {cand.get('title')}",
            flush=True,
        )

    if plan_only:
        return 0

    if not planned:
        print(
            f"[STAGE_COMPLETE] newly_staged=0 total_staged={len(existing_staged)} (target {max_staged_streams} met or queue exhausted)",
            flush=True,
        )
        return 0

    staged_dir.mkdir(parents=True, exist_ok=True)
    if not master_cookies_path.is_file():
        raise FileNotFoundError(f"Master YouTube cookies missing: {master_cookies_path}")
    yt_dlp_bin = _find_tool("yt-dlp")

    excluded_ids: set[str] = set(state.finished_streams.keys())
    staged_by_fam: dict[str, int] = defaultdict(int)
    for item in existing_staged:
        excluded_ids.add(str(item["video_id"]))
        if item.get("hud_family"):
            staged_by_fam[str(item["hud_family"])] += 1

    family_counts: dict[str, int] = defaultdict(int)
    bouts: dict[str, int] = defaultdict(int)
    for fam in families:
        family_counts[fam] = productive_streams[fam] + staged_by_fam[fam]
        bouts[fam] = state.bouts_by_fam[fam]

    cursors: dict[str, int] = {fam: 0 for fam in families}
    newly_staged = 0
    gcs_upload_failures = 0
    first_dl = True

    while len(existing_staged) + newly_staged < max_staged_streams:
        free_gb = shutil.disk_usage(staged_dir).free / (1024**3)
        if free_gb < min_free_disk_gb:
            print(
                f"[DISK_STOP] Free disk {free_gb:.1f} GB < min_free_disk_gb={min_free_disk_gb:.1f} GB; "
                f"stopping Phase 1 staging safely with {len(existing_staged) + newly_staged} staged slices.",
                flush=True,
            )
            break

        cand = _pick_next_balanced_candidate(
            ranked_by_family,
            families=families,
            cursors=cursors,
            excluded_video_ids=excluded_ids,
            family_counts=family_counts,
            bouts_by_fam=bouts,
        )
        if cand is None:
            break

        fam = str(cand["hud_family"])
        vid = str(cand["video_id"])
        url = str(cand.get("url") or f"https://www.youtube.com/watch?v={vid}")
        if not first_dl and inter_stream_pause_sec > 0:
            time.sleep(inter_stream_pause_sec)
        first_dl = False

        stage_item_dir = staged_dir / vid
        if stage_item_dir.exists():
            shutil.rmtree(stage_item_dir, ignore_errors=True)
        stage_item_dir.mkdir(parents=True, exist_ok=True)
        stream_mp4 = stage_item_dir / f"stream_{vid}.mp4"

        slice_start, slice_end, section_spec = compute_stream_slice(
            float(cand.get("duration_sec") or 0.0),
            slice_duration_sec,
        )
        slice_note = f" [slice {slice_start}s..{slice_end}s]" if section_spec else ""
        print(f"[DL_START] {vid} ({fam}){slice_note} | {cand.get('title')}", flush=True)

        try:
            dl_info = download_stream_1080p_safe(
                yt_dlp_bin=yt_dlp_bin,
                video_id=vid,
                url=url,
                dst_mp4=stream_mp4,
                master_cookies_path=master_cookies_path,
                concurrent_fragments=concurrent_fragments,
                section_spec=section_spec,
                slice_offset_sec=slice_start,
            )
        except BotGateStopError as exc:
            shutil.rmtree(stage_item_dir, ignore_errors=True)
            print(f"[FATAL_BOT_GATE] {exc}", file=sys.stderr, flush=True)
            return 2
        except Exception as exc:  # noqa: BLE001
            state.record_stream(
                {"video_id": vid, "hud_family": fam, "status": "download_exception", "error": str(exc)[:240]}
            )
            shutil.rmtree(stage_item_dir, ignore_errors=True)
            continue

        if not dl_info.get("ok"):
            print(
                f"[DL_SKIP] {vid} ({fam}): {dl_info.get('reason')} ({dl_info.get('error', '')[:140]})",
                flush=True,
            )
            state.record_stream(
                {
                    "video_id": vid,
                    "hud_family": fam,
                    "status": "skipped",
                    "reason": dl_info.get("reason"),
                    "error": dl_info.get("error", ""),
                }
            )
            shutil.rmtree(stage_item_dir, ignore_errors=True)
            continue

        meta_payload = build_staged_meta_payload(
            cand=cand,
            dl_info=dl_info,
            slice_offset_sec=slice_start,
            slice_end_sec=slice_end,
            section_spec=section_spec,
            stream_filename=stream_mp4.name,
        )

        if norm_stage_gcs and gcloud_bin:
            gcs_slice_uri = f"{norm_stage_gcs}/{vid}/{GCS_STAGED_SLICE_FILENAME}"
            gcs_meta_uri = f"{norm_stage_gcs}/{vid}/{GCS_STAGED_META_FILENAME}"
            gcs_meta_payload = {
                **meta_payload,
                "stream_filename": GCS_STAGED_SLICE_FILENAME,
                "gcs_slice_uri": gcs_slice_uri,
                "gcs_meta_uri": gcs_meta_uri,
            }
            stage_meta_local = stage_item_dir / GCS_STAGED_META_FILENAME
            write_staged_meta(stage_meta_local, gcs_meta_payload)
            t_up = time.perf_counter()
            slice_ok = _gcs_cp(gcloud_bin, stream_mp4, gcs_slice_uri, timeout=900)
            meta_ok = slice_ok and _gcs_cp(gcloud_bin, stage_meta_local, gcs_meta_uri, timeout=120)
            up_sec = round(time.perf_counter() - t_up, 1)
            if slice_ok and meta_ok:
                shutil.rmtree(stage_item_dir, ignore_errors=True)
                family_counts[fam] += 1
                staged_by_fam[fam] += 1
                newly_staged += 1
                print(
                    f"[STAGE_GCS_OK] {vid} ({fam}) [{len(existing_staged) + newly_staged}/{max_staged_streams}]: "
                    f"{dl_info['raw_height']}p@{dl_info['native_fps']:.0f}fps "
                    f"{dl_info['bytes'] / 1e9:.2f} GB dl={dl_info['download_sec']:.0f}s up={up_sec:.0f}s "
                    f"-> {gcs_slice_uri} (local slice deleted)",
                    flush=True,
                )
            else:
                # Retain local slice and write meta.json so zero downloaded data is lost.
                write_staged_meta(stage_item_dir / STAGED_META_FILENAME, meta_payload)
                gcs_upload_failures += 1
                print(
                    f"[STAGE_GCS_ERR] {vid} ({fam}): upload failed (slice_ok={slice_ok}, meta_ok={meta_ok}); "
                    f"retained local slice at {stage_item_dir}",
                    file=sys.stderr,
                    flush=True,
                )
                if gcs_upload_failures >= 3:
                    print(
                        "[STAGE_GCS_STOP] 3 consecutive/total GCS staging upload failures; stopping safely.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 1
            continue

        write_staged_meta(stage_item_dir / STAGED_META_FILENAME, meta_payload)
        family_counts[fam] += 1
        staged_by_fam[fam] += 1
        newly_staged += 1
        print(
            f"[STAGE_OK] {vid} ({fam}) [{len(existing_staged) + newly_staged}/{max_staged_streams}]: "
            f"{dl_info['raw_height']}p@{dl_info['native_fps']:.0f}fps "
            f"{dl_info['bytes'] / 1e9:.2f} GB in {dl_info['download_sec']:.0f}s",
            flush=True,
        )

    dst_label = norm_stage_gcs if norm_stage_gcs else str(staged_dir)
    print(
        f"[STAGE_COMPLETE] newly_staged={newly_staged} total_staged={len(existing_staged) + newly_staged} "
        f"staged_by_family={json.dumps(dict(sorted(staged_by_fam.items())), sort_keys=True)} -> {dst_label}",
        flush=True,
    )
    return 1 if gcs_upload_failures > 0 else 0


def run_process_gcs_staged_phase(
    *,
    staged_gcs_prefix: str,
    args: argparse.Namespace,
    families: tuple[str, ...],
) -> int:
    """Cloud Run Phase 2: sharded offline processing of GCS-staged slices into per-stream shard JSONs."""
    task_index = (
        args.task_index
        if args.task_index is not None
        else int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
    )
    task_count = (
        args.task_count
        if args.task_count is not None
        else int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1"))
    )
    prefix = staged_gcs_prefix.rstrip("/")
    shard_out_prefix = (
        args.shard_out_gcs_prefix.rstrip("/")
        if args.shard_out_gcs_prefix
        else f"{prefix}/{DEFAULT_SHARDS_SUBDIR}"
    )

    gcloud_bin = _find_tool("gcloud")
    all_staged = discover_gcs_staged_streams(gcloud_bin, prefix)
    my_items = shard_items_for_task(all_staged, task_index=task_index, task_count=task_count)
    print(
        f"[CLOUD_SHARD] task={task_index}/{task_count} total_staged={len(all_staged)} "
        f"assigned={len(my_items)} staged_prefix={prefix} shard_out={shard_out_prefix}",
        flush=True,
    )
    if args.plan_only:
        for idx, item in enumerate(my_items, 1):
            print(f"  {idx:2d}. {item['video_id']} -> {item['gcs_slice_uri']}", flush=True)
        return 0

    if not my_items:
        print(f"[CLOUD_SHARD] task={task_index}/{task_count}: no assigned slices; exiting 0.", flush=True)
        return 0

    raw_templates = json.loads(args.templates.read_text(encoding="utf-8"))["templates"]
    register_presets(raw_templates, "v1")
    register_presets(raw_templates, "v2", suffix_version=True)
    parsed_templates = load_hud_templates(args.templates, mask_version="v2")
    crossval_index = load_offline_crossval_index(args.crossval_cache)

    ffmpeg_bin = _find_tool("ffmpeg")
    ffprobe_bin = _find_tool("ffprobe")
    allowed_fams = set(families)

    existing_shard_vids = {
        Path(uri).stem for uri in _gcs_ls(gcloud_bin, f"{shard_out_prefix}/*.json")
    }
    failed_vids: list[str] = []
    completed_count = 0
    skipped_count = 0

    with (
        tempfile.TemporaryDirectory(prefix=f"rm_cloud_p2_t{task_index}_") as tmp_root_str,
        ThreadPoolExecutor(max_workers=max(1, args.upload_workers)) as upload_pool,
    ):
        tmp_root = Path(tmp_root_str)
        upload_stage_root = tmp_root / "_upload_stage"
        upload_stage_root.mkdir(parents=True, exist_ok=True)
        upload_slots = threading.Semaphore(max(10, args.upload_workers * 3))

        for idx, item in enumerate(my_items, 1):
            vid = str(item["video_id"])
            shard_uri = f"{shard_out_prefix}/{vid}.json"
            if vid in existing_shard_vids or _gcs_exists(gcloud_bin, shard_uri):
                print(
                    f"[SHARD_SKIP] task={task_index}/{task_count} ({idx}/{len(my_items)}) "
                    f"{vid}: shard already exists at {shard_uri}",
                    flush=True,
                )
                skipped_count += 1
                continue

            item_tmp = tmp_root / vid
            item_tmp.mkdir(parents=True, exist_ok=True)
            try:
                meta_local = item_tmp / GCS_STAGED_META_FILENAME
                if not _gcs_download_file(gcloud_bin, item["gcs_meta_uri"], meta_local, timeout=120):
                    raise RuntimeError(f"Failed downloading {item['gcs_meta_uri']}")
                meta = json.loads(meta_local.read_text(encoding="utf-8"))
                cand = dict(meta.get("cand") or {})
                dl_info = dict(meta.get("dl_info") or {})
                fam = str(meta.get("hud_family") or cand.get("hud_family") or "").strip()
                raw_offset = meta.get("slice_offset_sec")
                slice_offset = int(
                    raw_offset if raw_offset is not None else (dl_info.get("slice_offset_sec") or 0)
                )
                cand.setdefault("video_id", vid)
                cand.setdefault("hud_family", fam)
                dl_info["slice_offset_sec"] = slice_offset

                if fam not in allowed_fams or fam not in parsed_templates:
                    print(
                        f"[SHARD_SKIP] task={task_index}/{task_count} {vid}: family '{fam}' not active",
                        flush=True,
                    )
                    skipped_count += 1
                    continue

                slice_uri = str(meta.get("gcs_slice_uri") or item["gcs_slice_uri"])
                slice_local = item_tmp / GCS_STAGED_SLICE_FILENAME
                t_dl = time.perf_counter()
                if not _gcs_download_file(gcloud_bin, slice_uri, slice_local, timeout=600):
                    raise RuntimeError(f"Failed downloading {slice_uri}")
                dl_sec = round(time.perf_counter() - t_dl, 1)
                print(
                    f"[SHARD_START] task={task_index}/{task_count} ({idx}/{len(my_items)}) "
                    f"{vid} ({fam}) [offset={slice_offset}s, {slice_local.stat().st_size / 1e9:.2f} GB in {dl_sec}s]",
                    flush=True,
                )

                proc_work_dir = item_tmp / "work"
                proc_work_dir.mkdir(parents=True, exist_ok=True)
                shard_state_dir = item_tmp / "state"
                shard_state = TrainCorpusState(shard_state_dir)

                srec, upload_futs = process_downloaded_stream(
                    stream=cand,
                    stream_mp4=slice_local,
                    dl_info=dl_info,
                    work_dir=proc_work_dir,
                    upload_stage_root=upload_stage_root,
                    upload_pool=upload_pool,
                    upload_slots=upload_slots,
                    raw_templates=raw_templates,
                    parsed_templates=parsed_templates,
                    crossval_index=crossval_index,
                    state=shard_state,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    gcloud_bin=None if args.no_upload else gcloud_bin,
                    gcs_prefix=args.gcs_prefix,
                    fps=args.fps,
                    refine_fps=args.refine_fps,
                    max_clip_fps=args.max_clip_fps,
                    verify_frames=args.verify_frames,
                    ocr_workers=args.ocr_workers,
                    encode_workers=args.encode_workers,
                    max_bouts_this_stream=args.max_bouts_per_stream,
                    upload=not args.no_upload,
                )
                # Free /tmp slice and scratch directory immediately before awaiting remaining clip uploads.
                slice_local.unlink(missing_ok=True)
                shutil.rmtree(proc_work_dir, ignore_errors=True)

                n_up = sum(1 for fut in upload_futs if fut.result())
                completed_at = dt.datetime.now(dt.UTC).isoformat()
                srec["bouts_uploaded"] = n_up
                srec["completed_at_utc"] = completed_at

                dataset_rows = (
                    [
                        json.loads(ln)
                        for ln in shard_state.dataset_path.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    if shard_state.dataset_path.is_file()
                    else []
                )
                event_labels = (
                    [
                        json.loads(ln)
                        for ln in shard_state.events_path.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    if shard_state.events_path.is_file()
                    else []
                )
                shard_payload = {
                    "schema_version": "harvest_shard_v1",
                    "video_id": vid,
                    "hud_family": fam,
                    "task_index": task_index,
                    "task_count": task_count,
                    "completed_at_utc": completed_at,
                    "stream_record": srec,
                    "dataset_rows": dataset_rows,
                    "event_labels": event_labels,
                }
                shard_local = item_tmp / f"{vid}.json"
                write_staged_meta(shard_local, shard_payload)
                if not _gcs_cp(gcloud_bin, shard_local, shard_uri, timeout=120):
                    raise RuntimeError(f"Failed uploading shard manifest to {shard_uri}")

                if args.delete_staged_after_shard:
                    _gcs_rm(gcloud_bin, [slice_uri, item["gcs_meta_uri"]])

                completed_count += 1
                print(
                    f"[SHARD_OK] task={task_index}/{task_count} {vid} ({fam}): "
                    f"+{n_up}/{srec['bouts_encoded']} bouts uploaded -> {shard_uri}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                failed_vids.append(vid)
                print(
                    f"[SHARD_ERR] task={task_index}/{task_count} {vid}: "
                    f"{type(exc).__name__}: {str(exc)[:300]}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                shutil.rmtree(item_tmp, ignore_errors=True)

    print(
        f"[CLOUD_SHARD_DONE] task={task_index}/{task_count} completed={completed_count} "
        f"skipped={skipped_count} failed={len(failed_vids)}",
        flush=True,
    )
    return 1 if failed_vids else 0


def run_merge_gcs_shards(
    *,
    shards_gcs_prefix: str,
    out_dir: Path,
) -> int:
    """Downloads all _shards/*.json from GCS and atomically merges them into the 4 train_v1 manifests."""
    gcloud_bin = _find_tool("gcloud")
    prefix = shards_gcs_prefix.rstrip("/")
    uris = [
        u
        for u in _gcs_ls(gcloud_bin, f"{prefix}/*.json")
        if not u.endswith(f"/{GCS_STAGED_META_FILENAME}")
    ]
    if not uris and not prefix.endswith(f"/{DEFAULT_SHARDS_SUBDIR}"):
        uris = _gcs_ls(gcloud_bin, f"{prefix}/{DEFAULT_SHARDS_SUBDIR}/*.json")

    if not uris:
        print(f"[MERGE_COMPLETE] shards=0 (no shard JSONs found under {prefix})", flush=True)
        return 0

    shards: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="rm_merge_shards_") as tmp_str:
        tmp_dir = Path(tmp_str)

        def _fetch_shard(uri: str) -> dict[str, Any]:
            local = tmp_dir / Path(uri).name
            if not _gcs_download_file(gcloud_bin, uri, local, timeout=120):
                raise RuntimeError(f"Failed downloading shard {uri}")
            return json.loads(local.read_text(encoding="utf-8"))

        with ThreadPoolExecutor(max_workers=min(8, len(uris))) as pool:
            for payload in pool.map(_fetch_shard, uris):
                if isinstance(payload, dict):
                    shards.append(payload)

    state = TrainCorpusState(out_dir)
    summary = merge_shard_payloads_into_state(shards, state)
    print(
        f"[MERGE_COMPLETE] shards={summary['shards_processed']} "
        f"new_bouts={summary['new_bouts']} dup_bouts_skipped={summary['duplicate_bouts_skipped']} "
        f"new_events={summary['new_events']} new_streams={summary['new_streams']} "
        f"dup_streams_skipped={summary['duplicate_streams_skipped']} "
        f"total_bouts={summary['total_bouts']} total_streams={summary['total_streams']} "
        f"by_family={json.dumps(summary['by_family'], sort_keys=True)} -> {out_dir}",
        flush=True,
    )
    return 0


def run_cloud_smoke_test(args: argparse.Namespace) -> int:
    """Verifies OCR engine, OpenCV, ffmpeg/ffprobe, hud_templates, and GCS access in one fast step."""
    from PIL import ImageDraw

    ffmpeg_bin = _find_tool("ffmpeg")
    ffprobe_bin = _find_tool("ffprobe")
    gcloud_bin = _find_tool("gcloud")

    raw_templates = json.loads(args.templates.read_text(encoding="utf-8"))["templates"]
    register_presets(raw_templates, "v1")
    register_presets(raw_templates, "v2", suffix_version=True)
    parsed_templates = load_hud_templates(args.templates, mask_version="v2")

    ocr_backend = "apple_vision" if _get_macos_vision_ocr_bin() is not None else "rapidocr_onnxruntime"
    with tempfile.TemporaryDirectory(prefix="rm_smoke_") as tmp_str:
        img = Image.new("RGB", (640, 180), (16, 24, 36))
        draw = ImageDraw.Draw(img)
        draw.rectangle((10, 10, 630, 170), fill=(255, 255, 255))
        draw.text((40, 60), "5:00  2  0  0", fill=(0, 0, 0))
        crop_path = Path(tmp_str) / "smoke_hud.jpg"
        img.save(crop_path, format="JPEG", quality=95)
        readings = run_hud_ocr_over_crops([(0.0, crop_path)], parsed_templates["ibjjf_hud"], workers=1)

    bucket_prefix = args.gcs_prefix.rstrip("/")
    gcs_entries = _gcs_ls(gcloud_bin, f"{bucket_prefix}/")
    print(
        f"[SMOKE_OK] platform={sys.platform} cpu={os.cpu_count()} cv2={cv2.__version__} "
        f"ocr={ocr_backend} templates={len(parsed_templates)} smoke_readings={len(readings)} "
        f"ffmpeg={ffmpeg_bin} ffprobe={ffprobe_bin} gcs_probe_entries={len(gcs_entries)}",
        flush=True,
    )
    return 0


def run_process_staged_phase(
    *,
    staged_dir: Path,
    args: argparse.Namespace,
    families: tuple[str, ...],
) -> int:
    """Phase 2 (100% offline, zero YouTube cookies): processes staged slices and deletes each after queueing uploads."""
    allowed_fams = set(families)
    staged_items = [item for item in discover_staged_streams(staged_dir) if item["hud_family"] in allowed_fams]
    print(
        f"[STAGE_PROCESS] dir={staged_dir} discovered={len(staged_items)} (offline mode, zero cookies required)",
        flush=True,
    )
    if args.plan_only:
        for idx, item in enumerate(staged_items, 1):
            print(
                f"  {idx:2d}. {item['video_id']} ({item['hud_family']}, offset={item['slice_offset_sec']}s) "
                f"| {item['stream_mp4'].name}",
                flush=True,
            )
        return 0

    if not staged_items:
        print(f"[STAGE_PROCESS] No staged streams found in {staged_dir}", flush=True)
        return 0

    raw_templates = json.loads(args.templates.read_text(encoding="utf-8"))["templates"]
    register_presets(raw_templates, "v1")
    register_presets(raw_templates, "v2", suffix_version=True)
    parsed_templates = load_hud_templates(args.templates, mask_version="v2")
    crossval_index = load_offline_crossval_index(args.crossval_cache)

    ffmpeg_bin = _find_tool("ffmpeg")
    ffprobe_bin = _find_tool("ffprobe")
    gcloud_bin = None if args.no_upload else _find_tool("gcloud")

    state = TrainCorpusState(args.out_dir)
    productive_streams: dict[str, int] = defaultdict(int)
    for srec in state.finished_streams.values():
        if int(srec.get("bouts_uploaded") or 0) >= args.min_productive_bouts:
            productive_streams[str(srec.get("hud_family") or "")] += 1
    prod_lock = threading.Lock()

    print(
        f"[STATE] resuming offline processing with {len(state.match_ids)} bouts across "
        f"{dict(productive_streams)} productive streams",
        flush=True,
    )

    with (
        tempfile.TemporaryDirectory(prefix="rm_train_v1_stage_") as tmp_root_str,
        ThreadPoolExecutor(max_workers=max(1, args.upload_workers)) as upload_pool,
    ):
        tmp_root = Path(tmp_root_str)
        upload_stage_root = tmp_root / "_upload_stage"
        upload_stage_root.mkdir(parents=True, exist_ok=True)
        upload_slots = threading.Semaphore(max(10, args.upload_workers * 3))
        pending_finalizers: list[threading.Thread] = []

        for idx, item in enumerate(staged_items, 1):
            vid = str(item["video_id"])
            fam = str(item["hud_family"])
            cand = dict(item["cand"])
            dl_info = dict(item["dl_info"])
            stage_item_dir: Path = item["stage_dir"]
            stream_mp4: Path = item["stream_mp4"]

            if fam not in parsed_templates:
                print(f"[STAGE_SKIP] {vid} ({fam}): unknown hud_family template", flush=True)
                continue

            prev = state.finished_streams.get(vid)
            if prev and prev.get("status") == "completed":
                print(f"[STAGE_SKIP] {vid} ({fam}): already completed in {state.streams_path.name}", flush=True)
                continue

            rem_fam = max(0, args.max_bouts_per_family - state.bouts_by_fam[fam])
            rem_tot = max(0, args.max_total_bouts - len(state.match_ids))
            cap_stream = min(args.max_bouts_per_stream, rem_fam, rem_tot)
            if cap_stream <= 0:
                print(
                    f"[STAGE_CAP] {vid} ({fam}): bout cap reached (rem_fam={rem_fam}, rem_tot={rem_tot}); "
                    "leaving staged slice intact",
                    flush=True,
                )
                continue

            proc_work_dir = tmp_root / f"proc_{vid}"
            proc_work_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[STAGE_START] ({idx}/{len(staged_items)}) {vid} ({fam}) "
                f"[offset={dl_info.get('slice_offset_sec', 0)}s] | {cand.get('title') or vid}",
                flush=True,
            )
            try:
                srec, upload_futs = process_downloaded_stream(
                    stream=cand,
                    stream_mp4=stream_mp4,
                    dl_info=dl_info,
                    work_dir=proc_work_dir,
                    upload_stage_root=upload_stage_root,
                    upload_pool=upload_pool,
                    upload_slots=upload_slots,
                    raw_templates=raw_templates,
                    parsed_templates=parsed_templates,
                    crossval_index=crossval_index,
                    state=state,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    gcloud_bin=gcloud_bin,
                    gcs_prefix=args.gcs_prefix,
                    fps=args.fps,
                    refine_fps=args.refine_fps,
                    max_clip_fps=args.max_clip_fps,
                    verify_frames=args.verify_frames,
                    ocr_workers=args.ocr_workers,
                    encode_workers=args.encode_workers,
                    max_bouts_this_stream=cap_stream,
                    upload=not args.no_upload,
                )
                # Delete staged slice immediately after bouts are encoded and queued for GCS upload.
                shutil.rmtree(stage_item_dir, ignore_errors=True)
                shutil.rmtree(proc_work_dir, ignore_errors=True)

                def _finalize_staged_uploads(
                    s_meta: dict[str, Any],
                    futs: list[Future[bool]],
                    s_fam: str,
                    s_vid: str,
                ) -> None:
                    n_up = sum(1 for f in futs if f.result())
                    s_meta["bouts_uploaded"] = n_up
                    s_meta["completed_at_utc"] = dt.datetime.now(dt.UTC).isoformat()
                    if n_up >= args.min_productive_bouts:
                        with prod_lock:
                            productive_streams[s_fam] += 1
                    state.record_stream(s_meta)
                    print(
                        f"[STREAM_SUMMARY] {s_vid} ({s_fam}): +{n_up}/{s_meta['bouts_encoded']} bouts uploaded "
                        f"| total={len(state.match_ids)} by_fam={dict(state.bouts_by_fam)} "
                        f"productive_streams={dict(productive_streams)}",
                        flush=True,
                    )

                fin_t = threading.Thread(
                    target=_finalize_staged_uploads,
                    args=(srec, upload_futs, fam, vid),
                    daemon=True,
                )
                fin_t.start()
                pending_finalizers.append(fin_t)
            except Exception as exc:  # noqa: BLE001
                print(f"[PROC_ERR] {vid} ({fam}): {type(exc).__name__}: {str(exc)[:240]}", flush=True)
                state.record_stream(
                    {"video_id": vid, "hud_family": fam, "status": "process_error", "error": str(exc)[:240]}
                )
                shutil.rmtree(proc_work_dir, ignore_errors=True)

        for fin_t in pending_finalizers:
            fin_t.join()

    print(
        f"[HARVEST_COMPLETE] total_bouts={len(state.match_ids)} "
        f"by_family={json.dumps(dict(state.bouts_by_fam), sort_keys=True)} "
        f"productive_streams={json.dumps(dict(productive_streams), sort_keys=True)} "
        f"-> {state.dataset_path}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest tournament-disjoint 1080p train_v1 corpus.")
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE_PATH)
    ap.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES_PATH)
    ap.add_argument("--crossval-cache", type=Path, default=DEFAULT_CROSSVAL_CACHE_PATH)
    ap.add_argument("--benchmark-dataset", type=Path, default=DEFAULT_BENCHMARK_DATASET)
    ap.add_argument("--canonical-dataset", type=Path, default=DEFAULT_CANONICAL_DATASET)
    ap.add_argument("--master-cookies", type=Path, default=DEFAULT_MASTER_COOKIES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--gcs-prefix", type=str, default=DEFAULT_GCS_PREFIX)
    ap.add_argument("--families", type=str, default=",".join(CORE_FAMILIES))
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--download-only-dir",
        type=Path,
        default=None,
        help="Phase 1: download bounded afternoon slices into <DIR>/<video_id>/ without running OCR/encoding",
    )
    mode_group.add_argument(
        "--process-staged-dir",
        type=Path,
        default=None,
        help="Phase 2 (offline, zero cookies): process staged slices in <DIR> and delete each slice once queued",
    )
    mode_group.add_argument(
        "--process-gcs-staged-prefix",
        type=str,
        default=None,
        help="Cloud Run Phase 2: process sharded <gs://...>/<video_id>/stage_meta.json slices into shard manifests",
    )
    mode_group.add_argument(
        "--merge-gcs-shards",
        type=str,
        default=None,
        help="Merge all Cloud Run _shards/*.json manifests under <gs://...> into local train_v1 manifests",
    )
    mode_group.add_argument(
        "--smoke-test",
        action="store_true",
        help="Verify OCR backend, OpenCV, ffmpeg/ffprobe, hud_templates, and GCS access then exit 0",
    )
    ap.add_argument(
        "--stage-gcs-prefix",
        type=str,
        default=None,
        help="Optional GCS prefix for Phase 1 stream-to-GCS: uploads slice.mp4 + stage_meta.json and deletes local slice immediately",
    )
    ap.add_argument(
        "--task-index",
        type=int,
        default=None,
        help="Cloud Run shard task index (defaults to CLOUD_RUN_TASK_INDEX or 0)",
    )
    ap.add_argument(
        "--task-count",
        type=int,
        default=None,
        help="Cloud Run shard task count (defaults to CLOUD_RUN_TASK_COUNT or 1)",
    )
    ap.add_argument(
        "--shard-out-gcs-prefix",
        type=str,
        default=None,
        help="Output GCS prefix for per-stream shard JSONs (default: <process_gcs_staged_prefix>/_shards)",
    )
    ap.add_argument(
        "--delete-staged-after-shard",
        action="store_true",
        help="Delete staged raw GCS slice.mp4 and stage_meta.json after shard manifest upload succeeds",
    )
    ap.add_argument(
        "--max-staged-streams",
        type=int,
        default=DEFAULT_MAX_STAGED_STREAMS,
        help="Max total staged streams in --download-only-dir (default: 25)",
    )
    ap.add_argument("--streams-per-family", type=int, default=6)
    ap.add_argument("--min-productive-bouts", type=int, default=4, help="Min bouts for a stream to count toward target")
    ap.add_argument("--max-bouts-per-stream", type=int, default=30)
    ap.add_argument("--max-bouts-per-family", type=int, default=175)
    ap.add_argument("--max-total-bouts", type=int, default=700)
    ap.add_argument("--min-stream-duration-sec", type=float, default=10800.0)
    ap.add_argument(
        "--slice-duration-sec",
        type=int,
        default=None,
        help="Bounded slice duration in seconds via yt-dlp --download-sections (default: 3000 in --download-only-dir, 0 otherwise)",
    )
    ap.add_argument("--fps", type=float, default=0.5)
    ap.add_argument("--refine-fps", type=float, default=8.0)
    ap.add_argument("--max-clip-fps", type=float, default=30.0)
    ap.add_argument("--verify-frames", type=int, default=12)
    ap.add_argument("--concurrent-fragments", type=int, default=4)
    ap.add_argument(
        "--inter-stream-pause-sec",
        type=float,
        default=None,
        help="Pause between stream downloads in seconds (default: 4.0 in --download-only-dir, 5.0 otherwise)",
    )
    ap.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=None,
        help="Minimum free disk space in GB before downloading (default: 25.0 in --download-only-dir, 16.0 otherwise)",
    )
    ap.add_argument("--ocr-workers", type=int, default=max(4, min(8, os.cpu_count() or 6)))
    ap.add_argument("--encode-workers", type=int, default=max(2, min(4, (os.cpu_count() or 6) // 2)))
    ap.add_argument("--upload-workers", type=int, default=5)
    ap.add_argument("--prefetch-next", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="Print disjoint wave plan without downloading")
    args = ap.parse_args(argv)

    if args.smoke_test:
        return run_cloud_smoke_test(args)

    if args.merge_gcs_shards is not None:
        return run_merge_gcs_shards(
            shards_gcs_prefix=args.merge_gcs_shards,
            out_dir=args.out_dir,
        )

    families = tuple(f.strip() for f in args.families.split(",") if f.strip())
    for f in families:
        if f not in CORE_FAMILIES:
            raise SystemExit(f"Unsupported family '{f}'. Core families: {CORE_FAMILIES}")

    if args.process_gcs_staged_prefix is not None:
        return run_process_gcs_staged_phase(
            staged_gcs_prefix=args.process_gcs_staged_prefix,
            args=args,
            families=families,
        )

    # Phase 2: 100% offline processing of staged slices (requires zero YouTube cookies or yt-dlp).
    if args.process_staged_dir is not None:
        return run_process_staged_phase(
            staged_dir=args.process_staged_dir,
            args=args,
            families=families,
        )

    is_download_only = args.download_only_dir is not None or args.stage_gcs_prefix is not None
    slice_duration_sec = (
        args.slice_duration_sec
        if args.slice_duration_sec is not None
        else (DEFAULT_STAGE_SLICE_DURATION_SEC if is_download_only else 0)
    )
    inter_stream_pause_sec = (
        args.inter_stream_pause_sec
        if args.inter_stream_pause_sec is not None
        else (DEFAULT_STAGE_INTER_STREAM_PAUSE_SEC if is_download_only else 5.0)
    )
    min_free_disk_gb = (
        args.min_free_disk_gb
        if args.min_free_disk_gb is not None
        else (DEFAULT_STAGE_MIN_FREE_DISK_GB if is_download_only else 16.0)
    )

    banned_vids, banned_sigs = load_benchmark_exclusions(
        args.benchmark_dataset,
        extra_dataset_paths=[args.canonical_dataset],
    )
    queue_rows = [json.loads(x) for x in args.queue.read_text(encoding="utf-8").splitlines() if x.strip()]
    ranked = rank_disjoint_candidates_by_family(
        queue_rows,
        banned_vids,
        banned_sigs,
        families=families,
        min_stream_duration_sec=args.min_stream_duration_sec,
    )

    print(
        f"[DISJOINT_FILTER] banned_video_ids={len(banned_vids)} banned_event_signatures={len(banned_sigs)}",
        flush=True,
    )

    # Phase 1: Download-only staging mode (local or zero-disk-peak stream-to-GCS).
    if is_download_only:
        state = TrainCorpusState(args.out_dir)
        if args.download_only_dir is not None:
            return run_download_only_phase(
                staged_dir=args.download_only_dir,
                ranked_by_family=ranked,
                families=families,
                state=state,
                master_cookies_path=args.master_cookies,
                max_staged_streams=args.max_staged_streams,
                slice_duration_sec=slice_duration_sec,
                min_free_disk_gb=min_free_disk_gb,
                inter_stream_pause_sec=inter_stream_pause_sec,
                concurrent_fragments=args.concurrent_fragments,
                min_productive_bouts=args.min_productive_bouts,
                plan_only=args.plan_only,
                stage_gcs_prefix=args.stage_gcs_prefix,
            )
        with tempfile.TemporaryDirectory(prefix="rm_stage_gcs_") as stage_tmp_str:
            return run_download_only_phase(
                staged_dir=Path(stage_tmp_str),
                ranked_by_family=ranked,
                families=families,
                state=state,
                master_cookies_path=args.master_cookies,
                max_staged_streams=args.max_staged_streams,
                slice_duration_sec=slice_duration_sec,
                min_free_disk_gb=min_free_disk_gb,
                inter_stream_pause_sec=inter_stream_pause_sec,
                concurrent_fragments=args.concurrent_fragments,
                min_productive_bouts=args.min_productive_bouts,
                plan_only=args.plan_only,
                stage_gcs_prefix=args.stage_gcs_prefix,
            )

    for fam in families:
        cands = ranked[fam]
        top_preview = cands[: args.streams_per_family]
        est_sum = sum(int(x.get("estimated_bouts") or 0) for x in top_preview)
        print(
            f"  {fam:22s}: {len(cands):3d} eligible streams | top-{args.streams_per_family} est_bouts={est_sum}",
            flush=True,
        )
        for idx, s in enumerate(top_preview, 1):
            print(
                f"    {idx}. {s['video_id']} ({float(s.get('duration_sec', 0))/3600:.1f}h, "
                f"est={s.get('estimated_bouts')}) | {s.get('title')}",
                flush=True,
            )

    if args.plan_only:
        return 0

    raw_templates = json.loads(args.templates.read_text(encoding="utf-8"))["templates"]
    register_presets(raw_templates, "v1")
    register_presets(raw_templates, "v2", suffix_version=True)
    parsed_templates = load_hud_templates(args.templates, mask_version="v2")
    crossval_index = load_offline_crossval_index(args.crossval_cache)

    ffmpeg_bin = _find_tool("ffmpeg")
    ffprobe_bin = _find_tool("ffprobe")
    yt_dlp_bin = _find_tool("yt-dlp")
    gcloud_bin = None if args.no_upload else _find_tool("gcloud")

    state = TrainCorpusState(args.out_dir)
    productive_streams: dict[str, int] = defaultdict(int)
    for srec in state.finished_streams.values():
        if int(srec.get("bouts_uploaded") or 0) >= args.min_productive_bouts:
            productive_streams[str(srec.get("hud_family") or "")] += 1

    print(
        f"[STATE] resuming with {len(state.match_ids)} bouts across "
        f"{dict(productive_streams)} productive streams",
        flush=True,
    )

    cursors: dict[str, int] = {f: 0 for f in families}
    in_flight_fams: dict[str, int] = defaultdict(int)
    abort_event = threading.Event()
    bot_error_holder: list[str] = []
    state_pick_lock = threading.Lock()

    def _pick_next_stream() -> dict[str, Any] | None:
        with state_pick_lock:
            if abort_event.is_set() or len(state.match_ids) >= args.max_total_bouts:
                return None
            ordered_fams = sorted(
                families,
                key=lambda f: (productive_streams[f] + in_flight_fams[f], state.bouts_by_fam[f]),
            )
            for fam in ordered_fams:
                if productive_streams[fam] + in_flight_fams[fam] >= args.streams_per_family:
                    continue
                if state.bouts_by_fam[fam] >= args.max_bouts_per_family:
                    continue
                cands = ranked[fam]
                while cursors[fam] < len(cands):
                    cand = cands[cursors[fam]]
                    cursors[fam] += 1
                    vid = str(cand["video_id"])
                    if vid in state.finished_streams:
                        continue
                    in_flight_fams[fam] += 1
                    return cand
            return None

    with (
        tempfile.TemporaryDirectory(prefix="rm_train_v1_") as tmp_root_str,
        ThreadPoolExecutor(max_workers=max(1, args.upload_workers)) as upload_pool,
    ):
        tmp_root = Path(tmp_root_str)
        upload_stage_root = tmp_root / "_upload_stage"
        upload_stage_root.mkdir(parents=True, exist_ok=True)
        upload_slots = threading.Semaphore(max(10, args.upload_workers * 3))
        pending_finalizers: list[threading.Thread] = []

        ready_q: queue.Queue[tuple[dict[str, Any], Path, Path, dict[str, Any]] | None] = queue.Queue(maxsize=1)
        encode_idle = threading.Event()
        encode_idle.set()

        def _downloader_loop() -> None:
            first_dl = True
            try:
                while not abort_event.is_set():
                    if not args.prefetch_next:
                        encode_idle.wait()
                    while not abort_event.is_set():
                        free_gb = shutil.disk_usage(tmp_root).free / (1024**3)
                        if free_gb >= min_free_disk_gb or encode_idle.is_set():
                            break
                        time.sleep(3.0)

                    cand = _pick_next_stream()
                    if cand is None:
                        break

                    fam = str(cand["hud_family"])
                    vid = str(cand["video_id"])
                    url = str(cand.get("url") or f"https://www.youtube.com/watch?v={vid}")
                    if not first_dl and inter_stream_pause_sec > 0:
                        time.sleep(inter_stream_pause_sec)
                    first_dl = False

                    work_dir = tmp_root / vid
                    work_dir.mkdir(parents=True, exist_ok=True)
                    stream_mp4 = work_dir / f"stream_{vid}.mp4"
                    slice_start, slice_end, section_spec = compute_stream_slice(
                        float(cand.get("duration_sec") or 0.0),
                        slice_duration_sec,
                    )
                    slice_note = f" [slice {slice_start}s..{slice_end}s]" if section_spec else ""
                    print(f"[DL_START] {vid} ({fam}){slice_note} | {cand.get('title')}", flush=True)
                    try:
                        dl_info = download_stream_1080p_safe(
                            yt_dlp_bin=yt_dlp_bin,
                            video_id=vid,
                            url=url,
                            dst_mp4=stream_mp4,
                            master_cookies_path=args.master_cookies,
                            concurrent_fragments=args.concurrent_fragments,
                            section_spec=section_spec,
                            slice_offset_sec=slice_start,
                        )
                    except BotGateStopError as exc:
                        with state_pick_lock:
                            in_flight_fams[fam] = max(0, in_flight_fams[fam] - 1)
                        bot_error_holder.append(str(exc))
                        abort_event.set()
                        shutil.rmtree(work_dir, ignore_errors=True)
                        break
                    except Exception as exc:  # noqa: BLE001
                        with state_pick_lock:
                            in_flight_fams[fam] = max(0, in_flight_fams[fam] - 1)
                        state.record_stream(
                            {"video_id": vid, "hud_family": fam, "status": "download_exception", "error": str(exc)[:240]}
                        )
                        shutil.rmtree(work_dir, ignore_errors=True)
                        continue

                    if not dl_info.get("ok"):
                        with state_pick_lock:
                            in_flight_fams[fam] = max(0, in_flight_fams[fam] - 1)
                        print(
                            f"[DL_SKIP] {vid} ({fam}): {dl_info.get('reason')} ({dl_info.get('error', '')[:140]})",
                            flush=True,
                        )
                        state.record_stream(
                            {
                                "video_id": vid,
                                "hud_family": fam,
                                "status": "skipped",
                                "reason": dl_info.get("reason"),
                                "error": dl_info.get("error", ""),
                            }
                        )
                        shutil.rmtree(work_dir, ignore_errors=True)
                        continue

                    print(
                        f"[DL_DONE] {vid} ({fam}): {dl_info['raw_height']}p@{dl_info['native_fps']:.0f}fps "
                        f"{dl_info['bytes'] / 1e9:.2f} GB in {dl_info['download_sec']:.0f}s",
                        flush=True,
                    )
                    if not args.prefetch_next:
                        encode_idle.clear()
                    ready_q.put((cand, work_dir, stream_mp4, dl_info))
            finally:
                ready_q.put(None)

        dl_thread = threading.Thread(target=_downloader_loop, daemon=True)
        dl_thread.start()

        while True:
            item = ready_q.get()
            if item is None:
                break
            cand, work_dir, stream_mp4, dl_info = item
            fam = str(cand["hud_family"])
            vid = str(cand["video_id"])
            encode_idle.clear()
            handed_off_to_finalizer = False
            try:
                if abort_event.is_set():
                    continue
                rem_fam = max(0, args.max_bouts_per_family - state.bouts_by_fam[fam])
                rem_tot = max(0, args.max_total_bouts - len(state.match_ids))
                cap_stream = min(args.max_bouts_per_stream, rem_fam, rem_tot)
                if cap_stream <= 0:
                    continue
                srec, upload_futs = process_downloaded_stream(
                    stream=cand,
                    stream_mp4=stream_mp4,
                    dl_info=dl_info,
                    work_dir=work_dir,
                    upload_stage_root=upload_stage_root,
                    upload_pool=upload_pool,
                    upload_slots=upload_slots,
                    raw_templates=raw_templates,
                    parsed_templates=parsed_templates,
                    crossval_index=crossval_index,
                    state=state,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    gcloud_bin=gcloud_bin,
                    gcs_prefix=args.gcs_prefix,
                    fps=args.fps,
                    refine_fps=args.refine_fps,
                    max_clip_fps=args.max_clip_fps,
                    verify_frames=args.verify_frames,
                    ocr_workers=args.ocr_workers,
                    encode_workers=args.encode_workers,
                    max_bouts_this_stream=cap_stream,
                    upload=not args.no_upload,
                )
                # Unlink multi-GB raw stream MP4 immediately so disk clears BEFORE uploads finish!
                stream_mp4.unlink(missing_ok=True)
                shutil.rmtree(work_dir, ignore_errors=True)

                # Optimistically update productive stream count from encoded bouts so downloader picks balanced next stream
                with state_pick_lock:
                    in_flight_fams[fam] = max(0, in_flight_fams[fam] - 1)
                    if int(srec.get("bouts_encoded") or 0) >= args.min_productive_bouts:
                        productive_streams[fam] += 1
                handed_off_to_finalizer = True

                def _finalize_stream_uploads(
                    s_meta: dict[str, Any],
                    futs: list[Future[bool]],
                    s_fam: str,
                    s_vid: str,
                ) -> None:
                    n_up = sum(1 for f in futs if f.result())
                    s_meta["bouts_uploaded"] = n_up
                    s_meta["completed_at_utc"] = dt.datetime.now(dt.UTC).isoformat()
                    # Roll back optimistic productive count if uploads failed below threshold
                    if int(s_meta.get("bouts_encoded") or 0) >= args.min_productive_bouts and n_up < args.min_productive_bouts:
                        with state_pick_lock:
                            productive_streams[s_fam] = max(0, productive_streams[s_fam] - 1)
                    state.record_stream(s_meta)
                    print(
                        f"[STREAM_SUMMARY] {s_vid} ({s_fam}): +{n_up}/{s_meta['bouts_encoded']} bouts uploaded "
                        f"| total={len(state.match_ids)} by_fam={dict(state.bouts_by_fam)} "
                        f"productive_streams={dict(productive_streams)}",
                        flush=True,
                    )

                fin_t = threading.Thread(
                    target=_finalize_stream_uploads,
                    args=(srec, upload_futs, fam, vid),
                    daemon=True,
                )
                fin_t.start()
                pending_finalizers.append(fin_t)
            except Exception as exc:  # noqa: BLE001
                print(f"[PROC_ERR] {vid} ({fam}): {type(exc).__name__}: {str(exc)[:240]}", flush=True)
                state.record_stream(
                    {"video_id": vid, "hud_family": fam, "status": "process_error", "error": str(exc)[:240]}
                )
            finally:
                stream_mp4.unlink(missing_ok=True)
                shutil.rmtree(work_dir, ignore_errors=True)
                if not handed_off_to_finalizer:
                    with state_pick_lock:
                        in_flight_fams[fam] = max(0, in_flight_fams[fam] - 1)
                encode_idle.set()

        dl_thread.join(timeout=15)
        for fin_t in pending_finalizers:
            fin_t.join()

    if bot_error_holder:
        print(f"[FATAL_BOT_GATE] {bot_error_holder[0]}", file=sys.stderr, flush=True)
        return 2

    print(
        f"[HARVEST_COMPLETE] total_bouts={len(state.match_ids)} "
        f"by_family={json.dumps(dict(state.bouts_by_fam), sort_keys=True)} "
        f"productive_streams={json.dumps(dict(productive_streams), sort_keys=True)} "
        f"-> {state.dataset_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
