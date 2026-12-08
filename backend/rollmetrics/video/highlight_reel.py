"""Match Highlight Reel selector and social-ready ffmpeg renderer."""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from rollmetrics.video.ingest import resolve_binary, validate_video_file
from rollmetrics.video.media_studio import EMERALD, WHITE, _load_font

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
}

RENDER_PIPELINE_VERSION = "v4"

MUSIC_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "music"
MUSIC_TRACKS: dict[str, dict[str, str]] = {
    "boom_bap": {"id": "boom_bap", "label": "90s Boom-Bap", "file": "boom_bap.mp3"},
    "gritty_phonk": {"id": "gritty_phonk", "label": "Dark Phonk", "file": "gritty_phonk.mp3"},
    "kinetic_drive": {"id": "kinetic_drive", "label": "Kinetic Drive", "file": "kinetic_drive.mp3"},
    "none": {"id": "none", "label": "No Music", "file": ""},
}


def resolve_music_track_path(music_track: str | None) -> Path | None:
    """Resolves a bundled royalty-free music track ID to its local MP3 path."""
    key = (music_track or "none").strip().lower()
    entry = MUSIC_TRACKS.get(key)
    if not entry or not entry.get("file"):
        return None
    candidate = MUSIC_ASSETS_DIR / entry["file"]
    return candidate if candidate.is_file() and candidate.stat().st_size > 1024 else None


@dataclass
class HighlightClip:
    """Single selected clip window within a match highlight reel."""

    event_id: str
    start_sec: float
    end_sec: float
    actor: str
    actor_name: str
    call: str
    detail: str
    score_label: str
    priority: int = 50
    selected: bool = True

    @property
    def duration_sec(self) -> float:
        return max(0.5, round(self.end_sec - self.start_sec, 2))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration_sec"] = self.duration_sec
        return data


def _event_priority(ev: dict[str, Any]) -> int:
    """Scores a match event by highlight priority for BJJ reels."""
    call = str(ev.get("call") or "").upper()
    detail = str(ev.get("detail") or "").upper()
    combined = f"{call} {detail}"

    if ev.get("is_finish") or any(k in combined for k in ("SUBMISSION", "TAP", "CHOK", "ARMBAR", "TRIANGLE", "KIMURA", "FINISH")):
        return 100
    if any(k in combined for k in ("+4", "MOUNT", "BACK CONTROL", "BACK TAKE")):
        return 85
    if any(k in combined for k in ("+3", "GUARD PASS", "PASS")):
        return 75
    if any(k in combined for k in ("+2", "TAKEDOWN", "SWEEP", "KNEE ON BELLY")):
        return 65
    if any(k in combined for k in ("ADV", "NEAR", "SUB ATTEMPT", "ATTACK")):
        return 45
    if any(k in combined for k in ("PENALTY", "STALL", "WARNING", "FOUL")):
        return 10
    return 25


def _format_score_label(ev: dict[str, Any]) -> str:
    pts_a = ev.get("pts_a")
    pts_b = ev.get("pts_b")
    if pts_a is None or pts_b is None:
        return ""
    adv_a = int(ev.get("adv_a") or 0)
    adv_b = int(ev.get("adv_b") or 0)
    if adv_a or adv_b:
        return f"{int(pts_a)}({adv_a}) - {int(pts_b)}({adv_b})"
    return f"{int(pts_a)} - {int(pts_b)}"


def select_highlight_clips(
    events: list[dict[str, Any]],
    *,
    video_duration_sec: float | None = None,
    athlete_filter: str = "both",
    athlete_a_name: str = "Athlete A",
    athlete_b_name: str = "Athlete B",
    max_clips: int = 6,
    target_duration_sec: float = 60.0,
    include_all: bool = False,
) -> list[HighlightClip]:
    """Ranks, windows, merges, and orders match events into highlight clips."""
    norm_filter = (athlete_filter or "both").strip().upper()
    if norm_filter not in ("A", "B", "BOTH"):
        norm_filter = "BOTH"

    candidates: list[HighlightClip] = []
    for idx, ev in enumerate(events or []):
        actor = str(ev.get("actor") or "A").strip().upper()
        if actor not in ("A", "B"):
            actor = "A"
        if norm_filter in ("A", "B") and actor != norm_filter:
            continue

        priority = _event_priority(ev)
        if not include_all and priority <= 15:
            continue

        raw_ts = ev.get("video_sec", ev.get("timestamp_sec", 0.0))
        try:
            ts = max(0.0, float(raw_ts))
        except (TypeError, ValueError):
            ts = 0.0

        lead_in = 6.5 if priority >= 90 else 5.5
        tail = 5.5 if priority >= 90 else 4.0
        start_sec = max(0.0, round(ts - lead_in, 2))
        end_sec = round(ts + tail, 2)
        if video_duration_sec is not None and video_duration_sec > 1.0:
            end_sec = min(round(video_duration_sec, 2), end_sec)
            start_sec = min(start_sec, max(0.0, round(end_sec - 1.5, 2)))
        if end_sec - start_sec < 1.0:
            end_sec = round(start_sec + 2.0, 2)

        actor_name = athlete_b_name if actor == "B" else athlete_a_name
        call = str(ev.get("call") or ev.get("event_kind") or "Key Moment").strip()
        detail = str(ev.get("detail") or "").strip()
        event_id = str(ev.get("id") or f"ev_{idx + 1}")
        candidates.append(
            HighlightClip(
                event_id=event_id,
                start_sec=start_sec,
                end_sec=end_sec,
                actor=actor,
                actor_name=actor_name,
                call=call,
                detail=detail,
                score_label=_format_score_label(ev),
                priority=priority,
                selected=True,
            )
        )

    if not candidates:
        # Fallback: take a short opening/mid clip if match has no qualifying events
        dur = float(video_duration_sec or 15.0)
        clip_end = min(dur, 8.0) if dur > 2.0 else max(1.5, dur)
        return [
            HighlightClip(
                event_id="fallback_1",
                start_sec=0.0,
                end_sec=round(clip_end, 2),
                actor="A",
                actor_name=athlete_a_name,
                call="Match Highlight",
                detail="Key mat exchange",
                score_label="",
                priority=25,
                selected=True,
            )
        ]

    # Merge overlapping or nearly-adjacent clips in chronological order
    candidates.sort(key=lambda c: (c.start_sec, -c.priority))
    merged: list[HighlightClip] = []
    for clip in candidates:
        if merged and clip.start_sec <= merged[-1].end_sec + 1.5:
            prev = merged[-1]
            prev.end_sec = max(prev.end_sec, clip.end_sec)
            if clip.priority > prev.priority:
                prev.event_id = clip.event_id
                prev.actor = clip.actor
                prev.actor_name = clip.actor_name
                prev.call = clip.call
                prev.detail = clip.detail
                prev.score_label = clip.score_label or prev.score_label
                prev.priority = clip.priority
            elif clip.score_label:
                prev.score_label = clip.score_label
        else:
            merged.append(clip)

    if include_all:
        limit_clips = min(len(merged), 15)
        limit_dur = 120.0
    else:
        limit_clips = max(1, min(max_clips, len(merged)))
        limit_dur = max(12.0, float(target_duration_sec))

    # Pick top-priority clips up to the duration budget, then restore chronological order
    ranked = sorted(merged, key=lambda c: (-c.priority, c.start_sec))
    chosen: list[HighlightClip] = []
    acc_dur = 0.0
    for clip in ranked:
        if len(chosen) >= limit_clips:
            break
        if chosen and (acc_dur + clip.duration_sec) > limit_dur:
            continue
        chosen.append(clip)
        acc_dur += clip.duration_sec

    if not chosen:
        chosen = [ranked[0]]

    chosen.sort(key=lambda c: c.start_sec)
    return chosen


def build_reel_cache_key(
    match_id: str,
    *,
    aspect_ratio: str,
    smart_crop: bool,
    keep_audio: bool,
    show_overlays: bool,
    show_watermark: bool = True,
    music_track: str = "none",
    clips: list[dict[str, Any]],
) -> str:
    """Computes a deterministic 16-char hash for a highlight reel configuration."""
    normalized_clips = [
        {
            "start_sec": round(float(c.get("start_sec", 0.0)), 2),
            "end_sec": round(float(c.get("end_sec", 0.0)), 2),
            "actor_name": str(c.get("actor_name") or ""),
            "call": str(c.get("call") or ""),
            "detail": str(c.get("detail") or ""),
            "score_label": str(c.get("score_label") or ""),
        }
        for c in clips
    ]
    payload: dict[str, Any] = {
        "v": 8,
        "renderer_version": RENDER_PIPELINE_VERSION,
        "match_id": match_id,
        "aspect_ratio": aspect_ratio,
        "smart_crop": bool(smart_crop),
        "keep_audio": bool(keep_audio),
        "show_overlays": bool(show_overlays),
        "show_watermark": bool(show_watermark),
        "clips": normalized_clips,
    }
    clean_track = (music_track or "none").strip().lower()
    if clean_track and clean_track != "none":
        payload["music_track"] = clean_track
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:16]


def _probe_has_audio(video_path: Path) -> bool:
    """Returns True if the source video contains at least one audio stream."""
    try:
        ffprobe_bin = resolve_binary("ffprobe")
    except FileNotFoundError:
        return False
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "audio" in (proc.stdout or "").lower()


def _parse_fps_ratio(raw: str) -> float | None:
    """Parses an ffprobe fractional or decimal frame rate string into fps."""
    val = (raw or "").strip()
    if not val or val in ("0/0", "N/A"):
        return None
    try:
        if "/" in val:
            num_s, den_s = val.split("/", 1)
            num, den = float(num_s), float(den_s)
            if den <= 0.0:
                return None
            fps = num / den
        else:
            fps = float(val)
    except ValueError:
        return None
    return round(fps, 3) if 1.0 <= fps <= 240.0 else None


def _probe_video_fps(video_path: Path) -> float:
    """Probes avg_frame_rate or r_frame_rate via ffprobe, falling back to 30.0 on error."""
    try:
        ffprobe_bin = resolve_binary("ffprobe")
    except FileNotFoundError:
        return 30.0
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-of",
            "default=noprint_wrappers=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return 30.0
    parsed: dict[str, float] = {}
    for line in (proc.stdout or "").splitlines():
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        fps = _parse_fps_ratio(raw_val)
        if fps is not None:
            parsed[key.strip()] = fps
    return parsed.get("avg_frame_rate") or parsed.get("r_frame_rate") or 30.0


def compute_crop_rect(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
    action_box: tuple[float, float, float, float] | None = None,
) -> tuple[int, int, int, int]:
    """Computes an even-pixel (crop_w, crop_h, crop_x, crop_y) matching target aspect ratio."""
    sw = max(2, int(src_w))
    sh = max(2, int(src_h))
    target_ar = float(target_w) / float(target_h)
    src_ar = float(sw) / float(sh)

    if action_box is not None:
        x0, y0, x1, y1 = action_box
        cx = 0.5 * (x0 + x1) * sw
        cy = 0.5 * (y0 + y1) * sh
        act_w = max(0.24, min(1.0, (x1 - x0) * 1.45)) * sw
        act_h = max(0.28, min(1.0, (y1 - y0) * 1.45)) * sh
    else:
        cx = 0.5 * sw
        cy = 0.5 * sh
        act_w = sw
        act_h = sh

    if target_ar < 1.0:
        # Vertical 9:16 crop uses full source height by default on landscape video
        # so framing stays wider, sharper, and free of vertical ceiling bobbing.
        desired_h = float(sh)
        desired_w = desired_h * target_ar
        if desired_w > sw:
            desired_w = float(sw)
            desired_h = desired_w / target_ar
    else:
        # Landscape 16:9 or framed-vertical 6:5 action window (tight foreground zoom)
        if action_box is not None:
            desired_w = max(sw * 0.34, min(float(sw) * 0.88, max(act_w, act_h * target_ar)))
            desired_h = desired_w / target_ar
            if desired_h > sh * 0.86:
                desired_h = float(sh) * 0.86
                desired_w = desired_h * target_ar
        elif src_ar >= target_ar:
            desired_h = float(sh)
            desired_w = desired_h * target_ar
        else:
            desired_w = float(sw)
            desired_h = desired_w / target_ar

    cw = max(2, min(sw, round(desired_w) & ~1))
    ch = max(2, min(sh, round(desired_h) & ~1))
    x = max(0, min(sw - cw, round(cx - cw * 0.5)))
    max_y = max(0, int(sh * 0.90) - ch) if action_box is not None and int(sh * 0.90) >= ch else (sh - ch)
    y = max(0, min(max_y, round(cy - ch * 0.5)))
    return cw, ch, x, y


def _extract_motion_cluster(
    motion_raw: np.ndarray,
    *,
    prev_cx: float | None = None,
) -> tuple[float, float, float, float, float, float] | None:
    """Finds the densest foreground grappling cluster (cx, cy, x0, y0, x1, y1) in a motion map."""
    h, w = motion_raw.shape[:2]
    if h < 16 or w < 16:
        return None

    motion = motion_raw.copy()
    # Exclude extreme top ceiling lights and bottom broadcast scoreboard HUD without chopping standing heads
    y_top = int(h * 0.08)
    y_bot = int(h * 0.86)
    motion[:y_top, :] = 0.0
    motion[y_bot:, :] = 0.0

    # Mildly prefer foreground mat band over distant upper background
    y_fg = int(h * 0.34)
    motion[y_top:y_fg, :] *= 0.55

    peak = float(np.max(motion))
    if peak < 2.0:
        return None

    # 1D horizontal sliding window (~26% of frame width) locks tightly onto one grappling pair
    col_energy = np.sum(np.where(motion >= peak * 0.22, motion, 0.0), axis=0)
    win_w = max(8, int(w * 0.26))
    if col_energy.size >= win_w:
        csum = np.concatenate(([0.0], np.cumsum(col_energy)))
        win_scores = csum[win_w:] - csum[:-win_w]
        centers = (np.arange(win_scores.size, dtype=np.float32) + 0.5 * win_w) / float(w)
        if prev_cx is not None:
            # Strong temporal continuity prior prevents edge bystanders from hijacking the camera
            prior = 0.15 + 0.85 * np.exp(-0.5 * ((centers - prev_cx) / 0.18) ** 2)
            win_scores = win_scores * prior
        else:
            # Foreground mat-interior prior rejects bystanders walking along frame edges
            center_prior = 0.25 + 0.75 * np.exp(-0.5 * ((centers - 0.50) / 0.22) ** 2)
            win_scores = win_scores * center_prior
        best_x0 = int(np.argmax(win_scores))
        best_x1 = best_x0 + win_w
    else:
        best_x0, best_x1 = 0, w

    sub_motion = motion[:, best_x0:best_x1]
    sub_peak = float(np.max(sub_motion))
    if sub_peak < 1.5:
        return None
    ys, xs_local = np.where(sub_motion >= max(1.5, sub_peak * 0.25))
    if ys.size < 8:
        return None
    xs = xs_local + best_x0

    weights = motion[ys, xs]
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-6:
        return None
    cx = float(np.sum(xs * weights) / w_sum) / float(w)
    cy = float(np.sum(ys * weights) / w_sum) / float(h)

    x0 = max(0.0, min(cx - 0.11, float(np.percentile(xs, 10)) / float(w)))
    x1 = min(1.0, max(cx + 0.11, float(np.percentile(xs, 90)) / float(w)))
    y0 = max(0.18, min(cy - 0.12, float(np.percentile(ys, 10)) / float(h)))
    y1 = min(0.84, max(cy + 0.12, float(np.percentile(ys, 90)) / float(h)))
    return (cx, cy, round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def _gaussian_smooth_1d(vals: list[float], sigma: float) -> list[float]:
    """Applies symmetric edge-clamped 1D Gaussian smoothing with zero phase lag."""
    if len(vals) <= 1 or sigma <= 0.0:
        return list(vals)
    radius = max(1, round(2.5 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(np.asarray(vals, dtype=np.float64), (radius, radius), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return [float(v) for v in smoothed]


def _limit_velocity_1d(times: list[float], vals: list[float], max_pan_speed: float) -> list[float]:
    """Symmetrically velocity-limits a 1D trajectory without introducing phase lag."""
    n = len(vals)
    if n <= 1:
        return list(vals)
    fwd = list(vals)
    for i in range(1, n):
        dt = max(0.15, times[i] - times[i - 1])
        max_delta = max_pan_speed * dt
        fwd[i] = fwd[i - 1] + max(-max_delta, min(max_delta, fwd[i] - fwd[i - 1]))
    bwd = list(vals)
    for i in range(n - 2, -1, -1):
        dt = max(0.15, times[i + 1] - times[i])
        max_delta = max_pan_speed * dt
        bwd[i] = bwd[i + 1] + max(-max_delta, min(max_delta, bwd[i] - bwd[i + 1]))
    return [0.5 * (f + b) for f, b in zip(fwd, bwd, strict=True)]


def _smooth_trajectory(
    keyframes: list[tuple[float, float, float]],
    *,
    max_pan_speed: float = 0.22,
    sigma: float = 1.4,
) -> list[tuple[float, float, float]]:
    """Applies bidirectional Gaussian smoothing and velocity limiting for gimbal-like camera motion."""
    if len(keyframes) <= 1:
        return list(keyframes)

    times = [float(k[0]) for k in keyframes]
    xs = _gaussian_smooth_1d([float(k[1]) for k in keyframes], sigma)
    ys = _gaussian_smooth_1d([float(k[2]) for k in keyframes], sigma)

    xs = _limit_velocity_1d(times, xs, max_pan_speed)
    ys = _limit_velocity_1d(times, ys, max_pan_speed)

    polish_sigma = max(0.6, sigma * 0.6)
    xs = _gaussian_smooth_1d(xs, polish_sigma)
    ys = _gaussian_smooth_1d(ys, polish_sigma)

    return [
        (round(t_i, 3), round(x_i, 4), round(y_i, 4))
        for t_i, x_i, y_i in zip(times, xs, ys, strict=True)
    ]


def build_piecewise_linear_expr(keyframes: list[tuple[float, float]], max_val: int) -> str:
    """Builds a balanced ffmpeg crop x/y piecewise-linear expression over timestamp t."""
    if not keyframes:
        return "0"
    ordered = sorted(
        (
            (round(float(t), 3), round(max(0.0, min(float(max_val), float(v))), 1))
            for t, v in keyframes
        ),
        key=lambda kv: kv[0],
    )
    clamped: list[tuple[float, float]] = [ordered[0]]
    for t_k, v_k in ordered[1:]:
        if t_k - clamped[-1][0] < 0.02:
            clamped[-1] = (clamped[-1][0], v_k)
        else:
            clamped.append((t_k, v_k))

    if len(clamped) == 1:
        return str(round(clamped[0][1]))

    # Deduplicate near-identical values to keep the ffmpeg filter string compact
    if max(v for _, v in clamped) - min(v for _, v in clamped) < 4.0:
        avg = sum(v for _, v in clamped) / len(clamped)
        return str(round(avg))

    # Cap dense knot counts (> 36) via uniform subsampling while preserving exact endpoints
    if len(clamped) > 36:
        idxs = np.linspace(0, len(clamped) - 1, 36).round().astype(int)
        clamped = [clamped[i] for i in sorted(set(idxs.tolist()))]

    pieces: list[tuple[float | None, str]] = []
    for i in range(len(clamped) - 1):
        t0, v0 = clamped[i]
        t1, v1 = clamped[i + 1]
        dt = round(t1 - t0, 3)
        dv = round(v1 - v0, 1)
        if abs(dv) < 0.05:
            seg = f"{v0:.1f}"
        else:
            seg = f"({v0:.1f}+({dv:.1f})*(t-{t0:.3f})/{dt:.3f})"
        pieces.append((t1, seg))
    pieces.append((None, f"{clamped[-1][1]:.1f}"))

    def _build_tree(lo: int, hi: int) -> str:
        if lo == hi:
            return pieces[lo][1]
        mid = (lo + hi - 1) // 2
        t_split = pieces[mid][0]
        left_expr = _build_tree(lo, mid)
        right_expr = _build_tree(mid + 1, hi)
        return f"if(lt(t,{t_split:.3f}),{left_expr},{right_expr})"

    expr = _build_tree(0, len(pieces) - 1)
    return f"clip({expr},0,{max_val})"


def _fg_mask_no_shadows(frame_rgb: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """Computes foreground mask while suppressing chromaticity-invariant soft floor shadows."""
    diff_max = np.max(np.abs(frame_rgb - bg_rgb), axis=2)
    diff_mean = np.mean(np.abs(frame_rgb - bg_rgb), axis=2)
    raw = (diff_max > 24.0) | (diff_mean > 17.0)
    lum_a = np.mean(frame_rgb, axis=2)
    lum_b = np.maximum(np.mean(bg_rgb, axis=2), 1.0)
    ratio = lum_a / lum_b
    norm_a = frame_rgb / np.maximum(lum_a[..., None], 1.0)
    norm_b = bg_rgb / np.maximum(lum_b[..., None], 1.0)
    chroma_diff = np.max(np.abs(norm_a - norm_b), axis=2)
    is_shadow = (lum_a > 82.0) & (ratio >= 0.56) & (ratio <= 0.96) & (chroma_diff < 0.14)
    return raw & (~is_shadow)


def _compute_pair_color_hist(arr_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Computes a 64-bin normalized RGB appearance histogram excluding neutral bright mat pixels."""
    pix = arr_rgb[mask]
    if pix.shape[0] < 10:
        return np.ones(64, dtype=np.float32) / 64.0
    spread = pix.max(axis=1) - pix.min(axis=1)
    not_mat = ~((pix.min(axis=1) > 165.0) & (spread < 28.0))
    if int(np.sum(not_mat)) >= 10:
        pix = pix[not_mat]
    bins = np.clip((pix / 64.0).astype(np.int32), 0, 3)
    idx = bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2]
    hist = np.bincount(idx, minlength=64).astype(np.float32)
    hist /= max(1.0, float(np.sum(hist)))
    return hist


def _extract_foreground_pair_blobs(
    arr_rgb: np.ndarray,
    bg_rgb: np.ndarray,
) -> list[tuple[float, float, float, float, float, bool, np.ndarray]]:
    """Extracts shadow-free, depth-merged foreground grappling pair candidates from a static-camera frame."""
    a = arr_rgb[::2, ::2]
    b = bg_rgb[::2, ::2]
    mask = _fg_mask_no_shadows(a, b)
    mh, mw = mask.shape
    if mh < 12 or mw < 12:
        return []

    visited = np.zeros_like(mask, dtype=bool)
    raw: list[list[Any]] = []
    ys_all, xs_all = np.where(mask)
    for y0, x0 in zip(ys_all.tolist(), xs_all.tolist(), strict=False):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        mnx = mxx = x0
        mny = mxy = y0
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            mnx = min(mnx, cx)
            mxx = max(mxx, cx)
            mny = min(mny, cy)
            mxy = max(mxy, cy)
            for ny, nx in (
                (cy - 1, cx),
                (cy + 1, cx),
                (cy, cx - 1),
                (cy, cx + 1),
                (cy - 1, cx - 1),
                (cy - 1, cx + 1),
                (cy + 1, cx - 1),
                (cy + 1, cx + 1),
            ):
                if 0 <= ny < mh and 0 <= nx < mw and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if area >= 10:
            bx0, by0 = mnx / float(mw), mny / float(mh)
            bx1, by1 = (mxx + 1) / float(mw), (mxy + 1) / float(mh)
            is_edge_giant = (bx0 <= 0.02 or bx1 >= 0.98) and ((by1 - by0) > 0.30 or by0 <= 0.05)
            raw.append([bx0, by0, bx1, by1, area / float(mw * mh), is_edge_giant])

    raw.sort(key=lambda r: float(r[4]), reverse=True)
    used = [False] * len(raw)
    merged: list[tuple[float, float, float, float, float, bool, np.ndarray]] = []
    for i, item in enumerate(raw):
        if used[i]:
            continue
        seed = list(item)
        used[i] = True
        if not seed[5]:
            for j, other in enumerate(raw):
                if used[j] or other[5]:
                    continue
                gx = max(0.0, max(float(seed[0]) - float(other[2]), float(other[0]) - float(seed[2])))
                gy = max(0.0, max(float(seed[1]) - float(other[3]), float(other[1]) - float(seed[3])))
                depth_diff = abs(float(seed[3]) - float(other[3]))
                x_overlap = min(float(seed[2]), float(other[2])) - max(float(seed[0]), float(other[0]))
                can_merge = (gx <= 0.035 and gy <= 0.045 and depth_diff <= 0.09) or (
                    float(other[4]) < 0.006 and gx <= 0.025 and gy <= 0.035 and x_overlap > -0.02
                )
                if can_merge:
                    new_w = max(float(seed[2]), float(other[2])) - min(float(seed[0]), float(other[0]))
                    if new_w <= 0.34:
                        seed[0] = min(float(seed[0]), float(other[0]))
                        seed[1] = min(float(seed[1]), float(other[1]))
                        seed[2] = max(float(seed[2]), float(other[2]))
                        seed[3] = max(float(seed[3]), float(other[3]))
                        seed[4] = float(seed[4]) + float(other[4])
                        used[j] = True
        if float(seed[4]) >= 0.0025:
            ix0, iy0 = int(float(seed[0]) * mw), int(float(seed[1]) * mh)
            ix1 = max(ix0 + 1, min(mw, int(float(seed[2]) * mw)))
            iy1 = max(iy0 + 1, min(mh, int(float(seed[3]) * mh)))
            hist = _compute_pair_color_hist(a[iy0:iy1, ix0:ix1], mask[iy0:iy1, ix0:ix1])
            merged.append(
                (
                    float(seed[0]),
                    float(seed[1]),
                    float(seed[2]),
                    float(seed[3]),
                    float(seed[4]),
                    bool(seed[5]),
                    hist,
                )
            )
    return merged


def _build_match_background_model(
    video_path: Path,
    *,
    duration_sec: float,
    ffmpeg_bin: str,
    tmp_dir: Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Builds a ghost-free temporal-mode background and foreground pair color signature for static cameras."""
    if duration_sec < 15.0:
        return None
    n_samples = 12
    t_start = min(15.0, duration_sec * 0.04)
    t_end = max(t_start + 5.0, duration_sec * 0.95)
    frames: list[np.ndarray] = []
    for k in range(n_samples):
        ts = t_start + k * ((t_end - t_start) / float(max(1, n_samples - 1)))
        fp = tmp_dir / f"bg_sample_{k:02d}.jpg"
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=320:180",
                "-q:v",
                "5",
                str(fp),
                "-loglevel",
                "error",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and fp.is_file():
            with contextlib.suppress(OSError), Image.open(fp) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                if not frames or arr.shape == frames[0].shape:
                    frames.append(arr)
    if len(frames) < 6:
        return None

    stack = np.stack(frames, axis=0)
    n, h, w, _ = stack.shape
    raw_med = np.median(stack, axis=0)
    mad = np.median(np.abs(stack - raw_med[None, ...]), axis=0).mean(axis=2)
    static_ratio = float(np.mean(mad < 8.0))
    if static_ratio < 0.60:
        return None

    # Temporal-mode background eliminates ghosts where athletes spend >50% of the match
    best_score = np.full((h, w), -1.0, dtype=np.float32)
    best_count = np.zeros((h, w), dtype=np.float32)
    bg_mode = np.empty((h, w, 3), dtype=np.float32)
    for k in range(n):
        diff = np.max(np.abs(stack - stack[k : k + 1]), axis=3)
        inliers = diff < 10.0
        count = np.sum(inliers, axis=0).astype(np.float32)
        tight = 1.0 - np.sum(np.where(inliers, diff, 0.0), axis=0) / (np.maximum(count, 1.0) * 10.0)
        score = count + 0.5 * tight
        better = score > best_score
        best_score = np.where(better, score, best_score)
        best_count = np.where(better, count, best_count)
        bg_mode = np.where(better[..., None], stack[k], bg_mode)

    diff_win = np.max(np.abs(stack - bg_mode[None, ...]), axis=3)
    inlier_win = (diff_win < 12.0)[..., None].astype(np.float32)
    bg_clean = np.sum(stack * inlier_win, axis=0) / np.maximum(np.sum(inlier_win, axis=0), 1.0)

    # Spatial median repair on rare low-consensus pixels (<45% agreement)
    low_conf = best_count < max(3.0, 0.45 * n)
    if bool(np.any(low_conf)) and int(np.sum(low_conf)) < int(0.15 * h * w):
        ys_lc, xs_lc = np.where(low_conf)
        bg_fixed = bg_clean.copy()
        for y_i, x_i in zip(ys_lc.tolist(), xs_lc.tolist(), strict=False):
            y0_w, y1_w = max(0, y_i - 6), min(h, y_i + 7)
            x0_w, x1_w = max(0, x_i - 6), min(w, x_i + 7)
            good_nb = ~low_conf[y0_w:y1_w, x0_w:x1_w]
            if bool(np.any(good_nb)):
                bg_fixed[y_i, x_i] = np.median(bg_clean[y0_w:y1_w, x0_w:x1_w][good_nb], axis=0)
        bg_clean = bg_fixed

    # Learn match-wide foreground pair color appearance histogram
    match_hists: list[np.ndarray] = []
    for k in range(n):
        blobs = _extract_foreground_pair_blobs(stack[k], bg_clean)
        best_h: np.ndarray | None = None
        best_sc = -1.0
        for x0, _y0, x1, y1, area, is_edge, hist in blobs:
            if is_edge:
                continue
            cx = 0.5 * (x0 + x1)
            depth_w = max(0.05, y1 - 0.35) ** 2.2
            center_w = 0.35 + 0.65 * float(np.exp(-0.5 * ((cx - 0.5) / 0.28) ** 2))
            sc = (min(area, 0.12) ** 0.85) * depth_w * center_w
            if sc > best_sc:
                best_sc = sc
                best_h = hist
        if best_h is not None:
            match_hists.append(best_h)
    if match_hists:
        pair_hist = np.mean(match_hists, axis=0).astype(np.float32)
        pair_hist /= max(1e-6, float(np.sum(pair_hist)))
    else:
        pair_hist = np.ones(64, dtype=np.float32) / 64.0

    return bg_clean, pair_hist


def _build_contained_gimbal_path(
    times: list[float],
    padded_boxes: list[tuple[float, float, float, float]],
    *,
    cw_norm: float,
    ch_norm: float,
    dur_sec: float,
) -> list[tuple[float, float, float]]:
    """Builds a virtual-tripod deadband gimbal path guaranteed to keep padded athlete boxes in frame."""
    if not times or not padded_boxes:
        return []
    half_w = 0.5 * cw_norm
    half_h = 0.5 * ch_norm

    def _safe_bounds(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        px0, py0, px1, py1 = box
        min_cx = max(half_w, px1 - half_w)
        max_cx = min(1.0 - half_w, px0 + half_w)
        if min_cx > max_cx:
            mid_x = max(half_w, min(1.0 - half_w, 0.5 * (px0 + px1)))
            min_cx = max_cx = mid_x
        min_cy = max(half_h, py1 - half_h)
        max_cy = min(1.0 - half_h, py0 + half_h)
        if min_cy > max_cy:
            mid_y = max(half_h, min(1.0 - half_h, 0.5 * (py0 + py1)))
            min_cy = max_cy = mid_y
        return min_cx, max_cx, min_cy, max_cy

    # Deadband pass: keep camera rock-steady while the pair stays comfortably inside the safe zone
    deadband_pts: list[tuple[float, float, float]] = []
    bounds_list: list[tuple[float, float, float, float]] = []
    first_cx = 0.5 * (padded_boxes[0][0] + padded_boxes[0][2])
    first_cy = 0.5 * (padded_boxes[0][1] + padded_boxes[0][3])
    b0 = _safe_bounds(padded_boxes[0])
    hold_cx = max(b0[0], min(b0[1], first_cx))
    hold_cy = max(b0[2], min(b0[3], first_cy))

    for t_i, box in zip(times, padded_boxes, strict=False):
        min_cx, max_cx, min_cy, max_cy = _safe_bounds(box)
        bounds_list.append((min_cx, max_cx, min_cy, max_cy))
        des_cx = 0.5 * (box[0] + box[2])
        des_cy = 0.5 * (box[1] + box[3])
        if min_cx <= hold_cx <= max_cx and abs(des_cx - hold_cx) < 0.05:
            hold_cx = hold_cx + 0.12 * (des_cx - hold_cx)
        else:
            hold_cx = max(min_cx, min(max_cx, 0.55 * des_cx + 0.45 * hold_cx))
        if min_cy <= hold_cy <= max_cy and abs(des_cy - hold_cy) < 0.05:
            hold_cy = hold_cy + 0.12 * (des_cy - hold_cy)
        else:
            hold_cy = max(min_cy, min(max_cy, 0.55 * des_cy + 0.45 * hold_cy))
        hold_cx = max(min_cx, min(max_cx, hold_cx))
        hold_cy = max(min_cy, min(max_cy, hold_cy))
        deadband_pts.append((t_i, hold_cx, hold_cy))

    smoothed = _smooth_trajectory(deadband_pts, max_pan_speed=0.16, sigma=1.5)

    # Containment clamp followed by light Gaussian polish and final hard containment clamp
    clamped_xs: list[float] = []
    clamped_ys: list[float] = []
    for (_t_i, scx, scy), (min_cx, max_cx, min_cy, max_cy) in zip(smoothed, bounds_list, strict=False):
        clamped_xs.append(max(min_cx, min(max_cx, scx)))
        clamped_ys.append(max(min_cy, min(max_cy, scy)))

    polished_xs = _gaussian_smooth_1d(clamped_xs, 0.8)
    polished_ys = _gaussian_smooth_1d(clamped_ys, 0.8)

    contained: list[tuple[float, float, float]] = []
    for (t_i, _scx, _scy), px, py, (min_cx, max_cx, min_cy, max_cy) in zip(
        smoothed, polished_xs, polished_ys, bounds_list, strict=False
    ):
        contained.append(
            (
                t_i,
                round(max(min_cx, min(max_cx, px)), 4),
                round(max(min_cy, min(max_cy, py)), 4),
            )
        )

    contained.insert(0, (0.0, contained[0][1], contained[0][2]))
    contained.append((round(dur_sec, 3), contained[-1][1], contained[-1][2]))
    return contained


def _detect_static_camera_pair_track(
    video_path: Path,
    *,
    start_sec: float,
    dur_sec: float,
    ffmpeg_bin: str,
    tmp_dir: Path,
    clip_idx: int,
    bg_clean: np.ndarray,
    pair_hist: np.ndarray,
    src_w: int,
    src_h: int,
    fg_w: int,
    fg_h: int,
) -> tuple[tuple[int, int, int, int], list[tuple[float, float, float]]] | None:
    """Tracks the foreground grappling pair on a static camera with shadow-free segmentation and color lock."""
    sample_fps = 2.0
    pattern = tmp_dir / f"fgtrack_{clip_idx:02d}_%02d.jpg"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-t",
            f"{max(0.5, dur_sec):.3f}",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps:.2f},scale=320:180",
            "-q:v",
            "4",
            str(pattern),
            "-loglevel",
            "error",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None

    frame_files = sorted(tmp_dir.glob(f"fgtrack_{clip_idx:02d}_*.jpg"))[:24]
    frame_blobs: list[list[tuple[float, float, float, float, float, bool, np.ndarray]]] = []
    for fp in frame_files:
        with contextlib.suppress(OSError), Image.open(fp) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            if arr.shape == bg_clean.shape:
                frame_blobs.append(_extract_foreground_pair_blobs(arr, bg_clean))
    if len(frame_blobs) < 2:
        return None

    # Anchor clip on median position of the top appearance + foreground-depth matched pair
    prelim: list[tuple[float, float, float, float, float, bool, np.ndarray]] = []
    for blobs in frame_blobs:
        best_b = None
        best_sc = -1.0
        for b in blobs:
            x0, _y0, x1, y1, area, is_edge, hist = b
            if is_edge:
                continue
            cx = 0.5 * (x0 + x1)
            depth_w = max(0.05, y1 - 0.35) ** 2.3
            center_w = 0.35 + 0.65 * float(np.exp(-0.5 * ((cx - 0.5) / 0.28) ** 2))
            app_sim = float(np.sum(np.sqrt(np.maximum(0.0, hist * pair_hist))))
            sc = (min(area, 0.12) ** 0.85) * depth_w * center_w * (0.20 + 0.80 * app_sim)
            if sc > best_sc:
                best_sc = sc
                best_b = b
        if best_b is not None:
            prelim.append(best_b)
    if not prelim:
        return None

    anchor_cx = float(np.median([0.5 * (b[0] + b[2]) for b in prelim]))
    anchor_cy = float(np.median([0.5 * (b[1] + b[3]) for b in prelim]))

    # Frame-by-frame continuous pair tracking locked to appearance + proximity
    track: list[tuple[float, float, float, float]] = []
    prev_cx, prev_cy = anchor_cx, anchor_cy
    for blobs in frame_blobs:
        best_b = None
        best_sc = -1.0
        for b in blobs:
            x0, y0, x1, y1, area, is_edge, hist = b
            if is_edge:
                continue
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            dist = ((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5
            if dist > 0.20:
                continue
            depth_w = max(0.05, y1 - 0.35) ** 2.0
            app_sim = float(np.sum(np.sqrt(np.maximum(0.0, hist * pair_hist))))
            cont_w = float(np.exp(-0.5 * (dist / 0.09) ** 2))
            sc = (min(area, 0.12) ** 0.85) * depth_w * (0.20 + 0.80 * app_sim) * (0.20 + 0.80 * cont_w)
            if sc > best_sc:
                best_sc = sc
                best_b = b
        if best_b is not None:
            prev_cx = 0.5 * (best_b[0] + best_b[2])
            prev_cy = 0.5 * (best_b[1] + best_b[3])
            track.append((best_b[0], best_b[1], best_b[2], best_b[3]))
        elif track:
            track.append(track[-1])
        else:
            track.append((anchor_cx - 0.11, anchor_cy - 0.11, anchor_cx + 0.11, anchor_cy + 0.11))

    # 3-frame rolling median eliminates single-frame mask jitter
    m = len(track)
    smooth_boxes = [
        (
            float(np.median([track[j][0] for j in range(max(0, i - 1), min(m, i + 2))])),
            float(np.median([track[j][1] for j in range(max(0, i - 1), min(m, i + 2))])),
            float(np.median([track[j][2] for j in range(max(0, i - 1), min(m, i + 2))])),
            float(np.median([track[j][3] for j in range(max(0, i - 1), min(m, i + 2))])),
        )
        for i in range(m)
    ]

    # Asymmetric athlete padding: extra headroom above heads, comfortable limb margins
    padded: list[tuple[float, float, float, float]] = []
    for x0, y0, x1, y1 in smooth_boxes:
        bw, bh = x1 - x0, y1 - y0
        px0 = max(0.0, x0 - max(0.03, bw * 0.16))
        px1 = min(1.0, x1 + max(0.03, bw * 0.16))
        py0 = max(0.0, y0 - max(0.05, bh * 0.20))
        py1 = min(1.0, y1 + max(0.03, bh * 0.12))
        padded.append((px0, py0, px1, py1))

    fg_ar = float(fg_w) / float(max(1, fg_h))
    src_ar = float(src_w) / float(max(1, src_h))
    req_w = max(
        float(np.percentile([p[2] - p[0] for p in padded], 95)),
        float(np.percentile([p[3] - p[1] for p in padded], 95)) * fg_ar / src_ar,
    )
    min_w_norm = 0.28 if src_ar >= 1.0 else 0.45
    max_w_norm = 0.62 if fg_ar <= 1.25 else 0.84
    cw_norm = max(min_w_norm, min(max_w_norm, req_w))
    ch_norm = cw_norm * src_ar / fg_ar
    if ch_norm > 0.90:
        ch_norm = 0.90
        cw_norm = ch_norm * fg_ar / src_ar

    cw = max(2, min(src_w, round(cw_norm * src_w) & ~1))
    ch = max(2, min(src_h, round(ch_norm * src_h) & ~1))
    cw_norm_eff = cw / float(src_w)
    ch_norm_eff = ch / float(src_h)

    step_dt = dur_sec / float(max(1, m))
    times = [min(dur_sec, (i + 0.5) * step_dt) for i in range(m)]
    trajectory = _build_contained_gimbal_path(
        times,
        padded,
        cw_norm=cw_norm_eff,
        ch_norm=ch_norm_eff,
        dur_sec=dur_sec,
    )
    init_cx = trajectory[0][1] if trajectory else anchor_cx
    init_cy = trajectory[0][2] if trajectory else anchor_cy
    cx_px = max(0, min(src_w - cw, round(init_cx * src_w - cw * 0.5)))
    cy_px = max(0, min(src_h - ch, round(init_cy * src_h - ch * 0.5)))
    return (cw, ch, cx_px, cy_px), trajectory


def _detect_mat_action_trajectory(
    video_path: Path,
    *,
    start_sec: float,
    dur_sec: float,
    ffmpeg_bin: str,
    tmp_dir: Path,
    clip_idx: int,
) -> tuple[tuple[float, float, float, float], list[tuple[float, float, float]]] | None:
    """Single-pass fast motion tracker returning an overall action box and smooth (t, cx, cy) path."""
    sample_fps = max(1.0, min(2.0, 10.0 / max(1.0, dur_sec)))
    pattern = tmp_dir / f"track_{clip_idx:02d}_%02d.jpg"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-t",
            f"{max(0.5, dur_sec):.3f}",
            "-i",
            str(video_path),
            "-vf",
            f"fps={sample_fps:.2f},scale=240:-2",
            "-q:v",
            "6",
            str(pattern),
            "-loglevel",
            "error",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None

    frame_files = sorted(tmp_dir.glob(f"track_{clip_idx:02d}_*.jpg"))
    frames: list[np.ndarray] = []
    for fp in frame_files[:12]:
        with contextlib.suppress(OSError), Image.open(fp) as im:
            frames.append(np.asarray(im.convert("RGB"), dtype=np.float32))
    if len(frames) < 2:
        return None

    h, w = frames[0].shape[:2]
    if h < 16 or w < 16:
        return None

    pair_diffs: list[np.ndarray] = []
    for i in range(1, len(frames)):
        if frames[i].shape != frames[i - 1].shape:
            continue
        pair_diffs.append(np.mean(np.abs(frames[i] - frames[i - 1]), axis=2))
    if not pair_diffs:
        return None

    # Persistent-motion anchor: median + clipped mean rejects transient bystanders crossing the lens
    if len(pair_diffs) >= 3:
        avg_motion = 0.65 * np.median(pair_diffs, axis=0) + 0.35 * np.mean(
            np.minimum(pair_diffs, 25.0), axis=0
        )
    else:
        avg_motion = np.mean(pair_diffs, axis=0)
    overall = _extract_motion_cluster(avg_motion)
    if overall is None:
        return None

    anchor_cx, anchor_cy, x0, y0, x1, y1 = overall
    overall_box = (x0, y0, x1, y1)

    # Track per-step centroid across the clip for smooth camera panning
    raw_path: list[tuple[float, float, float]] = []
    prev_cx = anchor_cx
    prev_cy = anchor_cy
    step_dt = dur_sec / float(max(1, len(pair_diffs)))
    for idx_p, diff in enumerate(pair_diffs):
        t_mid = min(dur_sec, (idx_p + 0.5) * step_dt)
        cluster = _extract_motion_cluster(diff, prev_cx=prev_cx)
        if cluster is not None:
            cx_i, cy_i = cluster[0], cluster[1]
            prev_cx, prev_cy = cx_i, cy_i
        else:
            cx_i, cy_i = prev_cx, prev_cy
        raw_path.append((t_mid, cx_i, cy_i))

    # Anchor t=0.0 and t=dur_sec so interpolation covers the full clip cleanly
    if raw_path:
        raw_path.insert(0, (0.0, raw_path[0][1], raw_path[0][2]))
        raw_path.append((dur_sec, raw_path[-1][1], raw_path[-1][2]))

    smoothed = _smooth_trajectory(raw_path)
    return overall_box, smoothed


def _render_highlight_overlay_png(
    *,
    width: int,
    height: int,
    call: str,
    detail: str,
    score_label: str,
    out_png: Path,
    framed_vertical: bool = False,
    frame_y: int = 310,
    frame_h: int = 600,
    show_caption: bool = False,
    show_watermark: bool = True,
    clip_index: int = 1,
    total_clips: int = 1,
) -> Path:
    """Renders clean full-bleed editorial Instagram Reels overlays (scrims, subtle wordmark, optional tag)."""
    _ = (score_label, framed_vertical, frame_y, frame_h)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    grad = np.zeros((height, width, 4), dtype=np.uint8)

    # Subtle top editorial vignette so watermark and top framing feel polished
    top_h = min(height // 4, 220)
    if show_watermark or show_caption:
        y_top = np.linspace(1.0, 0.0, top_h, dtype=np.float32)
        alpha_top = (120.0 * (y_top**1.7)).astype(np.uint8)
        grad[:top_h, :, 0:3] = (8, 10, 14)
        grad[:top_h, :, 3] = alpha_top[:, None]

    # Soft bottom gradient scrim when optional move tags are shown
    if show_caption:
        bot_h = min(height // 3, 380)
        y_bot = np.linspace(0.0, 1.0, bot_h, dtype=np.float32)
        alpha_bot = (195.0 * (y_bot**1.5)).astype(np.uint8)
        grad[height - bot_h :, :, 0:3] = (8, 10, 14)
        grad[height - bot_h :, :, 3] = alpha_bot[:, None]

    img = Image.alpha_composite(img, Image.fromarray(grad, "RGBA"))
    draw = ImageDraw.Draw(img)

    if show_watermark:
        wm_font = _load_font(20 if height > width else 22, bold=True)
        wm_text = "ROLLMETRICS"
        bbox = draw.textbbox((0, 0), wm_text, font=wm_font)
        tw = bbox[2] - bbox[0]
        wm_x = width - tw - 32
        wm_y = 58 if height > width else 26
        draw.text((wm_x, wm_y), wm_text, fill=(*WHITE, 175), font=wm_font)

    if show_caption:
        clean_call = (call or "Highlight").strip()
        clean_detail = (detail or "").strip()
        is_score_call = any(tok in clean_call.upper() for tok in ("PTS", "ADV", "PEN", "+"))
        headline_text = (
            clean_detail
            if clean_detail and clean_detail.lower() != clean_call.lower()
            else ("Key Exchange" if is_score_call else clean_call)
        ).upper()[:24]
        eyebrow_text = f"{clip_index:02d} / {max(1, total_clips):02d}"

        num_font = _load_font(21, bold=True)
        move_font = _load_font(44 if height > width else 38, bold=True)
        base_x = 42
        base_y = height - 290 if height > width else height - 122

        shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shadow)
        sdraw.text((base_x + 20, base_y), eyebrow_text, fill=(0, 0, 0, 195), font=num_font)
        sdraw.text((base_x + 20, base_y + 28), headline_text, fill=(0, 0, 0, 215), font=move_font)
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=4))
        img = Image.alpha_composite(img, shadow)
        draw = ImageDraw.Draw(img)
        draw.rectangle([(base_x, base_y + 4), (base_x + 4, base_y + 78)], fill=(*EMERALD, 255))
        draw.text((base_x + 20, base_y), eyebrow_text, fill=(*EMERALD, 255), font=num_font)
        draw.text((base_x + 20, base_y + 28), headline_text, fill=(*WHITE, 250), font=move_font)

    img.save(out_png, format="PNG")
    return out_png


def render_highlight_reel(
    video_path: Path | str,
    clips: list[dict[str, Any]],
    output_path: Path | str,
    *,
    aspect_ratio: str = "9:16",
    smart_crop: bool = True,
    keep_audio: bool = True,
    show_overlays: bool = False,
    show_watermark: bool = True,
    music_track: str = "none",
    athlete_gi_colors: tuple[str, str] | None = None,
    gemini_api_key: str | None = None,
    match_context: dict[str, Any] | None = None,
    unique_soundtrack: bool = True,
    custom_music_path: Path | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Renders a full-bleed Instagram Reels style highlight MP4 (H.264 yuv420p CFR 30fps +faststart)."""
    if not clips:
        raise ValueError("At least one highlight clip is required.")
    if aspect_ratio not in ASPECT_DIMENSIONS:
        raise ValueError(f"Unsupported aspect ratio: {aspect_ratio!r}. Choose '16:9' or '9:16'.")

    src = Path(video_path).expanduser().resolve()
    meta = validate_video_file(src)
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_binary("ffmpeg")

    target_w, target_h = ASPECT_DIMENSIONS[aspect_ratio]
    src_has_audio = keep_audio and _probe_has_audio(src)
    src_fps = _probe_video_fps(src)
    music_key = (music_track or "none").strip().lower()
    est_reel_dur = sum(
        max(0.5, float(c.get("end_sec", 0.0)) - float(c.get("start_sec", 0.0))) for c in clips
    )
    soundtrack_source = "none"
    used_music = False

    if progress_cb:
        progress_cb(10, "Preparing highlight clips")

    with contextlib.ExitStack() as stack:
        tmp_s = stack.enter_context(tempfile.TemporaryDirectory(prefix="rollmetrics_highlight_"))
        tmp_dir = Path(tmp_s)
        part_paths: list[Path] = []
        part_durs: list[float] = []
        total_duration = 0.0

        resolved_custom = (
            custom_music_path
            if custom_music_path is not None
            and custom_music_path.is_file()
            and custom_music_path.stat().st_size > 1024
            else None
        )
        should_generate_unique = (
            music_key != "none" and resolved_custom is None and unique_soundtrack
        )
        soundtrack_future: Future[Path | None] | None = None
        if should_generate_unique:
            from rollmetrics.video.soundtrack import generate_unique_soundtrack

            unique_mp3 = tmp_dir / "unique_soundtrack.mp3"
            soundtrack_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lyria")
            stack.callback(soundtrack_executor.shutdown, wait=False)
            soundtrack_future = soundtrack_executor.submit(
                generate_unique_soundtrack,
                unique_mp3,
                music_track=music_key,
                target_duration_sec=est_reel_dur,
                api_key=gemini_api_key,
                match_context=match_context,
            )

        src_w = meta.width or 1280
        src_h = meta.height or 720
        fg_w, fg_h = target_w, target_h

        onnx_tracker: Any | None = None
        athlete_profile: Any | None = None
        if smart_crop:
            try:
                from rollmetrics.video import athlete_tracker as _at_mod

                if _at_mod.is_onnx_tracker_available():
                    onnx_tracker = _at_mod
                    with contextlib.suppress(OSError, RuntimeError, ValueError):
                        athlete_profile = _at_mod.build_match_athlete_profile(
                            src,
                            duration_sec=meta.duration_sec,
                            ffmpeg_bin=ffmpeg_bin,
                            tmp_dir=tmp_dir,
                            athlete_gi_colors=athlete_gi_colors,
                        )
            except ImportError:
                onnx_tracker = None

        bg_model: tuple[np.ndarray, np.ndarray] | None = None
        bg_model_built = False

        sports_grade = "eq=contrast=1.08:saturation=1.18:brightness=-0.02:gamma=0.98,unsharp=5:5:0.45:5:5:0.0"

        for idx, clip in enumerate(clips, start=1):
            start_sec = max(0.0, min(float(clip.get("start_sec", 0.0)), max(0.0, meta.duration_sec - 0.3)))
            raw_end = float(clip.get("end_sec", start_sec + 5.0))
            dur_sec = max(0.5, min(raw_end - start_sec, max(0.5, meta.duration_sec - start_sec)))

            if progress_cb:
                pct = 15 + int((idx - 1) / max(1, len(clips)) * 68)
                progress_cb(pct, f"Rendering clip {idx} of {len(clips)}")

            action_box: tuple[float, float, float, float] | None = None
            trajectory: list[tuple[float, float, float]] = []
            tracked_crop_rect: tuple[int, int, int, int] | None = None

            if smart_crop and onnx_tracker is not None:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    onnx_res = onnx_tracker.track_athletes_onnx(
                        src,
                        start_sec=start_sec,
                        dur_sec=dur_sec,
                        ffmpeg_bin=ffmpeg_bin,
                        tmp_dir=tmp_dir,
                        clip_idx=idx,
                        profile=athlete_profile,
                        src_w=src_w,
                        src_h=src_h,
                        fg_w=fg_w,
                        fg_h=fg_h,
                    )
                    if onnx_res is not None:
                        tracked_crop_rect, trajectory = onnx_res

            if smart_crop and tracked_crop_rect is None:
                if not bg_model_built:
                    bg_model_built = True
                    with contextlib.suppress(OSError, RuntimeError, ValueError):
                        bg_model = _build_match_background_model(
                            src,
                            duration_sec=meta.duration_sec,
                            ffmpeg_bin=ffmpeg_bin,
                            tmp_dir=tmp_dir,
                        )
                if bg_model is not None:
                    with contextlib.suppress(OSError, RuntimeError, ValueError):
                        static_res = _detect_static_camera_pair_track(
                            src,
                            start_sec=start_sec,
                            dur_sec=dur_sec,
                            ffmpeg_bin=ffmpeg_bin,
                            tmp_dir=tmp_dir,
                            clip_idx=idx,
                            bg_clean=bg_model[0],
                            pair_hist=bg_model[1],
                            src_w=src_w,
                            src_h=src_h,
                            fg_w=fg_w,
                            fg_h=fg_h,
                        )
                        if static_res is not None:
                            tracked_crop_rect, trajectory = static_res

            if smart_crop and tracked_crop_rect is None:
                with contextlib.suppress(OSError, RuntimeError, ValueError):
                    detected = _detect_mat_action_trajectory(
                        src,
                        start_sec=start_sec,
                        dur_sec=dur_sec,
                        ffmpeg_bin=ffmpeg_bin,
                        tmp_dir=tmp_dir,
                        clip_idx=idx,
                    )
                    if detected is not None:
                        action_box, trajectory = detected

            if tracked_crop_rect is not None:
                cw, ch, cx, cy = tracked_crop_rect
            else:
                cw, ch, cx, cy = compute_crop_rect(
                    src_w,
                    src_h,
                    fg_w,
                    fg_h,
                    action_box=action_box,
                )

            if trajectory and len(trajectory) >= 2:
                max_x = max(0, src_w - cw)
                if tracked_crop_rect is not None:
                    max_y = max(0, src_h - ch)
                else:
                    max_y = (
                        max(0, int(src_h * 0.86) - ch)
                        if int(src_h * 0.86) >= ch
                        else max(0, src_h - ch)
                    )
                x_kfs = [(t_k, cx_k * src_w - cw * 0.5) for t_k, cx_k, _ in trajectory]
                y_kfs = [(t_k, cy_k * src_h - ch * 0.5) for t_k, _, cy_k in trajectory]
                x_expr = build_piecewise_linear_expr(x_kfs, max_x)
                y_expr = build_piecewise_linear_expr(y_kfs, max_y)
                crop_filter = f"setpts=PTS-STARTPTS,crop=w={cw}:h={ch}:x='{x_expr}':y='{y_expr}'"
            else:
                crop_filter = f"setpts=PTS-STARTPTS,crop={cw}:{ch}:{cx}:{cy}"

            # Crisp 0.50x slow-mo climax only on genuine high-framerate (>=48fps) sources for clips >= 6.0s;
            # standard 24/25/30fps sources render at sharp 1.0x with zero frame blending.
            use_slow_climax = src_fps >= 48.0 and dur_sec >= 6.0
            slow_src_dur = 1.5 if use_slow_climax else 0.0
            slow_factor = 0.50
            normal_dur = dur_sec - slow_src_dur
            clip_out_dur = normal_dur + (slow_src_dur / slow_factor if use_slow_climax else 0.0)
            total_duration += clip_out_dur

            part_mp4 = tmp_dir / f"clip_{idx:02d}.mp4"
            fade_dur = min(0.18, clip_out_dur * 0.25)
            fade_out_start = max(0.0, clip_out_dur - fade_dur)

            cmd = [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-t",
                f"{dur_sec:.3f}",
                "-i",
                str(src),
            ]

            overlay_input_idx: int | None = None
            if show_overlays or show_watermark:
                overlay_png = _render_highlight_overlay_png(
                    width=target_w,
                    height=target_h,
                    call=str(clip.get("call") or "Highlight"),
                    detail=str(clip.get("detail") or ""),
                    score_label=str(clip.get("score_label") or ""),
                    out_png=tmp_dir / f"overlay_{idx:02d}.png",
                    show_caption=show_overlays,
                    show_watermark=show_watermark,
                    clip_index=idx,
                    total_clips=len(clips),
                )
                cmd.extend(["-loop", "1", "-t", f"{clip_out_dur:.3f}", "-i", str(overlay_png)])
                overlay_input_idx = 1

            if keep_audio and not src_has_audio:
                cmd.extend(
                    [
                        "-f",
                        "lavfi",
                        "-t",
                        f"{clip_out_dur:.3f}",
                        "-i",
                        "anullsrc=channel_layout=stereo:sample_rate=48000",
                    ]
                )
                audio_input_idx = 2 if overlay_input_idx is not None else 1
            else:
                audio_input_idx = 0

            filter_parts: list[str] = []
            crop_ar = float(cw) / float(max(1, ch))
            target_ar = float(target_w) / float(max(1, target_h))
            use_ambient_wide = aspect_ratio == "9:16" and crop_ar > (target_ar + 0.08)
            if use_ambient_wide:
                fg_scaled_w = target_w
                fg_scaled_h = max(2, min(target_h, round(float(target_w) / crop_ar) & ~1))
                bg_w = max(32, (target_w // 4) & ~1)
                bg_h = max(32, (target_h // 4) & ~1)
                filter_parts.append(f"[0:v]{crop_filter},split=2[vsrc_bg][vsrc_fg]")
                filter_parts.append(
                    f"[vsrc_bg]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,"
                    f"crop={bg_w}:{bg_h},gblur=sigma=10,eq=brightness=-0.26:saturation=0.60,"
                    f"scale={target_w}:{target_h}:flags=bilinear,setsar=1[vbg]"
                )
                filter_parts.append(
                    f"[vsrc_fg]scale={fg_scaled_w}:{fg_scaled_h}:flags=lanczos,setsar=1,{sports_grade}[vfg]"
                )
                filter_parts.append("[vbg][vfg]overlay=0:(H-h)/2:shortest=1[vcomp]")
                base_src_lbl = "[vcomp]"
            else:
                base_chain = f"{crop_filter},scale={target_w}:{target_h}:flags=lanczos,setsar=1,{sports_grade}"
                filter_parts.append(f"[0:v]{base_chain}[vcomp]")
                base_src_lbl = "[vcomp]"

            if use_slow_climax:
                filter_parts.append(f"{base_src_lbl}split=2[vn][vs]")
                filter_parts.append(f"[vn]trim=start=0:end={normal_dur:.3f},setpts=PTS-STARTPTS,fps=30[v1]")
                filter_parts.append(
                    f"[vs]trim=start={normal_dur:.3f}:end={dur_sec:.3f},"
                    "setpts=2.0*(PTS-STARTPTS),fps=30[v2]"
                )
                filter_parts.append("[v1][v2]concat=n=2:v=1:a=0,fps=30[vbase]")
            else:
                filter_parts.append(f"{base_src_lbl}fps=30[vbase]")

            if overlay_input_idx is not None:
                if show_overlays and clip_out_dur >= 1.5:
                    ov_out_st = max(0.7, clip_out_dur - 0.45)
                    filter_parts.append(
                        f"[{overlay_input_idx}:v]format=rgba,"
                        f"fade=t=in:st=0.25:d=0.35:alpha=1,fade=t=out:st={ov_out_st:.2f}:d=0.35:alpha=1[ovf]"
                    )
                    filter_parts.append("[vbase][ovf]overlay=0:0:shortest=1,format=yuv420p[vout]")
                else:
                    filter_parts.append(
                        f"[vbase][{overlay_input_idx}:v]overlay=0:0:shortest=1,format=yuv420p[vout]"
                    )
                video_map = "[vout]"
            else:
                filter_parts.append("[vbase]format=yuv420p[vout]")
                video_map = "[vout]"

            if keep_audio:
                if src_has_audio:
                    if use_slow_climax:
                        filter_parts.append(f"[{audio_input_idx}:a]asplit=2[an][as]")
                        filter_parts.append(f"[an]atrim=start=0:end={normal_dur:.3f},asetpts=PTS-STARTPTS[a1]")
                        filter_parts.append(
                            f"[as]atrim=start={normal_dur:.3f}:end={dur_sec:.3f},"
                            "asetpts=PTS-STARTPTS,atempo=0.50,volume=0.80[a2]"
                        )
                        filter_parts.append(
                            "[a1][a2]concat=n=2:v=0:a=1,aresample=48000,aformat=channel_layouts=stereo,"
                            "highpass=f=90,dynaudnorm=f=150:g=15,"
                            f"afade=t=in:st=0:d={fade_dur:.3f},afade=t=out:st={fade_out_start:.3f}:d={fade_dur:.3f}[aout]"
                        )
                    else:
                        filter_parts.append(
                            f"[{audio_input_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                            f"highpass=f=90,dynaudnorm=f=150:g=15,"
                            f"afade=t=in:st=0:d={fade_dur:.3f},afade=t=out:st={fade_out_start:.3f}:d={fade_dur:.3f}[aout]"
                        )
                else:
                    filter_parts.append(
                        f"[{audio_input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo[aout]"
                    )

            cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", video_map])
            if keep_audio:
                cmd.extend(["-map", "[aout]", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"])
            else:
                cmd.append("-an")

            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "21",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    "30",
                    "-t",
                    f"{clip_out_dur:.3f}",
                    str(part_mp4),
                ]
            )

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not part_mp4.is_file():
                raise RuntimeError(f"Highlight clip {idx} render failed: {proc.stderr.strip()[-400:]}")
            part_paths.append(part_mp4)
            part_durs.append(clip_out_dur)

        if progress_cb:
            progress_cb(88, "Stitching final highlight reel")

        bundled_fallback = resolve_music_track_path(music_key)
        has_music_candidate = (
            resolved_custom is not None or should_generate_unique or bundled_fallback is not None
        )
        stitch_dest = (tmp_dir / "stitched_pre_music.mp4") if has_music_candidate else out

        xfade_d = 0.22
        use_xfade = len(part_paths) >= 2 and min(part_durs) >= 1.2
        if use_xfade:
            stitch_cmd: list[str] = [ffmpeg_bin, "-y"]
            for p in part_paths:
                stitch_cmd.extend(["-i", str(p)])
            vf_chain: list[str] = []
            af_chain: list[str] = []
            cur_v = "0:v"
            cur_a = "0:a"
            offset = part_durs[0] - xfade_d
            for i in range(1, len(part_paths)):
                out_v = f"xv{i}" if i < len(part_paths) - 1 else "vfinal"
                vf_chain.append(
                    f"[{cur_v}][{i}:v]xfade=transition=fadeblack:duration={xfade_d:.2f}:offset={offset:.3f}[{out_v}]"
                )
                cur_v = out_v
                if keep_audio:
                    out_a = f"xa{i}" if i < len(part_paths) - 1 else "afinal"
                    af_chain.append(f"[{cur_a}][{i}:a]acrossfade=d={xfade_d:.2f}[{out_a}]")
                    cur_a = out_a
                offset += part_durs[i] - xfade_d

            stitch_cmd.extend(["-filter_complex", ";".join(vf_chain + af_chain), "-map", "[vfinal]"])
            if keep_audio:
                stitch_cmd.extend(["-map", "[afinal]", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"])
            else:
                stitch_cmd.append("-an")
            stitch_cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "21",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    "30",
                    "-movflags",
                    "+faststart",
                    str(stitch_dest),
                ]
            )
            proc_concat = subprocess.run(stitch_cmd, capture_output=True, text=True, check=False)
            total_duration = max(0.5, total_duration - xfade_d * (len(part_paths) - 1))
        else:
            concat_txt = tmp_dir / "concat.txt"
            concat_txt.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p in part_paths) + "\n",
                encoding="utf-8",
            )
            concat_cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(stitch_dest),
            ]
            proc_concat = subprocess.run(concat_cmd, capture_output=True, text=True, check=False)
        if proc_concat.returncode != 0 or not stitch_dest.is_file():
            raise RuntimeError(f"Highlight reel concat failed: {proc_concat.stderr.strip()[-400:]}")

        music_path: Path | None = None
        if resolved_custom is not None:
            music_path = resolved_custom
            soundtrack_source = "custom"
        else:
            if soundtrack_future is not None:
                if not soundtrack_future.done() and progress_cb:
                    progress_cb(91, "Composing unique soundtrack")
                try:
                    generated_path = soundtrack_future.result(timeout=125.0)
                except Exception:  # noqa: BLE001
                    generated_path = None
                if (
                    generated_path is not None
                    and generated_path.is_file()
                    and generated_path.stat().st_size > 1024
                ):
                    music_path = generated_path
                    soundtrack_source = "lyria-3.5"
            if music_path is None and bundled_fallback is not None:
                music_path = bundled_fallback
                soundtrack_source = "bundled"

        if music_path is not None:
            used_music = True
            if progress_cb:
                progress_cb(93, "Mixing soundtrack")
            fade_out_d = min(1.8, max(0.3, total_duration * 0.25))
            fade_out_st = max(0.0, total_duration - fade_out_d)
            music_chain = (
                f"[1:a]atrim=0:{total_duration:.3f},asetpts=PTS-STARTPTS,"
                f"aresample=48000,aformat=channel_layouts=stereo,"
                f"afade=t=in:st=0:d=0.35,afade=t=out:st={fade_out_st:.3f}:d={fade_out_d:.3f}"
            )
            if keep_audio and src_has_audio:
                audio_fc = (
                    f"[0:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.26[amat];"
                    f"{music_chain},volume=0.86[amus];"
                    "[amat][amus]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                    "alimiter=limit=0.95[amix_out]"
                )
            else:
                audio_fc = f"{music_chain},volume=0.94,alimiter=limit=0.95[amix_out]"

            mix_cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(stitch_dest),
                "-stream_loop",
                "-1",
                "-i",
                str(music_path),
                "-filter_complex",
                audio_fc,
                "-map",
                "0:v:0",
                "-map",
                "[amix_out]",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "160k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out),
            ]
            proc_mix = subprocess.run(mix_cmd, capture_output=True, text=True, check=False)
            if proc_mix.returncode != 0 or not out.is_file():
                # Graceful fallback: copy across filesystems if soundtrack mix fails
                shutil.copy2(stitch_dest, out)
                used_music = False
                soundtrack_source = "none"
        elif has_music_candidate and stitch_dest != out:
            shutil.copy2(stitch_dest, out)

    if progress_cb:
        progress_cb(98, "Finalizing")

    return {
        "output_path": str(out),
        "filename": out.name,
        "aspect_ratio": aspect_ratio,
        "width": target_w,
        "height": target_h,
        "clip_count": len(clips),
        "duration_sec": round(total_duration, 2),
        "size_bytes": out.stat().st_size,
        "has_audio": keep_audio or used_music,
        "music_track": music_key,
        "soundtrack_source": soundtrack_source,
        "renderer_version": RENDER_PIPELINE_VERSION,
    }
