"""Match Highlight Reel selector and social-ready ffmpeg renderer."""

from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from rollmetrics.video.ingest import resolve_binary, validate_video_file
from rollmetrics.video.media_studio import EMERALD, WHITE, _load_font

ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
}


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
        tail = 5.5 if priority >= 90 else 4.5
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
        if merged and clip.start_sec <= merged[-1].end_sec + 1.2:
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
    payload = {
        "v": 3,
        "match_id": match_id,
        "aspect_ratio": aspect_ratio,
        "smart_crop": bool(smart_crop),
        "keep_audio": bool(keep_audio),
        "show_overlays": bool(show_overlays),
        "show_watermark": bool(show_watermark),
        "clips": normalized_clips,
    }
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
        act_w = max(0.35, min(1.0, (x1 - x0) * 1.25)) * sw
        act_h = max(0.45, min(1.0, (y1 - y0) * 1.25)) * sh
    else:
        cx = 0.5 * sw
        cy = 0.5 * sh
        act_w = sw
        act_h = sh

    if target_ar < 1.0:
        # Vertical 9:16 crop from landscape or square source
        max_h = float(sh) * (0.84 if action_box is not None else 1.0)
        max_w = min(float(sw), max_h * target_ar)
        if action_box is not None:
            desired_h = max(sh * 0.78, min(max_h, max(act_h, act_w / target_ar)))
            desired_w = desired_h * target_ar
            if desired_w > sw:
                desired_w = float(sw)
                desired_h = desired_w / target_ar
        else:
            desired_w = max_w
            desired_h = desired_w / target_ar
            if desired_h > sh:
                desired_h = float(sh)
                desired_w = desired_h * target_ar
    else:
        # Landscape 16:9 crop (optional action zoom)
        if action_box is not None:
            desired_w = max(sw * 0.68, min(float(sw) * 0.88, max(act_w, act_h * target_ar)))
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

    cw = max(2, min(sw, int(desired_w) & ~1))
    ch = max(2, min(sh, int(desired_h) & ~1))
    x = max(0, min(sw - cw, round(cx - cw * 0.5)))
    max_y = max(0, int(sh * 0.86) - ch) if action_box is not None and int(sh * 0.86) >= ch else (sh - ch)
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
    # Zero out top bleachers/spectators and bottom broadcast scoreboard HUD
    y_top = int(h * 0.28)
    y_bot = int(h * 0.84)
    motion[:y_top, :] = 0.0
    motion[y_bot:, :] = 0.0

    # Emphasize foreground mat band (y >= 0.48) over background adjacent mats/referees
    y_fg = int(h * 0.48)
    motion[y_top:y_fg, :] *= 0.35

    peak = float(np.max(motion))
    if peak < 2.0:
        return None

    # 1D horizontal sliding window (~38% of frame width) locks onto the densest grappling cluster
    col_energy = np.sum(np.where(motion >= peak * 0.22, motion, 0.0), axis=0)
    win_w = max(8, int(w * 0.38))
    if col_energy.size >= win_w:
        csum = np.concatenate(([0.0], np.cumsum(col_energy)))
        win_scores = csum[win_w:] - csum[:-win_w]
        if prev_cx is not None:
            # Gentle temporal continuity prior so the camera glides smoothly with the same pair
            centers = (np.arange(win_scores.size, dtype=np.float32) + 0.5 * win_w) / float(w)
            prior = 0.55 + 0.45 * np.exp(-0.5 * ((centers - prev_cx) / 0.28) ** 2)
            win_scores = win_scores * prior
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

    x0 = max(0.0, min(cx - 0.16, float(np.percentile(xs, 10)) / float(w)))
    x1 = min(1.0, max(cx + 0.16, float(np.percentile(xs, 90)) / float(w)))
    y0 = max(0.18, min(cy - 0.18, float(np.percentile(ys, 10)) / float(h)))
    y1 = min(0.84, max(cy + 0.18, float(np.percentile(ys, 90)) / float(h)))
    return (cx, cy, round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def _smooth_trajectory(
    keyframes: list[tuple[float, float, float]],
    *,
    max_pan_speed: float = 0.22,
) -> list[tuple[float, float, float]]:
    """Applies bidirectional EMA smoothing and velocity clamping for gimbal-like camera motion."""
    if len(keyframes) <= 1:
        return keyframes

    pts = [list(k) for k in keyframes]
    alpha = 0.45
    # Forward pass with velocity clamp
    for i in range(1, len(pts)):
        dt = max(0.2, pts[i][0] - pts[i - 1][0])
        max_delta = max_pan_speed * dt
        for axis in (1, 2):
            target = alpha * pts[i][axis] + (1.0 - alpha) * pts[i - 1][axis]
            delta = max(-max_delta, min(max_delta, target - pts[i - 1][axis]))
            pts[i][axis] = pts[i - 1][axis] + delta

    # Backward smoothing pass to remove phase lag
    for i in range(len(pts) - 2, -1, -1):
        for axis in (1, 2):
            pts[i][axis] = alpha * pts[i][axis] + (1.0 - alpha) * pts[i + 1][axis]

    return [(round(p[0], 3), round(p[1], 4), round(p[2], 4)) for p in pts]


def build_piecewise_linear_expr(keyframes: list[tuple[float, float]], max_val: int) -> str:
    """Builds an ffmpeg crop x/y piecewise-linear expression over timestamp t."""
    if not keyframes:
        return "0"
    clamped = [(round(t, 3), round(max(0.0, min(float(max_val), v)), 1)) for t, v in keyframes]
    if len(clamped) == 1:
        return str(round(clamped[0][1]))

    # Deduplicate near-identical values to keep the ffmpeg filter string compact
    if max(v for _, v in clamped) - min(v for _, v in clamped) < 4.0:
        avg = sum(v for _, v in clamped) / len(clamped)
        return str(round(avg))

    expr = f"{clamped[-1][1]:.1f}"
    for i in range(len(clamped) - 2, -1, -1):
        t0, v0 = clamped[i]
        t1, v1 = clamped[i + 1]
        dt = max(0.05, round(t1 - t0, 3))
        dv = round(v1 - v0, 1)
        seg = f"({v0:.1f}+({dv:.1f})*(t-{t0:.3f})/{dt:.3f})"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return f"clip({expr},0,{max_val})"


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
    show_caption: bool = True,
    show_watermark: bool = True,
) -> Path:
    """Renders modular transparent RGBA overlays (optional top badge and/or technique tag)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if framed_vertical:
        # Subtle hairline frame dividers around the wide action window
        draw.rectangle([(0, frame_y - 2), (width, frame_y)], fill=(248, 250, 252, 42))
        draw.rectangle([(0, frame_y + frame_h), (width, frame_y + frame_h + 2)], fill=(248, 250, 252, 42))

    if show_watermark:
        mark_font = _load_font(22, bold=True)
        pill_w, pill_h = 166, 44
        if framed_vertical:
            mx = (width - pill_w) // 2
            my = max(48, frame_y - 74)
        else:
            mx = width - pill_w - 28
            my = 24
        draw.rounded_rectangle(
            [(mx, my), (mx + pill_w, my + pill_h)],
            radius=10,
            fill=(11, 14, 19, 195),
            outline=(248, 250, 252, 55),
            width=1,
        )
        draw.text((mx + 22, my + 10), "RollMetrics", fill=(*WHITE, 238), font=mark_font)

    if show_caption:
        clean_score = (score_label or "").strip()
        if clean_score in ("0 - 0", "0(0) - 0(0)"):
            clean_score = ""

        clean_call = (call or "Highlight").strip()
        clean_detail = (detail or "").strip()
        if clean_detail and clean_detail.lower() != clean_call.lower():
            eyebrow_text = clean_call.upper()[:28]
            headline_text = clean_detail[:30]
        else:
            eyebrow_text = "HIGHLIGHT"
            headline_text = clean_call[:30]

        if framed_vertical:
            margin_x = 28
            card_w = width - margin_x * 2
            card_h = 110
            cy0 = min(height - card_h - 56, frame_y + frame_h + 36)
        else:
            margin_x = 28
            card_w = min(width - margin_x * 2, 580)
            card_h = 98
            cy0 = height - 36 - card_h

        draw.rounded_rectangle(
            [(margin_x, cy0), (margin_x + card_w, cy0 + card_h)],
            radius=12,
            fill=(11, 14, 19, 218),
            outline=(36, 48, 64, 225),
            width=1,
        )
        draw.rectangle(
            [(margin_x, cy0 + 10), (margin_x + 7, cy0 + card_h - 10)],
            fill=(*EMERALD, 255),
        )

        eyebrow_font = _load_font(20, bold=True)
        headline_font = _load_font(32, bold=True)
        score_font = _load_font(22, bold=True)

        draw.text((margin_x + 24, cy0 + 16), eyebrow_text, fill=(*EMERALD, 255), font=eyebrow_font)
        draw.text((margin_x + 24, cy0 + 48), headline_text, fill=(*WHITE, 255), font=headline_font)

        if clean_score:
            badge_w = max(106, len(clean_score) * 13 + 32)
            bx0 = margin_x + card_w - badge_w - 16
            by0 = cy0 + (card_h - 42) // 2
            draw.rounded_rectangle(
                [(bx0, by0), (bx0 + badge_w, by0 + 42)],
                radius=8,
                fill=(17, 24, 39, 240),
                outline=(*EMERALD, 190),
                width=1,
            )
            draw.text((bx0 + 16, by0 + 9), clean_score, fill=(*WHITE, 255), font=score_font)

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
    show_overlays: bool = True,
    show_watermark: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Renders a social-ready highlight MP4 (H.264 yuv420p CFR 30fps +faststart)."""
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

    if progress_cb:
        progress_cb(10, "Preparing highlight clips")

    with tempfile.TemporaryDirectory(prefix="rollmetrics_highlight_") as tmp_s:
        tmp_dir = Path(tmp_s)
        part_paths: list[Path] = []
        total_duration = 0.0

        for idx, clip in enumerate(clips, start=1):
            start_sec = max(0.0, min(float(clip.get("start_sec", 0.0)), max(0.0, meta.duration_sec - 0.3)))
            raw_end = float(clip.get("end_sec", start_sec + 5.0))
            dur_sec = max(0.5, min(raw_end - start_sec, max(0.5, meta.duration_sec - start_sec)))
            total_duration += dur_sec

            if progress_cb:
                pct = 15 + int((idx - 1) / max(1, len(clips)) * 68)
                progress_cb(pct, f"Rendering clip {idx} of {len(clips)}")

            action_box: tuple[float, float, float, float] | None = None
            trajectory: list[tuple[float, float, float]] = []
            if smart_crop:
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

            src_w = meta.width or 1280
            src_h = meta.height or 720
            is_framed_vertical = aspect_ratio == "9:16" and src_w >= src_h
            fg_w, fg_h = (target_w, 600) if is_framed_vertical else (target_w, target_h)
            frame_y = (target_h - fg_h) // 2 - 20 if is_framed_vertical else 0

            cw, ch, cx, cy = compute_crop_rect(
                src_w,
                src_h,
                fg_w,
                fg_h,
                action_box=action_box,
            )

            if trajectory and len(trajectory) >= 2:
                max_x = max(0, src_w - cw)
                max_y = max(0, int(src_h * 0.86) - ch) if int(src_h * 0.86) >= ch else max(0, src_h - ch)
                x_kfs = [(t_k, cx_k * src_w - cw * 0.5) for t_k, cx_k, _ in trajectory]
                y_kfs = [(t_k, cy_k * src_h - ch * 0.5) for t_k, _, cy_k in trajectory]
                x_expr = build_piecewise_linear_expr(x_kfs, max_x)
                y_expr = build_piecewise_linear_expr(y_kfs, max_y)
                crop_filter = f"setpts=PTS-STARTPTS,crop=w={cw}:h={ch}:x='{x_expr}':y='{y_expr}'"
            else:
                crop_filter = f"setpts=PTS-STARTPTS,crop={cw}:{ch}:{cx}:{cy}"

            part_mp4 = tmp_dir / f"clip_{idx:02d}.mp4"
            fade_dur = min(0.18, dur_sec * 0.25)
            fade_out_start = max(0.0, dur_sec - fade_dur)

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
            if show_overlays or show_watermark or is_framed_vertical:
                overlay_png = _render_highlight_overlay_png(
                    width=target_w,
                    height=target_h,
                    call=str(clip.get("call") or "Highlight"),
                    detail=str(clip.get("detail") or ""),
                    score_label=str(clip.get("score_label") or ""),
                    out_png=tmp_dir / f"overlay_{idx:02d}.png",
                    framed_vertical=is_framed_vertical,
                    frame_y=frame_y,
                    frame_h=fg_h,
                    show_caption=show_overlays,
                    show_watermark=show_watermark,
                )
                cmd.extend(["-i", str(overlay_png)])
                overlay_input_idx = 1

            if keep_audio and not src_has_audio:
                # Provide silent stereo track so concat stays consistent if mixed
                cmd.extend(["-f", "lavfi", "-t", f"{dur_sec:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
                audio_input_idx = 2 if overlay_input_idx is not None else 1
            else:
                audio_input_idx = 0

            filter_parts: list[str] = []
            if is_framed_vertical:
                # Instagram Reels framed 9:16: dark blurred ambient mat fill + wider 6:5 panning action window
                bg_crop_h = max(2, int(src_h * 0.85) & ~1)
                filter_parts.append("[0:v]split=2[vbg_in][vfg_in]")
                filter_parts.append(
                    f"[vbg_in]setpts=PTS-STARTPTS,crop={src_w}:{bg_crop_h}:0:0,"
                    f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                    f"crop={target_w}:{target_h},gblur=sigma=20,eq=brightness=-0.16:saturation=0.75,"
                    f"setsar=1,fps=30[vbg]"
                )
                filter_parts.append(
                    f"[vfg_in]{crop_filter},scale={fg_w}:{fg_h}:flags=lanczos,setsar=1,fps=30[vfg]"
                )
                if overlay_input_idx is not None:
                    filter_parts.append(f"[vbg][vfg]overlay=0:{frame_y}[vcomp]")
                    filter_parts.append(f"[vcomp][{overlay_input_idx}:v]overlay=0:0[vout]")
                else:
                    filter_parts.append(f"[vbg][vfg]overlay=0:{frame_y}[vout]")
                video_map = "[vout]"
            else:
                video_chain = (
                    f"{crop_filter},"
                    f"scale={target_w}:{target_h}:flags=lanczos,"
                    f"setsar=1,fps=30"
                )
                if overlay_input_idx is not None:
                    filter_parts.append(f"[0:v]{video_chain}[vbase]")
                    filter_parts.append(f"[vbase][{overlay_input_idx}:v]overlay=0:0[vout]")
                    video_map = "[vout]"
                else:
                    filter_parts.append(f"[0:v]{video_chain}[vout]")
                    video_map = "[vout]"

            if keep_audio:
                if src_has_audio:
                    filter_parts.append(
                        f"[{audio_input_idx}:a]aresample=48000,aformat=channel_layouts=stereo,"
                        f"afade=t=in:st=0:d={fade_dur:.3f},afade=t=out:st={fade_out_start:.3f}:d={fade_dur:.3f}[aout]"
                    )
                else:
                    filter_parts.append(f"[{audio_input_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo[aout]")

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
                    "22",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    "30",
                    "-shortest",
                    str(part_mp4),
                ]
            )

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not part_mp4.is_file():
                raise RuntimeError(f"Highlight clip {idx} render failed: {proc.stderr.strip()[-400:]}")
            part_paths.append(part_mp4)

        if progress_cb:
            progress_cb(88, "Stitching final highlight reel")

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
            str(out),
        ]
        proc_concat = subprocess.run(concat_cmd, capture_output=True, text=True, check=False)
        if proc_concat.returncode != 0 or not out.is_file():
            raise RuntimeError(f"Highlight reel concat failed: {proc_concat.stderr.strip()[-400:]}")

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
        "has_audio": keep_audio,
    }
