"""Dynamic 1200x630 OpenGraph / oEmbed card renderer for shared matches and highlight reels."""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from rollmetrics.video.media_studio import _load_font

CARD_W = 1200
CARD_H = 630

BG_TATAMI = (11, 14, 19)
TEXT_PRIMARY = (248, 250, 252)
TEXT_SECONDARY = (203, 213, 225)
TEXT_MUTED = (148, 163, 184)
ACCENT_EMERALD = (16, 185, 129)
ACCENT_EMERALD_SOFT = (167, 243, 208)


def extract_preview_frame_to_jpeg(
    source: str,
    output_path: Path,
    *,
    seek_sec: float = 12.0,
    headers: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
    timeout_sec: float = 12.0,
) -> Path | None:
    """Extract a single JPEG preview frame from a local video or authenticated HTTPS URL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".part.jpg")
    for candidate_sec in (max(0.5, float(seek_sec)), 2.0, 0.2):
        cmd: list[str] = [ffmpeg_bin, "-y"]
        if headers:
            cmd.extend(["-headers", headers])
        cmd.extend(
            [
                "-ss",
                f"{candidate_sec:.2f}",
                "-i",
                source,
                "-frames:v",
                "1",
                "-vf",
                "scale='min(1280,iw)':-2",
                "-q:v",
                "3",
                str(tmp_path),
            ]
        )
        try:
            subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                timeout=timeout_sec,
            )
        except (OSError, subprocess.TimeoutExpired):
            tmp_path.unlink(missing_ok=True)
            return None
        if tmp_path.is_file() and tmp_path.stat().st_size >= 1000:
            tmp_path.replace(output_path)
            return output_path
    tmp_path.unlink(missing_ok=True)
    return None


def _cover_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", (target_w, target_h), BG_TATAMI)
    scale = max(target_w / src_w, target_h / src_h)
    new_w = max(target_w, round(src_w * scale))
    new_h = max(target_h, round(src_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = max(0, (new_w - target_w) // 2)
    top = max(0, (new_h - target_h) // 2)
    return resized.crop((left, top, left + target_w, top + target_h))


def _rounded_mask(width: int, height: int, radius: int) -> Image.Image:
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, fill=255)
    return mask


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Any,
    max_width: int,
    max_lines: int = 2,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
            if len(lines) >= max_lines - 1:
                break
    if current:
        consumed = sum(len(line.split()) for line in lines)
        rest = " ".join(words[consumed:]) if consumed < len(words) else current
        while len(rest) > 4:
            bbox = draw.textbbox((0, 0), rest, font=font)
            if bbox[2] - bbox[0] <= max_width:
                break
            rest = rest[:-2].rstrip() + "..."
        lines.append(rest)
    return lines[:max_lines]


def _draw_kamon_mark(draw: ImageDraw.ImageDraw, x: int, y: int, size: int = 26) -> None:
    half = size // 2
    cx = x + half
    cy = y + half
    outer = [(cx, y), (x + size, cy), (cx, y + size), (x, cy)]
    inner_r = max(4, int(size * 0.26))
    inner = [(cx, cy - inner_r), (cx + inner_r, cy), (cx, cy + inner_r), (cx - inner_r, cy)]
    draw.polygon(outer, outline=TEXT_PRIMARY, width=2)
    draw.polygon(inner, fill=TEXT_PRIMARY)


def _draw_play_badge(canvas: Image.Image, cx: int, cy: int, radius: int = 34) -> None:
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        fill=(11, 14, 19, 168),
        outline=(248, 250, 252, 215),
        width=2,
    )
    tri_r = max(10, int(radius * 0.38))
    offset_x = max(2, int(radius * 0.08))
    triangle = [
        (cx - tri_r // 2 + offset_x, cy - tri_r),
        (cx + tri_r + offset_x, cy),
        (cx - tri_r // 2 + offset_x, cy + tri_r),
    ]
    odraw.polygon(triangle, fill=(248, 250, 252, 245))
    composited = Image.alpha_composite(canvas.convert("RGBA"), overlay)
    canvas.paste(composited.convert("RGB"))


def _build_subtitle(match: dict[str, Any]) -> str:
    parts: list[str] = []
    belt_label = str(match.get("belt_label") or "").strip()
    if belt_label:
        parts.append(belt_label)
    events = match.get("events") if isinstance(match.get("events"), list) else []
    if events:
        last_ev = events[-1] if isinstance(events[-1], dict) else {}
        pts_a = int(last_ev.get("pts_a") or 0)
        pts_b = int(last_ev.get("pts_b") or 0)
        if pts_a > 0 or pts_b > 0:
            parts.append(f"{pts_a} - {pts_b}")
    win_label = str(match.get("win_label") or "").strip().upper()
    if "SUB" in win_label:
        parts.append("Submission")
    return " · ".join(parts[:3])


def render_share_og_card(
    output_path: Path,
    *,
    match: dict[str, Any],
    action_frame_path: Path | None = None,
    reel_frame_path: Path | None = None,
    is_reel_focus: bool = True,
) -> Path:
    """Compose a 1200x630 match & highlight reel preview card JPEG."""
    canvas = Image.new("RGB", (CARD_W, CARD_H), BG_TATAMI)

    bg_source: Image.Image | None = None
    for candidate in (action_frame_path, reel_frame_path):
        if candidate and candidate.is_file():
            with contextlib.suppress(OSError, ValueError):
                bg_source = Image.open(candidate).convert("RGB")
                break

    if bg_source is not None:
        backdrop = _cover_crop(bg_source, CARD_W, CARD_H).filter(ImageFilter.GaussianBlur(radius=16))
        backdrop_rgba = backdrop.convert("RGBA")
        # Smooth left-to-right dark gradient scrim so typography has high contrast
        scrim = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(scrim)
        for x in range(CARD_W):
            t = x / max(1, CARD_W - 1)
            alpha = int(238 - 115 * min(1.0, max(0.0, (t - 0.18) / 0.82)))
            sdraw.line([(x, 0), (x, CARD_H)], fill=(11, 14, 19, max(122, min(240, alpha))))
        canvas = Image.alpha_composite(backdrop_rgba, scrim).convert("RGB")

    # Right-side framed media preview (vertical 9:16 reel frame preferred when available)
    reel_img: Image.Image | None = None
    if reel_frame_path and reel_frame_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            reel_img = Image.open(reel_frame_path).convert("RGB")

    action_img: Image.Image | None = None
    if action_frame_path and action_frame_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            action_img = Image.open(action_frame_path).convert("RGB")

    left_max_w = 660
    if reel_img is not None:
        frame_w, frame_h = 304, 540
        fx = CARD_W - frame_w - 78
        fy = (CARD_H - frame_h) // 2
        radius = 22
        cropped = _cover_crop(reel_img, frame_w, frame_h)
        shadow = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        sh_draw = ImageDraw.Draw(shadow)
        sh_draw.rounded_rectangle(
            (fx - 4, fy + 8, fx + frame_w + 4, fy + frame_h + 14),
            radius=radius + 4,
            fill=(0, 0, 0, 165),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))
        canvas = Image.alpha_composite(canvas.convert("RGBA"), shadow).convert("RGB")
        canvas.paste(cropped, (fx, fy), _rounded_mask(frame_w, frame_h, radius))

        rim = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(rim)
        rdraw.rounded_rectangle(
            (fx, fy, fx + frame_w, fy + frame_h),
            radius=radius,
            outline=(248, 250, 252, 58),
            width=2,
        )
        canvas = Image.alpha_composite(canvas.convert("RGBA"), rim).convert("RGB")
        _draw_play_badge(canvas, fx + frame_w // 2, fy + frame_h // 2, radius=34)
        left_max_w = fx - 108
    elif action_img is not None:
        frame_w, frame_h = 540, 304
        fx = CARD_W - frame_w - 64
        fy = (CARD_H - frame_h) // 2
        radius = 18
        cropped = _cover_crop(action_img, frame_w, frame_h)
        shadow = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        sh_draw = ImageDraw.Draw(shadow)
        sh_draw.rounded_rectangle(
            (fx - 4, fy + 8, fx + frame_w + 4, fy + frame_h + 14),
            radius=radius + 4,
            fill=(0, 0, 0, 165),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=16))
        canvas = Image.alpha_composite(canvas.convert("RGBA"), shadow).convert("RGB")
        canvas.paste(cropped, (fx, fy), _rounded_mask(frame_w, frame_h, radius))

        rim = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(rim)
        rdraw.rounded_rectangle(
            (fx, fy, fx + frame_w, fy + frame_h),
            radius=radius,
            outline=(248, 250, 252, 54),
            width=2,
        )
        canvas = Image.alpha_composite(canvas.convert("RGBA"), rim).convert("RGB")
        _draw_play_badge(canvas, fx + frame_w // 2, fy + frame_h // 2, radius=32)
        left_max_w = fx - 92

    # Left typography column
    draw = ImageDraw.Draw(canvas)
    margin_x = 68

    # Eyebrow badge
    badge_text = "HIGHLIGHT REEL" if (is_reel_focus or reel_img is not None) else "MATCH BREAKDOWN"
    badge_font = _load_font(17, bold=True)
    bb = draw.textbbox((0, 0), badge_text, font=badge_font)
    bw = (bb[2] - bb[0]) + 34
    bh = 36
    pill_overlay = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(pill_overlay)
    pdraw.rounded_rectangle(
        (margin_x, 126, margin_x + bw, 126 + bh),
        radius=999,
        fill=(16, 185, 129, 40),
        outline=(52, 211, 153, 125),
        width=1,
    )
    canvas = Image.alpha_composite(canvas.convert("RGBA"), pill_overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin_x + 17, 134), badge_text, fill=ACCENT_EMERALD_SOFT, font=badge_font)

    # Match title
    ath_a = str((match.get("athlete_a") or {}).get("name") or "").strip()
    ath_b = str((match.get("athlete_b") or {}).get("name") or "").strip()
    if ath_a and ath_b:
        headline = f"{ath_a} vs. {ath_b}"
    else:
        headline = str(match.get("title") or match.get("pill") or "Match Breakdown").strip()

    title_size = 56 if len(headline) <= 24 else 46
    title_font = _load_font(title_size, bold=True)
    title_lines = _wrap_text(draw, headline, title_font, max_width=left_max_w, max_lines=2)
    cur_y = 192
    line_step = int(title_size * 1.18)
    for line in title_lines:
        draw.text((margin_x, cur_y), line, fill=TEXT_PRIMARY, font=title_font)
        cur_y += line_step

    # Subtitle (belt / score / submission, never robotic clip counts)
    subtitle = _build_subtitle(match)
    if subtitle:
        sub_font = _load_font(25, bold=False)
        draw.text((margin_x, cur_y + 18), subtitle, fill=TEXT_SECONDARY, font=sub_font)

    # Bottom-left brand anchor
    brand_y = CARD_H - 90
    _draw_kamon_mark(draw, margin_x, brand_y + 2, size=26)
    brand_font = _load_font(23, bold=True)
    domain_font = _load_font(19, bold=False)
    draw.text((margin_x + 38, brand_y + 2), "RollMetrics", fill=TEXT_PRIMARY, font=brand_font)
    brand_w = draw.textbbox((0, 0), "RollMetrics", font=brand_font)[2]
    draw.text(
        (margin_x + 38 + brand_w + 16, brand_y + 5),
        "rollmetrics.ca",
        fill=TEXT_MUTED,
        font=domain_font,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".tmp.jpg")
    canvas.save(tmp_out, format="JPEG", quality=90, optimize=True, progressive=True)
    tmp_out.replace(output_path)
    return output_path
