"""Dynamic 1200x630 OpenGraph / oEmbed card renderer optimized for mobile text embeds."""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from rollmetrics.video.media_studio import _load_font

CARD_W = 1200
CARD_H = 630

BG_TATAMI = (11, 14, 19)
TEXT_PRIMARY = (248, 250, 252)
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
    # Mat grappling action sits slightly below midline in 9:16 reels; bias vertical crop
    # slightly downward so both athletes sit cleanly above the bottom headline.
    v_bias = 0.57 if src_h > src_w else 0.50
    top = max(0, min(new_h - target_h, round((new_h - target_h) * v_bias)))
    return resized.crop((left, top, left + target_w, top + target_h))


def _compact_headline(match: dict[str, Any]) -> str:
    ath_a = str((match.get("athlete_a") or {}).get("name") or "").strip()
    ath_b = str((match.get("athlete_b") or {}).get("name") or "").strip()
    if ath_a and ath_b:
        full = f"{ath_a} vs. {ath_b}"
        if len(full) <= 19:
            return full
        first_a = ath_a.split()[0]
        first_b = ath_b.split()[0]
        if first_a.lower() != first_b.lower():
            return f"{first_a} vs. {first_b}"
        return full
    return str(match.get("title") or match.get("pill") or "Match Breakdown").strip()


def _fit_headline(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
) -> tuple[Any, list[str], int]:
    """Choose the largest bold font size that fits cleanly in 1 line (or 2 lines for long titles)."""
    for size in (96, 88, 80, 72, 64):
        font = _load_font(size, bold=True)
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= max_width:
            return font, [text], size

    # Fallback: clean 2-line wrap at 64px
    font = _load_font(64, bold=True)
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if draw.textbbox((0, 0), cand, font=font)[2] <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) == 1:
                break
    consumed = sum(len(ln.split()) for ln in lines)
    rest = " ".join(words[consumed:]) if consumed < len(words) else cur
    while len(rest) > 4 and draw.textbbox((0, 0), rest, font=font)[2] > max_width:
        rest = rest[:-2].rstrip() + "..."
    if rest:
        lines.append(rest)
    return font, lines[:2], 64


def _draw_kamon_mark(canvas: Image.Image, x: int, y: int, size: int = 44) -> None:
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    half = size // 2
    cx = x + half
    cy = y + half
    outer = [(cx, y), (x + size, cy), (cx, y + size), (x, cy)]
    inner_r = max(6, round(size * 0.25))
    inner = [(cx, cy - inner_r), (cx + inner_r, cy), (cx, cy + inner_r), (cx - inner_r, cy)]
    odraw.polygon(outer, fill=(11, 14, 19, 130), outline=(248, 250, 252, 235), width=3)
    odraw.polygon(inner, fill=(248, 250, 252, 245))
    composited = Image.alpha_composite(canvas.convert("RGBA"), overlay)
    canvas.paste(composited.convert("RGB"))


def _draw_play_badge(canvas: Image.Image, cx: int, cy: int, radius: int = 56) -> None:
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.ellipse(
        (cx - radius - 4, cy - radius + 4, cx + radius + 4, cy + radius + 12),
        fill=(0, 0, 0, 145),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))
    base = Image.alpha_composite(canvas.convert("RGBA"), shadow)

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        fill=(11, 14, 19, 165),
        outline=(248, 250, 252, 235),
        width=4,
    )
    tri_r = max(14, round(radius * 0.38))
    offset_x = max(4, round(radius * 0.1))
    triangle = [
        (cx - tri_r // 2 + offset_x, cy - tri_r),
        (cx + tri_r + offset_x, cy),
        (cx - tri_r // 2 + offset_x, cy + tri_r),
    ]
    odraw.polygon(triangle, fill=(248, 250, 252, 250))
    composited = Image.alpha_composite(base, overlay)
    canvas.paste(composited.convert("RGB"))


def render_share_og_card(
    output_path: Path,
    *,
    match: dict[str, Any],
    action_frame_path: Path | None = None,
    reel_frame_path: Path | None = None,
    is_reel_focus: bool = True,
) -> Path:
    """Compose a bold, full-bleed 1200x630 thumbnail legible at mobile text-embed scale."""
    canvas = Image.new("RGB", (CARD_W, CARD_H), BG_TATAMI)

    # Prefer the tracked highlight reel frame (center-cropped to crisp full-bleed 1200x630),
    # falling back cleanly to the match action frame.
    hero_img: Image.Image | None = None
    for candidate in (reel_frame_path, action_frame_path):
        if candidate and candidate.is_file():
            with contextlib.suppress(OSError, ValueError):
                hero_img = Image.open(candidate).convert("RGB")
                break

    if hero_img is not None:
        full_bleed = _cover_crop(hero_img, CARD_W, CARD_H)
        full_bleed = ImageEnhance.Contrast(full_bleed).enhance(1.06)
        full_bleed = ImageEnhance.Color(full_bleed).enhance(1.05)

        # Clean top & bottom cinema gradient scrims so photo breathes in center and text pops
        scrim = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(scrim)
        top_end = int(CARD_H * 0.28)
        for y in range(top_end):
            t = 1.0 - (y / max(1, top_end))
            alpha = int(145 * (t**1.6))
            sdraw.line([(0, y), (CARD_W, y)], fill=(11, 14, 19, alpha))

        bot_start = int(CARD_H * 0.42)
        for y in range(bot_start, CARD_H):
            t = (y - bot_start) / max(1, CARD_H - bot_start)
            alpha = int(236 * (t**1.45))
            sdraw.line([(0, y), (CARD_W, y)], fill=(11, 14, 19, alpha))

        canvas = Image.alpha_composite(full_bleed.convert("RGBA"), scrim).convert("RGB")

    # Top-left bold pill badge (sized generously for 240px mobile SMS embeds)
    margin_x = 56
    badge_text = "HIGHLIGHT REEL" if (is_reel_focus or reel_frame_path is not None) else "MATCH BREAKDOWN"
    badge_font = _load_font(26, bold=True)
    tmp_draw = ImageDraw.Draw(canvas)
    bb = tmp_draw.textbbox((0, 0), badge_text, font=badge_font)
    text_w = bb[2] - bb[0]
    text_h = bb[3] - bb[1]
    pad_x, pad_y = 26, 14
    bw = text_w + pad_x * 2
    bh = text_h + pad_y * 2
    pill_y = 44

    pill_overlay = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(pill_overlay)
    pdraw.rounded_rectangle(
        (margin_x, pill_y, margin_x + bw, pill_y + bh),
        radius=999,
        fill=(11, 14, 19, 175),
        outline=(52, 211, 153, 190),
        width=2,
    )
    canvas = Image.alpha_composite(canvas.convert("RGBA"), pill_overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin_x + pad_x - bb[0], pill_y + pad_y - bb[1]),
        badge_text,
        fill=ACCENT_EMERALD_SOFT,
        font=badge_font,
    )

    # Top-right clean geometric Kamon mark (minimal brand signature)
    _draw_kamon_mark(canvas, CARD_W - margin_x - 46, 46, size=46)

    # Centered big translucent play badge right over the action
    _draw_play_badge(canvas, CARD_W // 2, int(CARD_H * 0.45), radius=56)

    # Bottom-left huge bold headline (legible instantly on iPhone SMS / iMessage previews)
    draw = ImageDraw.Draw(canvas)
    headline = _compact_headline(match)
    title_font, title_lines, title_size = _fit_headline(draw, headline, max_width=CARD_W - margin_x * 2)
    line_step = round(title_size * 1.12)
    total_text_h = line_step * len(title_lines)
    start_y = CARD_H - 48 - total_text_h

    # Subtle drop shadow behind headline for maximum crispness
    shadow_layer = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow_layer)
    for idx, line in enumerate(title_lines):
        ly = start_y + idx * line_step
        sh_draw.text((margin_x, ly + 4), line, fill=(0, 0, 0, 170), font=title_font)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), shadow_layer).convert("RGB")

    draw = ImageDraw.Draw(canvas)
    for idx, line in enumerate(title_lines):
        ly = start_y + idx * line_step
        draw.text((margin_x, ly), line, fill=TEXT_PRIMARY, font=title_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".tmp.jpg")
    canvas.save(tmp_out, format="JPEG", quality=90, optimize=True, progressive=True)
    tmp_out.replace(output_path)
    return output_path
