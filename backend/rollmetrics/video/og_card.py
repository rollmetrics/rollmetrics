"""Dynamic 1200x630 OpenGraph / oEmbed card renderer optimized for mobile text embeds."""

from __future__ import annotations

import contextlib
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from rollmetrics.video.media_studio import _load_font

CARD_W = 1200
CARD_H = 630

BG_TATAMI = (11, 14, 19)
TEXT_PRIMARY = (248, 250, 252)
ACCENT_EMERALD_SOFT = (167, 243, 208)

_GENERIC_ATHLETE_NAMES = {"athlete a", "athlete b", "competitor a", "competitor b", ""}


def extract_preview_frame_to_jpeg(
    source: str,
    output_path: Path,
    *,
    seek_sec: float = 12.0,
    headers: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
    timeout_sec: float = 10.0,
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


def _laplacian_sharpness(rgb: np.ndarray) -> float:
    if rgb.ndim != 3 or rgb.shape[0] < 6 or rgb.shape[1] < 6:
        return 0.0
    g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.var(lap))


def _detect_sharp_vertical_band(rgb: np.ndarray) -> tuple[float, float]:
    """Detect the crisp in-focus vertical band to avoid wide-fit ambient blur bars."""
    if rgb.ndim != 3 or rgb.shape[0] < 24 or rgb.shape[1] < 24:
        return 0.0, 1.0
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    row_e = np.abs(np.diff(gray, axis=1)).mean(axis=1)
    peak = float(np.percentile(row_e, 90))
    if peak < 2.0:
        return 0.0, 1.0
    active = np.where(row_e >= peak * 0.35)[0]
    if len(active) < gray.shape[0] * 0.25:
        return 0.0, 1.0
    h = float(gray.shape[0])
    return float(active[0]) / h, float(active[-1]) / h


def _select_foreground_grappling_box(
    dets: Sequence[tuple[float, float, float, float, float]],
    *,
    img_w: int,
    img_h: int,
    band_y0: float = 0.0,
    band_y1: float = 1.0,
) -> tuple[float, float, float, float] | None:
    """Pick the primary foreground grappling pair box while ignoring corner spectators and tall refs."""
    if not dets:
        return None
    img_ar = float(img_w) / max(1.0, float(img_h))

    in_band = [
        d for d in dets if (band_y0 - 0.05) <= 0.5 * (d[1] + d[3]) <= (band_y1 + 0.05)
    ] or list(dets)

    # Filter obvious corner spectators touching extreme edges
    non_corner = [
        d for d in in_band if not ((d[0] < 0.02 or d[2] > 0.98) and d[3] > 0.96)
    ] or in_band

    def _box_weight(d: tuple[float, float, float, float, float]) -> float:
        bw = max(1e-3, d[2] - d[0])
        bh = max(1e-3, d[3] - d[1])
        px_w_over_h = (bw * img_ar) / bh
        # Grappling pairs/engaged fighters are wider relative to height than a solitary standing ref
        grappling_shape = 1.85 if px_w_over_h >= 0.62 else 0.65
        mat_depth = 0.55 + 0.85 * d[3]
        return (bw * bh) * mat_depth * grappling_shape * float(d[4])

    ranked = sorted(non_corner, key=_box_weight, reverse=True)
    primary = ranked[0]
    chosen = [primary]
    for cand in ranked[1:]:
        gx = max(0.0, max(primary[0], cand[0]) - min(primary[2], cand[2]))
        gy = max(0.0, max(primary[1], cand[1]) - min(primary[3], cand[3]))
        if gx < 0.18 and gy < 0.22:
            chosen.append(cand)
            break

    ux0 = min(d[0] for d in chosen)
    uy0 = min(d[1] for d in chosen)
    ux1 = max(d[2] for d in chosen)
    uy1 = max(d[3] for d in chosen)
    return (ux0, uy0, ux1, uy1)


def select_best_hero_frame(
    candidates: Sequence[tuple[Path, float]],
) -> tuple[Path, tuple[float, float, float, float] | None] | None:
    """Rank candidate JPEG frames by sharpness, dynamic posture, event priority, and framing."""
    valid_paths = [(p, float(prio)) for p, prio in candidates if p and p.is_file() and p.stat().st_size >= 1000]
    if not valid_paths:
        return None

    detect_fn = None
    with contextlib.suppress(Exception):
        from rollmetrics.video.athlete_tracker import (
            detect_persons_onnx,
            is_onnx_tracker_available,
        )

        if is_onnx_tracker_available():
            detect_fn = detect_persons_onnx

    best_score = -1e9
    best_result: tuple[Path, tuple[float, float, float, float] | None] | None = None

    for fp, prio in valid_paths:
        try:
            pil = Image.open(fp).convert("RGB")
        except (OSError, ValueError):
            continue
        rgb = np.asarray(pil)
        img_h, img_w = rgb.shape[:2]
        yb0, yb1 = _detect_sharp_vertical_band(rgb)
        band_rgb = rgb[int(yb0 * img_h) : max(int(yb0 * img_h) + 8, int(yb1 * img_h)), :]
        lum_mean = float(band_rgb.mean())
        lum_p90 = float(np.percentile(band_rgb, 90))

        # Reject dark fade transitions immediately
        if lum_p90 < 90.0 or lum_mean < 36.0:
            score = -10.0 + (lum_mean / 100.0)
            box = None
        else:
            dets = detect_fn(pil, score_thr=0.25) if detect_fn is not None else []
            box = _select_foreground_grappling_box(
                dets, img_w=img_w, img_h=img_h, band_y0=yb0, band_y1=yb1
            )
            if box is not None:
                ux0, uy0, ux1, uy1 = box
                uh = max(0.05, uy1 - uy0)
                bx0, bx1 = max(0, int(ux0 * img_w)), min(img_w, int(ux1 * img_w))
                by0, by1 = max(0, int(uy0 * img_h)), min(img_h, int(uy1 * img_h))
                sharp = _laplacian_sharpness(rgb[by0 : max(by0 + 8, by1), bx0 : max(bx0 + 8, bx1)])
                sharp_sc = min(2.2, sharp / 240.0)
                posture_sc = min(1.6, uh / 0.34) * 2.2
                prio_sc = (max(0.0, min(100.0, prio)) / 100.0) * 2.0
                # Reward frames where athletes rise cleanly above bottom headline without clipping top
                head_sc = 0.8 if (0.04 <= uy0 <= 0.48) else (0.4 if uy0 <= 0.56 else 0.0)
                score = sharp_sc + posture_sc + prio_sc + head_sc
            else:
                sharp = _laplacian_sharpness(band_rgb)
                score = min(2.0, sharp / 300.0) + (max(0.0, min(100.0, prio)) / 100.0) * 1.5

        if score > best_score:
            best_score = score
            best_result = (fp, box)

    return best_result


def extract_best_hero_frame(
    source: str,
    cache_dir: Path,
    *,
    prefix: str,
    timestamps_with_priority: Sequence[tuple[float, float]],
    headers: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[Path, tuple[float, float, float, float] | None] | None:
    """Parallel-extract up to 6 peak candidate frames and return the highest-scoring hero shot."""
    targets = list(timestamps_with_priority)[:6]
    if not targets:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _grab(item: tuple[int, tuple[float, float]]) -> tuple[Path, float] | None:
        idx, (ts, prio) = item
        out_fp = cache_dir / f"{prefix}_cand_{idx}.jpg"
        got = extract_preview_frame_to_jpeg(
            source,
            out_fp,
            seek_sec=ts,
            headers=headers,
            ffmpeg_bin=ffmpeg_bin,
            timeout_sec=10.0,
        )
        return (got, prio) if got is not None else None

    with ThreadPoolExecutor(max_workers=min(6, len(targets))) as pool:
        results = list(pool.map(_grab, enumerate(targets)))

    valid = [r for r in results if r is not None]
    best = select_best_hero_frame(valid)

    # Clean up non-winning candidate JPEGs to keep disk tidy
    win_path = best[0] if best else None
    for fp, _prio in valid:
        if win_path is None or fp != win_path:
            fp.unlink(missing_ok=True)
    return best


def _cover_crop(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    focus_box: tuple[float, float, float, float] | None = None,
) -> Image.Image:
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", (target_w, target_h), BG_TATAMI)

    target_ar = float(target_w) / float(target_h)
    src_ar = float(src_w) / float(src_h)

    if focus_box is not None and src_ar >= 1.1:
        # Tight cinematic framing on landscape HD footage: centers on foreground grapplers
        # while trimming distant mirrors and empty side walls.
        ux0, uy0, ux1, uy1 = focus_box
        bh = max(0.12, uy1 - uy0)
        crop_h = max(0.56, min(0.78, bh * 1.42))
        crop_w = crop_h * target_ar * (src_h / src_w)
        if crop_w > 0.84:
            crop_w = 0.84
            crop_h = min(1.0, crop_w / target_ar * (src_w / src_h))
        cx = 0.5 * (ux0 + ux1)
        top_y = min(uy0 - 0.12 * crop_h, (uy0 + 0.52 * bh) - 0.46 * crop_h)
        x0 = max(0.0, min(1.0 - crop_w, cx - 0.5 * crop_w))
        y0 = max(0.0, min(1.0 - crop_h, top_y))
        px0, py0 = round(x0 * src_w), round(y0 * src_h)
        px1, py1 = round((x0 + crop_w) * src_w), round((y0 + crop_h) * src_h)
        return img.crop((px0, py0, max(px0 + 16, px1), max(py0 + 16, py1))).resize(
            (target_w, target_h), Image.Resampling.LANCZOS
        )

    scale = max(target_w / src_w, target_h / src_h)
    new_w = max(target_w, round(src_w * scale))
    new_h = max(target_h, round(src_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = max(0, (new_w - target_w) // 2)
    if focus_box is not None:
        uy0, uy1 = focus_box[1], focus_box[3]
        focus_y_norm = uy0 + 0.52 * (uy1 - uy0)
        top = max(0, min(new_h - target_h, round(focus_y_norm * new_h - target_h * 0.48)))
    else:
        v_bias = 0.57 if src_h > src_w else 0.50
        top = max(0, min(new_h - target_h, round((new_h - target_h) * v_bias)))
    return resized.crop((left, top, left + target_w, top + target_h))


def _compact_headline(match: dict[str, Any]) -> str:
    ath_a = str((match.get("athlete_a") or {}).get("name") or "").strip()
    ath_b = str((match.get("athlete_b") or {}).get("name") or "").strip()
    has_real_names = (
        ath_a.lower() not in _GENERIC_ATHLETE_NAMES
        and ath_b.lower() not in _GENERIC_ATHLETE_NAMES
    )
    if has_real_names:
        full = f"{ath_a} vs. {ath_b}"
        if len(full) <= 19:
            return full
        first_a = ath_a.split()[0]
        first_b = ath_b.split()[0]
        if first_a.lower() != first_b.lower():
            return f"{first_a} vs. {first_b}"
        return full
    title = str(match.get("title") or match.get("pill") or "").strip()
    if title:
        return title
    if ath_a and ath_b:
        return f"{ath_a} vs. {ath_b}"
    return "Match Breakdown"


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


def _draw_kamon_mark(canvas: Image.Image, x: int, y: int, size: int = 46) -> None:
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
    focus_box: tuple[float, float, float, float] | None = None,
    is_reel_focus: bool = True,
) -> Path:
    """Compose a bold, full-bleed 1200x630 thumbnail legible at mobile text-embed scale."""
    canvas = Image.new("RGB", (CARD_W, CARD_H), BG_TATAMI)

    # Prefer crisp native 16:9 HD action_frame_path when provided, else fall back to reel_frame_path.
    hero_img: Image.Image | None = None
    for candidate in (action_frame_path, reel_frame_path):
        if candidate and candidate.is_file():
            with contextlib.suppress(OSError, ValueError):
                hero_img = Image.open(candidate).convert("RGB")
                break

    if hero_img is not None:
        full_bleed = _cover_crop(hero_img, CARD_W, CARD_H, focus_box=focus_box)
        full_bleed = ImageEnhance.Contrast(full_bleed).enhance(1.06)
        full_bleed = ImageEnhance.Color(full_bleed).enhance(1.05)

        scrim = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(scrim)
        top_end = int(CARD_H * 0.28)
        for y in range(top_end):
            t = 1.0 - (y / max(1, top_end))
            alpha = int(145 * (t**1.6))
            sdraw.line([(0, y), (CARD_W, y)], fill=(11, 14, 19, alpha))

        bot_start = int(CARD_H * 0.44)
        for y in range(bot_start, CARD_H):
            t = (y - bot_start) / max(1, CARD_H - bot_start)
            alpha = int(236 * (t**1.45))
            sdraw.line([(0, y), (CARD_W, y)], fill=(11, 14, 19, alpha))

        canvas = Image.alpha_composite(full_bleed.convert("RGBA"), scrim).convert("RGB")

    margin_x = 56
    badge_text = (
        "HIGHLIGHT REEL" if (is_reel_focus or reel_frame_path is not None) else "MATCH BREAKDOWN"
    )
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

    _draw_kamon_mark(canvas, CARD_W - margin_x - 46, 46, size=46)
    _draw_play_badge(canvas, CARD_W // 2, int(CARD_H * 0.45), radius=56)

    draw = ImageDraw.Draw(canvas)
    headline = _compact_headline(match)
    title_font, title_lines, title_size = _fit_headline(
        draw, headline, max_width=CARD_W - margin_x * 2
    )
    line_step = round(title_size * 1.12)
    total_text_h = line_step * len(title_lines)
    start_y = CARD_H - 48 - total_text_h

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
