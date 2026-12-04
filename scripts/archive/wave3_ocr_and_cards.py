#!/usr/bin/env python3
"""Wave 3 Automated Scoreboard OCR, Tight-Cropped Cards, and 8s End-of-Fight GIFs.

Processes newly ingested Wave 3 broadcast candidates (``wave3_candidates.jsonl``)
plus any existing broadcast matches in ``matches.jsonl`` that are missing from
both ``labels.jsonl`` and ``ocr_verify_queue.json``.

For each bout:
1. Downloads ``gs://rollmetrics-ibjjf-vault/clips/{mid}/raw.mp4`` to a temporary
   workspace (deleted immediately after processing).
2. Locates the Opening, End-of-Bout (last frame with visible scoreboard), and
   Hand-Raise frames.
3. Builds a 1380x500 tight-cropped scoreboard verification card (``{mid}.jpg``)
   and an 8-second looping 480x270 8fps end-of-fight GIF (``{mid}_end.gif``).
4. Runs ``gemini-4-neon`` scoreboard OCR on the card + tight scoreboard crop to
   extract athlete names, appearances, end clock, points/advantages/penalties,
   draft winner, and draft method.
5. Uploads ``{mid}.jpg`` and ``{mid}_end.gif`` to
   ``gs://rollmetrics-ibjjf-vault/ocr_cards/`` and writes all OCR drafts to
   ``knowledge_base/evals/scoreboard_v2/wave3_ocr_drafts.json``.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
from google import genai
from rollmetrics.evals.scoreboard_bench.labeler import _get_macos_vision_ocr_bin
from rollmetrics.evals.scoreboard_bench.masking import _find_binary, _glyph_edge_density
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
DEFAULT_BUCKET = "gs://rollmetrics-ibjjf-vault"
DEFAULT_MODEL = "gemini-4-neon"

COMPILATION_RE = re.compile(r"every\s+match\s+from|all\s+matches|compilation|highlights", re.IGNORECASE)
VALID_METHODS = {"points", "advantages", "penalties", "submission", "referee_decision", "dq"}

CARD_WIDTH = 1380
CARD_HEIGHT = 500
HEADER_HEIGHT = 28
TOP_PANEL_H = 258
TOP_PANEL_W = CARD_WIDTH // 3  # 460
BOTTOM_PANEL_H = CARD_HEIGHT - HEADER_HEIGHT - TOP_PANEL_H  # 214

OCR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scoreboard_visible": {"type": "boolean"},
        "athlete_a_name": {"type": "string"},
        "athlete_b_name": {"type": "string"},
        "clock_at_end": {"type": "string"},
        "athlete_a_appearance": {"type": "string"},
        "athlete_b_appearance": {"type": "string"},
        "draft_points_a": {"type": "integer"},
        "draft_adv_a": {"type": "integer"},
        "draft_pen_a": {"type": "integer"},
        "draft_points_b": {"type": "integer"},
        "draft_adv_b": {"type": "integer"},
        "draft_pen_b": {"type": "integer"},
        "draft_winner": {"type": "string", "enum": ["A", "B", "unknown"]},
        "draft_method": {
            "type": "string",
            "enum": ["points", "advantages", "penalties", "submission", "referee_decision", "dq"],
        },
        "ocr_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "ocr_notes": {"type": "string"},
    },
    "required": [
        "scoreboard_visible",
        "athlete_a_name",
        "athlete_b_name",
        "clock_at_end",
        "athlete_a_appearance",
        "athlete_b_appearance",
        "draft_points_a",
        "draft_adv_a",
        "draft_pen_a",
        "draft_points_b",
        "draft_adv_b",
        "draft_pen_b",
        "draft_winner",
        "draft_method",
        "ocr_confidence",
        "ocr_notes",
    ],
}


def _find_tool(name: str) -> str:
    found = _find_binary(name)
    if found:
        return found
    for prefix in (
        Path.home() / "google-cloud-sdk" / "bin",
        Path("/opt/homebrew/share/google-cloud-sdk/bin"),
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ):
        cand = prefix / name
        if cand.exists():
            return str(cand)
    raise RuntimeError(f"Required binary '{name}' not found on PATH.")


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _probe_duration(ffprobe: str, video_path: Path) -> float:
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    try:
        dur = float((proc.stdout or "").strip())
        return dur if dur > 0 else 0.0
    except ValueError:
        return 0.0


def _extract_frame(ffmpeg: str, video_path: Path, sec: float, out_path: Path) -> Image.Image | None:
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{max(0.0, sec):.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out_path),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=25,
    )
    if proc.returncode != 0 or not out_path.is_file():
        return None
    with Image.open(out_path) as im:
        return im.convert("RGB").copy()


def _crop_scoreboard_strip(img: Image.Image, overlay_preset: str) -> Image.Image:
    w, h = img.size
    if overlay_preset == "ibjjf_top_left_bug":
        box = (0, 0, int(w * 0.60), int(h * 0.25))
    else:
        # Captures both full lower bar (flograppling_lower_bar / smoothcomp)
        # and bottom-left white box (ibjjf_crown_bottom_left) without horizontal stretch.
        box = (0, int(h * 0.74), w, int(h * 0.995))
    return img.crop(box)


def _crop_scoreboard_tight_for_ocr(img: Image.Image, overlay_preset: str) -> Image.Image:
    """Tighter scoreboard crop for Apple Vision clock detection and Gemini OCR digit clarity."""
    w, h = img.size
    if overlay_preset == "ibjjf_crown_bottom_left":
        return img.crop((0, int(h * 0.72), int(w * 0.45), int(h * 0.995)))
    return _crop_scoreboard_strip(img, overlay_preset)


def _scoreboard_density(img: Image.Image, overlay_preset: str) -> float:
    strip = _crop_scoreboard_strip(img, overlay_preset)
    arr = np.asarray(strip, dtype=np.uint8)
    return _glyph_edge_density(arr)


CLOCK_TOKEN_RE = re.compile(r"(?<!\d)(\d{0,2}):([0-5]\d)(?!\d)")


def _vision_ocr_has_clock(vision_bin: Path | None, strip_paths: list[Path]) -> dict[Path, bool]:
    """Runs native Apple Vision OCR in one batch call to detect scoreboard clock tokens."""
    if not vision_bin or not strip_paths:
        return {}
    proc = subprocess.run(
        [str(vision_bin), *[str(p) for p in strip_paths]],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        rows = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    out: dict[Path, bool] = {}
    for row in rows:
        p = Path(str(row.get("path") or ""))
        has_clk = False
        for tok in row.get("tokens") or []:
            txt = str(tok.get("text") or "").strip()
            if CLOCK_TOKEN_RE.search(txt):
                has_clk = True
                break
        out[p] = has_clk
    return out


def _locate_key_timestamps(
    ffmpeg: str,
    video_path: Path,
    duration: float,
    overlay_preset: str,
    tmp_dir: Path,
    hint_start_sec: float = 0.0,
) -> tuple[float, float, float, Image.Image, Image.Image, Image.Image]:
    """Finds Opening, End-of-Bout (last visible scoreboard), and Hand-Raise frames."""
    vision_bin = _get_macos_vision_ocr_bin()
    open_ts = min(max(hint_start_sec + 12.0, duration * 0.06, 8.0), max(8.0, duration * 0.25))

    # Build coarse probe timestamps spanning from late-match back to mid-match
    raw_times: list[float] = []
    for off in (3.0, 8.0, 15.0, 25.0, 40.0, 60.0, 85.0, 115.0, 150.0, 190.0):
        t = duration - off
        if t > open_ts + 4.0:
            raw_times.append(round(t, 1))
    for frac in (0.88, 0.80, 0.72, 0.64, 0.56, 0.48, 0.40):
        t = duration * frac
        if t > open_ts + 4.0:
            raw_times.append(round(t, 1))
    if not raw_times:
        raw_times = [round(max(open_ts + 1.0, duration - 4.0), 1)]

    # Deduplicate (within 3s) and sort newest -> oldest
    probe_times: list[float] = []
    for t in sorted(set(raw_times), reverse=True):
        if not probe_times or abs(probe_times[-1] - t) >= 3.0:
            probe_times.append(t)

    candidates: list[tuple[float, Image.Image, Path]] = []
    for idx, ts in enumerate(probe_times):
        img = _extract_frame(ffmpeg, video_path, ts, tmp_dir / f"probe_{idx}.jpg")
        if img is None:
            continue
        strip = _crop_scoreboard_tight_for_ocr(img, overlay_preset)
        strip_path = tmp_dir / f"strip_{idx}.jpg"
        strip.save(strip_path, format="JPEG", quality=85)
        candidates.append((ts, img, strip_path))

    if not candidates:
        raise RuntimeError(f"Could not extract any frames from {video_path}")

    # Primary: use Apple Vision OCR to detect the latest frame with a live match clock
    clock_map = _vision_ocr_has_clock(vision_bin, [c[2] for c in candidates])
    latest_sb_idx: int | None = None
    for i, (_ts, _img, sp) in enumerate(candidates):
        if clock_map.get(sp):
            latest_sb_idx = i
            break

    if latest_sb_idx is not None:
        end_ts, end_img, _ = candidates[latest_sb_idx]
        # Binary search between end_ts (last known scoreboard) and t_after (first no-scoreboard)
        # to pinpoint within ~1.5s of the exact final frame with a live scoreboard.
        if latest_sb_idx > 0:
            lo_ts, lo_img = end_ts, end_img
            hi_ts = candidates[latest_sb_idx - 1][0]
            for step_i in range(6):
                if hi_ts - lo_ts <= 1.5:
                    break
                mid_ts = round(0.5 * (lo_ts + hi_ts), 1)
                mimg = _extract_frame(ffmpeg, video_path, mid_ts, tmp_dir / f"bin_{step_i}.jpg")
                if mimg is None:
                    hi_ts = mid_ts
                    continue
                msp = tmp_dir / f"bstrip_{step_i}.jpg"
                _crop_scoreboard_tight_for_ocr(mimg, overlay_preset).save(msp, format="JPEG", quality=85)
                if _vision_ocr_has_clock(vision_bin, [msp]).get(msp):
                    lo_ts, lo_img = mid_ts, mimg
                else:
                    hi_ts = mid_ts
            end_ts, end_img = lo_ts, lo_img
    else:
        # Fallback if Vision OCR is unavailable or no clock detected: edge-density heuristic
        scored = [(ts, _scoreboard_density(img, overlay_preset), img) for ts, img, _ in candidates]
        max_dens = max(c[1] for c in scored)
        thresh = max(0.012, max_dens * 0.55)
        end_ts, _, end_img = scored[0]
        for ts, dens, img in scored:
            if dens >= thresh:
                end_ts, end_img = ts, img
                break

    # Opening frame: try open_ts (fallback to mid-match if open_ts failed)
    open_img = _extract_frame(ffmpeg, video_path, open_ts, tmp_dir / "open.jpg")
    if open_img is None:
        open_ts = min(duration * 0.15, end_ts)
        open_img = _extract_frame(ffmpeg, video_path, open_ts, tmp_dir / "open_fb.jpg") or end_img

    # Hand-raise frame: 7-10s after end_ts (clamped before clip end)
    hand_ts = min(duration - 2.5, end_ts + 8.0) if end_ts + 4.0 < duration else max(0.0, duration - 2.0)
    hand_img = _extract_frame(ffmpeg, video_path, hand_ts, tmp_dir / "hand.jpg") or end_img

    return round(open_ts, 1), round(end_ts, 1), round(hand_ts, 1), open_img, end_img, hand_img


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    text_color: tuple[int, int, int] = (248, 250, 252),
    min_width: int = 200,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    bw = max(min_width, tw + 16)
    bh = th + 10
    draw.rectangle((x, y, x + bw, y + bh), fill=(11, 14, 19))
    draw.text((x + 8, y + 4), text, fill=text_color, font=font)


def _build_scoreboard_card(
    match_id: str,
    split_tag: str,
    overlay_preset: str,
    open_img: Image.Image,
    end_img: Image.Image,
    hand_img: Image.Image,
    out_jpg: Path,
) -> bytes:
    """Renders the 1380x500 4-panel tight-cropped scoreboard verification card."""
    canvas = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), (11, 14, 19))
    draw = ImageDraw.Draw(canvas)
    font_hdr = _load_font(14, bold=True)
    font_lbl = _load_font(12, bold=True)

    header_text = f"{match_id} [{split_tag.upper()}] | TIGHT END-OF-MATCH SCOREBOARD ZOOM BELOW"
    draw.text((10, 6), header_text, fill=(248, 250, 252), font=font_hdr)

    panels = [
        ("1. Opening (A=Left, B=Right)", open_img),
        ("2. End of Bout", end_img),
        ("3. Hand Raise", hand_img),
    ]
    for idx, (label, img) in enumerate(panels):
        x0 = idx * TOP_PANEL_W
        resized = img.resize((TOP_PANEL_W, TOP_PANEL_H), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, HEADER_HEIGHT))
        _draw_badge(draw, x0 + 6, HEADER_HEIGHT + 6, label, font_lbl, min_width=210)

    # Tight scoreboard zoom panel across bottom
    sb_strip = _crop_scoreboard_strip(end_img, overlay_preset)
    sb_zoom = sb_strip.resize((CARD_WIDTH, BOTTOM_PANEL_H), Image.Resampling.LANCZOS)
    canvas.paste(sb_zoom, (0, HEADER_HEIGHT + TOP_PANEL_H))
    _draw_badge(
        draw,
        6,
        HEADER_HEIGHT + TOP_PANEL_H + 6,
        "TIGHT SCOREBOARD CROP (End of Bout)",
        font_lbl,
        text_color=(245, 158, 11),
        min_width=290,
    )

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format="JPEG", quality=88, optimize=True)

    # Also return tight scoreboard crop bytes for high-clarity OCR input
    buf = io.BytesIO()
    _crop_scoreboard_tight_for_ocr(end_img, overlay_preset).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _build_end_gif(
    ffmpeg: str,
    video_path: Path,
    end_ts: float,
    duration: float,
    out_gif: Path,
    tmp_dir: Path,
) -> None:
    """Generates an 8-second looping 480x270 8fps end-of-fight GIF."""
    gif_dur = 8.0
    start_t = max(0.0, min(end_ts - 5.5, duration - gif_dur))
    if duration < gif_dur:
        start_t = 0.0
        gif_dur = max(2.0, duration)

    palette_path = tmp_dir / "palette.png"
    vf_scale = "fps=8,scale=480:270:flags=lanczos"

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{start_t:.2f}",
            "-t",
            f"{gif_dur:.2f}",
            "-i",
            str(video_path),
            "-vf",
            f"{vf_scale},palettegen=stats_mode=diff",
            str(palette_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{start_t:.2f}",
            "-t",
            f"{gif_dur:.2f}",
            "-i",
            str(video_path),
            "-i",
            str(palette_path),
            "-lavfi",
            f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=4",
            "-loop",
            "0",
            str(out_gif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=90,
    )


def _is_zero_clock(clock_str: str) -> bool:
    s = str(clock_str or "").strip()
    if not s:
        return False
    return bool(re.fullmatch(r"0*:0*0?", s))


def _normalize_ocr_draft(raw: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Sanitizes and cross-checks OCR output fields against IBJJF scoreboard rules."""
    visible = bool(raw.get("scoreboard_visible", True))
    a_name = str(raw.get("athlete_a_name") or "").strip()
    b_name = str(raw.get("athlete_b_name") or "").strip()
    if not a_name and meta.get("athlete_a") and str(meta["athlete_a"]).lower() != "unknown":
        a_name = str(meta["athlete_a"]).strip()
    if not b_name and meta.get("athlete_b") and str(meta["athlete_b"]).lower() != "unknown":
        b_name = str(meta["athlete_b"]).strip()

    clock_end = str(raw.get("clock_at_end") or "").strip()
    a_app = str(raw.get("athlete_a_appearance") or meta.get("athlete_a_appearance") or "Athlete A").strip()
    b_app = str(raw.get("athlete_b_appearance") or meta.get("athlete_b_appearance") or "Athlete B").strip()

    pa = max(0, int(raw.get("draft_points_a") or 0))
    aa = max(0, int(raw.get("draft_adv_a") or 0))
    na = max(0, int(raw.get("draft_pen_a") or 0))
    pb = max(0, int(raw.get("draft_points_b") or 0))
    ab = max(0, int(raw.get("draft_adv_b") or 0))
    nb = max(0, int(raw.get("draft_pen_b") or 0))

    winner = str(raw.get("draft_winner") or "unknown").strip().upper()
    if winner not in ("A", "B"):
        if pa != pb:
            winner = "A" if pa > pb else "B"
        elif aa != ab:
            winner = "A" if aa > ab else "B"
        elif na != nb:
            winner = "A" if na < nb else "B"
        else:
            winner = "unknown"

    method = str(raw.get("draft_method") or "points").strip().lower()
    if method not in VALID_METHODS:
        method = "points"

    # Sanity-check regulation-end method when clock is 0:00 and not submission/dq
    if _is_zero_clock(clock_end) and method not in ("submission", "dq"):
        if pa != pb:
            method = "points"
        elif aa != ab:
            method = "advantages"
        elif na != nb:
            method = "penalties"
        else:
            method = "referee_decision"
    if (na >= 4 or nb >= 4) and method != "submission":
        method = "dq"

    return {
        "scoreboard_visible": visible,
        "athlete_a_name": a_name,
        "athlete_b_name": b_name,
        "clock_at_end": clock_end,
        "athlete_a_appearance": a_app,
        "athlete_b_appearance": b_app,
        "draft_points_a": pa,
        "draft_adv_a": aa,
        "draft_pen_a": na,
        "draft_points_b": pb,
        "draft_adv_b": ab,
        "draft_pen_b": nb,
        "draft_winner": winner,
        "draft_method": method,
        "ocr_confidence": str(raw.get("ocr_confidence") or "medium").strip().lower(),
        "ocr_notes": str(raw.get("ocr_notes") or "").strip(),
    }


def _run_neon_scoreboard_ocr(
    client: Any,
    card_jpg: Path,
    tight_crop_bytes: bytes,
    meta: dict[str, Any],
    *,
    model_id: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    card_bytes = card_jpg.read_bytes()
    event_name = str(meta.get("event_name") or "").strip()
    uniform = str(meta.get("uniform") or "gi").strip()
    belt = str(meta.get("belt") or "black").strip()
    hint_a = str(meta.get("athlete_a") or "").strip()
    hint_b = str(meta.get("athlete_b") or "").strip()

    prompt = (
        "You are an expert IBJJF broadcast scoreboard OCR reader.\n"
        "Image 1 is a 4-panel verification card showing (1) Opening, (2) End of Bout, (3) Hand Raise, and a bottom scoreboard zoom.\n"
        "Image 2 is the raw high-resolution crop of the End-of-Bout scoreboard strip.\n\n"
        f"Metadata hints (verify strictly against the pixels; scoreboard row order defines A vs B):\n"
        f"- Event: {event_name or 'IBJJF Tournament'}\n"
        f"- Division: {belt} belt {uniform}\n"
        f"- Title athlete hints: {hint_a} vs {hint_b}\n\n"
        "STRICT RULES:\n"
        "1. Set scoreboard_visible=false ONLY if there is NO on-screen digital broadcast scoreboard overlay anywhere in the images.\n"
        "2. Athlete A is ALWAYS the TOP row (stacked bottom-left scoreboard) or LEFT side (horizontal lower-bar scoreboard). "
        "Athlete B is ALWAYS the BOTTOM row or RIGHT side.\n"
        "3. Read exact names printed on the scoreboard into athlete_a_name and athlete_b_name.\n"
        "4. Read the exact match clock shown at End of Bout into clock_at_end (e.g. '0:00', ':00', '2:14').\n"
        "5. Read exact integer values from the scoreboard:\n"
        "   - FloGrappling/IBJJF stacked white/blue box: large black/white digit = points; yellow/gold box = advantages; red box = penalties.\n"
        "   - Horizontal lower bar: large main number = points; yellow/small A = advantages; red/small P = penalties.\n"
        "6. Describe each athlete's gi/rashguard color, belt color, and any green/yellow competition belt or ankle band in athlete_a_appearance and athlete_b_appearance.\n"
        "7. Determine draft_winner ('A' or 'B') from the referee's raised hand in Panels 2/3, scoreboard winner highlight, or IBJJF tiebreaker (points -> advantages -> fewer penalties).\n"
        "8. Determine draft_method: 'submission' if the clock stopped early (not 0:00) with a tap/finish; 'dq' if 4 penalties; otherwise 'points', 'advantages', 'penalties', or 'referee_decision'.\n"
        "Return strict JSON matching the schema."
    )

    items = [
        {"type": "image", "data": base64.b64encode(card_bytes).decode("ascii"), "mime_type": "image/jpeg"},
        {"type": "image", "data": base64.b64encode(tight_crop_bytes).decode("ascii"), "mime_type": "image/jpeg"},
        {"type": "text", "text": prompt},
    ]

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.interactions.create(
                model=model_id,
                input=items,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": OCR_RESPONSE_SCHEMA,
                },
                generation_config={"thinking_level": "medium", "temperature": 0.0},
            )
            txt = extract_interaction_text(resp)
            parsed = parse_json_lenient(txt)
            if isinstance(parsed, dict):
                return _normalize_ocr_draft(parsed, meta)
            raise ValueError(f"Non-dict JSON from OCR: {txt[:200]}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"OCR failed after 3 attempts: {last_err}")


def _gcs_download(gcloud: str, src_uri: str, dst_path: Path) -> None:
    proc = subprocess.run(
        [gcloud, "storage", "cp", src_uri, str(dst_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0 or not dst_path.is_file():
        raise RuntimeError(f"Failed to download {src_uri}: {proc.stderr.strip()[:300]}")


def _gcs_upload(gcloud: str, src_path: Path, dst_uri: str) -> None:
    proc = subprocess.run(
        [gcloud, "storage", "cp", str(src_path), dst_uri],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to upload {dst_uri}: {proc.stderr.strip()[:300]}")


def collect_target_matches(
    v2_dir: Path,
    candidates_path: Path,
    *,
    include_missing_existing: bool = True,
    match_id_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Builds the deduplicated list of matches to process."""
    targets: dict[str, dict[str, Any]] = {}

    # 1. Newly ingested Wave 3 candidates
    if candidates_path.is_file():
        for line in candidates_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            mid = str(row.get("match_id") or "").strip()
            if not mid:
                continue
            row.setdefault("split", "wave3")
            row["origin"] = "wave3_candidates"
            targets[mid] = row

    # 2. Existing broadcast matches missing from BOTH labels.jsonl and ocr_verify_queue.json
    if include_missing_existing:
        matches_path = v2_dir / "matches.jsonl"
        labels_path = v2_dir / "labels.jsonl"
        queue_path = v2_dir / "ocr_verify_queue.json"
        splits_path = v2_dir / "splits.json"

        labeled_ids = {
            json.loads(line)["match_id"]
            for line in labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        } if labels_path.is_file() else set()

        queued_ids = {
            str(it.get("match_id") or "")
            for it in json.loads(queue_path.read_text(encoding="utf-8")).get("items", [])
        } if queue_path.is_file() else set()

        splits_data = json.loads(splits_path.read_text(encoding="utf-8")) if splits_path.is_file() else {}
        cal_ids = set(splits_data.get("calibration_match_ids", []))
        held_ids = set(splits_data.get("heldout_match_ids", []))

        if matches_path.is_file():
            for line in matches_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                mid = str(row.get("match_id") or "").strip()
                if not mid.startswith(("flograppling-", "youtube-colo-")):
                    continue
                if mid in labeled_ids or mid in queued_ids or mid in targets:
                    continue
                ev_name = str(row.get("event_name") or "")
                if COMPILATION_RE.search(ev_name):
                    continue
                row["split"] = "heldout" if mid in held_ids else ("calibration" if mid in cal_ids else "wave3")
                row["origin"] = "existing_missing_broadcast"
                targets[mid] = row

    ordered = [targets[k] for k in sorted(targets)]
    if match_id_filter:
        ordered = [r for r in ordered if r["match_id"] in match_id_filter]
    return ordered


def process_single_match(
    meta: dict[str, Any],
    *,
    client: Any,
    gcloud: str,
    ffmpeg: str,
    ffprobe: str,
    bucket: str,
    model_id: str,
    local_cache_dir: Path,
    skip_upload: bool = False,
) -> dict[str, Any]:
    mid = str(meta["match_id"])
    overlay_preset = str(meta.get("overlay_preset") or "flograppling_lower_bar")
    split_tag = str(meta.get("split") or "wave3")
    raw_uri = str(meta.get("gcs_raw_uri") or f"{bucket.rstrip('/')}/clips/{mid}/raw.mp4")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"w3_ocr_{mid}_"))
    try:
        raw_mp4 = tmp_dir / "raw.mp4"
        _gcs_download(gcloud, raw_uri, raw_mp4)

        dur = _probe_duration(ffprobe, raw_mp4)
        if dur <= 5.0:
            dur = float(meta.get("duration_sec") or meta.get("end_sec") or 0.0)
        if dur <= 5.0:
            raise RuntimeError(f"Invalid video duration ({dur}s) for {mid}")

        open_ts, end_ts, hand_ts, open_img, end_img, hand_img = _locate_key_timestamps(
            ffmpeg,
            raw_mp4,
            dur,
            overlay_preset,
            tmp_dir,
            hint_start_sec=float(meta.get("start_sec") or 0.0),
        )

        card_jpg = tmp_dir / f"{mid}.jpg"
        end_gif = tmp_dir / f"{mid}_end.gif"
        tight_crop_bytes = _build_scoreboard_card(
            mid, split_tag, overlay_preset, open_img, end_img, hand_img, card_jpg
        )
        _build_end_gif(ffmpeg, raw_mp4, end_ts, dur, end_gif, tmp_dir)

        ocr = _run_neon_scoreboard_ocr(client, card_jpg, tight_crop_bytes, meta, model_id=model_id)

        # Cache locally for Annotation Studio preview & upload to GCS
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(card_jpg, local_cache_dir / f"{mid}.jpg")
        shutil.copy2(end_gif, local_cache_dir / f"{mid}_end.gif")

        card_obj = f"ocr_cards/{mid}.jpg"
        gif_obj = f"ocr_cards/{mid}_end.gif"
        if not skip_upload:
            _gcs_upload(gcloud, card_jpg, f"{bucket.rstrip('/')}/{card_obj}")
            _gcs_upload(gcloud, end_gif, f"{bucket.rstrip('/')}/{gif_obj}")

        return {
            "match_id": mid,
            "video_id": str(meta.get("video_id") or ""),
            "url": str(meta.get("url") or ""),
            "source": str(meta.get("source") or ""),
            "origin": str(meta.get("origin") or "wave3_candidates"),
            "event_name": str(meta.get("event_name") or ""),
            "event_group": str(meta.get("event_group") or ""),
            "division": str(meta.get("division") or ""),
            "split": split_tag,
            "uniform": str(meta.get("uniform") or "gi"),
            "belt": str(meta.get("belt") or "black"),
            "overlay_preset": overlay_preset,
            "duration_sec": round(dur, 1),
            "active_bout_start_sec": round(float(meta.get("start_sec") or 0.0), 1),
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
            "gcs_raw_uri": raw_uri,
            "gcs_masked_uri": str(meta.get("gcs_masked_uri") or f"{bucket.rstrip('/')}/clips/{mid}/masked.mp4"),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _write_output(out_path: Path, results_by_id: dict[str, dict[str, Any]], errors_by_id: dict[str, str]) -> None:
    all_items = [results_by_id[k] for k in sorted(results_by_id)]
    visible_items = [it for it in all_items if it.get("scoreboard_visible", True)]
    no_sb_items = [it for it in all_items if not it.get("scoreboard_visible", True)]
    payload = {
        "version": "wave3_ocr_drafts_v1",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "count": len(visible_items),
        "total_processed": len(all_items),
        "skipped_no_scoreboard_count": len(no_sb_items),
        "error_count": len(errors_by_id),
        "items": visible_items,
        "no_scoreboard_items": no_sb_items,
        "errors": errors_by_id,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Wave 3 scoreboard OCR cards, 8s GIFs, and Neon OCR drafts.")
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_V2_DIR / "wave3_candidates.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_V2_DIR / "wave3_ocr_drafts.json")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-missing-existing", action="store_true")
    parser.add_argument("--match-ids", default="", help="Optional comma-separated match IDs to process.")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-process matches already in --out.")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required in .env or environment.")
    client = genai.Client(api_key=api_key)

    gcloud = _find_tool("gcloud")
    ffmpeg = _find_tool("ffmpeg")
    ffprobe = _find_tool("ffprobe")

    match_filter = {m.strip() for m in args.match_ids.split(",") if m.strip()} or None
    targets = collect_target_matches(
        args.v2_dir.resolve(),
        args.candidates.resolve(),
        include_missing_existing=not args.no_missing_existing,
        match_id_filter=match_filter,
    )

    # Load existing results for seamless resume (preserving non-filtered items when --force + --match-ids)
    results_by_id: dict[str, dict[str, Any]] = {}
    errors_by_id: dict[str, str] = {}
    if args.out.is_file():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        for it in list(prev.get("items") or []) + list(prev.get("no_scoreboard_items") or []):
            mid_prev = str(it.get("match_id") or "")
            if not mid_prev:
                continue
            if args.force and (match_filter is None or mid_prev in match_filter):
                continue
            results_by_id[mid_prev] = it

    pending = [t for t in targets if t["match_id"] not in results_by_id]
    print(
        f"Targets: {len(targets)} total ({len(results_by_id)} already cached, {len(pending)} pending) | "
        f"model={args.model} workers={args.workers}"
    )

    if not pending:
        _write_output(args.out, results_by_id, errors_by_id)
        print(f"Nothing pending. Wrote {args.out}")
        return 0

    local_cache_dir = REPO_ROOT / "data" / "runtime" / "encyclopedia" / "ocr_cards"
    done_count = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {
            ex.submit(
                process_single_match,
                meta,
                client=client,
                gcloud=gcloud,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                bucket=args.bucket,
                model_id=args.model,
                local_cache_dir=local_cache_dir,
                skip_upload=args.skip_upload,
            ): meta["match_id"]
            for meta in pending
        }
        for fut in as_completed(fut_map):
            mid = fut_map[fut]
            done_count += 1
            try:
                res = fut.result()
                results_by_id[mid] = res
                sb_tag = "SB" if res["scoreboard_visible"] else "NO_SB"
                print(
                    f"[{done_count}/{len(pending)}] {mid} [{sb_tag}] "
                    f"{res['athlete_a_name']} vs {res['athlete_b_name']} | "
                    f"pts={res['draft_points_a']}-{res['draft_points_b']} "
                    f"adv={res['draft_adv_a']}-{res['draft_adv_b']} "
                    f"pen={res['draft_pen_a']}-{res['draft_pen_b']} "
                    f"clk={res['clock_at_end']} win={res['draft_winner']} ({res['draft_method']})",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                errors_by_id[mid] = str(exc)
                print(f"[{done_count}/{len(pending)}] ERROR {mid}: {exc}", flush=True)
            # Checkpoint after every match so progress is never lost
            _write_output(args.out, results_by_id, errors_by_id)

    visible_n = sum(1 for v in results_by_id.values() if v.get("scoreboard_visible", True))
    no_sb_n = sum(1 for v in results_by_id.values() if not v.get("scoreboard_visible", True))
    print(
        f"Complete! visible_scoreboard={visible_n}, no_scoreboard={no_sb_n}, errors={len(errors_by_id)} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
