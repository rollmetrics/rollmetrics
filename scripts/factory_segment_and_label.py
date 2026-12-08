#!/usr/bin/env python3
"""Track 1 Self-Gating 10x Data Factory: single-pass stream segmentation, masking, and HUD labeling.

For each queued live tournament stream:
1. Downloads 720p MP4 (chunked to <= 90 min windows when needed so local disk stays < 2 GB).
2. Samples the template HUD crop at 0.5 fps and runs native Apple Vision OCR in parallel batches.
3. Detects exact bout [start_sec, end_sec] boundaries via clock-reset transitions
   (5:00/6:00/7:00/8:00/10:00 -> 0:00), interstitial gaps, or Smoothcomp winner banners.
4. Extracts tick-by-tick timestamped score-change events (+2/+3/+4/adv/pen) and final scores.
5. Builds a 4-panel HUD verification card (start + end + winner banner + tight HUD crop) and
   runs gemini-4-neon double-check for athlete names, belt, uniform, final score, and method.
6. Slices raw.mp4, renders 100% zero-pixel leakage-verified masked.mp4 via masking.py +
   assert_frame_leakage_free, uploads raw.mp4 + masked.mp4 + hud_card.jpg to
   gs://rollmetrics-ibjjf-vault/factory_clips/{match_id}/, deletes all local temp files
   immediately, and appends each bout incrementally to segmented_labeled_bouts.jsonl.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
from google import genai
from google.genai import types
from rollmetrics.evals.scoreboard_bench.hud_masks import (
    DEFAULT_MASK_VERSION,
    MASK_VERSIONS,
    leakage_crop_for,
    uncovered_graphics,
    validate_mask_version,
)
from rollmetrics.evals.scoreboard_bench.labeler import _get_macos_vision_ocr_bin
from rollmetrics.evals.scoreboard_bench.masking import (
    _find_binary,
    assert_frame_leakage_free,
    create_masked_video_clip,
    mask_frame_scoreboard,
)
from rollmetrics.evals.scoreboard_bench.schema import (
    OVERLAY_PRESETS,
    NormalizedBox,
    OverlayPreset,
    ScoreboardLeakageError,
)
from rollmetrics.video.global_var_scorer import extract_interaction_text, parse_json_lenient

DEFAULT_STAGING_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "factory_staging"
DEFAULT_QUEUE_PATH = DEFAULT_STAGING_DIR / "stream_queue.jsonl"
DEFAULT_TEMPLATES_PATH = DEFAULT_STAGING_DIR / "hud_templates.json"
DEFAULT_OUTPUT_PATH = DEFAULT_STAGING_DIR / "segmented_labeled_bouts.jsonl"
DEFAULT_SPLITS_PATH = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2" / "splits.json"
DEFAULT_TMP_ROOT = REPO_ROOT / "data" / "runtime" / "factory_tmp"
DEFAULT_GCS_PREFIX = "gs://rollmetrics-ibjjf-vault/factory_clips"
DEFAULT_NEON_MODEL = "gemini-4-neon"
DEFAULT_FALLBACK_MODEL = "gemini-4-hydrogen"

VALID_BELTS = ("white", "blue", "purple", "brown", "black")
VALID_UNIFORMS = ("gi", "nogi")
VALID_AGE_DIVS = ("juvenile", "adult", "master")
VALID_METHODS = ("points", "advantages", "penalties", "submission", "dq", "referee_decision")
REGULATION_STARTS_SEC = (300, 360, 420, 480, 600)

WINNER_BANNER_RE = re.compile(
    r"\b(winner|vencedor|vencedora|won\s+by|by\s+submission|by\s+points|by\s+advantage|"
    r"referee\s+decision|finaliza[cç][aã]o|por\s+pontos|desclassifica[cç][aã]o)\b",
    re.IGNORECASE,
)
CLOCK_RE = re.compile(r"^(\d{1,2})[:.](\d{2})$")

CARD_WIDTH = 1380
CARD_HEIGHT = 500
HEADER_HEIGHT = 28
TOP_PANEL_H = 258
TOP_PANEL_W = CARD_WIDTH // 3
BOTTOM_PANEL_H = CARD_HEIGHT - HEADER_HEIGHT - TOP_PANEL_H

NEON_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scoreboard_visible": {"type": "boolean"},
        "athlete_a_name": {"type": "string"},
        "athlete_b_name": {"type": "string"},
        "athlete_a_appearance": {"type": "string"},
        "athlete_b_appearance": {"type": "string"},
        "belt": {"type": "string", "enum": list(VALID_BELTS)},
        "uniform": {"type": "string", "enum": list(VALID_UNIFORMS)},
        "age_division": {"type": "string", "enum": list(VALID_AGE_DIVS)},
        "division": {"type": "string"},
        "clock_at_end": {"type": "string"},
        "final_points_a": {"type": "integer"},
        "final_adv_a": {"type": "integer"},
        "final_pen_a": {"type": "integer"},
        "final_points_b": {"type": "integer"},
        "final_adv_b": {"type": "integer"},
        "final_pen_b": {"type": "integer"},
        "winner": {"type": "string", "enum": ["A", "B", "draw", "referee_decision", "unknown"]},
        "method": {"type": "string", "enum": list(VALID_METHODS)},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "notes": {"type": "string"},
    },
    "required": [
        "scoreboard_visible",
        "athlete_a_name",
        "athlete_b_name",
        "athlete_a_appearance",
        "athlete_b_appearance",
        "belt",
        "uniform",
        "age_division",
        "division",
        "clock_at_end",
        "final_points_a",
        "final_adv_a",
        "final_pen_a",
        "final_points_b",
        "final_adv_b",
        "final_pen_b",
        "winner",
        "method",
        "confidence",
        "notes",
    ],
}


@dataclass
class HudFrameReading:
    """Single 0.5 fps OCR observation of a HUD crop."""

    t_sec: float
    clock_str: str = ""
    clock_sec: int | None = None
    pts_a: int | None = None
    adv_a: int = 0
    pen_a: int = 0
    pts_b: int | None = None
    adv_b: int = 0
    pen_b: int = 0
    is_winner_banner: bool = False
    has_hud: bool = False
    raw_text: str = ""


@dataclass
class BoutSegment:
    """Detected bout boundaries within a stream."""

    start_sec: float
    end_sec: float
    hud_end_sec: float
    start_clock_sec: int
    end_clock_sec: int
    end_reason: str
    banner_sec: float | None = None

    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 2)


@dataclass
class TimelineExtraction:
    """Tick-by-tick score deltas and final HUD score extracted from Vision OCR."""

    events: list[dict[str, Any]] = field(default_factory=list)
    final_score_a: dict[str, int] = field(
        default_factory=lambda: {"points": 0, "advantages": 0, "penalties": 0}
    )
    final_score_b: dict[str, int] = field(
        default_factory=lambda: {"points": 0, "advantages": 0, "penalties": 0}
    )
    timeline_sum_a: dict[str, int] = field(
        default_factory=lambda: {"points": 0, "advantages": 0, "penalties": 0}
    )
    timeline_sum_b: dict[str, int] = field(
        default_factory=lambda: {"points": 0, "advantages": 0, "penalties": 0}
    )
    timeline_sum_matches_final: bool = True
    valid_score_frames: int = 0
    clock_at_end: str = ""


def _find_tool(name: str) -> str:
    found = _find_binary(name)
    if found:
        return found
    for prefix in (
        Path.home() / "google-cloud-sdk" / "bin",
        Path("/opt/homebrew/share/google-cloud-sdk/bin"),
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        REPO_ROOT / ".venv" / "bin",
    ):
        cand = prefix / name
        if cand.exists():
            return str(cand)
    raise RuntimeError(f"Required binary '{name}' not found on PATH.")


def parse_clock_seconds(text: str) -> int | None:
    """Parses MM:SS or :SS clock strings into total seconds (0..1200)."""
    clean = (text or "").strip().replace(" ", "").replace(";", ":").replace(".", ":")
    if not clean:
        return None
    if clean.startswith(":") and len(clean) == 3 and clean[1:].isdigit():
        sec = int(clean[1:])
        return sec if 0 <= sec < 60 else None
    m = CLOCK_RE.match(clean)
    if not m:
        return None
    mm = int(m.group(1))
    ss = int(m.group(2))
    if 0 <= mm <= 20 and 0 <= ss < 60:
        return mm * 60 + ss
    return None


def format_clock(clock_sec: int | None) -> str:
    if clock_sec is None or clock_sec < 0:
        return ""
    return f"{clock_sec // 60}:{clock_sec % 60:02d}"


def is_ibjjf_legal_points(pts: int) -> bool:
    """IBJJF points are sums of +2, +3, +4: 0 and >= 2 are legal; 1 and negatives are illegal."""
    return pts == 0 or pts >= 2


def is_ibjjf_legal_score(pts: int, adv: int, pen: int) -> bool:
    return is_ibjjf_legal_points(pts) and adv >= 0 and 0 <= pen <= 4


def _coerce_box(raw: Any, fallback: tuple[float, float, float, float]) -> NormalizedBox:
    if isinstance(raw, NormalizedBox):
        return raw
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        x0, y0, x1, y1 = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    elif isinstance(raw, dict):
        x0 = float(raw.get("x0", fallback[0]))
        y0 = float(raw.get("y0", fallback[1]))
        x1 = float(raw.get("x1", fallback[2]))
        y1 = float(raw.get("y1", fallback[3]))
    else:
        x0, y0, x1, y1 = fallback
    x0 = max(0.0, min(0.99, x0))
    y0 = max(0.0, min(0.99, y0))
    x1 = max(x0 + 0.01, min(1.0, x1))
    y1 = max(y0 + 0.01, min(1.0, y1))
    return NormalizedBox(x0=x0, y0=y0, x1=x1, y1=y1)


def _pad_box(box: NormalizedBox, pad_x: float = 0.015, pad_y: float = 0.015) -> NormalizedBox:
    return NormalizedBox(
        x0=max(0.0, round(box.x0 - pad_x, 4)),
        y0=max(0.0, round(box.y0 - pad_y, 4)),
        x1=min(1.0, round(box.x1 + pad_x, 4)),
        y1=min(1.0, round(box.y1 + pad_y, 4)),
    )


def load_hud_templates(templates_path: Path, mask_version: str = DEFAULT_MASK_VERSION) -> dict[str, dict[str, Any]]:
    """Loads hud_templates.json flexibly into a dict keyed by hud_family name.

    `mask_version` picks the blackout boxes: "v1" (default, reproducible) is the padded hud box plus
    `mask_boxes`; "v2" uses the tight `mask_boxes_v2` (score card + clock strip) when a template
    defines them and falls back to v1 otherwise (see rollmetrics.evals.scoreboard_bench.hud_masks).
    """
    mask_version = validate_mask_version(mask_version)
    raw = json.loads(templates_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "templates" in raw and isinstance(raw["templates"], dict):
        items = raw["templates"]
    elif isinstance(raw, dict) and "families" in raw and isinstance(raw["families"], dict):
        items = raw["families"]
    elif isinstance(raw, list):
        items = {
            str(entry.get("hud_family") or entry.get("name") or f"template_{i}"): entry
            for i, entry in enumerate(raw)
            if isinstance(entry, dict)
        }
    elif isinstance(raw, dict):
        items = {k: v for k, v in raw.items() if isinstance(v, dict)}
    else:
        raise ValueError(f"Unsupported hud_templates.json format in {templates_path}")

    normalized: dict[str, dict[str, Any]] = {}
    for family, cfg in items.items():
        hud_raw = (
            cfg.get("hud_box")
            or cfg.get("hud_bbox")
            or cfg.get("scoreboard_crop")
            or cfg.get("scoreboard_box")
            or cfg.get("bbox")
        )
        hud_box = _coerce_box(hud_raw, (0.0, 0.78, 1.0, 1.0))
        clock_raw = cfg.get("clock_box") or cfg.get("clock_crop") or cfg.get("clock_bbox")
        clock_box = _coerce_box(clock_raw, (hud_box.x0, hud_box.y0, hud_box.x1, hud_box.y1))

        raw_masks = cfg.get("mask_boxes") or cfg.get("extra_mask_boxes") or []
        mask_boxes: list[NormalizedBox] = [_pad_box(hud_box, pad_x=0.015, pad_y=0.015)]
        if isinstance(raw_masks, list):
            for mb in raw_masks:
                mask_boxes.append(_coerce_box(mb, (hud_box.x0, hud_box.y0, hud_box.x1, hud_box.y1)))
        effective_version = "v1"
        leak_crop = hud_box
        if mask_version != "v1" and isinstance(cfg.get(f"mask_boxes_{mask_version}"), list):
            mask_boxes = [_coerce_box(mb, (hud_box.x0, hud_box.y0, hud_box.x1, hud_box.y1))
                          for mb in cfg[f"mask_boxes_{mask_version}"]]
            effective_version = mask_version
            leak_crop = leakage_crop_for(cfg, mask_version)
            missing = uncovered_graphics(cfg, mask_version)
            if missing:
                raise ValueError(f"Template '{family}' mask {mask_version} leaves HUD graphics uncovered: {missing}")

        raw_layout = str(cfg.get("layout") or "").strip().lower()
        if raw_layout in ("top_split_ibjjf", "top_split_cbjj", "bottom_bar_smoothcomp", "stacked", "horizontal"):
            layout = raw_layout
        else:
            hud_w = hud_box.x1 - hud_box.x0
            hud_h = hud_box.y1 - hud_box.y0
            layout = "horizontal" if hud_w >= 0.55 and hud_h <= 0.25 else "stacked"

        normalized[family] = {
            "hud_family": family,
            "hud_box": hud_box,
            "clock_box": clock_box,
            "mask_boxes": mask_boxes,
            "mask_version": effective_version,
            "leakage_crop": leak_crop,
            "layout": layout,
            "raw_config": cfg,
        }
    return normalized


def register_template_preset(template_name: str, template_cfg: dict[str, Any]) -> OverlayPreset:
    """Registers a template's HUD crop and blackout mask boxes into OVERLAY_PRESETS."""
    hud_box: NormalizedBox = template_cfg["hud_box"]
    mask_boxes: list[NormalizedBox] = list(template_cfg["mask_boxes"])
    version = str(template_cfg.get("mask_version") or DEFAULT_MASK_VERSION)
    preset = OverlayPreset(
        name=template_name,
        scoreboard_crop=template_cfg.get("leakage_crop") or hud_box,
        mask_boxes=mask_boxes,
        description=f"Data factory HUD template '{template_name}' (mask {version})",
    )
    OVERLAY_PRESETS[template_name] = preset
    OVERLAY_PRESETS[f"{template_name}@{version}"] = preset
    return preset


def parse_hud_ocr_tokens(
    tokens: list[dict[str, Any]],
    t_sec: float,
    template_cfg: dict[str, Any] | None = None,
) -> HudFrameReading:
    """Maps Apple Vision OCR tokens (bottom-left origin x,y in [0,1]) to a HudFrameReading."""
    reading = HudFrameReading(t_sec=round(t_sec, 2))
    if not tokens:
        return reading

    raw_texts = [str(tok.get("text", "")).strip() for tok in tokens if str(tok.get("text", "")).strip()]
    joined = " | ".join(raw_texts)
    reading.raw_text = joined[:240]
    if WINNER_BANNER_RE.search(joined):
        reading.is_winner_banner = True

    layout = (template_cfg or {}).get("layout", "stacked")

    clock_tok: dict[str, Any] | None = None
    for tok in tokens:
        txt = str(tok.get("text", "")).strip()
        csec = parse_clock_seconds(txt)
        if csec is not None:
            clock_tok = tok
            reading.clock_sec = csec
            reading.clock_str = format_clock(csec)
            reading.has_hud = True
            break

    # Collect standalone small integer tokens (points 0..40, adv 0..15, pen 0..4)
    num_tokens: list[tuple[int, float, float, float]] = []
    for tok in tokens:
        if tok is clock_tok:
            continue
        txt = str(tok.get("text", "")).strip()
        if not txt.isdigit() or len(txt) > 2:
            continue
        val = int(txt)
        if val > 40:
            continue
        x = float(tok.get("x", 0.0)) + 0.5 * float(tok.get("w", 0.0))
        y = float(tok.get("y", 0.0)) + 0.5 * float(tok.get("h", 0.0))
        h = float(tok.get("h", 0.0))
        num_tokens.append((val, x, y, h))

    if len(num_tokens) >= 2:
        reading.has_hud = True
        if layout in ("top_split_ibjjf", "top_split_cbjj"):
            # IBJJF / CBJJ top-left stacked card: x < 0.45, columns left-to-right = (pts, adv, pen)
            card_nums = [n for n in num_tokens if n[1] < 0.45]
            if len(card_nums) >= 2:
                top_nums = sorted([n for n in card_nums if n[2] >= 0.45], key=lambda n: n[1])
                bot_nums = sorted([n for n in card_nums if n[2] < 0.45], key=lambda n: n[1])
                _assign_ibjjf_row_scores(reading, "A", top_nums)
                _assign_ibjjf_row_scores(reading, "B", bot_nums)
        elif layout == "bottom_bar_smoothcomp":
            # Smoothcomp bottom bar: ignore division footer (y < 0.25); A on left, B on right
            bar_nums = [n for n in num_tokens if n[2] >= 0.25]
            left_nums = sorted([n for n in bar_nums if 0.28 <= n[1] <= 0.44], key=lambda n: n[1])
            right_nums = sorted([n for n in bar_nums if 0.58 <= n[1] <= 0.74], key=lambda n: n[1])
            _assign_smoothcomp_side_scores(reading, "A", left_nums)
            _assign_smoothcomp_side_scores(reading, "B", right_nums)
        elif layout == "horizontal":
            left_nums = sorted([n for n in num_tokens if n[1] < 0.5], key=lambda n: n[1])
            right_nums = sorted([n for n in num_tokens if n[1] >= 0.5], key=lambda n: n[1])
            _assign_side_scores(reading, "A", left_nums, largest_is_points=True)
            _assign_side_scores(reading, "B", right_nums, largest_is_points=True)
        else:
            # Generic stacked layout: Vision y=1 is top (Athlete A), y=0 is bottom (Athlete B)
            ys = [n[2] for n in num_tokens]
            y_mid = 0.5 * (min(ys) + max(ys)) if (max(ys) - min(ys)) > 0.12 else 0.5
            top_nums = sorted([n for n in num_tokens if n[2] >= y_mid], key=lambda n: n[1])
            bot_nums = sorted([n for n in num_tokens if n[2] < y_mid], key=lambda n: n[1])
            _assign_side_scores(reading, "A", top_nums, largest_is_points=True)
            _assign_side_scores(reading, "B", bot_nums, largest_is_points=True)

    return reading


def _assign_ibjjf_row_scores(
    reading: HudFrameReading,
    side: str,
    nums: list[tuple[int, float, float, float]],
) -> None:
    """Assigns IBJJF/CBJJ row digits strictly left-to-right: (points, advantages, penalties)."""
    if not nums:
        return
    pts = nums[0][0]
    adv = nums[1][0] if len(nums) >= 2 else 0
    pen = min(4, nums[2][0]) if len(nums) >= 3 else 0
    if side == "A":
        reading.pts_a, reading.adv_a, reading.pen_a = pts, adv, pen
    else:
        reading.pts_b, reading.adv_b, reading.pen_b = pts, adv, pen


def _assign_smoothcomp_side_scores(
    reading: HudFrameReading,
    side: str,
    nums: list[tuple[int, float, float, float]],
) -> None:
    """Assigns Smoothcomp side digits: tallest glyph is points; smaller upper=adv, lower=pen."""
    if not nums:
        return
    pts_idx = max(range(len(nums)), key=lambda i: (round(nums[i][3], 2), nums[i][1] if side == "A" else -nums[i][1]))
    pts = nums[pts_idx][0]
    others = [nums[i] for i in range(len(nums)) if i != pts_idx]
    adv = 0
    pen = 0
    for val, _x, y, _h in others:
        if y >= 0.48:
            adv = val
        else:
            pen = min(4, val)
    if side == "A":
        reading.pts_a, reading.adv_a, reading.pen_a = pts, adv, pen
    else:
        reading.pts_b, reading.adv_b, reading.pen_b = pts, adv, pen


def _assign_side_scores(
    reading: HudFrameReading,
    side: str,
    nums: list[tuple[int, float, float, float]],
    *,
    largest_is_points: bool = True,
) -> None:
    """Assigns (pts, adv, pen) for one athlete from spatially sorted integer tokens."""
    if not nums:
        return
    # Identify the primary points digit: tallest glyph if clearly taller, else rightmost/primary
    if largest_is_points and len(nums) >= 2:
        pts_idx = max(range(len(nums)), key=lambda i: (round(nums[i][3], 2), i))
    else:
        pts_idx = len(nums) - 1

    pts = nums[pts_idx][0]
    others = [nums[i] for i in range(len(nums)) if i != pts_idx]
    adv = 0
    pen = 0
    if len(others) == 1:
        adv = others[0][0]
    elif len(others) >= 2:
        # In stacked HUDs, adv is usually above pen (higher y); in horizontal, adv is left of pen
        if abs(others[0][2] - others[1][2]) > 0.08:
            others_sorted = sorted(others[:2], key=lambda n: -n[2])
        else:
            others_sorted = sorted(others[:2], key=lambda n: n[1])
        adv = others_sorted[0][0]
        pen = min(4, others_sorted[1][0])

    if side == "A":
        reading.pts_a = pts
        reading.adv_a = adv
        reading.pen_a = pen
    else:
        reading.pts_b = pts
        reading.adv_b = adv
        reading.pen_b = pen


def _is_near_regulation_start(clock_sec: int) -> bool:
    return any((reg - 12) <= clock_sec <= (reg + 2) for reg in REGULATION_STARTS_SEC)


def segment_bouts_from_readings(
    readings: list[HudFrameReading],
    *,
    min_duration_sec: float = 60.0,
    max_duration_sec: float = 700.0,
    interstitial_gap_sec: float = 12.0,
) -> list[BoutSegment]:
    """Segments a stream into clean [start_sec, end_sec] bouts from HUD clock/banner readings."""
    if not readings:
        return []

    ordered = sorted(readings, key=lambda r: r.t_sec)
    segments: list[BoutSegment] = []

    active_start: float | None = None
    active_start_clock: int = 0
    last_clock_t: float | None = None
    last_clock_val: int | None = None
    min_clock_seen: int | None = None
    max_clock_seen: int | None = None
    last_countdown_t: float | None = None
    zero_clock_t: float | None = None
    banner_t: float | None = None

    def _close_bout(end_t: float, hud_end_t: float, reason: str) -> None:
        nonlocal active_start, active_start_clock, last_clock_t, last_clock_val
        nonlocal min_clock_seen, max_clock_seen, last_countdown_t, zero_clock_t, banner_t
        if active_start is None:
            return
        dur = end_t - active_start
        clock_moved = (
            (max_clock_seen - min_clock_seen)
            if (max_clock_seen is not None and min_clock_seen is not None)
            else 0
        )
        if min_duration_sec <= dur <= max_duration_sec and clock_moved >= 20:
            segments.append(
                BoutSegment(
                    start_sec=round(active_start, 2),
                    end_sec=round(end_t, 2),
                    hud_end_sec=round(hud_end_t, 2),
                    start_clock_sec=active_start_clock,
                    end_clock_sec=last_clock_val if last_clock_val is not None else 0,
                    end_reason=reason,
                    banner_sec=round(banner_t, 2) if banner_t is not None else None,
                )
            )
        active_start = None
        active_start_clock = 0
        last_clock_t = None
        last_clock_val = None
        min_clock_seen = None
        max_clock_seen = None
        last_countdown_t = None
        zero_clock_t = None
        banner_t = None

    for r in ordered:
        # 1. Winner banner ends an active bout
        if r.is_winner_banner and active_start is not None:
            banner_t = r.t_sec
            hud_end = last_clock_t if last_clock_t is not None else r.t_sec
            _close_bout(end_t=r.t_sec + 2.0, hud_end_t=hud_end, reason="winner_banner")
            continue

        # 2. Missing clock / interstitial card
        if r.clock_sec is None:
            if (
                active_start is not None
                and last_clock_t is not None
                and (r.t_sec - last_clock_t) >= interstitial_gap_sec
            ):
                _close_bout(
                    end_t=min(last_clock_t + 6.0, r.t_sec),
                    hud_end_t=last_clock_t,
                    reason="interstitial_gap",
                )
            continue

        csec = r.clock_sec

        # 3. If no bout is active, start one when a valid running clock appears
        if active_start is None:
            if csec >= 60:
                active_start = r.t_sec
                active_start_clock = csec
                last_clock_t = r.t_sec
                last_clock_val = csec
                min_clock_seen = csec
                max_clock_seen = csec
                last_countdown_t = r.t_sec
            continue

        # 4. Detect sharp upward clock reset (new bout starting!)
        if last_clock_val is not None and (csec - last_clock_val) >= 90 and _is_near_regulation_start(csec):
            hud_end = last_clock_t if last_clock_t is not None else max(active_start, r.t_sec - 2.0)
            end_t = min(hud_end + 4.0, max(active_start, r.t_sec - 2.0))
            _close_bout(end_t=end_t, hud_end_t=hud_end, reason="clock_reset")
            # Immediately start the new bout at this reset
            active_start = r.t_sec
            active_start_clock = csec
            last_clock_t = r.t_sec
            last_clock_val = csec
            min_clock_seen = csec
            max_clock_seen = csec
            last_countdown_t = r.t_sec
            continue

        # 5. Update active bout clock tracking
        if last_clock_val is not None and csec < last_clock_val:
            last_countdown_t = r.t_sec
        elif (
            last_clock_val is not None
            and csec == last_clock_val
            and csec > 0
            and last_countdown_t is not None
            and (r.t_sec - active_start) >= min_duration_sec
            and (r.t_sec - last_countdown_t) >= 35.0
            and (max_clock_seen or 0) - csec >= 25
        ):
            # Clock froze mid-bout for >= 35s (submission / early stoppage)
            _close_bout(
                end_t=min(last_countdown_t + 8.0, r.t_sec),
                hud_end_t=last_countdown_t,
                reason="clock_frozen_stoppage",
            )
            continue

        last_clock_t = r.t_sec
        last_clock_val = csec
        min_clock_seen = csec if min_clock_seen is None else min(min_clock_seen, csec)
        max_clock_seen = csec if max_clock_seen is None else max(max_clock_seen, csec)

        # 6. Clock hit 0:00 -> close bout after short hand-raise window
        if csec == 0:
            if zero_clock_t is None:
                zero_clock_t = r.t_sec
            elif (r.t_sec - zero_clock_t) >= 6.0:
                _close_bout(end_t=zero_clock_t + 6.0, hud_end_t=zero_clock_t, reason="clock_zero")
                continue

        # 7. Hard safety cap if bout exceeds max_duration_sec
        if (r.t_sec - active_start) > max_duration_sec:
            _close_bout(
                end_t=active_start + max_duration_sec,
                hud_end_t=r.t_sec,
                reason="max_duration_cap",
            )

    # Flush trailing bout at end of stream
    if active_start is not None and last_clock_t is not None:
        _close_bout(
            end_t=zero_clock_t + 4.0 if zero_clock_t is not None else last_clock_t + 2.0,
            hud_end_t=zero_clock_t if zero_clock_t is not None else last_clock_t,
            reason="stream_eof",
        )

    # Merge consecutive segments where the clock paused and continued downward (no upward reset)
    merged: list[BoutSegment] = []
    for seg in segments:
        if (
            merged
            and merged[-1].end_reason not in ("clock_zero", "winner_banner", "clock_reset")
            and (seg.start_sec - merged[-1].end_sec) <= 45.0
            and seg.start_clock_sec <= merged[-1].end_clock_sec + 4
            and (seg.end_sec - merged[-1].start_sec) <= max_duration_sec
        ):
            prev = merged[-1]
            merged[-1] = BoutSegment(
                start_sec=prev.start_sec,
                end_sec=seg.end_sec,
                hud_end_sec=seg.hud_end_sec,
                start_clock_sec=prev.start_clock_sec,
                end_clock_sec=seg.end_clock_sec,
                end_reason=seg.end_reason,
                banner_sec=seg.banner_sec,
            )
        else:
            merged.append(seg)

    return merged


def extract_score_timeline(
    readings: list[HudFrameReading],
    start_sec: float,
    end_sec: float,
    *,
    min_persist_frames: int = 2,
) -> TimelineExtraction:
    """Extracts smoothed, IBJJF-legal tick-by-tick score delta events within [start_sec, end_sec]."""
    in_window = [
        r
        for r in sorted(readings, key=lambda x: x.t_sec)
        if start_sec <= r.t_sec <= end_sec and not r.is_winner_banner
    ]

    result = TimelineExtraction()
    if not in_window:
        return result

    for r in reversed(in_window):
        if r.clock_str:
            result.clock_at_end = r.clock_str
            break

    # Filter to frames with IBJJF-legal integer score readings for both athletes
    valid_states: list[tuple[HudFrameReading, tuple[int, int, int, int, int, int]]] = []
    for r in in_window:
        if r.pts_a is None or r.pts_b is None:
            continue
        if not is_ibjjf_legal_score(r.pts_a, r.adv_a, r.pen_a):
            continue
        if not is_ibjjf_legal_score(r.pts_b, r.adv_b, r.pen_b):
            continue
        state = (r.pts_a, r.adv_a, r.pen_a, r.pts_b, r.adv_b, r.pen_b)
        valid_states.append((r, state))

    result.valid_score_frames = len(valid_states)
    if not valid_states:
        return result

    cur = (0, 0, 0, 0, 0, 0)
    pending_state: tuple[int, int, int, int, int, int] | None = None
    pending_count = 0
    pending_first_r: HudFrameReading | None = None

    def _emit_transition(
        prev_s: tuple[int, int, int, int, int, int],
        new_s: tuple[int, int, int, int, int, int],
        first_r: HudFrameReading,
    ) -> None:
        d_pa = new_s[0] - prev_s[0]
        d_aa = new_s[1] - prev_s[1]
        d_na = new_s[2] - prev_s[2]
        d_pb = new_s[3] - prev_s[3]
        d_ab = new_s[4] - prev_s[4]
        d_nb = new_s[5] - prev_s[5]

        elapsed = round(max(0.0, first_r.t_sec - start_sec), 2)
        score_after = {
            "pts_a": new_s[0],
            "adv_a": new_s[1],
            "pen_a": new_s[2],
            "pts_b": new_s[3],
            "adv_b": new_s[4],
            "pen_b": new_s[5],
        }
        if d_pa != 0 or d_aa != 0 or d_na != 0:
            result.events.append(
                {
                    "match_elapsed_sec": elapsed,
                    "video_sec": round(first_r.t_sec, 2),
                    "match_clock_str": first_r.clock_str,
                    "athlete": "A",
                    "side": "A",
                    "pts_delta": d_pa,
                    "point_delta": d_pa,
                    "adv_delta": d_aa,
                    "pen_delta": d_na,
                    "score_after": score_after,
                }
            )
        if d_pb != 0 or d_ab != 0 or d_nb != 0:
            result.events.append(
                {
                    "match_elapsed_sec": elapsed,
                    "video_sec": round(first_r.t_sec, 2),
                    "match_clock_str": first_r.clock_str,
                    "athlete": "B",
                    "side": "B",
                    "pts_delta": d_pb,
                    "point_delta": d_pb,
                    "adv_delta": d_ab,
                    "pen_delta": d_nb,
                    "score_after": score_after,
                }
            )

    for idx, (r, state) in enumerate(valid_states):
        # Monotonic non-decreasing filter eliminates mid-bout Apple Vision OCR digit-drop flicker
        # (e.g. +10, -10, +10) and enforces IBJJF-legal positive point increments (>= +2).
        pa, aa, na, pb, ab, nb = state
        c_pa, c_aa, c_na, c_pb, c_ab, c_nb = cur
        if pa < c_pa or pb < c_pb or aa < c_aa or ab < c_ab or na < c_na or nb < c_nb:
            continue
        if (pa - c_pa == 1) or (pb - c_pb == 1):
            continue

        if state == cur:
            pending_state = None
            pending_count = 0
            pending_first_r = None
            continue
        if state == pending_state:
            pending_count += 1
        else:
            pending_state = state
            pending_count = 1
            pending_first_r = r

        is_last = idx == len(valid_states) - 1
        if pending_count >= min_persist_frames or (is_last and pending_count >= 1 and len(valid_states) <= 2):
            assert pending_first_r is not None
            _emit_transition(cur, state, pending_first_r)
            cur = state
            pending_state = None
            pending_count = 0
            pending_first_r = None

    result.final_score_a = {"points": cur[0], "advantages": cur[1], "penalties": cur[2]}
    result.final_score_b = {"points": cur[3], "advantages": cur[4], "penalties": cur[5]}

    sum_a = {"points": 0, "advantages": 0, "penalties": 0}
    sum_b = {"points": 0, "advantages": 0, "penalties": 0}
    for ev in result.events:
        target = sum_a if ev["athlete"] == "A" else sum_b
        target["points"] += int(ev["pts_delta"])
        target["advantages"] += int(ev["adv_delta"])
        target["penalties"] += int(ev["pen_delta"])

    result.timeline_sum_a = sum_a
    result.timeline_sum_b = sum_b
    result.timeline_sum_matches_final = (sum_a == result.final_score_a and sum_b == result.final_score_b)
    return result


def reconcile_bout_label(
    timeline: TimelineExtraction,
    neon_check: dict[str, Any],
    segment: BoutSegment,
) -> dict[str, Any] | None:
    """Reconciles Vision tick-by-tick HUD timeline with gemini-4-neon verification."""
    if not bool(neon_check.get("scoreboard_visible", True)):
        return None

    n_pa = int(neon_check.get("final_points_a", 0))
    n_aa = int(neon_check.get("final_adv_a", 0))
    n_na = int(neon_check.get("final_pen_a", 0))
    n_pb = int(neon_check.get("final_points_b", 0))
    n_ab = int(neon_check.get("final_adv_b", 0))
    n_nb = int(neon_check.get("final_pen_b", 0))

    if not is_ibjjf_legal_score(n_pa, n_aa, n_na) or not is_ibjjf_legal_score(n_pb, n_ab, n_nb):
        return None

    neon_a = {"points": n_pa, "advantages": n_aa, "penalties": n_na}
    neon_b = {"points": n_pb, "advantages": n_ab, "penalties": n_nb}

    vision_agreed = (
        timeline.valid_score_frames > 0
        and timeline.final_score_a == neon_a
        and timeline.final_score_b == neon_b
    )

    final_a = neon_a
    final_b = neon_b
    points_timeline_agreed = (
        timeline.valid_score_frames > 0
        and timeline.timeline_sum_a["points"] == final_a["points"]
        and timeline.timeline_sum_b["points"] == final_b["points"]
    )
    if not points_timeline_agreed:
        return None

    timeline_matches_final = (
        timeline.timeline_sum_a["points"] == final_a["points"]
        and timeline.timeline_sum_b["points"] == final_b["points"]
    )

    clock_end = str(neon_check.get("clock_at_end") or timeline.clock_at_end or format_clock(segment.end_clock_sec)).strip()
    winner = str(neon_check.get("winner") or "unknown").strip()
    if winner not in ("A", "B", "draw", "referee_decision"):
        if final_a["points"] != final_b["points"]:
            winner = "A" if final_a["points"] > final_b["points"] else "B"
        elif final_a["advantages"] != final_b["advantages"]:
            winner = "A" if final_a["advantages"] > final_b["advantages"] else "B"
        elif final_a["penalties"] != final_b["penalties"]:
            winner = "A" if final_a["penalties"] < final_b["penalties"] else "B"
        else:
            winner = "referee_decision"

    method = str(neon_check.get("method") or "points").strip().lower()
    if method not in VALID_METHODS:
        method = "points"
    if (final_a["penalties"] >= 4 or final_b["penalties"] >= 4) and method != "submission":
        method = "dq"
    elif method not in ("submission", "dq"):
        if final_a["points"] != final_b["points"]:
            method = "points"
            winner = "A" if final_a["points"] > final_b["points"] else "B"
        elif final_a["advantages"] != final_b["advantages"]:
            method = "advantages"
            winner = "A" if final_a["advantages"] > final_b["advantages"] else "B"
        elif final_a["penalties"] != final_b["penalties"]:
            method = "penalties"
            winner = "A" if final_a["penalties"] < final_b["penalties"] else "B"
        else:
            method = "referee_decision"

    belt = str(neon_check.get("belt") or "black").strip().lower()
    if belt not in VALID_BELTS:
        belt = "black"
    uniform = str(neon_check.get("uniform") or "gi").strip().lower()
    if uniform not in VALID_UNIFORMS:
        uniform = "gi"
    age_div = str(neon_check.get("age_division") or "adult").strip().lower()
    if age_div not in VALID_AGE_DIVS:
        age_div = "adult"

    return {
        "athlete_a": str(neon_check.get("athlete_a_name") or "Athlete A").strip() or "Athlete A",
        "athlete_b": str(neon_check.get("athlete_b_name") or "Athlete B").strip() or "Athlete B",
        "athlete_a_appearance": str(neon_check.get("athlete_a_appearance") or "Athlete A").strip(),
        "athlete_b_appearance": str(neon_check.get("athlete_b_appearance") or "Athlete B").strip(),
        "belt": belt,
        "uniform": uniform,
        "age_division": age_div,
        "division": str(neon_check.get("division") or f"{belt} {uniform}").strip(),
        "clock_at_end": clock_end,
        "final_score_a": final_a,
        "final_score_b": final_b,
        "winner": winner,
        "method": method,
        "events": timeline.events,
        "timeline_sum_a": timeline.timeline_sum_a,
        "timeline_sum_b": timeline.timeline_sum_b,
        "timeline_sum_matches_final": timeline_matches_final,
        "hud_ocr_agreed": vision_agreed,
        "ocr_confidence": str(neon_check.get("confidence") or "medium").strip().lower(),
        "ocr_notes": str(neon_check.get("notes") or "").strip(),
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_hud_composite_card(
    match_id: str,
    hud_family: str,
    hud_box: NormalizedBox,
    open_img: Image.Image,
    end_img: Image.Image,
    banner_img: Image.Image,
    out_jpg: Path,
) -> bytes:
    """Renders a 1380x500 4-panel verification card and returns tight HUD crop JPEG bytes."""
    canvas = Image.new("RGB", (CARD_WIDTH, CARD_HEIGHT), (11, 14, 19))
    draw = ImageDraw.Draw(canvas)
    font_hdr = _load_font(14, bold=True)
    font_lbl = _load_font(12, bold=True)

    draw.text(
        (10, 6),
        f"{match_id} [{hud_family}] | START / END / WINNER BANNER + TIGHT HUD CROP",
        fill=(248, 250, 252),
        font=font_hdr,
    )

    panels = [
        ("1. Bout Start", open_img),
        ("2. End of Bout", end_img),
        ("3. Hand Raise / Banner", banner_img),
    ]
    for idx, (label, img) in enumerate(panels):
        x0 = idx * TOP_PANEL_W
        resized = img.convert("RGB").resize((TOP_PANEL_W, TOP_PANEL_H), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, HEADER_HEIGHT))
        draw.rectangle((x0 + 6, HEADER_HEIGHT + 6, x0 + 210, HEADER_HEIGHT + 28), fill=(11, 14, 19))
        draw.text((x0 + 12, HEADER_HEIGHT + 10), label, fill=(248, 250, 252), font=font_lbl)

    w, h = end_img.size
    px0, py0, px1, py1 = hud_box.to_pixel_rect(w, h)
    hud_crop = end_img.convert("RGB").crop((px0, py0, px1, py1))
    hud_zoom = hud_crop.resize((CARD_WIDTH, BOTTOM_PANEL_H), Image.Resampling.LANCZOS)
    canvas.paste(hud_zoom, (0, HEADER_HEIGHT + TOP_PANEL_H))
    draw.rectangle(
        (6, HEADER_HEIGHT + TOP_PANEL_H + 6, 300, HEADER_HEIGHT + TOP_PANEL_H + 28),
        fill=(11, 14, 19),
    )
    draw.text(
        (12, HEADER_HEIGHT + TOP_PANEL_H + 10),
        "TIGHT HUD CROP (End of Bout)",
        fill=(245, 158, 11),
        font=font_lbl,
    )

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format="JPEG", quality=88, optimize=True)

    buf = io.BytesIO()
    hud_crop.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _extract_frame(ffmpeg_bin: str, video_path: Path, ts_sec: float) -> Image.Image | None:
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
            "-q:v",
            "3",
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
    return Image.open(io.BytesIO(proc.stdout)).convert("RGB")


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


def _download_stream_window(
    yt_dlp_bin: str,
    url: str,
    dst_mp4: Path,
    *,
    section_start_sec: float | None = None,
    section_end_sec: float | None = None,
) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    if dst_mp4.is_file() and dst_mp4.stat().st_size > 10_000:
        return
    cmd = [
        yt_dlp_bin,
        "-f",
        (
            "bestvideo[height<=720][vcodec^=avc1][filesize<1800M][ext=mp4]/"
            "bestvideo[height<=480][vcodec^=avc1][ext=mp4]/"
            "bestvideo[height<=720][filesize<1800M][ext=mp4]/"
            "bestvideo[height<=480][ext=mp4]/"
            "best[height<=720][ext=mp4]/best[height<=720]/best"
        ),
        "--no-playlist",
        "--no-part",
        "--concurrent-fragments",
        "8",
        "--socket-timeout",
        "30",
        "--retries",
        "3",
        "--quiet",
        "--no-warnings",
    ]
    if section_start_sec is not None and section_end_sec is not None:
        s_str = str(dt.timedelta(seconds=int(section_start_sec)))
        e_str = str(dt.timedelta(seconds=int(section_end_sec)))
        cmd.extend(["--download-sections", f"*{s_str}-{e_str}"])
    cmd.extend(["-o", str(dst_mp4), url])
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1800)
    if not dst_mp4.is_file() or dst_mp4.stat().st_size < 10_000:
        raise RuntimeError(f"Downloaded stream missing or empty: {dst_mp4}")


def _extract_hud_crops_at_fps(
    ffmpeg_bin: str,
    video_path: Path,
    hud_box: NormalizedBox,
    crops_dir: Path,
    fps: float = 0.5,
) -> list[tuple[float, Path]]:
    """Samples HUD crops across the stream at `fps` via a single ffmpeg pass."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    cw = hud_box.x1 - hud_box.x0
    ch = hud_box.y1 - hud_box.y0
    vf = (
        f"fps={fps:.4f},"
        f"crop=w='trunc(iw*{cw:.4f}/2)*2':h='trunc(ih*{ch:.4f}/2)*2':"
        f"x='trunc(iw*{hud_box.x0:.4f}/2)*2':y='trunc(ih*{hud_box.y0:.4f}/2)*2'"
    )
    pattern = crops_dir / "hud_%06d.jpg"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-q:v",
            "3",
            str(pattern),
        ],
        check=True,
        capture_output=True,
        timeout=600,
    )
    files = sorted(crops_dir.glob("hud_*.jpg"))
    dt_step = 1.0 / fps
    return [(round(idx * dt_step, 2), p) for idx, p in enumerate(files)]


def _run_vision_ocr_batch(
    vision_bin: Path,
    batch: list[tuple[float, Path]],
    template_cfg: dict[str, Any],
) -> list[HudFrameReading]:
    if not batch:
        return []
    paths = [str(p) for _, p in batch]
    proc = subprocess.run(
        [str(vision_bin), *paths],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    parsed = json.loads(proc.stdout or "[]")
    by_path = {str(item.get("path", "")): item.get("tokens", []) for item in parsed if isinstance(item, dict)}
    out: list[HudFrameReading] = []
    for t_sec, p in batch:
        toks = by_path.get(str(p), [])
        out.append(parse_hud_ocr_tokens(toks, t_sec=t_sec, template_cfg=template_cfg))
    return out


def run_vision_ocr_over_crops(
    crops: list[tuple[float, Path]],
    template_cfg: dict[str, Any],
    *,
    batch_size: int = 64,
    workers: int = 4,
) -> list[HudFrameReading]:
    """Runs native Apple Vision OCR in parallel batches over extracted HUD crops."""
    vision_bin = _get_macos_vision_ocr_bin()
    if not vision_bin:
        raise RuntimeError("Native Apple Vision OCR binary is unavailable on this platform.")
    batches = [crops[i : i + batch_size] for i in range(0, len(crops), batch_size)]
    readings: list[HudFrameReading] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_run_vision_ocr_batch, vision_bin, b, template_cfg) for b in batches]
        for fut in as_completed(futs):
            readings.extend(fut.result())
    readings.sort(key=lambda r: r.t_sec)
    return readings


def run_neon_double_check(
    client: Any,
    card_jpg: Path,
    tight_hud_bytes: bytes,
    stream_meta: dict[str, Any],
    timeline: TimelineExtraction,
    *,
    model_id: str = DEFAULT_NEON_MODEL,
    fallback_model_id: str = DEFAULT_FALLBACK_MODEL,
) -> dict[str, Any]:
    """Runs gemini-4-neon (with automatic gemini-4-hydrogen fallback) structured HUD verification."""
    card_bytes = card_jpg.read_bytes()
    event_name = str(stream_meta.get("event_name") or stream_meta.get("title") or "BJJ Tournament").strip()
    hud_family = str(stream_meta.get("hud_family") or "unknown").strip()
    layout = str(stream_meta.get("layout") or "stacked").strip()

    prompt = (
        "You are an expert BJJ/IBJJF broadcast scoreboard OCR verifier.\n"
        "Image 1 is a 4-panel verification card showing (1) Bout Start, (2) End of Bout, "
        "(3) Hand Raise or Winner Banner, and (bottom) a zoomed End-of-Bout HUD strip.\n"
        "Image 2 is the raw high-resolution crop of the End-of-Bout HUD.\n\n"
        f"Stream context:\n"
        f"- Event / Title: {event_name}\n"
        f"- HUD family: {hud_family} (layout: {layout})\n"
        f"- Automated Vision OCR draft final score: "
        f"A={timeline.final_score_a} vs B={timeline.final_score_b}, clock={timeline.clock_at_end}\n\n"
        "STRICT RULES:\n"
        "1. Set scoreboard_visible=false ONLY if there is NO digital broadcast scoreboard HUD.\n"
        "2. Athlete A is ALWAYS the TOP row (stacked HUD) or LEFT side (horizontal HUD). "
        "Athlete B is ALWAYS the BOTTOM row or RIGHT side.\n"
        "3. Read exact athlete names printed on the HUD. Do not invent names if unreadable.\n"
        "4. Read exact integer final points, advantages, and penalties from the HUD pixels. "
        "Note IBJJF points can NEVER be 1 (only 0, 2, 3, 4, 5, ...).\n"
        "5. Identify belt color (white/blue/purple/brown/black), uniform (gi/nogi), and age_division "
        "(juvenile/adult/master) from the HUD text and athletes' uniforms.\n"
        "6. Determine winner ('A' or 'B') from the winner banner, referee hand raise, or IBJJF tiebreaker.\n"
        "7. Determine method: 'submission' if stopped early by tap/banner, 'dq' if 4 penalties, "
        "else 'points', 'advantages', 'penalties', or 'referee_decision'.\n"
        "Return strict JSON matching the schema."
    )

    contents = [
        types.Part.from_bytes(data=card_bytes, mime_type="image/jpeg"),
        types.Part.from_bytes(data=tight_hud_bytes, mime_type="image/jpeg"),
        prompt,
    ]
    gen_cfg = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=NEON_CHECK_SCHEMA,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
    )

    models_to_try = [model_id]
    if fallback_model_id and fallback_model_id != model_id:
        models_to_try.append(fallback_model_id)

    last_err: Exception | None = None
    for m_id in models_to_try:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=m_id,
                    contents=contents,
                    config=gen_cfg,
                )
                txt = getattr(resp, "text", None) or extract_interaction_text(resp)
                parsed = parse_json_lenient(txt)
                if isinstance(parsed, dict):
                    return parsed
                raise ValueError(f"Non-dict JSON from {m_id}: {str(txt)[:160]}")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt == 0:
                    time.sleep(1.0)
    raise RuntimeError(f"HUD verification failed across {models_to_try}: {last_err}")


def _slice_raw_clip(
    ffmpeg_bin: str,
    src_video: Path,
    start_sec: float,
    end_sec: float,
    dst_mp4: Path,
) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, end_sec - start_sec)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.2f}",
            "-t",
            f"{duration:.2f}",
            "-i",
            str(src_video),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst_mp4),
        ],
        check=True,
        capture_output=True,
        timeout=300,
    )


def _upload_to_gcs(gcloud_bin: str, local_path: Path, gcs_uri: str) -> None:
    subprocess.run(
        [gcloud_bin, "storage", "cp", str(local_path), gcs_uri, "--quiet"],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _slugify(text: str, max_len: int = 28) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug[:max_len] or "bout"


def _load_heldout_video_ids(splits_path: Path) -> set[str]:
    if not splits_path.exists():
        return set()
    try:
        data = json.loads(splits_path.read_text(encoding="utf-8"))
        return {str(v) for v in data.get("heldout_video_ids", []) if v}
    except Exception:  # noqa: BLE001
        return set()


def _load_existing_state(output_path: Path) -> tuple[set[str], dict[str, int], set[str]]:
    existing_ids: set[str] = set()
    family_counts: dict[str, int] = {}
    seen_video_ids: set[str] = set()
    if not output_path.exists():
        return existing_ids, family_counts, seen_video_ids
    for line in output_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid = str(rec.get("match_id") or "")
        if mid:
            existing_ids.add(mid)
        vid = str(rec.get("video_id") or "")
        if vid:
            seen_video_ids.add(vid)
        fam = str(rec.get("hud_family") or rec.get("overlay_preset") or "")
        if fam:
            family_counts[fam] = family_counts.get(fam, 0) + 1
    return existing_ids, family_counts, seen_video_ids


def _append_jsonl_record(output_path: Path, record: dict[str, Any], lock: threading.Lock) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=True) + "\n"
    with lock, output_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def process_stream_window(
    *,
    stream: dict[str, Any],
    template_cfg: dict[str, Any],
    window_idx: int,
    window_start_sec: float | None,
    window_end_sec: float | None,
    client: Any,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    yt_dlp_bin: str,
    gcloud_bin: str | None,
    tmp_root: Path,
    output_path: Path,
    gcs_prefix: str,
    existing_ids: set[str],
    write_lock: threading.Lock,
    fps: float = 0.5,
    ocr_workers: int = 4,
    bout_workers: int = 4,
    verify_model: str = DEFAULT_NEON_MODEL,
    max_bouts: int | None = None,
    upload: bool = True,
) -> list[dict[str, Any]]:
    """Downloads one stream (or chunk window), segments, masks, verifies, uploads, and cleans up."""
    video_id = str(stream.get("video_id") or "").strip()
    url = str(stream.get("url") or f"https://www.youtube.com/watch?v={video_id}").strip()
    hud_family = str(template_cfg["hud_family"])
    hud_box: NormalizedBox = template_cfg["hud_box"]
    register_template_preset(hud_family, template_cfg)

    work_dir = tmp_root / f"{video_id}_w{window_idx}"
    work_dir.mkdir(parents=True, exist_ok=True)
    stream_mp4 = work_dir / "stream.mp4"
    crops_dir = work_dir / "hud_crops"
    offset_sec = float(window_start_sec or 0.0)
    emitted: list[dict[str, Any]] = []

    try:
        t0 = time.monotonic()
        _download_stream_window(
            yt_dlp_bin,
            url,
            stream_mp4,
            section_start_sec=window_start_sec,
            section_end_sec=window_end_sec,
        )
        size_mb = stream_mp4.stat().st_size / (1024 * 1024)
        local_dur = _probe_duration(ffprobe_bin, stream_mp4)
        print(
            f"[DOWNLOADED] {video_id} ({hud_family}): {size_mb:.1f} MB, {local_dur:.0f}s "
            f"in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        t_ocr = time.monotonic()
        crops = _extract_hud_crops_at_fps(ffmpeg_bin, stream_mp4, hud_box, crops_dir, fps=fps)
        readings = run_vision_ocr_over_crops(crops, template_cfg, workers=ocr_workers)
        shutil.rmtree(crops_dir, ignore_errors=True)

        segments = segment_bouts_from_readings(readings)
        print(
            f"[SEGMENTED] {video_id} ({hud_family}): {len(crops)} crops -> {len(segments)} candidate bouts "
            f"in {time.monotonic() - t_ocr:.1f}s",
            flush=True,
        )

        emitted_lock = threading.Lock()
        stop_flag = threading.Event()
        seen_pair_keys: set[tuple[str, str]] = set()
        if output_path.exists():
            for line in output_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    ex = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(ex.get("video_id") or "") == video_id:
                    ea = re.sub(r"[^a-z0-9]+", "", str(ex.get("athlete_a") or "").lower())
                    eb = re.sub(r"[^a-z0-9]+", "", str(ex.get("athlete_b") or "").lower())
                    if ea and eb:
                        seen_pair_keys.add((ea, eb))

        def _process_one_bout(seg_idx: int, seg: BoutSegment) -> dict[str, Any] | None:
            if stop_flag.is_set():
                return None
            abs_start = round(offset_sec + seg.start_sec, 2)
            abs_end = round(offset_sec + seg.end_sec, 2)
            match_id = f"fac_{_slugify(hud_family, 16)}_{video_id}_{int(abs_start):05d}"
            with write_lock:
                if match_id in existing_ids:
                    return None

            bout_dir = work_dir / f"bout_{seg_idx:03d}"
            bout_dir.mkdir(parents=True, exist_ok=True)
            try:
                timeline = extract_score_timeline(readings, seg.start_sec, seg.end_sec)
                open_ts = min(local_dur - 1.0, seg.start_sec + 4.0)
                end_ts = min(local_dur - 1.0, max(seg.start_sec + 5.0, seg.hud_end_sec))
                banner_ts = min(
                    local_dur - 1.0,
                    seg.banner_sec if seg.banner_sec is not None else min(local_dur - 1.0, seg.end_sec + 3.0),
                )

                open_img = _extract_frame(ffmpeg_bin, stream_mp4, open_ts)
                end_img = _extract_frame(ffmpeg_bin, stream_mp4, end_ts)
                banner_img = _extract_frame(ffmpeg_bin, stream_mp4, banner_ts) or end_img
                if open_img is None or end_img is None or banner_img is None:
                    return None

                card_jpg = bout_dir / "hud_card.jpg"
                tight_hud_bytes = build_hud_composite_card(
                    match_id=match_id,
                    hud_family=hud_family,
                    hud_box=hud_box,
                    open_img=open_img,
                    end_img=end_img,
                    banner_img=banner_img,
                    out_jpg=card_jpg,
                )

                if str(verify_model).strip().lower() in ("none", "", "ocr_only"):
                    # $0.00 OCR-only mode: trust the Vision tick-by-tick timeline; reconcile still requires
                    # the timeline point deltas to sum exactly to the final HUD score.
                    neon_check = {
                        "scoreboard_visible": timeline.valid_score_frames > 0,
                        "final_points_a": timeline.final_score_a["points"],
                        "final_adv_a": timeline.final_score_a["advantages"],
                        "final_pen_a": timeline.final_score_a["penalties"],
                        "final_points_b": timeline.final_score_b["points"],
                        "final_adv_b": timeline.final_score_b["advantages"],
                        "final_pen_b": timeline.final_score_b["penalties"],
                        "clock_at_end": timeline.clock_at_end,
                        "confidence": "ocr_only",
                        "notes": "OCR-only label (no VLM verification)",
                    }
                else:
                    neon_check = run_neon_double_check(
                        client,
                        card_jpg,
                        tight_hud_bytes,
                        {**stream, "hud_family": hud_family, "layout": template_cfg["layout"]},
                        timeline,
                        model_id=verify_model,
                    )
                reconciled = reconcile_bout_label(timeline, neon_check, seg)
                if reconciled is None:
                    print(
                        f"[BOUT_SKIP] {match_id}: vision={timeline.timeline_sum_a['points']}-"
                        f"{timeline.timeline_sum_b['points']} vs verify="
                        f"{neon_check.get('final_points_a')}-{neon_check.get('final_points_b')}",
                        flush=True,
                    )
                    return None

                pair_key = (
                    re.sub(r"[^a-z0-9]+", "", reconciled["athlete_a"].lower()),
                    re.sub(r"[^a-z0-9]+", "", reconciled["athlete_b"].lower()),
                )
                if pair_key[0] and pair_key[1] and pair_key != ("athletea", "athleteb"):
                    with emitted_lock:
                        if pair_key in seen_pair_keys or (pair_key[1], pair_key[0]) in seen_pair_keys:
                            print(
                                f"[BOUT_DUP_SKIP] {match_id}: duplicate pair "
                                f"{reconciled['athlete_a']} vs {reconciled['athlete_b']}",
                                flush=True,
                            )
                            return None
                        seen_pair_keys.add(pair_key)

                # Explicit frame-level zero-pixel leakage check before video render
                masked_end = mask_frame_scoreboard(end_img, preset_name=hud_family)
                assert_frame_leakage_free(masked_end, preset_name=hud_family, allow_codec_luma_floor=0.0)

                raw_mp4 = bout_dir / "raw.mp4"
                masked_mp4 = bout_dir / "masked.mp4"
                _slice_raw_clip(ffmpeg_bin, stream_mp4, seg.start_sec, seg.end_sec, raw_mp4)
                mask_audit = create_masked_video_clip(
                    src_video=stream_mp4,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    dst_video=masked_mp4,
                    preset_name=hud_family,
                    target_height=480,
                )
                if not mask_audit.get("leakage_free"):
                    return None

                gcs_dir = f"{gcs_prefix.rstrip('/')}/{match_id}"
                gcs_raw = f"{gcs_dir}/raw.mp4"
                gcs_masked = f"{gcs_dir}/masked.mp4"
                gcs_card = f"{gcs_dir}/hud_card.jpg"
                if upload and gcloud_bin:
                    _upload_to_gcs(gcloud_bin, raw_mp4, gcs_raw)
                    _upload_to_gcs(gcloud_bin, masked_mp4, gcs_masked)
                    _upload_to_gcs(gcloud_bin, card_jpg, gcs_card)

                abs_events = []
                for ev in reconciled["events"]:
                    ev_copy = dict(ev)
                    ev_copy["video_sec"] = round(offset_sec + float(ev["video_sec"]), 2)
                    abs_events.append(ev_copy)

                record: dict[str, Any] = {
                    "match_id": match_id,
                    "video_id": video_id,
                    "url": url,
                    "source": str(
                        stream.get("channel_name")
                        or stream.get("channel_handle")
                        or stream.get("channel")
                        or stream.get("source")
                        or hud_family
                    ),
                    "event_id": str(stream.get("event_id") or video_id),
                    "event_name": str(
                        stream.get("event_name")
                        or stream.get("event_hint")
                        or stream.get("title")
                        or hud_family
                    ),
                    "hud_family": hud_family,
                    "hud_template": hud_family,
                    "overlay_preset": hud_family,
                    "start_sec": abs_start,
                    "end_sec": abs_end,
                    "duration_sec": seg.duration_sec,
                    "end_reason": seg.end_reason,
                    "athlete_a": reconciled["athlete_a"],
                    "athlete_b": reconciled["athlete_b"],
                    "athlete_a_appearance": reconciled["athlete_a_appearance"],
                    "athlete_b_appearance": reconciled["athlete_b_appearance"],
                    "belt": reconciled["belt"],
                    "uniform": reconciled["uniform"],
                    "age_division": reconciled["age_division"],
                    "division": reconciled["division"],
                    "clock_at_end": reconciled["clock_at_end"],
                    "points_a": reconciled["final_score_a"]["points"],
                    "adv_a": reconciled["final_score_a"]["advantages"],
                    "pen_a": reconciled["final_score_a"]["penalties"],
                    "points_b": reconciled["final_score_b"]["points"],
                    "adv_b": reconciled["final_score_b"]["advantages"],
                    "pen_b": reconciled["final_score_b"]["penalties"],
                    "final_score_a": reconciled["final_score_a"],
                    "final_score_b": reconciled["final_score_b"],
                    "winner": reconciled["winner"],
                    "method": reconciled["method"],
                    "events": abs_events,
                    "timeline_sum_a": reconciled["timeline_sum_a"],
                    "timeline_sum_b": reconciled["timeline_sum_b"],
                    "timeline_sum_matches_final": reconciled["timeline_sum_matches_final"],
                    "hud_ocr_agreed": reconciled["hud_ocr_agreed"],
                    "ocr_confidence": reconciled["ocr_confidence"],
                    "ocr_notes": reconciled["ocr_notes"],
                    "leakage_check_passed": True,
                    "audit_frames_verified": int(mask_audit.get("audit_frames_verified", 3)),
                    "hud_crop_box": hud_box.model_dump(exclude_none=True),
                    "mask_boxes": [b.model_dump(exclude_none=True) for b in template_cfg["mask_boxes"]],
                    "mask_version": str(template_cfg.get("mask_version") or DEFAULT_MASK_VERSION),
                    "gcs_raw_uri": gcs_raw,
                    "gcs_masked_uri": gcs_masked,
                    "gcs_hud_card_uri": gcs_card,
                    "created_at_utc": dt.datetime.now(dt.UTC).isoformat(),
                }
                with emitted_lock:
                    if max_bouts is not None and len(emitted) >= max_bouts:
                        stop_flag.set()
                        return None
                    _append_jsonl_record(output_path, record, write_lock)
                    existing_ids.add(match_id)
                    emitted.append(record)
                    if max_bouts is not None and len(emitted) >= max_bouts:
                        stop_flag.set()
                print(
                    f"[BOUT_OK] {match_id}: {record['points_a']}-{record['points_b']} "
                    f"({record['method']}, ev={len(abs_events)}, {record['duration_sec']:.0f}s)",
                    flush=True,
                )
                return record
            except ScoreboardLeakageError as exc:
                print(f"[LEAKAGE_REJECT] {match_id}: {exc}", file=sys.stderr, flush=True)
                return None
            except Exception as exc:  # noqa: BLE001
                print(f"[BOUT_ERR] {match_id}: {exc}", file=sys.stderr, flush=True)
                return None
            finally:
                shutil.rmtree(bout_dir, ignore_errors=True)

        with ThreadPoolExecutor(max_workers=max(1, bout_workers)) as pool:
            futs = [pool.submit(_process_one_bout, i, s) for i, s in enumerate(segments)]
            for fut in as_completed(futs):
                fut.result()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return emitted


def _resolve_stream_family(stream: dict[str, Any], templates: dict[str, dict[str, Any]]) -> str | None:
    for key in ("hud_family", "template_id", "overlay_preset", "family"):
        val = str(stream.get(key) or "").strip()
        if val in templates:
            return val
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 1 single-pass stream segmenter + HUD labeler.")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES_PATH)
    parser.add_argument(
        "--mask-version",
        choices=list(MASK_VERSIONS),
        default=DEFAULT_MASK_VERSION,
        help="HUD blackout mask version (v1 = padded hud box, v2 = tight score card + clock strip boxes)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_ROOT)
    parser.add_argument("--gcs-prefix", type=str, default=DEFAULT_GCS_PREFIX)
    parser.add_argument("--priority", type=int, default=1, help="Filter priority (0 = all priorities)")
    parser.add_argument("--families", type=str, default="", help="Optional comma-separated HUD families")
    parser.add_argument("--target-per-family", type=int, default=25)
    parser.add_argument("--max-total-bouts", type=int, default=200)
    parser.add_argument("--max-bouts-per-stream", type=int, default=15)
    parser.add_argument("--chunk-sec", type=int, default=36000, help="Max download window in seconds (0/large = full stream)")
    parser.add_argument("--chunk-overlap-sec", type=int, default=720)
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--ocr-workers", type=int, default=4)
    parser.add_argument("--bout-workers", type=int, default=4)
    parser.add_argument("--verify-model", type=str, default=DEFAULT_NEON_MODEL)
    parser.add_argument("--skip-processed-videos", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args(argv)

    load_dotenv(REPO_ROOT / ".env")
    ocr_only = str(args.verify_model).strip().lower() in ("none", "", "ocr_only")
    client = None
    if not ocr_only:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY must be set in environment or .env")
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=35_000))
    ffmpeg_bin = _find_tool("ffmpeg")
    ffprobe_bin = _find_tool("ffprobe")
    yt_dlp_bin = _find_tool("yt-dlp")
    gcloud_bin = None if args.no_upload else _find_tool("gcloud")

    templates = load_hud_templates(args.templates, mask_version=args.mask_version)
    allowed_families = {f.strip() for f in args.families.split(",") if f.strip()} or set(templates.keys())
    heldout_vids = _load_heldout_video_ids(args.splits)
    existing_ids, family_counts, seen_video_ids = _load_existing_state(args.output)
    write_lock = threading.Lock()

    streams: list[dict[str, Any]] = []
    for line in args.queue.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if args.priority and int(item.get("priority", 2)) != args.priority:
            continue
        vid = str(item.get("video_id") or "").strip()
        if not vid or vid in heldout_vids:
            continue
        if args.skip_processed_videos and vid in seen_video_ids:
            continue
        fam = _resolve_stream_family(item, templates)
        if not fam or fam not in allowed_families:
            continue
        item["_resolved_family"] = fam
        streams.append(item)

    total_new = 0
    for stream in streams:
        if len(existing_ids) >= args.max_total_bouts:
            break
        fam = stream["_resolved_family"]
        if family_counts.get(fam, 0) >= args.target_per_family:
            continue

        vid = str(stream["video_id"])
        dur_sec = float(stream.get("duration_sec") or 0.0)
        remaining_fam = max(1, args.target_per_family - family_counts.get(fam, 0))
        stream_cap = min(args.max_bouts_per_stream, remaining_fam)

        windows: list[tuple[float | None, float | None]]
        if dur_sec > args.chunk_sec:
            windows = []
            cur_s = 0.0
            while cur_s < dur_sec:
                cur_e = min(dur_sec, cur_s + args.chunk_sec)
                windows.append((cur_s, cur_e))
                if cur_e >= dur_sec:
                    break
                cur_s = max(cur_s + 60.0, cur_e - args.chunk_overlap_sec)
        else:
            windows = [(None, None)]

        stream_emitted = 0
        for w_idx, (w_s, w_e) in enumerate(windows):
            if stream_emitted >= stream_cap or family_counts.get(fam, 0) >= args.target_per_family:
                break
            print(
                f"[STREAM] {vid} ({fam}) window {w_idx + 1}/{len(windows)} "
                f"target_rem={args.target_per_family - family_counts.get(fam, 0)}",
                flush=True,
            )
            try:
                bouts = process_stream_window(
                    stream=stream,
                    template_cfg=templates[fam],
                    window_idx=w_idx,
                    window_start_sec=w_s,
                    window_end_sec=w_e,
                    client=client,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    yt_dlp_bin=yt_dlp_bin,
                    gcloud_bin=gcloud_bin,
                    tmp_root=args.tmp_dir,
                    output_path=args.output,
                    gcs_prefix=args.gcs_prefix,
                    existing_ids=existing_ids,
                    write_lock=write_lock,
                    fps=args.fps,
                    ocr_workers=args.ocr_workers,
                    bout_workers=args.bout_workers,
                    verify_model=args.verify_model,
                    max_bouts=stream_cap - stream_emitted,
                    upload=not args.no_upload,
                )
                stream_emitted += len(bouts)
                total_new += len(bouts)
                family_counts[fam] = family_counts.get(fam, 0) + len(bouts)
                print(
                    f"[STREAM_DONE] {vid} w{w_idx}: +{len(bouts)} bouts "
                    f"(family {fam}={family_counts[fam]}/{args.target_per_family})",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[STREAM_ERR] {vid} w{w_idx}: {exc}", file=sys.stderr, flush=True)

    print(
        f"[FACTORY_COMPLETE] new_bouts={total_new} total_bouts={len(existing_ids)} "
        f"by_family={json.dumps(family_counts, sort_keys=True)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
