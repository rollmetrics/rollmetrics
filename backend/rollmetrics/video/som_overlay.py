"""SAM 2 + Set-of-Mark ([A] Cyan / [B] Amber) visual prompting overlay for disputed replay clips."""

from __future__ import annotations

import importlib
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rollmetrics.video.ingest import resolve_binary
from rollmetrics.video.tracking import extract_hsv_signature

ATHLETE_A_COLOR_HEX = "#38BDF8"
ATHLETE_B_COLOR_HEX = "#F59E0B"
ATHLETE_A_RGB: tuple[int, int, int] = (56, 189, 248)
ATHLETE_B_RGB: tuple[int, int, int] = (245, 158, 11)
LEGEND_TEXT = "[A] Cyan | [B] Amber"
DEFAULT_REPLAY_FPS = 12
DEFAULT_ANCHOR_A_BOX: tuple[float, float, float, float] = (0.14, 0.24, 0.44, 0.80)
DEFAULT_ANCHOR_B_BOX: tuple[float, float, float, float] = (0.56, 0.24, 0.86, 0.80)

_COLOR_SYNONYMS: dict[str, str] = {
    "white": "white",
    "ivory": "white",
    "cream": "white",
    "light": "white",
    "black": "black",
    "charcoal": "black",
    "onyx": "black",
    "dark": "black",
    "blue": "blue",
    "navy": "blue",
    "royal": "blue",
    "cobalt": "blue",
    "indigo": "blue",
    "teal": "blue",
    "cyan": "blue",
    "red": "red",
    "crimson": "red",
    "maroon": "red",
    "burgundy": "red",
    "grey": "gray",
    "gray": "gray",
    "silver": "gray",
    "ash": "gray",
    "green": "green",
    "olive": "green",
    "emerald": "green",
    "yellow": "yellow",
    "gold": "yellow",
    "amber": "yellow",
    "purple": "purple",
    "violet": "purple",
    "pink": "pink",
    "orange": "orange",
    "brown": "brown",
    "tan": "brown",
    "camo": "green",
}

_SIMILAR_COLOR_PAIRS: set[frozenset[str]] = {
    frozenset({"black", "gray"}),
    frozenset({"white", "gray"}),
}

_DEFAULT_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
_DEFAULT_SAM2_CHECKPOINT = "sam2.1_hiera_small.pt"


@dataclass(frozen=True)
class SomFrameMasks:
    """Per-frame athlete segmentation masks, bounding boxes, and torso centroids."""

    frame_index: int
    mask_a: np.ndarray
    mask_b: np.ndarray
    centroid_a: tuple[float, float]
    centroid_b: tuple[float, float]
    box_a: tuple[float, float, float, float]
    box_b: tuple[float, float, float, float]


@dataclass(frozen=True)
class SomOverlayResult:
    """Metadata returned after rendering a Set-of-Mark replay clip."""

    output_path: Path
    backend: str
    frames_rendered: int
    fps: float
    width: int
    height: int
    start_sec: float
    end_sec: float
    legend_text: str = LEGEND_TEXT


def _extract_base_color(appearance: str) -> str:
    """Extracts the primary canonical uniform color family from a free-text appearance string."""
    tokens = re.findall(r"[a-z]+", (appearance or "").lower())
    for token in tokens:
        if token in _COLOR_SYNONYMS:
            return _COLOR_SYNONYMS[token]
    return ""


def needs_som_overlay(app_a: str, app_b: str, is_disputed: bool = False) -> bool:
    """Returns True when athletes share similar uniform colors or on disputed 20s VAR windows."""
    if is_disputed:
        return True
    col_a = _extract_base_color(app_a)
    col_b = _extract_base_color(app_b)
    if not col_a or not col_b:
        return True
    if col_a == col_b:
        return True
    return frozenset({col_a, col_b}) in _SIMILAR_COLOR_PAIRS


def _clamp_box(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Clamps a normalized [x0, y0, x1, y1] bounding box into valid unit bounds."""
    x0 = max(0.0, min(0.98, float(box[0])))
    y0 = max(0.0, min(0.98, float(box[1])))
    x1 = max(x0 + 0.02, min(1.0, float(box[2])))
    y1 = max(y0 + 0.02, min(1.0, float(box[3])))
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def _box_to_ellipse_mask(
    height: int,
    width: int,
    box: tuple[float, float, float, float],
) -> np.ndarray:
    """Builds a smooth elliptical boolean mask inside a normalized bounding box."""
    x0, y0, x1, y1 = _clamp_box(box)
    cx = 0.5 * (x0 + x1) * width
    cy = 0.5 * (y0 + y1) * height
    rx = max(2.0, 0.5 * (x1 - x0) * width)
    ry = max(2.0, 0.5 * (y1 - y0) * height)
    yy, xx = np.ogrid[:height, :width]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


def _mask_geometry(
    mask: np.ndarray,
    fallback_box: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float, float, float]]:
    """Computes normalized centroid and tight bounding box for a boolean mask."""
    h, w = mask.shape[:2]
    ys, xs = np.where(mask)
    if ys.size == 0:
        bx = _clamp_box(fallback_box)
        return ((0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])), bx)
    cx = float(np.mean(xs)) / float(max(1, w))
    cy = float(np.mean(ys)) / float(max(1, h))
    box = _clamp_box(
        (
            float(np.min(xs)) / float(max(1, w)),
            float(np.min(ys)) / float(max(1, h)),
            float(np.max(xs) + 1) / float(max(1, w)),
            float(np.max(ys) + 1) / float(max(1, h)),
        )
    )
    return ((round(cx, 4), round(cy, 4)), box)


def _crop_mask_signature(frame_rgb: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Computes an L2-normalized HSV histogram for an athlete crop."""
    h, w = frame_rgb.shape[:2]
    x0 = max(0, min(w - 1, round(box[0] * w)))
    y0 = max(0, min(h - 1, round(box[1] * h)))
    x1 = max(x0 + 1, min(w, round(box[2] * w)))
    y1 = max(y0 + 1, min(h, round(box[3] * h)))
    return extract_hsv_signature(frame_rgb[y0:y1, x0:x1])


def _select_sam2_device() -> str | None:
    """Returns 'cuda' or 'mps' when torch + sam2 are installed with GPU acceleration."""
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("sam2")
    except (ImportError, OSError, RuntimeError):
        return None
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return None


def _load_optional_cv2() -> Any | None:
    """Imports OpenCV if installed in the active Python environment."""
    try:
        return importlib.import_module("cv2")
    except (ImportError, OSError):
        return None


def _propagate_masks_sam2(
    frames_rgb: list[np.ndarray],
    jpeg_dir: Path,
    anchor_a_box: tuple[float, float, float, float],
    anchor_b_box: tuple[float, float, float, float],
    *,
    sam2_predictor: Any | None = None,
) -> list[SomFrameMasks] | None:
    """Propagates Athlete A and B masks across frames using SAM 2 on MPS/CUDA."""
    if not frames_rgb:
        return None
    predictor = sam2_predictor
    if predictor is None:
        device = _select_sam2_device()
        if device is None:
            return None
        try:
            build_mod = importlib.import_module("sam2.build_sam")
            predictor = build_mod.build_sam2_video_predictor(
                _DEFAULT_SAM2_CONFIG,
                _DEFAULT_SAM2_CHECKPOINT,
                device=device,
            )
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
            return None

    h, w = frames_rgb[0].shape[:2]
    box_a_px = np.array(
        [anchor_a_box[0] * w, anchor_a_box[1] * h, anchor_a_box[2] * w, anchor_a_box[3] * h],
        dtype=np.float32,
    )
    box_b_px = np.array(
        [anchor_b_box[0] * w, anchor_b_box[1] * h, anchor_b_box[2] * w, anchor_b_box[3] * h],
        dtype=np.float32,
    )

    try:
        state = predictor.init_state(video_path=str(jpeg_dir))
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            box=box_a_px,
        )
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=2,
            box=box_b_px,
        )
        results: list[SomFrameMasks] = []
        last_box_a = anchor_a_box
        last_box_b = anchor_b_box
        for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
            mask_a = np.zeros((h, w), dtype=bool)
            mask_b = np.zeros((h, w), dtype=bool)
            for slot, obj_id in enumerate(obj_ids):
                raw_logit = mask_logits[slot]
                arr = np.asarray(raw_logit)
                if arr.ndim == 3:
                    arr = arr[0]
                binary = arr > 0.0
                if int(obj_id) == 1:
                    mask_a = binary
                elif int(obj_id) == 2:
                    mask_b = binary
            mask_b = mask_b & ~mask_a
            cent_a, last_box_a = _mask_geometry(mask_a, last_box_a)
            cent_b, last_box_b = _mask_geometry(mask_b, last_box_b)
            results.append(
                SomFrameMasks(
                    frame_index=int(f_idx),
                    mask_a=mask_a,
                    mask_b=mask_b,
                    centroid_a=cent_a,
                    centroid_b=cent_b,
                    box_a=last_box_a,
                    box_b=last_box_b,
                )
            )
    except (OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None

    return results if len(results) == len(frames_rgb) else None


def _smooth_binary_mask_numpy(mask: np.ndarray) -> np.ndarray:
    """Applies a fast 3x3 morphological majority filter using pure NumPy."""
    h, w = mask.shape
    if h < 3 or w < 3:
        return mask
    padded = np.pad(mask.astype(np.uint8), 1, mode="edge")
    neighbors = (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    return neighbors >= 4


def _compute_foreground_mask(
    frame_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    prev_rgb: np.ndarray,
    *,
    cv2_mod: Any | None = None,
) -> np.ndarray:
    """Computes a clean foreground mask using OpenCV when installed or a pure-NumPy fallback."""
    if cv2_mod is not None:
        frame_u8 = np.clip(frame_rgb, 0, 255).astype(np.uint8)
        bg_u8 = np.clip(bg_rgb, 0, 255).astype(np.uint8)
        prev_u8 = np.clip(prev_rgb, 0, 255).astype(np.uint8)
        diff_bg = np.mean(cv2_mod.absdiff(frame_u8, bg_u8), axis=2)
        diff_prev = np.mean(cv2_mod.absdiff(frame_u8, prev_u8), axis=2)
        energy = np.clip(0.65 * diff_bg + 0.35 * diff_prev, 0, 255).astype(np.uint8)
        thresh_val = max(12.0, float(np.percentile(energy, 82)))
        _, binary = cv2_mod.threshold(energy, thresh_val, 255, cv2_mod.THRESH_BINARY)
        kernel = np.ones((5, 5), dtype=np.uint8)
        opened = cv2_mod.morphologyEx(binary, cv2_mod.MORPH_OPEN, kernel)
        closed = cv2_mod.morphologyEx(opened, cv2_mod.MORPH_CLOSE, kernel)
        return closed > 0

    diff_bg = np.mean(np.abs(frame_rgb.astype(np.float32) - bg_rgb.astype(np.float32)), axis=2)
    diff_prev = np.mean(np.abs(frame_rgb.astype(np.float32) - prev_rgb.astype(np.float32)), axis=2)
    energy = 0.65 * diff_bg + 0.35 * diff_prev
    peak = float(np.max(energy))
    if peak < 10.0:
        return np.zeros(frame_rgb.shape[:2], dtype=bool)
    thresh = max(12.0, float(np.percentile(energy, 82)))
    return _smooth_binary_mask_numpy(energy >= thresh)


def _split_initial_foreground(
    fg_mask: np.ndarray,
    anchor_a_box: tuple[float, float, float, float] | None,
    anchor_b_box: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Initializes Athlete A (left/anchor A) and Athlete B (right/anchor B) masks on frame 0."""
    h, w = fg_mask.shape
    box_a = _clamp_box(anchor_a_box) if anchor_a_box is not None else DEFAULT_ANCHOR_A_BOX
    box_b = _clamp_box(anchor_b_box) if anchor_b_box is not None else DEFAULT_ANCHOR_B_BOX

    if anchor_a_box is not None and anchor_b_box is not None:
        ell_a = _box_to_ellipse_mask(h, w, box_a)
        ell_b = _box_to_ellipse_mask(h, w, box_b)
        mask_a = fg_mask & ell_a
        mask_b = fg_mask & ell_b & ~mask_a
        if int(mask_a.sum()) < 24:
            mask_a = ell_a
        if int(mask_b.sum()) < 24:
            mask_b = ell_b & ~mask_a
        return mask_a, mask_b, box_a, box_b

    ys, xs = np.where(fg_mask)
    if ys.size < 48:
        mask_a = _box_to_ellipse_mask(h, w, box_a)
        mask_b = _box_to_ellipse_mask(h, w, box_b) & ~mask_a
        return mask_a, mask_b, box_a, box_b

    split_x = float(np.median(xs))
    xx = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
    mask_a = fg_mask & (xx <= split_x)
    mask_b = fg_mask & (xx > split_x)
    if int(mask_a.sum()) < 24:
        mask_a = _box_to_ellipse_mask(h, w, box_a)
    if int(mask_b.sum()) < 24:
        mask_b = _box_to_ellipse_mask(h, w, box_b) & ~mask_a
    return mask_a, mask_b, box_a, box_b


def propagate_masks_fallback(
    frames_rgb: list[np.ndarray],
    anchor_a_box: tuple[float, float, float, float] | None = None,
    anchor_b_box: tuple[float, float, float, float] | None = None,
    *,
    cv2_mod: Any | None = None,
) -> tuple[list[SomFrameMasks], str]:
    """Deterministic foreground-split + color/motion tracker for CPU-only environments."""
    backend_name = "opencv_fallback" if cv2_mod is not None else "numpy_fallback"
    if not frames_rgb:
        return [], backend_name

    h, w = frames_rgb[0].shape[:2]
    sample_step = max(1, len(frames_rgb) // 12)
    bg_stack = np.stack(frames_rgb[::sample_step], axis=0).astype(np.float32)
    bg_rgb = np.median(bg_stack, axis=0)

    yy_norm = np.broadcast_to((np.arange(h, dtype=np.float32) / float(max(1, h)))[:, None], (h, w))
    xx_norm = np.broadcast_to((np.arange(w, dtype=np.float32) / float(max(1, w)))[None, :], (h, w))

    fg0 = _compute_foreground_mask(frames_rgb[0], bg_rgb, frames_rgb[0], cv2_mod=cv2_mod)
    mask_a, mask_b, box_a, box_b = _split_initial_foreground(fg0, anchor_a_box, anchor_b_box)
    cent_a, box_a = _mask_geometry(mask_a, box_a)
    cent_b, box_b = _mask_geometry(mask_b, box_b)

    sig_a = _crop_mask_signature(frames_rgb[0], box_a)
    sig_b = _crop_mask_signature(frames_rgb[0], box_b)
    color_a = np.mean(frames_rgb[0][mask_a], axis=0).astype(np.float32)
    color_b = np.mean(frames_rgb[0][mask_b], axis=0).astype(np.float32)
    vel_a = (0.0, 0.0)
    vel_b = (0.0, 0.0)

    results: list[SomFrameMasks] = [
        SomFrameMasks(
            frame_index=0,
            mask_a=mask_a,
            mask_b=mask_b,
            centroid_a=cent_a,
            centroid_b=cent_b,
            box_a=box_a,
            box_b=box_b,
        )
    ]

    for f_idx in range(1, len(frames_rgb)):
        frame = frames_rgb[f_idx]
        prev = frames_rgb[f_idx - 1]
        fg = _compute_foreground_mask(frame, bg_rgb, prev, cv2_mod=cv2_mod)

        pred_ax = max(0.05, min(0.95, cent_a[0] + 0.35 * vel_a[0]))
        pred_ay = max(0.05, min(0.95, cent_a[1] + 0.35 * vel_a[1]))
        pred_bx = max(0.05, min(0.95, cent_b[0] + 0.35 * vel_b[0]))
        pred_by = max(0.05, min(0.95, cent_b[1] + 0.35 * vel_b[1]))

        if int(fg.sum()) < 48:
            next_mask_a = mask_a
            next_mask_b = mask_b
        else:
            dist_a = np.hypot(xx_norm - pred_ax, yy_norm - pred_ay)
            dist_b = np.hypot(xx_norm - pred_bx, yy_norm - pred_by)
            frame_f = frame.astype(np.float32)
            col_dist_a = np.linalg.norm(frame_f - color_a[None, None, :], axis=2) / 441.67
            col_dist_b = np.linalg.norm(frame_f - color_b[None, None, :], axis=2) / 441.67
            cost_a = 0.70 * dist_a + 0.30 * col_dist_a
            cost_b = 0.70 * dist_b + 0.30 * col_dist_b

            cand_a = fg & (cost_a <= cost_b)
            cand_b = fg & (cost_b < cost_a)

            if int(cand_a.sum()) >= 24 and int(cand_b.sum()) >= 24:
                _, cand_box_a = _mask_geometry(cand_a, box_a)
                _, cand_box_b = _mask_geometry(cand_b, box_b)
                cand_sig_a = _crop_mask_signature(frame, cand_box_a)
                cand_sig_b = _crop_mask_signature(frame, cand_box_b)
                straight = float(np.dot(sig_a, cand_sig_a) + np.dot(sig_b, cand_sig_b))
                swapped = float(np.dot(sig_a, cand_sig_b) + np.dot(sig_b, cand_sig_a))
                if swapped > straight + 0.35:
                    cand_a, cand_b = cand_b, cand_a
                next_mask_a, next_mask_b = cand_a, cand_b
            else:
                next_mask_a = cand_a if int(cand_a.sum()) >= 24 else mask_a
                next_mask_b = cand_b if int(cand_b.sum()) >= 24 else (mask_b & ~next_mask_a)

        new_cent_a, new_box_a = _mask_geometry(next_mask_a, box_a)
        new_cent_b, new_box_b = _mask_geometry(next_mask_b, box_b)
        vel_a = (new_cent_a[0] - cent_a[0], new_cent_a[1] - cent_a[1])
        vel_b = (new_cent_b[0] - cent_b[0], new_cent_b[1] - cent_b[1])
        cent_a, box_a = new_cent_a, new_box_a
        cent_b, box_b = new_cent_b, new_box_b
        mask_a, mask_b = next_mask_a, next_mask_b

        if int(mask_a.sum()) >= 24:
            color_a = 0.80 * color_a + 0.20 * np.mean(frame[mask_a], axis=0).astype(np.float32)
            sig_a = 0.80 * sig_a + 0.20 * _crop_mask_signature(frame, box_a)
            sig_a /= max(1e-8, float(np.linalg.norm(sig_a)))
        if int(mask_b.sum()) >= 24:
            color_b = 0.80 * color_b + 0.20 * np.mean(frame[mask_b], axis=0).astype(np.float32)
            sig_b = 0.80 * sig_b + 0.20 * _crop_mask_signature(frame, box_b)
            sig_b /= max(1e-8, float(np.linalg.norm(sig_b)))

        results.append(
            SomFrameMasks(
                frame_index=f_idx,
                mask_a=mask_a,
                mask_b=mask_b,
                centroid_a=cent_a,
                centroid_b=cent_b,
                box_a=box_a,
                box_b=box_b,
            )
        )

    return results, backend_name


def _mask_contour_ring(mask: np.ndarray) -> np.ndarray:
    """Computes a crisp 2px outer contour ring from a boolean segmentation mask."""
    h, w = mask.shape
    if h < 3 or w < 3 or not np.any(mask):
        return np.zeros((h, w), dtype=bool)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
        & padded[1:-1, 1:-1]
    )
    edge = mask & ~eroded
    p_edge = np.pad(edge, 1, mode="constant", constant_values=False)
    dilated = (
        p_edge[1:-1, 1:-1]
        | p_edge[:-2, 1:-1]
        | p_edge[2:, 1:-1]
        | p_edge[1:-1, :-2]
        | p_edge[1:-1, 2:]
    )
    return dilated


def _draw_torso_badge(
    draw: ImageDraw.ImageDraw,
    center_px: tuple[int, int],
    label: str,
    color_rgb: tuple[int, int, int],
    frame_size: tuple[int, int],
    font: ImageFont.ImageFont,
) -> None:
    """Draws a compact non-occluding [A] or [B] badge anchored at an athlete's torso."""
    w, h = frame_size
    badge_w, badge_h = 34, 22
    cx = max(badge_w // 2 + 6, min(w - badge_w // 2 - 6, center_px[0]))
    cy = max(44, min(h - badge_h // 2 - 6, center_px[1]))
    x0 = cx - badge_w // 2
    y0 = cy - badge_h // 2
    x1 = x0 + badge_w
    y1 = y0 + badge_h
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=5,
        fill=(11, 14, 19, 215),
        outline=(*color_rgb, 245),
        width=2,
    )
    draw.text((x0 + 7, y0 + 5), label, fill=(*color_rgb, 255), font=font)


def _draw_legend_bar(
    draw: ImageDraw.ImageDraw,
    legend_text: str,
    font: ImageFont.ImageFont,
) -> None:
    """Draws the crisp top-left Set-of-Mark legend bar ([A] Cyan | [B] Amber)."""
    x0, y0 = 10, 10
    bar_w = max(176, len(legend_text) * 7 + 44)
    bar_h = 26
    draw.rounded_rectangle(
        [x0, y0, x0 + bar_w, y0 + bar_h],
        radius=6,
        fill=(11, 14, 19, 225),
        outline=(51, 65, 85, 240),
        width=1,
    )
    draw.ellipse([x0 + 8, y0 + 8, x0 + 18, y0 + 18], fill=(*ATHLETE_A_RGB, 255))
    draw.text((x0 + 24, y0 + 7), "[A] Cyan", fill=(*ATHLETE_A_RGB, 255), font=font)
    draw.text((x0 + 82, y0 + 7), "|", fill=(148, 163, 184, 255), font=font)
    draw.ellipse([x0 + 94, y0 + 8, x0 + 104, y0 + 18], fill=(*ATHLETE_B_RGB, 255))
    draw.text((x0 + 110, y0 + 7), "[B] Amber", fill=(*ATHLETE_B_RGB, 255), font=font)


def render_som_frame(
    frame_rgb: np.ndarray,
    masks: SomFrameMasks,
    *,
    legend_text: str = LEGEND_TEXT,
) -> np.ndarray:
    """Renders translucent contours, compact [A]/[B] torso badges, and top-left legend onto a frame."""
    h, w = frame_rgb.shape[:2]
    base_img = Image.fromarray(np.clip(frame_rgb, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = np.zeros((h, w, 4), dtype=np.uint8)

    # Subtle translucent interior tint keeps grips and limbs clearly readable.
    overlay[masks.mask_a] = (*ATHLETE_A_RGB, 36)
    overlay[masks.mask_b] = (*ATHLETE_B_RGB, 36)

    contour_a = _mask_contour_ring(masks.mask_a)
    contour_b = _mask_contour_ring(masks.mask_b)
    overlay[contour_a] = (*ATHLETE_A_RGB, 215)
    overlay[contour_b] = (*ATHLETE_B_RGB, 215)

    composited = Image.alpha_composite(base_img, Image.fromarray(overlay, mode="RGBA"))
    hud = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud)
    font = ImageFont.load_default()

    _draw_torso_badge(
        draw,
        (round(masks.centroid_a[0] * w), round(masks.centroid_a[1] * h)),
        "[A]",
        ATHLETE_A_RGB,
        (w, h),
        font,
    )
    _draw_torso_badge(
        draw,
        (round(masks.centroid_b[0] * w), round(masks.centroid_b[1] * h)),
        "[B]",
        ATHLETE_B_RGB,
        (w, h),
        font,
    )
    _draw_legend_bar(draw, legend_text=legend_text, font=font)

    final_rgb = Image.alpha_composite(composited, hud).convert("RGB")
    return np.asarray(final_rgb, dtype=np.uint8)


def _extract_clip_frames(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    fps: int,
    jpeg_dir: Path,
    ffmpeg_bin: str,
) -> list[np.ndarray]:
    """Extracts RGB frames from [start_sec, end_sec] into a temporary JPEG folder."""
    duration = max(0.25, float(end_sec) - float(start_sec))
    pattern = jpeg_dir / "%05d.jpg"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, float(start_sec)):.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(video_path),
            "-vf",
            f"fps={max(1, int(fps))}",
            "-q:v",
            "3",
            str(pattern),
        ],
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg frame extraction failed: {err}")

    frame_paths = sorted(jpeg_dir.glob("*.jpg"))
    frames: list[np.ndarray] = []
    for fp in frame_paths:
        with Image.open(fp) as im:
            frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return frames


def _encode_frames_to_mp4(
    frames_rgb: list[np.ndarray],
    out_path: Path,
    fps: int,
    ffmpeg_bin: str,
) -> None:
    """Encodes rendered RGB frames into a faststart H.264 MP4 replay clip."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    even_w = w - (w % 2)
    even_h = h - (h % 2)

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{even_w}x{even_h}",
            "-r",
            str(max(1, int(fps))),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ],
        input=b"".join(f[:even_h, :even_w, :3].tobytes() for f in frames_rgb),
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0 or not out_path.is_file():
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg MP4 encoding failed: {err}")


def render_som_replay_clip(
    video_path: Path | str,
    out_path: Path | str,
    start_sec: float,
    end_sec: float,
    anchor_a_box: tuple[float, float, float, float] | None = None,
    anchor_b_box: tuple[float, float, float, float] | None = None,
    *,
    fps: int = DEFAULT_REPLAY_FPS,
    use_sam2: bool = True,
    sam2_predictor: Any | None = None,
) -> SomOverlayResult:
    """Renders a Set-of-Mark ([A] Cyan / [B] Amber) overlay onto a 20s replay clip."""
    src = Path(video_path)
    dst = Path(out_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source video does not exist: {src}")
    if float(end_sec) <= float(start_sec):
        raise ValueError("end_sec must be greater than start_sec.")

    ffmpeg_bin = resolve_binary("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="rollmetrics_som_") as tmp_name:
        jpeg_dir = Path(tmp_name)
        frames = _extract_clip_frames(
            video_path=src,
            start_sec=float(start_sec),
            end_sec=float(end_sec),
            fps=fps,
            jpeg_dir=jpeg_dir,
            ffmpeg_bin=ffmpeg_bin,
        )
        if not frames:
            raise RuntimeError(f"No video frames extracted from {src} in [{start_sec}, {end_sec}].")

        frame_masks: list[SomFrameMasks] | None = None
        backend_used = "numpy_fallback"
        if use_sam2:
            box_a = _clamp_box(anchor_a_box) if anchor_a_box is not None else DEFAULT_ANCHOR_A_BOX
            box_b = _clamp_box(anchor_b_box) if anchor_b_box is not None else DEFAULT_ANCHOR_B_BOX
            frame_masks = _propagate_masks_sam2(
                frames,
                jpeg_dir,
                box_a,
                box_b,
                sam2_predictor=sam2_predictor,
            )
            if frame_masks is not None:
                backend_used = "sam2"

        if frame_masks is None:
            cv2_mod = _load_optional_cv2()
            frame_masks, backend_used = propagate_masks_fallback(
                frames,
                anchor_a_box=anchor_a_box,
                anchor_b_box=anchor_b_box,
                cv2_mod=cv2_mod,
            )

        rendered = [
            render_som_frame(frame, masks, legend_text=LEGEND_TEXT)
            for frame, masks in zip(frames, frame_masks, strict=True)
        ]
        _encode_frames_to_mp4(rendered, dst, fps=fps, ffmpeg_bin=ffmpeg_bin)

    h, w = rendered[0].shape[:2]
    return SomOverlayResult(
        output_path=dst,
        backend=backend_used,
        frames_rendered=len(rendered),
        fps=float(max(1, int(fps))),
        width=w - (w % 2),
        height=h - (h % 2),
        start_sec=float(start_sec),
        end_sec=float(end_sec),
        legend_text=LEGEND_TEXT,
    )
