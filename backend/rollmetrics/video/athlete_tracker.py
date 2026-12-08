"""Apache-2.0 ONNX YOLOX-Nano athlete pair tracker and smooth gimbal camera path."""

from __future__ import annotations

import contextlib
import math
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

YOLOX_NANO_PATH: Path = (
    Path(__file__).resolve().parents[1] / "assets" / "models" / "yolox_nano.onnx"
)

_YOLOX_INPUT_SIZE = 416
_YOLOX_STRIDES = (8, 16, 32)


def _build_yolox_grids() -> tuple[np.ndarray, np.ndarray]:
    """Precomputes YOLOX 416x416 anchor grid offsets and stride multipliers."""
    grids: list[np.ndarray] = []
    strides: list[np.ndarray] = []
    for stride in _YOLOX_STRIDES:
        gs = _YOLOX_INPUT_SIZE // stride
        xv, yv = np.meshgrid(np.arange(gs, dtype=np.float32), np.arange(gs, dtype=np.float32))
        grids.append(np.stack((xv, yv), axis=2).reshape(-1, 2))
        strides.append(np.full((gs * gs, 1), float(stride), dtype=np.float32))
    return np.concatenate(grids, axis=0), np.concatenate(strides, axis=0)


_YOLOX_GRIDS, _YOLOX_EXPANDED_STRIDES = _build_yolox_grids()
_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[Path, Any] = {}


@dataclass
class AthleteAppearanceProfile:
    """Match-wide color appearance profile distinguishing grappling athletes from referees."""

    athlete_hist: np.ndarray
    referee_hist: np.ndarray | None = None
    gi_hints: tuple[str, str] = ("", "")


def is_onnx_tracker_available() -> bool:
    """Returns True when onnxruntime imports cleanly and the bundled YOLOX-Nano model exists."""
    if not YOLOX_NANO_PATH.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except (ImportError, OSError, RuntimeError):
        return False
    return True


def _get_onnx_session() -> Any:
    """Returns a thread-safe lazy-cached ONNX Runtime CPU session for YOLOX-Nano."""
    model_path = YOLOX_NANO_PATH
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLOX-Nano ONNX model missing at {model_path}")
    resolved = model_path.resolve()
    cached = _SESSION_CACHE.get(resolved)
    if cached is not None:
        return cached
    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(resolved)
        if cached is not None:
            return cached
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        with contextlib.suppress(AttributeError):
            opts.log_severity_level = 3
        session = ort.InferenceSession(
            str(resolved),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        _SESSION_CACHE[resolved] = session
        return session


def _nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thr: float,
) -> list[int]:
    """Greedy non-maximum suppression over normalized xyxy boxes."""
    if boxes.shape[0] == 0:
        return []
    x0 = boxes[:, 0]
    y0 = boxes[:, 1]
    x1 = boxes[:, 2]
    y1 = boxes[:, 3]
    areas = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(x0[i], x0[rest])
        yy0 = np.maximum(y0[i], y0[rest])
        xx1 = np.minimum(x1[i], x1[rest])
        yy1 = np.minimum(y1[i], y1[rest])
        inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
        denom = np.maximum(1e-6, areas[i] + areas[rest] - inter)
        iou = inter / denom
        order = rest[iou <= iou_thr]
    return keep


def detect_persons_onnx(
    image_rgb: Image.Image | np.ndarray,
    *,
    score_thr: float = 0.25,
    iou_thr: float = 0.45,
) -> list[tuple[float, float, float, float, float]]:
    """Detects COCO person boxes via YOLOX-Nano ONNX, returning normalized (x0, y0, x1, y1, score)."""
    if isinstance(image_rgb, Image.Image):
        pil_img = image_rgb.convert("RGB")
    else:
        arr = np.asarray(image_rgb)
        if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 4 or arr.shape[1] < 4:
            return []
        rgb_u8 = np.clip(arr[:, :, :3], 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(rgb_u8, mode="RGB")

    img_w, img_h = pil_img.size
    if img_w < 4 or img_h < 4:
        return []

    ratio = min(float(_YOLOX_INPUT_SIZE) / float(img_h), float(_YOLOX_INPUT_SIZE) / float(img_w))
    new_w = max(1, min(_YOLOX_INPUT_SIZE, int(img_w * ratio)))
    new_h = max(1, min(_YOLOX_INPUT_SIZE, int(img_h * ratio)))

    resized_rgb = np.asarray(
        pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    padded = np.full((_YOLOX_INPUT_SIZE, _YOLOX_INPUT_SIZE, 3), 114.0, dtype=np.float32)
    padded[:new_h, :new_w] = resized_rgb[:, :, ::-1]
    blob = np.ascontiguousarray(padded.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    session = _get_onnx_session()
    input_name = session.get_inputs()[0].name
    raw_outputs = session.run(None, {input_name: blob})
    if not raw_outputs:
        return []

    pred = np.asarray(raw_outputs[0], dtype=np.float32)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2 or pred.shape[0] == 0 or pred.shape[1] < 6:
        return []

    pred = pred.copy()
    if pred.shape[0] == _YOLOX_GRIDS.shape[0]:
        pred[:, :2] = (pred[:, :2] + _YOLOX_GRIDS) * _YOLOX_EXPANDED_STRIDES
        pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -20.0, 20.0)) * _YOLOX_EXPANDED_STRIDES

    person_scores = pred[:, 4] * pred[:, 5]
    if pred.shape[1] > 6:
        top_cls = np.argmax(pred[:, 5:], axis=1)
        mask = (top_cls == 0) & (person_scores >= score_thr)
    else:
        mask = person_scores >= score_thr

    if not bool(np.any(mask)):
        return []

    kept = pred[mask]
    scores = person_scores[mask]

    cx = kept[:, 0]
    cy = kept[:, 1]
    bw = kept[:, 2]
    bh = kept[:, 3]
    scale_x = ratio * float(img_w)
    scale_y = ratio * float(img_h)

    x0 = np.clip((cx - 0.5 * bw) / scale_x, 0.0, 1.0)
    y0 = np.clip((cy - 0.5 * bh) / scale_y, 0.0, 1.0)
    x1 = np.clip((cx + 0.5 * bw) / scale_x, 0.0, 1.0)
    y1 = np.clip((cy + 0.5 * bh) / scale_y, 0.0, 1.0)

    valid = (x1 > x0 + 1e-4) & (y1 > y0 + 1e-4)
    if not bool(np.any(valid)):
        return []

    boxes = np.stack((x0[valid], y0[valid], x1[valid], y1[valid]), axis=1)
    scores = scores[valid]
    keep_idx = _nms_boxes(boxes, scores, iou_thr)

    return [
        (
            round(float(boxes[i, 0]), 5),
            round(float(boxes[i, 1]), 5),
            round(float(boxes[i, 2]), 5),
            round(float(boxes[i, 3]), 5),
            round(float(scores[i]), 5),
        )
        for i in keep_idx
    ]


def _box_px_aspect(box: tuple[float, float, float, float], img_ar: float) -> float:
    """Computes pixel height-to-width ratio of a normalized box."""
    bw = max(1e-5, box[2] - box[0])
    bh = max(1e-5, box[3] - box[1])
    return (bh / bw) / max(0.25, img_ar)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Computes intersection-over-union between two normalized xyxy boxes."""
    xx0 = max(a[0], b[0])
    yy0 = max(a[1], b[1])
    xx1 = min(a[2], b[2])
    yy1 = min(a[3], b[3])
    inter = max(0.0, xx1 - xx0) * max(0.0, yy1 - yy0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _horiz_gap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Computes non-negative horizontal gap between two normalized xyxy boxes."""
    return max(0.0, max(a[0] - b[2], b[0] - a[2]))


def _is_edge_occluder(box: tuple[float, float, float, float]) -> bool:
    """Returns True for seated corner spectator heads or lens-crossing edge occluders."""
    x0, y0, x1, y1 = box
    bw = max(0.0, x1 - x0)
    bh = max(0.0, y1 - y0)
    area = bw * bh
    touches_side = x0 <= 0.025 or x1 >= 0.975
    touches_edge = touches_side or y0 <= 0.02 or y1 >= 0.95
    # Seated foreground spectator heads sit in the bottom-left / bottom-right corner;
    # keep close-up athletes grappling near the bottom center of a gym mat.
    if y1 >= 0.95 and touches_side and area >= 0.08:
        return True
    if touches_side and area >= 0.24:
        return True
    if area >= 0.54:
        return True
    if (x0 <= 0.015 or x1 >= 0.985) and area >= 0.16 and bh >= 0.45:
        return True
    if y0 <= 0.015 and y1 >= 0.95 and area >= 0.18:
        return True
    return bool(touches_edge and y0 <= 0.02 and area >= 0.24)


def _is_background_crowd(
    box: tuple[float, float, float, float],
    img_ar: float,
    *,
    strict: bool = True,
) -> bool:
    """Returns True for tiny background crowd or upper-wall spectator detections."""
    x0, y0, x1, y1 = box
    bw = max(0.0, x1 - x0)
    bh = max(0.0, y1 - y0)
    if strict:
        if bh < 0.14 or y1 < 0.34:
            return True
        return bool(bw < 0.042 and bh < 0.21)
    if y1 < 0.30 or bh < 0.10:
        return True
    px_ar = _box_px_aspect(box, img_ar)
    if bh < 0.14 and (px_ar >= 1.70 or bw < 0.055):
        return True
    return bool(bw < 0.042 and bh < 0.21 and px_ar >= 1.80)


def _compute_box_color_hist(
    arr_rgb: np.ndarray,
    box: tuple[float, float, float, float],
    *,
    inset: float = 0.15,
) -> np.ndarray:
    """Computes a 64-bin normalized RGB histogram over the inset interior of a normalized box."""
    h, w = arr_rgb.shape[:2]
    x0, y0, x1, y1 = box
    bw = max(1e-5, x1 - x0)
    bh = max(1e-5, y1 - y0)
    ix0 = max(0, min(w - 1, math.floor((x0 + inset * bw) * w)))
    ix1 = max(ix0 + 1, min(w, math.ceil((x1 - inset * bw) * w)))
    iy0 = max(0, min(h - 1, math.floor((y0 + inset * bh) * h)))
    iy1 = max(iy0 + 1, min(h, math.ceil((y1 - inset * bh) * h)))
    patch = arr_rgb[iy0:iy1, ix0:ix1]
    if patch.size < 12:
        return np.full(64, 1.0 / 64.0, dtype=np.float32)
    pix = patch.reshape(-1, 3).astype(np.float32)
    bins = np.clip((pix / 64.0).astype(np.int32), 0, 3)
    idx = bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2]
    hist = np.bincount(idx, minlength=64).astype(np.float32)
    total = float(np.sum(hist))
    if total <= 1e-6:
        return np.full(64, 1.0 / 64.0, dtype=np.float32)
    return hist / total


def _bhattacharyya(h1: np.ndarray, h2: np.ndarray) -> float:
    """Computes Bhattacharyya similarity in [0, 1] between two normalized histograms."""
    return float(np.sum(np.sqrt(np.maximum(0.0, h1 * h2))))


def _gi_hint_compatibility(
    arr_rgb: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    gi_hints: tuple[str, str],
) -> float:
    """Computes soft [0, 1] compatibility between candidate interior pixels and optional gi color hints."""
    active_hints = [h.strip().lower() for h in gi_hints if h and h.strip()]
    if not active_hints or not boxes:
        return 0.5
    h, w = arr_rgb.shape[:2]
    chunks: list[np.ndarray] = []
    for x0, y0, x1, y1 in boxes:
        bw = max(1e-5, x1 - x0)
        bh = max(1e-5, y1 - y0)
        ix0 = max(0, min(w - 1, int((x0 + 0.15 * bw) * w)))
        ix1 = max(ix0 + 1, min(w, int((x1 - 0.15 * bw) * w)))
        iy0 = max(0, min(h - 1, int((y0 + 0.15 * bh) * h)))
        iy1 = max(iy0 + 1, min(h, int((y1 - 0.15 * bh) * h)))
        patch = arr_rgb[iy0:iy1, ix0:ix1]
        if patch.size >= 12:
            chunks.append(patch.reshape(-1, 3).astype(np.float32))
    if not chunks:
        return 0.5
    pix = np.concatenate(chunks, axis=0)
    r = pix[:, 0]
    g = pix[:, 1]
    b = pix[:, 2]
    v = np.maximum(np.maximum(r, g), b) / 255.0
    mn = np.minimum(np.minimum(r, g), b) / 255.0
    sat = (v - mn) / np.maximum(v, 1e-4)

    hint_scores: list[float] = []
    for hint in active_hints:
        if "white" in hint:
            frac = float(np.mean((v >= 0.64) & (sat <= 0.26)))
            hint_scores.append(min(1.0, frac * 2.5))
        elif "blue" in hint or "navy" in hint:
            frac = float(np.mean((b > r + 18.0) & (b > g + 6.0) & (v >= 0.16)))
            hint_scores.append(min(1.0, frac * 2.5))
        elif "black" in hint:
            frac = float(np.mean((v <= 0.32) & (sat <= 0.45)))
            hint_scores.append(min(1.0, frac * 2.2))
    if not hint_scores:
        return 0.5
    return float(np.mean(hint_scores))


def build_match_athlete_profile(
    video_path: Path,
    *,
    duration_sec: float,
    ffmpeg_bin: str,
    tmp_dir: Path,
    athlete_gi_colors: tuple[str, str] | None = None,
    n_samples: int = 14,
) -> AthleteAppearanceProfile | None:
    """Learns match-wide athlete and referee appearance histograms across sampled frames."""
    if not is_onnx_tracker_available() or duration_sec < 1.0:
        return None

    hints: tuple[str, str] = ("", "")
    if athlete_gi_colors is not None and len(athlete_gi_colors) >= 2:
        hints = (
            str(athlete_gi_colors[0] or "").strip().lower(),
            str(athlete_gi_colors[1] or "").strip().lower(),
        )

    samples = max(2, int(n_samples))
    t_start = max(0.0, duration_sec * 0.04)
    t_end = max(t_start + 0.5, min(duration_sec - 0.2, duration_sec * 0.95))
    if t_end <= t_start:
        t_end = max(t_start + 0.1, duration_sec * 0.95)

    athlete_hists: list[tuple[float, np.ndarray]] = []
    fallback_hists: list[tuple[float, np.ndarray]] = []
    referee_hists: list[tuple[float, np.ndarray]] = []

    for k in range(samples):
        ts = t_start + k * ((t_end - t_start) / float(max(1, samples - 1)))
        fp = tmp_dir / f"profile_sample_{k:02d}.jpg"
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
                "scale=640:-2",
                "-q:v",
                "4",
                str(fp),
                "-loglevel",
                "error",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not fp.is_file():
            continue

        arr_rgb: np.ndarray | None = None
        with contextlib.suppress(OSError), Image.open(fp) as im:
            arr_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr_rgb is None or arr_rgb.ndim != 3:
            continue

        img_h, img_w = arr_rgb.shape[:2]
        img_ar = float(img_w) / float(max(1, img_h))
        raw_dets = detect_persons_onnx(arr_rgb, score_thr=0.25, iou_thr=0.45)
        fg_dets = [
            d
            for d in raw_dets
            if not _is_edge_occluder(d[:4]) and not _is_background_crowd(d[:4], img_ar, strict=True)
        ]
        if not fg_dets:
            continue

        best_grapple_sc = -1.0
        best_grapple_hist: np.ndarray | None = None
        grapple_boxes: list[tuple[float, float, float, float]] = []

        # Single squat/wide entangled grappling boxes
        for d in fg_dets:
            box = d[:4]
            px_ar = _box_px_aspect(box, img_ar)
            bw = box[2] - box[0]
            bh = box[3] - box[1]
            area = bw * bh
            cx = 0.5 * (box[0] + box[2])
            depth_w = max(0.10, (box[3] - 0.30) / 0.55) ** 1.4
            center_w = 0.30 + 0.70 * math.exp(-0.5 * ((cx - 0.50) / 0.32) ** 2)
            base_w = (min(area, 0.16) ** 0.6) * depth_w * center_w
            if px_ar < 1.85 and bw >= 0.06:
                sc = base_w * 2.5
                grapple_boxes.append(box)
                if sc > best_grapple_sc:
                    best_grapple_sc = sc
                    best_grapple_hist = _compute_box_color_hist(arr_rgb, box, inset=0.15)
            fallback_hists.append((base_w, _compute_box_color_hist(arr_rgb, box, inset=0.15)))

        # Closely-adjacent / overlapping foreground pairs
        for i in range(len(fg_dets)):
            for j in range(i + 1, len(fg_dets)):
                bi = fg_dets[i][:4]
                bj = fg_dets[j][:4]
                gap = _horiz_gap(bi, bj)
                depth_diff = abs(bi[3] - bj[3])
                if gap < 0.08 and depth_diff < 0.10:
                    ux0 = min(bi[0], bj[0])
                    uy0 = min(bi[1], bj[1])
                    ux1 = max(bi[2], bj[2])
                    uy1 = max(bi[3], bj[3])
                    if ux1 - ux0 > 0.55:
                        continue
                    area = (ux1 - ux0) * (uy1 - uy0)
                    cx = 0.5 * (ux0 + ux1)
                    depth_w = max(0.10, (uy1 - 0.30) / 0.55) ** 1.4
                    center_w = 0.30 + 0.70 * math.exp(-0.5 * ((cx - 0.50) / 0.32) ** 2)
                    ar_i = _box_px_aspect(bi, img_ar)
                    ar_j = _box_px_aspect(bj, img_ar)
                    both_tall = ar_i >= 2.20 and ar_j >= 2.20
                    pair_mult = 0.9 if both_tall else 1.8
                    sc = (min(area, 0.18) ** 0.6) * depth_w * center_w * pair_mult
                    grapple_boxes.append((ux0, uy0, ux1, uy1))
                    if sc > best_grapple_sc:
                        hi = _compute_box_color_hist(arr_rgb, bi, inset=0.15)
                        hj = _compute_box_color_hist(arr_rgb, bj, inset=0.15)
                        ai = (bi[2] - bi[0]) * (bi[3] - bi[1])
                        aj = (bj[2] - bj[0]) * (bj[3] - bj[1])
                        comb = (ai * hi + aj * hj) / max(1e-6, ai + aj)
                        best_grapple_sc = sc
                        best_grapple_hist = comb / max(1e-6, float(np.sum(comb)))

        if best_grapple_hist is not None and best_grapple_sc > 0.0:
            athlete_hists.append((best_grapple_sc, best_grapple_hist))

        # Isolated tall upright standing referee detections in the mat band
        has_grapple = len(grapple_boxes) > 0
        for idx_i, det in enumerate(fg_dets):
            box = det[:4]
            px_ar = _box_px_aspect(box, img_ar)
            bh = box[3] - box[1]
            if px_ar < 2.25 or bh < 0.20 or box[3] < 0.38 or box[3] > 0.92:
                continue
            isolated = True
            for idx_j, other in enumerate(fg_dets):
                if idx_i == idx_j:
                    continue
                ob = other[:4]
                if _box_iou(box, ob) >= 0.05 or _horiz_gap(box, ob) < 0.02:
                    isolated = False
                    break
            if not isolated:
                continue
            if not has_grapple and px_ar < 2.55:
                continue
            ref_hist = _compute_box_color_hist(arr_rgb, box, inset=0.15)
            ref_w = min(0.12, (box[2] - box[0]) * bh) ** 0.5 * (1.5 if has_grapple else 0.7)
            referee_hists.append((ref_w, ref_hist))

    chosen_ath = athlete_hists if athlete_hists else fallback_hists
    if not chosen_ath:
        return None

    ath_acc = np.zeros(64, dtype=np.float32)
    ath_w_sum = 0.0
    for w_i, h_i in chosen_ath:
        ath_acc += float(w_i) * h_i
        ath_w_sum += float(w_i)
    athlete_hist = ath_acc / max(1e-6, ath_w_sum)
    athlete_hist /= max(1e-6, float(np.sum(athlete_hist)))

    referee_hist: np.ndarray | None = None
    if len(referee_hists) >= 2:
        ref_acc = np.zeros(64, dtype=np.float32)
        ref_w_sum = 0.0
        for w_i, h_i in referee_hists:
            ref_acc += float(w_i) * h_i
            ref_w_sum += float(w_i)
        cand_ref = ref_acc / max(1e-6, ref_w_sum)
        cand_ref /= max(1e-6, float(np.sum(cand_ref)))
        # Keep referee profile whenever visually distinguishable from the athletes
        if _bhattacharyya(cand_ref, athlete_hist) < 0.985:
            referee_hist = cand_ref

    return AthleteAppearanceProfile(
        athlete_hist=athlete_hist.astype(np.float32),
        referee_hist=referee_hist.astype(np.float32) if referee_hist is not None else None,
        gi_hints=hints,
    )


def _gaussian_smooth_1d(values: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase bidirectional Gaussian filter with edge-replicated boundary padding."""
    if values.size <= 2 or sigma <= 1e-4:
        return values.copy()
    radius = max(1, math.ceil(3.0 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    kernel /= float(np.sum(kernel))
    padded = np.pad(values.astype(np.float64), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _velocity_limit_symmetric(
    times: list[float],
    values: np.ndarray,
    max_speed: float,
) -> np.ndarray:
    """Applies zero-lag symmetric velocity limiting preserving the exact max_speed bound."""
    n = values.size
    if n <= 1 or max_speed <= 0.0:
        return values.copy()

    fwd = values.astype(np.float64).copy()
    for i in range(1, n):
        dt = max(0.05, float(times[i] - times[i - 1]))
        max_delta = max_speed * dt
        delta = fwd[i] - fwd[i - 1]
        if delta > max_delta:
            fwd[i] = fwd[i - 1] + max_delta
        elif delta < -max_delta:
            fwd[i] = fwd[i - 1] - max_delta

    bwd = values.astype(np.float64).copy()
    for i in range(n - 2, -1, -1):
        dt = max(0.05, float(times[i + 1] - times[i]))
        max_delta = max_speed * dt
        delta = bwd[i] - bwd[i + 1]
        if delta > max_delta:
            bwd[i] = bwd[i + 1] + max_delta
        elif delta < -max_delta:
            bwd[i] = bwd[i + 1] - max_delta

    return 0.5 * (fwd + bwd)


def build_smooth_gimbal_path(
    times: list[float],
    padded_boxes: list[tuple[float, float, float, float]],
    *,
    cw_norm: float,
    ch_norm: float,
    dur_sec: float,
    max_pan_speed: float = 0.16,
    deadband: float = 0.055,
) -> list[tuple[float, float, float]]:
    """Builds a C2-smooth deadband gimbal path guaranteed to contain padded athlete boxes."""
    n = min(len(times), len(padded_boxes))
    if n == 0:
        return []

    half_w = 0.5 * max(0.02, min(1.0, float(cw_norm)))
    half_h = 0.5 * max(0.02, min(1.0, float(ch_norm)))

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

    def _desired_center(
        box: tuple[float, float, float, float],
        bounds: tuple[float, float, float, float],
    ) -> tuple[float, float]:
        px0, py0, px1, py1 = box
        min_cx, max_cx, min_cy, max_cy = bounds
        des_cx = max(min_cx, min(max_cx, 0.5 * (px0 + px1)))
        des_cy = 0.5 * (py0 + py1)
        if ch_norm < 0.98:
            # Ground zoomed crops on athletes and mat floor instead of empty ceiling rafters
            grounded_cy = py0 + 0.34 * ch_norm
            des_cy = max(des_cy, grounded_cy)
        des_cy = max(min_cy, min(max_cy, des_cy))
        return des_cx, des_cy

    used_times = [float(times[i]) for i in range(n)]
    used_boxes = [padded_boxes[i] for i in range(n)]
    bounds_list = [_safe_bounds(b) for b in used_boxes]

    hold_cx, hold_cy = _desired_center(used_boxes[0], bounds_list[0])
    dead_x = np.empty(n, dtype=np.float64)
    dead_y = np.empty(n, dtype=np.float64)

    for i in range(n):
        min_cx, max_cx, min_cy, max_cy = bounds_list[i]
        des_cx, des_cy = _desired_center(used_boxes[i], bounds_list[i])

        if min_cx <= hold_cx <= max_cx and abs(des_cx - hold_cx) < deadband:
            hold_cx = hold_cx + 0.10 * (des_cx - hold_cx)
        else:
            hold_cx = 0.60 * des_cx + 0.40 * hold_cx
        hold_cx = max(min_cx, min(max_cx, hold_cx))

        if min_cy <= hold_cy <= max_cy and abs(des_cy - hold_cy) < deadband:
            hold_cy = hold_cy + 0.10 * (des_cy - hold_cy)
        else:
            hold_cy = 0.60 * des_cy + 0.40 * hold_cy
        hold_cy = max(min_cy, min(max_cy, hold_cy))

        dead_x[i] = hold_cx
        dead_y[i] = hold_cy

    # Bidirectional Gaussian -> symmetric velocity limit -> light C2 Gaussian polish
    sm_x = _gaussian_smooth_1d(dead_x, sigma=1.6)
    sm_y = _gaussian_smooth_1d(dead_y, sigma=1.6)

    sm_x = _velocity_limit_symmetric(used_times, sm_x, max_pan_speed)
    sm_y = _velocity_limit_symmetric(used_times, sm_y, max_pan_speed)

    sm_x = _gaussian_smooth_1d(sm_x, sigma=0.95)
    sm_y = _gaussian_smooth_1d(sm_y, sigma=0.95)

    # Soft containment clamp guarantees athletes stay framed despite smoothing lag
    contained: list[tuple[float, float, float]] = []
    for i in range(n):
        min_cx, max_cx, min_cy, max_cy = bounds_list[i]
        cx_i = max(min_cx, min(max_cx, float(sm_x[i])))
        cy_i = max(min_cy, min(max_cy, float(sm_y[i])))
        contained.append((round(used_times[i], 3), round(cx_i, 4), round(cy_i, 4)))

    end_t = round(max(0.0, float(dur_sec)), 3)
    if contained[0][0] > 0.001:
        contained.insert(0, (0.0, contained[0][1], contained[0][2]))
    else:
        contained[0] = (0.0, contained[0][1], contained[0][2])

    if contained[-1][0] < end_t - 0.001:
        contained.append((end_t, contained[-1][1], contained[-1][2]))
    else:
        contained[-1] = (max(end_t, contained[-1][0]), contained[-1][1], contained[-1][2])

    return contained


@dataclass
class _FrameCandidate:
    """Scored candidate grappling box on a single video frame."""

    box: tuple[float, float, float, float]
    unary: float
    kind: str
    is_bridge: bool = False
    bridge_run: int = 0


def _build_frame_candidates(
    arr_rgb: np.ndarray,
    raw_dets: list[tuple[float, float, float, float, float]],
    profile: AthleteAppearanceProfile | None,
) -> list[_FrameCandidate]:
    """Builds and scores single-entangled, two-person union, and single-person candidates."""
    img_h, img_w = arr_rgb.shape[:2]
    img_ar = float(img_w) / float(max(1, img_h))

    persons = [
        d
        for d in raw_dets
        if not _is_edge_occluder(d[:4]) and not _is_background_crowd(d[:4], img_ar, strict=False)
    ]
    if not persons:
        return []

    person_info: list[dict[str, Any]] = []
    for det in persons:
        box = det[:4]
        det_score = float(det[4])
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        area = bw * bh
        px_ar = _box_px_aspect(box, img_ar)
        hist = _compute_box_color_hist(arr_rgb, box, inset=0.15)
        ath_sim = _bhattacharyya(hist, profile.athlete_hist) if profile is not None else 0.5
        ref_sim = (
            _bhattacharyya(hist, profile.referee_hist)
            if (profile is not None and profile.referee_hist is not None)
            else 0.0
        )
        is_ref_like = (
            px_ar >= 2.15
            and profile is not None
            and profile.referee_hist is not None
            and ref_sim > ath_sim + 0.015
        )
        person_info.append(
            {
                "box": box,
                "score": det_score,
                "bw": bw,
                "bh": bh,
                "area": area,
                "px_ar": px_ar,
                "hist": hist,
                "ath_sim": ath_sim,
                "ref_sim": ref_sim,
                "is_ref_like": is_ref_like,
            }
        )

    candidates: list[_FrameCandidate] = []
    gi_hints = profile.gi_hints if profile is not None else ("", "")
    has_ref = profile is not None and profile.referee_hist is not None

    # (a) Single detections: entangled squat grapple boxes vs single upright detections
    for info in person_info:
        box = info["box"]
        px_ar = info["px_ar"]
        area = info["area"]
        cx = 0.5 * (box[0] + box[2])
        y1 = box[3]
        ath_sim = info["ath_sim"]
        ref_sim = info["ref_sim"]
        is_ref_like = info["is_ref_like"]

        depth_term = 1.35 * max(0.0, min(1.0, (y1 - 0.30) / 0.65))
        center_term = 0.55 * math.exp(-0.5 * ((cx - 0.50) / 0.30) ** 2)
        size_term = 0.85 * min(1.0, (area / 0.16) ** 0.5)
        conf_term = 0.20 * min(1.0, info["score"])
        gi_term = 0.20 * _gi_hint_compatibility(arr_rgb, [box], gi_hints)

        if px_ar < 1.90:
            kind = "entangled"
            geom_term = 1.45 if px_ar < 1.55 else 1.20
            app_term = 2.00 * ath_sim if profile is not None else 0.0
            contrast_term = 1.60 * (ath_sim - ref_sim) if has_ref else 0.0
            ref_pen = 0.0
            if has_ref and px_ar >= 1.65:
                ref_pen = -0.80 * max(0.0, ref_sim - ath_sim)
        else:
            kind = "single"
            geom_term = -0.25 if px_ar < 2.25 else -0.95
            if box[1] <= 0.02 and px_ar >= 1.90:
                geom_term -= 0.75
            app_term = 1.80 * ath_sim if profile is not None else 0.0
            contrast_term = 1.80 * (ath_sim - ref_sim) if has_ref else 0.0
            ref_pen = 0.0
            if has_ref:
                ref_pen = -2.20 * max(0.0, ref_sim - ath_sim + 0.02)
                if is_ref_like:
                    ref_pen -= 1.00

        unary = (
            geom_term
            + depth_term
            + center_term
            + size_term
            + conf_term
            + app_term
            + contrast_term
            + ref_pen
            + gi_term
        )
        candidates.append(_FrameCandidate(box=box, unary=unary, kind=kind))

    # (b) Two-person engagement unions (strictly pairs, never absorbing a 3rd referee box)
    n_p = len(person_info)
    for i in range(n_p):
        pi = person_info[i]
        bi = pi["box"]
        for j in range(i + 1, n_p):
            pj = person_info[j]
            bj = pj["box"]

            gap = _horiz_gap(bi, bj)
            if gap > 0.24:
                continue
            if abs(bi[3] - bj[3]) > 0.16:
                continue
            min_bw = min(pi["bw"], pj["bw"])
            area_ratio = min(pi["area"], pj["area"]) / max(1e-5, max(pi["area"], pj["area"]))
            if min_bw < 0.045 or (area_ratio < 0.14 and gap > 0.0):
                continue

            ux0 = min(bi[0], bj[0])
            uy0 = min(bi[1], bj[1])
            ux1 = max(bi[2], bj[2])
            uy1 = max(bi[3], bj[3])
            uw = ux1 - ux0
            uh = uy1 - uy0
            if uw > 0.74:
                continue
            if (bi[1] <= 0.02 and pi["px_ar"] >= 1.95) or (bj[1] <= 0.02 and pj["px_ar"] >= 1.95):
                continue

            ubox = (ux0, uy0, ux1, uy1)
            uarea = uw * uh
            ucx = 0.5 * (ux0 + ux1)
            depth_term = 1.35 * max(0.0, min(1.0, (uy1 - 0.30) / 0.65))
            center_term = 0.55 * math.exp(-0.5 * ((ucx - 0.50) / 0.30) ** 2)
            size_term = 0.90 * min(1.0, (uarea / 0.18) ** 0.5)
            conf_term = 0.20 * min(1.0, 0.5 * (pi["score"] + pj["score"]))
            gi_term = 0.20 * _gi_hint_compatibility(arr_rgb, [bi, bj], gi_hints)

            # Two distinct overlapping/close non-referee grapplers beat a single-athlete crop
            both_grappling = pi["px_ar"] < 1.90 and pj["px_ar"] < 1.90
            base_pair_geom = 1.85 if (both_grappling and gap <= 0.10) else 1.55
            geom_term = base_pair_geom - 1.35 * max(0.0, gap - 0.04)

            # Combined pixel histogram matches dual-gi athlete profiles (e.g. white + blue) cleanly
            if profile is not None:
                comb_hist = (pi["area"] * pi["hist"] + pj["area"] * pj["hist"]) / max(
                    1e-6, pi["area"] + pj["area"]
                )
                comb_hist = comb_hist / max(1e-6, float(np.sum(comb_hist)))
                comb_ath = _bhattacharyya(comb_hist, profile.athlete_hist)
                app_term = 2.05 * comb_ath
                if has_ref:
                    min_contrast = min(pi["ath_sim"] - pi["ref_sim"], pj["ath_sim"] - pj["ref_sim"])
                    mean_contrast = 0.5 * (
                        (pi["ath_sim"] - pi["ref_sim"]) + (pj["ath_sim"] - pj["ref_sim"])
                    )
                    contrast_term = 2.00 * (0.55 * min_contrast + 0.45 * mean_contrast)
                else:
                    contrast_term = 0.0
            else:
                app_term = 0.0
                contrast_term = 0.0

            ref_pen = 0.0
            if pi["is_ref_like"] or pj["is_ref_like"]:
                ref_pen -= 1.95
            # Prevent an already-entangled ground pair from absorbing a nearby standing referee
            if (pi["px_ar"] < 1.70 and pj["px_ar"] >= 2.20) or (
                pj["px_ar"] < 1.70 and pi["px_ar"] >= 2.20
            ):
                tall_p = pj if pj["px_ar"] >= 2.20 else pi
                if gap > 0.015 or _box_iou(bi, bj) < 0.04:
                    ref_pen -= 1.35
                    if has_ref:
                        ref_pen -= 1.50 * max(0.0, tall_p["ref_sim"] - tall_p["ath_sim"] + 0.02)

            unary = (
                geom_term
                + depth_term
                + center_term
                + size_term
                + conf_term
                + app_term
                + contrast_term
                + ref_pen
                + gi_term
            )
            candidates.append(_FrameCandidate(box=ubox, unary=unary, kind="pair"))

    candidates.sort(key=lambda c: c.unary, reverse=True)
    return candidates[:12]


def _solve_viterbi_track(
    frame_cands: list[list[_FrameCandidate]],
) -> list[tuple[float, float, float, float]] | None:
    """Solves globally optimal athlete-pair sequence across frames with occlusion bridging."""
    n_frames = len(frame_cands)
    if n_frames == 0:
        return None
    if not any(frame_cands):
        return None

    # Build DP lattice with carry-forward occlusion-bridge states
    dp_states: list[list[_FrameCandidate]] = []
    dp_scores: list[list[float]] = []
    dp_back: list[list[int]] = []

    def _box_metrics(box: tuple[float, float, float, float]) -> tuple[float, float, float]:
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        area = max(1e-4, (box[2] - box[0]) * (box[3] - box[1]))
        return cx, cy, area

    def _trans_cost(
        prev_box: tuple[float, float, float, float],
        curr_box: tuple[float, float, float, float],
    ) -> float:
        pcx, pcy, parea = _box_metrics(prev_box)
        ccx, ccy, carea = _box_metrics(curr_box)
        dist2 = (ccx - pcx) ** 2 + (ccy - pcy) ** 2
        area_log = math.log(carea / parea)
        return 18.0 * dist2 + 0.35 * (area_log * area_log)

    # Find first frame with detections to seed initial states if frame 0 is empty
    first_nonempty = next(i for i, c in enumerate(frame_cands) if c)

    for t in range(n_frames):
        real_cands = list(frame_cands[t])
        states_t: list[_FrameCandidate] = list(real_cands)

        if t == 0:
            # Always include up to 2 lookahead bridge seeds from early frames so a missing
            # opening-frame detection cannot hijack frame 0 onto a bystander or referee
            lookahead_pool: list[_FrameCandidate] = []
            for future_t in range(1, min(n_frames, 4)):
                for fc in frame_cands[future_t][:2]:
                    if fc.kind in ("entangled", "pair") or not states_t:
                        lookahead_pool.append(fc)
            lookahead_pool.sort(key=lambda c: c.unary, reverse=True)
            if not states_t:
                for seed in frame_cands[first_nonempty][:3]:
                    states_t.append(
                        _FrameCandidate(
                            box=seed.box,
                            unary=seed.unary - 0.50,
                            kind="bridge",
                            is_bridge=True,
                            bridge_run=1,
                        )
                    )
            else:
                for seed in lookahead_pool[:2]:
                    states_t.append(
                        _FrameCandidate(
                            box=seed.box,
                            unary=seed.unary - 0.65,
                            kind="bridge",
                            is_bridge=True,
                            bridge_run=1,
                        )
                    )
            dp_states.append(states_t)
            dp_scores.append([s.unary for s in states_t])
            dp_back.append([-1 for _ in states_t])
            continue

        prev_states = dp_states[t - 1]
        prev_scores = dp_scores[t - 1]

        # Carry forward up to 3 top-scoring previous states as occlusion bridges
        prev_order = sorted(range(len(prev_states)), key=lambda idx: prev_scores[idx], reverse=True)
        for p_idx in prev_order[:3]:
            ps = prev_states[p_idx]
            next_run = ps.bridge_run + 1 if ps.is_bridge else 1
            if next_run <= 4 or not real_cands:
                bridge_unary = ps.unary - (0.55 if next_run == 1 else 0.70)
                states_t.append(
                    _FrameCandidate(
                        box=ps.box,
                        unary=bridge_unary,
                        kind="bridge",
                        is_bridge=True,
                        bridge_run=next_run,
                    )
                )

        scores_t: list[float] = []
        back_t: list[int] = []
        for curr in states_t:
            best_sc = -1e18
            best_p = 0
            for p_idx, prev in enumerate(prev_states):
                sc = prev_scores[p_idx] + curr.unary - _trans_cost(prev.box, curr.box)
                if sc > best_sc:
                    best_sc = sc
                    best_p = p_idx
            scores_t.append(best_sc)
            back_t.append(best_p)

        dp_states.append(states_t)
        dp_scores.append(scores_t)
        dp_back.append(back_t)

    # Backtrack optimal path
    best_last = int(np.argmax(dp_scores[-1]))
    chosen_states: list[_FrameCandidate] = [dp_states[-1][best_last]]
    cur_idx = best_last
    for t in range(n_frames - 1, 0, -1):
        cur_idx = dp_back[t][cur_idx]
        chosen_states.append(dp_states[t - 1][cur_idx])
    chosen_states.reverse()

    # Interpolate smoothly across bridged occlusion frames between nearest real detections
    real_indices = [i for i, st in enumerate(chosen_states) if not st.is_bridge]
    if not real_indices:
        return [st.box for st in chosen_states]

    boxes = [st.box for st in chosen_states]
    for i, st in enumerate(chosen_states):
        if not st.is_bridge:
            continue
        left_candidates = [r for r in real_indices if r < i]
        right_candidates = [r for r in real_indices if r > i]
        if left_candidates and right_candidates:
            li = left_candidates[-1]
            ri = right_candidates[0]
            alpha = float(i - li) / float(ri - li)
            lb = boxes[li]
            rb = boxes[ri]
            boxes[i] = (
                lb[0] + alpha * (rb[0] - lb[0]),
                lb[1] + alpha * (rb[1] - lb[1]),
                lb[2] + alpha * (rb[2] - lb[2]),
                lb[3] + alpha * (rb[3] - lb[3]),
            )
        elif left_candidates:
            boxes[i] = boxes[left_candidates[-1]]
        else:
            boxes[i] = boxes[right_candidates[0]]

    return boxes


def _compute_smart_crop_dims(
    padded_boxes: list[tuple[float, float, float, float]],
    *,
    src_w: int,
    src_h: int,
    fg_w: int,
    fg_h: int,
) -> tuple[int, int]:
    """Computes even-pixel (cw, ch) with full-height 9:16 default and gentle zoom on distant shots."""
    sw = max(2, int(src_w))
    sh = max(2, int(src_h))
    src_ar = float(sw) / float(sh)
    fg_ar = float(max(1, int(fg_w))) / float(max(1, int(fg_h)))

    p90_w = float(np.percentile([b[2] - b[0] for b in padded_boxes], 90))
    p95_w = float(np.percentile([b[2] - b[0] for b in padded_boxes], 95))
    p95_h = float(np.percentile([b[3] - b[1] for b in padded_boxes], 95))

    if src_ar > 1.2 and fg_ar < 1.0:
        full_w_norm = min(1.0, fg_ar / src_ar)
        if p95_w < 0.24 and p95_h < 0.48:
            req_h = max(0.72, min(1.0, max(p95_h * 1.15, (p95_w * 1.15) * src_ar / fg_ar)))
            ch_norm = req_h
            cw_norm = min(1.0, ch_norm * fg_ar / src_ar)
        elif p90_w > 0.42:
            # Close-up wide-span grapple exceeds a strict 9:16 slice: widen crop cleanly
            # so highlight_reel.py frames BOTH athletes head-to-toe over blurred ambient bleed.
            ch_norm = 1.0
            cw_norm = min(0.84, max(full_w_norm, p90_w * 1.04))
        else:
            ch_norm = 1.0
            cw_norm = full_w_norm
    elif fg_ar >= 1.0:
        req_w = max(p95_w * 1.15, (p95_h * 1.15) * fg_ar / src_ar)
        cw_norm = max(0.42, min(0.94, req_w))
        ch_norm = cw_norm * src_ar / fg_ar
        if ch_norm > 1.0:
            ch_norm = 1.0
            cw_norm = min(1.0, ch_norm * fg_ar / src_ar)
    else:
        ch_norm = max(0.72, min(1.0, max(p95_h * 1.15, (p95_w * 1.15) * src_ar / fg_ar)))
        cw_norm = min(1.0, ch_norm * fg_ar / src_ar)

    cw = max(2, min(sw, round(cw_norm * sw) & ~1))
    ch = max(2, min(sh, round(ch_norm * sh) & ~1))
    return cw, ch


def track_athletes_onnx(
    video_path: Path,
    *,
    start_sec: float,
    dur_sec: float,
    ffmpeg_bin: str,
    tmp_dir: Path,
    clip_idx: int,
    profile: AthleteAppearanceProfile | None,
    src_w: int,
    src_h: int,
    fg_w: int,
    fg_h: int,
) -> tuple[tuple[int, int, int, int], list[tuple[float, float, float]]] | None:
    """Tracks grappling athletes via ONNX YOLOX-Nano + Viterbi DP and returns crop rect + gimbal path."""
    if not is_onnx_tracker_available():
        return None
    if dur_sec <= 0.2 or src_w < 4 or src_h < 4 or fg_w < 2 or fg_h < 2:
        return None

    max_frames = 36
    sample_fps = min(2.5, float(max_frames - 2) / max(1.0, float(dur_sec)))
    sample_fps = max(0.5, sample_fps)
    pattern = tmp_dir / f"onnxtrack_{clip_idx:02d}_%03d.jpg"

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
            f"fps={sample_fps:.3f},scale=640:-2",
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

    frame_files = sorted(tmp_dir.glob(f"onnxtrack_{clip_idx:02d}_*.jpg"))[:max_frames]
    if len(frame_files) < 2:
        return None

    frame_cands: list[list[_FrameCandidate]] = []
    valid_count = 0
    for fp in frame_files:
        arr_rgb: np.ndarray | None = None
        with contextlib.suppress(OSError), Image.open(fp) as im:
            arr_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr_rgb is None or arr_rgb.ndim != 3:
            frame_cands.append([])
            continue
        raw_dets = detect_persons_onnx(arr_rgb, score_thr=0.22, iou_thr=0.45)
        cands = _build_frame_candidates(arr_rgb, raw_dets, profile)
        if cands:
            valid_count += 1
        frame_cands.append(cands)

    if valid_count == 0:
        return None

    track = _solve_viterbi_track(frame_cands)
    if not track:
        return None

    # 3-frame rolling median eliminates single-frame detector jitter
    m = len(track)
    smooth_boxes: list[tuple[float, float, float, float]] = [
        (
            float(np.median([track[j][0] for j in range(max(0, i - 1), min(m, i + 2))])),
            float(np.median([track[j][1] for j in range(max(0, i - 1), min(m, i + 2))])),
            float(np.median([track[j][2] for j in range(max(0, i - 1), min(m, i + 2))])),
            float(np.median([track[j][3] for j in range(max(0, i - 1), min(m, i + 2))])),
        )
        for i in range(m)
    ]

    # Asymmetric athlete padding: extra headroom above heads and comfortable body margins
    padded: list[tuple[float, float, float, float]] = []
    for x0, y0, x1, y1 in smooth_boxes:
        bw = max(0.01, x1 - x0)
        bh = max(0.01, y1 - y0)
        px0 = max(0.0, x0 - max(0.035, bw * 0.16))
        px1 = min(1.0, x1 + max(0.035, bw * 0.16))
        py0 = max(0.0, y0 - max(0.04, bh * 0.18))
        py1 = min(1.0, y1 + max(0.025, bh * 0.10))
        padded.append((px0, py0, px1, py1))

    cw, ch = _compute_smart_crop_dims(padded, src_w=src_w, src_h=src_h, fg_w=fg_w, fg_h=fg_h)
    cw_norm_eff = float(cw) / float(src_w)
    ch_norm_eff = float(ch) / float(src_h)

    step_dt = float(dur_sec) / float(max(1, m))
    times = [min(float(dur_sec), (i + 0.5) * step_dt) for i in range(m)]
    trajectory = build_smooth_gimbal_path(
        times,
        padded,
        cw_norm=cw_norm_eff,
        ch_norm=ch_norm_eff,
        dur_sec=float(dur_sec),
    )
    if not trajectory:
        return None

    init_cx = trajectory[0][1]
    init_cy = trajectory[0][2]
    cx_px = max(0, min(src_w - cw, round(init_cx * src_w - cw * 0.5)))
    cy_px = max(0, min(src_h - ch, round(init_cy * src_h - ch * 0.5)))
    return (cw, ch, cx_px, cy_px), trajectory
