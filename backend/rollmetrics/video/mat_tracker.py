"""Dynamic foreground-athlete tracking crop, outer-mat dimming, and referee-aware 720p rendering."""

from __future__ import annotations

import importlib
import json
import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter
from pydantic import BaseModel, Field

from rollmetrics.evals.scoreboard_bench.ref_ablation import detect_standing_referee_box
from rollmetrics.video.ingest import resolve_binary

Box4 = tuple[float, float, float, float]
PersonDetector = Callable[[np.ndarray], list[tuple[float, float, float, float, float]]]

DEFAULT_SAMPLE_FPS = 2.0
DEFAULT_EMA_ALPHA = 0.22
DEFAULT_MARGIN_RATIO = 0.35
DEFAULT_BG_BRIGHTNESS = 0.30
DEFAULT_MIN_WIDTH = 0.40
DEFAULT_MIN_HEIGHT = 0.40
DEFAULT_FALLBACK_BOX: Box4 = (0.15, 0.15, 0.85, 0.85)


class TrajectoryFrame(BaseModel):
    """Per-sample athlete union box, EMA-smoothed crop window, and optional referee box."""

    timestamp_sec: float
    raw_box: Box4
    smooth_box: Box4
    active_roi: Box4
    referee_box: Box4 | None = None
    athlete_count: int = 0


class MatTrajectory(BaseModel):
    """Smoothed virtual-camera trajectory sampled across a grappling match clip."""

    video_path: str
    backend: Literal["ultralytics", "opencv", "numpy"]
    sample_fps: float = DEFAULT_SAMPLE_FPS
    ema_alpha: float = DEFAULT_EMA_ALPHA
    margin_ratio: float = DEFAULT_MARGIN_RATIO
    source_width: int
    source_height: int
    duration_sec: float
    frames: list[TrajectoryFrame] = Field(default_factory=list)


class TrackedVideoResult(BaseModel):
    """Summary metadata returned after rendering a tracked 720p match video."""

    input_path: Path
    output_path: Path
    backend: Literal["ultralytics", "opencv", "numpy"]
    ref_mode: Literal["visible", "masked"]
    output_width: int
    output_height: int
    output_fps: float
    frames_rendered: int
    ref_inset_frames: int = 0
    ref_masked_frames: int = 0
    trajectory: MatTrajectory


def _even_int(val: float, minimum: int = 2) -> int:
    rounded = max(minimum, round(val))
    return rounded if rounded % 2 == 0 else rounded + 1


def _clamp_box(box: Box4) -> Box4:
    x0 = max(0.0, min(0.99, float(box[0])))
    y0 = max(0.0, min(0.99, float(box[1])))
    x1 = max(x0 + 0.01, min(1.0, float(box[2])))
    y1 = max(y0 + 0.01, min(1.0, float(box[3])))
    return (round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5))


def _box_area(box: Box4) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _box_center(box: Box4) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _intersection_area(a: Box4, b: Box4) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _union_box(boxes: list[Box4]) -> Box4:
    return _clamp_box(
        (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
    )


def expand_and_clamp_box(
    box: Box4,
    *,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    min_width: float = DEFAULT_MIN_WIDTH,
    min_height: float = DEFAULT_MIN_HEIGHT,
    source_aspect: float | None = None,
    target_aspect: float | None = None,
) -> Box4:
    """Expands a normalized box by margin_ratio, enforces min size, and optionally matches aspect."""
    x0, y0, x1, y1 = _clamp_box(box)
    cx, cy = _box_center((x0, y0, x1, y1))
    w = max(min_width, min(1.0, (x1 - x0) * (1.0 + max(0.0, margin_ratio))))
    h = max(min_height, min(1.0, (y1 - y0) * (1.0 + max(0.0, margin_ratio))))

    if source_aspect and target_aspect and source_aspect > 0 and target_aspect > 0:
        norm_ratio = target_aspect / source_aspect
        if w / max(h, 1e-6) < norm_ratio:
            w = min(1.0, h * norm_ratio)
            h = min(1.0, w / norm_ratio)
        else:
            h = min(1.0, w / norm_ratio)
            w = min(1.0, h * norm_ratio)

    nx0 = max(0.0, min(1.0 - w, cx - 0.5 * w))
    ny0 = max(0.0, min(1.0 - h, cy - 0.5 * h))
    return _clamp_box((nx0, ny0, nx0 + w, ny0 + h))


def smooth_box_sequence(boxes: list[Box4], *, alpha: float = DEFAULT_EMA_ALPHA) -> list[Box4]:
    """Applies causal exponential moving average smoothing to a sequence of normalized boxes."""
    if not boxes:
        return []
    a = max(0.01, min(1.0, float(alpha)))
    smoothed: list[Box4] = [_clamp_box(boxes[0])]
    for raw in boxes[1:]:
        prev = smoothed[-1]
        cur = _clamp_box(raw)
        blended = (
            a * cur[0] + (1.0 - a) * prev[0],
            a * cur[1] + (1.0 - a) * prev[1],
            a * cur[2] + (1.0 - a) * prev[2],
            a * cur[3] + (1.0 - a) * prev[3],
        )
        smoothed.append(_clamp_box(blended))
    return smoothed


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s)
        return float(num_s) / den if den > 0 else 30.0
    return float(rate_str)


def _probe_video(video_path: Path) -> tuple[int, int, float, float]:
    """Returns (width, height, fps, duration_sec) using ffprobe."""
    ffprobe = resolve_binary("ffprobe")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,duration:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise ValueError(f"No video stream found in {video_path}")
    stream = streams[0]
    width = int(stream["width"])
    height = int(stream["height"])
    fps = _parse_fps(str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"))
    if fps <= 0 or fps > 240:
        fps = _parse_fps(str(stream.get("r_frame_rate") or "30/1"))
    dur_raw = stream.get("duration") or (payload.get("format") or {}).get("duration") or 0.0
    duration_sec = max(0.0, float(dur_raw))
    return width, height, fps, duration_sec


def _sample_video_frames(
    video_path: Path,
    *,
    src_width: int,
    src_height: int,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    max_width: int = 640,
) -> list[tuple[float, np.ndarray]]:
    """Extracts RGB24 frames at sample_fps via a single streaming ffmpeg pipe."""
    ffmpeg = resolve_binary("ffmpeg")
    scale_w = min(src_width, max_width)
    scale_w = _even_int(scale_w, minimum=32)
    scale_h = _even_int(src_height * (scale_w / float(max(1, src_width))), minimum=32)

    cmd = [ffmpeg, "-v", "error"]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end_sec is not None and end_sec > start_sec:
        cmd.extend(["-t", f"{end_sec - start_sec:.3f}"])
    cmd.extend(
        [
            "-vf",
            f"fps={sample_fps:.4f},scale={scale_w}:{scale_h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    proc = subprocess.run(cmd, check=True, capture_output=True)
    raw = proc.stdout
    frame_bytes = scale_w * scale_h * 3
    if not raw or frame_bytes <= 0:
        return []

    count = len(raw) // frame_bytes
    frames: list[tuple[float, np.ndarray]] = []
    for idx in range(count):
        offset = idx * frame_bytes
        arr = np.frombuffer(raw, dtype=np.uint8, count=frame_bytes, offset=offset).reshape(
            (scale_h, scale_w, 3)
        )
        ts = round(start_sec + idx / float(sample_fps), 4)
        frames.append((ts, arr.copy()))
    return frames


def _try_import_cv2() -> Any | None:
    try:
        return importlib.import_module("cv2")
    except ImportError:
        return None


def _try_load_ultralytics_detector(model_name: str = "yolo11n-pose.pt") -> PersonDetector | None:
    """Loads ultralytics YOLO11n-pose/seg when installed; returns None if absent."""
    try:
        ultra = importlib.import_module("ultralytics")
    except ImportError:
        return None

    yolo_cls = getattr(ultra, "YOLO", None)
    if yolo_cls is None:
        return None
    try:
        model = yolo_cls(model_name)
    except (OSError, RuntimeError, ValueError):
        return None

    def _detect(frame_rgb: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        h, w = frame_rgb.shape[:2]
        if h <= 0 or w <= 0:
            return []
        results = model.predict(frame_rgb, classes=[0], verbose=False)
        out: list[tuple[float, float, float, float, float]] = []
        for res in results or []:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            xyxy = getattr(boxes, "xyxy", None)
            confs = getattr(boxes, "conf", None)
            if xyxy is None:
                continue
            xyxy_arr = np.asarray(xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else xyxy, dtype=np.float32)
            conf_arr = (
                np.asarray(confs.cpu().numpy() if hasattr(confs, "cpu") else confs, dtype=np.float32)
                if confs is not None
                else np.ones(len(xyxy_arr), dtype=np.float32)
            )
            for row, conf in zip(xyxy_arr, conf_arr, strict=False):
                if len(row) < 4:
                    continue
                x0 = max(0.0, min(1.0, float(row[0]) / w))
                y0 = max(0.0, min(1.0, float(row[1]) / h))
                x1 = max(0.0, min(1.0, float(row[2]) / w))
                y1 = max(0.0, min(1.0, float(row[3]) / h))
                if x1 > x0 + 0.01 and y1 > y0 + 0.01:
                    out.append((x0, y0, x1, y1, float(conf)))
        return out

    return _detect


def _select_grappling_pair_and_referee(
    detections: list[tuple[float, float, float, float, float]],
    prev_center: tuple[float, float],
) -> tuple[Box4 | None, Box4 | None, int]:
    """Selects the two interacting foreground grapplers and optional standing referee."""
    valid: list[tuple[Box4, float]] = []
    for det in detections:
        box = _clamp_box((det[0], det[1], det[2], det[3]))
        conf = float(det[4]) if len(det) >= 5 else 1.0
        area = _box_area(box)
        # Skip tiny distant background detections or ceiling spectators
        if area < 0.006 or box[3] < 0.16:
            continue
        valid.append((box, conf))

    if not valid:
        return None, None, 0

    if len(valid) == 1:
        return valid[0][0], None, 1

    best_pair: tuple[int, int] = (0, 1)
    best_score = -1e9
    for i in range(len(valid)):
        bi, ci = valid[i]
        cxi, cyi = _box_center(bi)
        ai = _box_area(bi)
        for j in range(i + 1, len(valid)):
            bj, cj = valid[j]
            cxj, cyj = _box_center(bj)
            aj = _box_area(bj)
            mid_x = 0.5 * (cxi + cxj)
            mid_y = 0.5 * (cyi + cyj)
            pair_dist = math.hypot(cxi - cxj, cyi - cyj)
            center_dist = math.hypot(mid_x - prev_center[0], mid_y - prev_center[1])
            overlap_bonus = 0.35 if _intersection_area(bi, bj) > 0.0 else 0.0
            score = (
                1.8 * (ai + aj)
                + 0.25 * (ci + cj)
                + overlap_bonus
                - 1.1 * pair_dist
                - 0.8 * center_dist
            )
            if score > best_score:
                best_score = score
                best_pair = (i, j)

    i_idx, j_idx = best_pair
    grappler_union = _union_box([valid[i_idx][0], valid[j_idx][0]])

    # Look for a standing referee among remaining detected persons
    ref_box: Box4 | None = None
    best_ref_score = 0.0
    for idx, (box, conf) in enumerate(valid):
        if idx in (i_idx, j_idx):
            continue
        bw = max(1e-4, box[2] - box[0])
        bh = max(1e-4, box[3] - box[1])
        aspect = bh / bw
        if aspect >= 1.25 and box[1] <= 0.45 and _box_area(box) >= 0.012:
            r_score = aspect * conf * _box_area(box)
            if r_score > best_ref_score:
                best_ref_score = r_score
                ref_box = box

    return grappler_union, ref_box, 2


def _detect_motion_box_opencv(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    prev_center: tuple[float, float],
    cv2_mod: Any,
) -> tuple[Box4 | None, int]:
    """Deterministic OpenCV motion-contour and foreground-centroid tracker fallback."""
    h, w = curr_rgb.shape[:2]
    prev_g = cv2_mod.cvtColor(prev_rgb, cv2_mod.COLOR_RGB2GRAY)
    curr_g = cv2_mod.cvtColor(curr_rgb, cv2_mod.COLOR_RGB2GRAY)
    diff = cv2_mod.absdiff(curr_g, prev_g)
    blurred = cv2_mod.GaussianBlur(diff, (5, 5), 0)
    _, thresh = cv2_mod.threshold(blurred, 18, 255, cv2_mod.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2_mod.dilate(thresh, kernel, iterations=2)

    found = cv2_mod.findContours(dilated, cv2_mod.RETR_EXTERNAL, cv2_mod.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]

    min_contour_area = max(36.0, 0.002 * w * h)
    scored: list[tuple[float, Box4]] = []
    for cnt in contours:
        area = float(cv2_mod.contourArea(cnt))
        if area < min_contour_area:
            continue
        x, y, bw, bh = cv2_mod.boundingRect(cnt)
        box = _clamp_box((x / w, y / h, (x + bw) / w, (y + bh) / h))
        cx, cy = _box_center(box)
        dist = math.hypot(cx - prev_center[0], cy - prev_center[1])
        score = (area / float(w * h)) / (0.25 + dist)
        scored.append((score, box))

    if not scored:
        return None, 0

    scored.sort(key=lambda item: item[0], reverse=True)
    top_boxes = [item[1] for item in scored[:2]]
    return _union_box(top_boxes), len(top_boxes)


def _detect_motion_box_numpy(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    prev_center: tuple[float, float],
) -> tuple[Box4 | None, int]:
    """Pure-NumPy foreground motion-centroid fallback when ultralytics and OpenCV are absent."""
    h, w = curr_rgb.shape[:2]
    prev_luma = (
        0.299 * prev_rgb[:, :, 0].astype(np.float32)
        + 0.587 * prev_rgb[:, :, 1].astype(np.float32)
        + 0.114 * prev_rgb[:, :, 2].astype(np.float32)
    )
    curr_luma = (
        0.299 * curr_rgb[:, :, 0].astype(np.float32)
        + 0.587 * curr_rgb[:, :, 1].astype(np.float32)
        + 0.114 * curr_rgb[:, :, 2].astype(np.float32)
    )
    diff = np.abs(curr_luma - prev_luma)
    # Fast 3x3 box blur on interior pixels to suppress single-pixel noise
    if h >= 3 and w >= 3:
        smooth = (
            diff[0 : h - 2, 0 : w - 2]
            + diff[0 : h - 2, 1 : w - 1]
            + diff[0 : h - 2, 2:w]
            + diff[1 : h - 1, 0 : w - 2]
            + diff[1 : h - 1, 1 : w - 1]
            + diff[1 : h - 1, 2:w]
            + diff[2:h, 0 : w - 2]
            + diff[2:h, 1 : w - 1]
            + diff[2:h, 2:w]
        ) / 9.0
        diff = np.pad(smooth, ((1, 1), (1, 1)), mode="edge")

    peak = float(np.max(diff))
    if peak < 12.0:
        return None, 0

    mask = diff >= max(12.0, peak * 0.25)
    ys, xs = np.where(mask)
    if ys.size < 20:
        return None, 0

    # Foreground-centroid weighting suppresses distant edge/adjacent-mat motion
    nx = xs.astype(np.float32) / float(w)
    ny = ys.astype(np.float32) / float(h)
    dists = np.hypot(nx - prev_center[0], ny - prev_center[1])
    keep = dists <= float(np.percentile(dists, 85)) + 0.08
    if int(np.sum(keep)) >= 12:
        xs = xs[keep]
        ys = ys[keep]

    x0 = float(np.percentile(xs, 3)) / float(w)
    x1 = float(np.percentile(xs, 97)) / float(w)
    y0 = float(np.percentile(ys, 3)) / float(h)
    y1 = float(np.percentile(ys, 97)) / float(h)
    if x1 <= x0 + 0.02 or y1 <= y0 + 0.02:
        return None, 0
    return _clamp_box((x0, y0, x1, y1)), 2


def _detect_referee_fallback(frame_rgb: np.ndarray, grappler_box: Box4 | None) -> Box4 | None:
    """Uses dark-attire standing referee heuristic when YOLO did not supply a referee box."""
    detected = detect_standing_referee_box(Image.fromarray(frame_rgb, mode="RGB"))
    if detected is None:
        return None
    cand: Box4 = (detected.x0, detected.y0, detected.x1, detected.y1)
    if grappler_box is not None:
        # Ignore if the dark silhouette is almost entirely inside the athlete union box
        cand_area = max(1e-6, _box_area(cand))
        if _intersection_area(cand, grappler_box) / cand_area > 0.70:
            return None
    return cand


def compute_smooth_athlete_trajectory(
    video_path: str | Path,
    *,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    ema_alpha: float = DEFAULT_EMA_ALPHA,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    min_width: float = DEFAULT_MIN_WIDTH,
    min_height: float = DEFAULT_MIN_HEIGHT,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_aspect: float = 16.0 / 9.0,
    prefer_ultralytics: bool = True,
    yolo_model_name: str = "yolo11n-pose.pt",
    person_detector: PersonDetector | None = None,
) -> MatTrajectory:
    """Tracks the foreground grappling pair at 2 fps and returns an EMA-smoothed crop trajectory."""
    vpath = Path(video_path)
    src_w, src_h, _fps, duration_sec = _probe_video(vpath)
    src_aspect = float(src_w) / float(max(1, src_h))

    sampled = _sample_video_frames(
        vpath,
        src_width=src_w,
        src_height=src_h,
        sample_fps=sample_fps,
        start_sec=start_sec,
        end_sec=end_sec,
    )

    detector = person_detector
    backend: Literal["ultralytics", "opencv", "numpy"]
    cv2_mod: Any | None = None
    if detector is not None:
        backend = "ultralytics"
    elif prefer_ultralytics:
        detector = _try_load_ultralytics_detector(yolo_model_name)
        if detector is not None:
            backend = "ultralytics"
        else:
            cv2_mod = _try_import_cv2()
            backend = "opencv" if cv2_mod is not None else "numpy"
    else:
        cv2_mod = _try_import_cv2()
        backend = "opencv" if cv2_mod is not None else "numpy"

    raw_boxes: list[Box4 | None] = []
    ref_boxes: list[Box4 | None] = []
    counts: list[int] = []
    timestamps: list[float] = []
    prev_center: tuple[float, float] = (0.5, 0.55)

    for idx, (ts, frame_rgb) in enumerate(sampled):
        timestamps.append(ts)
        box: Box4 | None = None
        ref_box: Box4 | None = None
        count = 0

        if detector is not None:
            dets = detector(frame_rgb)
            box, ref_box, count = _select_grappling_pair_and_referee(dets, prev_center)
            if ref_box is None:
                ref_box = _detect_referee_fallback(frame_rgb, box)
        elif idx > 0:
            prev_frame = sampled[idx - 1][1]
            if cv2_mod is not None:
                box, count = _detect_motion_box_opencv(prev_frame, frame_rgb, prev_center, cv2_mod)
            else:
                box, count = _detect_motion_box_numpy(prev_frame, frame_rgb, prev_center)
            ref_box = _detect_referee_fallback(frame_rgb, box)
        else:
            ref_box = _detect_referee_fallback(frame_rgb, None)

        if box is not None:
            prev_center = _box_center(box)
        raw_boxes.append(box)
        ref_boxes.append(ref_box)
        counts.append(count)

    # Backfill leading None frames from the first valid detection, then forward-fill gaps
    first_valid = next((b for b in raw_boxes if b is not None), DEFAULT_FALLBACK_BOX)
    filled_raw: list[Box4] = []
    last_box = first_valid
    for b in raw_boxes:
        if b is not None:
            last_box = b
        filled_raw.append(last_box)

    expanded_crops = [
        expand_and_clamp_box(
            b,
            margin_ratio=margin_ratio,
            min_width=min_width,
            min_height=min_height,
            source_aspect=src_aspect,
            target_aspect=target_aspect,
        )
        for b in filled_raw
    ]
    smoothed_crops = smooth_box_sequence(expanded_crops, alpha=ema_alpha)

    expanded_rois = [
        expand_and_clamp_box(
            b,
            margin_ratio=0.12,
            min_width=0.18,
            min_height=0.18,
        )
        for b in filled_raw
    ]
    smoothed_rois = smooth_box_sequence(expanded_rois, alpha=ema_alpha)

    traj_frames = [
        TrajectoryFrame(
            timestamp_sec=ts,
            raw_box=raw_b,
            smooth_box=sm_b,
            active_roi=roi_b,
            referee_box=ref_b,
            athlete_count=cnt,
        )
        for ts, raw_b, sm_b, roi_b, ref_b, cnt in zip(
            timestamps, filled_raw, smoothed_crops, smoothed_rois, ref_boxes, counts, strict=True
        )
    ]

    return MatTrajectory(
        video_path=str(vpath),
        backend=backend,
        sample_fps=sample_fps,
        ema_alpha=ema_alpha,
        margin_ratio=margin_ratio,
        source_width=src_w,
        source_height=src_h,
        duration_sec=duration_sec,
        frames=traj_frames,
    )


def _interpolate_box(a: Box4, b: Box4, weight: float) -> Box4:
    w = max(0.0, min(1.0, weight))
    return _clamp_box(
        (
            a[0] + (b[0] - a[0]) * w,
            a[1] + (b[1] - a[1]) * w,
            a[2] + (b[2] - a[2]) * w,
            a[3] + (b[3] - a[3]) * w,
        )
    )


def _lookup_trajectory_at(
    trajectory: MatTrajectory,
    timestamp_sec: float,
) -> tuple[Box4, Box4, Box4 | None]:
    """Linearly interpolates smooth_box and active_roi at timestamp_sec."""
    frames = trajectory.frames
    if not frames:
        return DEFAULT_FALLBACK_BOX, DEFAULT_FALLBACK_BOX, None
    if timestamp_sec <= frames[0].timestamp_sec or len(frames) == 1:
        f0 = frames[0]
        return f0.smooth_box, f0.active_roi, f0.referee_box
    if timestamp_sec >= frames[-1].timestamp_sec:
        fl = frames[-1]
        return fl.smooth_box, fl.active_roi, fl.referee_box

    lo = 0
    hi = len(frames) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if frames[mid].timestamp_sec <= timestamp_sec:
            lo = mid
        else:
            hi = mid

    fa = frames[lo]
    fb = frames[hi]
    span = max(1e-6, fb.timestamp_sec - fa.timestamp_sec)
    w = (timestamp_sec - fa.timestamp_sec) / span
    smooth = _interpolate_box(fa.smooth_box, fb.smooth_box, w)
    roi = _interpolate_box(fa.active_roi, fb.active_roi, w)
    ref = fa.referee_box if w < 0.5 else fb.referee_box
    if ref is None:
        ref = fa.referee_box or fb.referee_box
    return smooth, roi, ref


def _blur_standing_referee_upper_band(
    frame_rgb: np.ndarray,
    ref_box: Box4,
    active_roi: Box4,
) -> tuple[np.ndarray, bool]:
    """Blurs the standing referee upper band cleanly without occluding grounded athletes."""
    h, w = frame_rgb.shape[:2]
    rx0, ry0, rx1, ry1 = ref_box
    # If the referee horizontally overlaps grounded athletes, stop blur above the athlete ROI top
    horiz_overlap = min(rx1, active_roi[2]) - max(rx0, active_roi[0])
    blur_y1 = min(ry1, active_roi[1]) if horiz_overlap > 0.02 and active_roi[1] > ry0 + 0.04 else ry1
    if blur_y1 <= ry0 + 0.02:
        return frame_rgb, False

    px0 = max(0, min(w - 2, round(rx0 * w)))
    py0 = max(0, min(h - 2, round(ry0 * h)))
    px1 = max(px0 + 2, min(w, round(rx1 * w)))
    py1 = max(py0 + 2, min(h, round(blur_y1 * h)))

    out = frame_rgb.copy()
    patch = Image.fromarray(out[py0:py1, px0:px1], mode="RGB")
    blurred = patch.filter(ImageFilter.GaussianBlur(radius=10))
    out[py0:py1, px0:px1] = np.asarray(blurred, dtype=np.uint8)
    return out, True


def _apply_outer_perimeter_dimming(
    cropped_rgb: np.ndarray,
    crop_box: Box4,
    active_roi: Box4,
    *,
    bg_brightness: float = DEFAULT_BG_BRIGHTNESS,
) -> np.ndarray:
    """Dims outer-perimeter pixels outside active_roi smoothly down to bg_brightness."""
    if bg_brightness >= 0.999:
        return cropped_rgb

    h, w = cropped_rgb.shape[:2]
    cw = max(1e-6, crop_box[2] - crop_box[0])
    ch = max(1e-6, crop_box[3] - crop_box[1])

    rx0 = max(0.0, min(1.0, (active_roi[0] - crop_box[0]) / cw))
    ry0 = max(0.0, min(1.0, (active_roi[1] - crop_box[1]) / ch))
    rx1 = max(rx0 + 0.02, min(1.0, (active_roi[2] - crop_box[0]) / cw))
    ry1 = max(ry0 + 0.02, min(1.0, (active_roi[3] - crop_box[1]) / ch))

    feather = 0.07
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)

    mx = np.minimum(
        np.clip((xs - (rx0 - feather)) / feather, 0.0, 1.0),
        np.clip(((rx1 + feather) - xs) / feather, 0.0, 1.0),
    )
    my = np.minimum(
        np.clip((ys - (ry0 - feather)) / feather, 0.0, 1.0),
        np.clip(((ry1 + feather) - ys) / feather, 0.0, 1.0),
    )
    mask = my[:, None] * mx[None, :]
    gain = float(bg_brightness) + (1.0 - float(bg_brightness)) * mask
    dimmed = np.clip(cropped_rgb.astype(np.float32) * gain[:, :, None], 0.0, 255.0).astype(np.uint8)
    return dimmed


def _composite_referee_inset(
    rendered_rgb: np.ndarray,
    full_frame_rgb: np.ndarray,
    crop_box: Box4,
    ref_box: Box4,
) -> tuple[np.ndarray, bool]:
    """Pastes a compact upper-right referee inset when the tight crop pushes the referee out."""
    ref_area = max(1e-6, _box_area(ref_box))
    visible_fraction = _intersection_area(crop_box, ref_box) / ref_area
    if visible_fraction >= 0.50:
        return rendered_rgb, False

    fh, fw = full_frame_rgb.shape[:2]
    rx0 = max(0, min(fw - 2, round(ref_box[0] * fw)))
    ry0 = max(0, min(fh - 2, round(ref_box[1] * fh)))
    rx1 = max(rx0 + 2, min(fw, round(ref_box[2] * fw)))
    ry1 = max(ry0 + 2, min(fh, round(ref_box[3] * fh)))

    ref_patch = Image.fromarray(full_frame_rgb[ry0:ry1, rx0:rx1], mode="RGB")
    oh, ow = rendered_rgb.shape[:2]
    inset_h = max(48, round(oh * 0.22))
    patch_aspect = max(0.35, min(1.2, (rx1 - rx0) / float(max(1, ry1 - ry0))))
    inset_w = max(36, min(round(ow * 0.18), round(inset_h * patch_aspect)))
    resized = np.asarray(ref_patch.resize((inset_w, inset_h), Image.Resampling.BILINEAR), dtype=np.uint8)

    out = rendered_rgb.copy()
    margin = 12
    border = 2
    y0 = margin
    x0 = max(margin, ow - inset_w - margin)
    y1 = min(oh, y0 + inset_h)
    x1 = min(ow, x0 + inset_w)

    # Clean matte border around the referee inset
    by0 = max(0, y0 - border)
    bx0 = max(0, x0 - border)
    by1 = min(oh, y1 + border)
    bx1 = min(ow, x1 + border)
    out[by0:by1, bx0:bx1] = (248, 250, 252)
    out[y0:y1, x0:x1] = resized[: y1 - y0, : x1 - x0]
    return out, True


def render_tracked_mat_video(
    video_path: str | Path,
    output_path: str | Path,
    *,
    trajectory: MatTrajectory | None = None,
    ref_mode: Literal["visible", "masked"] = "visible",
    bg_brightness: float = DEFAULT_BG_BRIGHTNESS,
    output_height: int = 720,
    output_width: int | None = 1280,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    ema_alpha: float = DEFAULT_EMA_ALPHA,
    margin_ratio: float = DEFAULT_MARGIN_RATIO,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    prefer_ultralytics: bool = True,
    person_detector: PersonDetector | None = None,
) -> TrackedVideoResult:
    """Renders a smooth 720p H.264/yuv420p tracked video with outer-mat dimming and ref_mode."""
    if ref_mode not in ("visible", "masked"):
        raise ValueError(f"Unsupported ref_mode: {ref_mode!r}. Expected 'visible' or 'masked'.")

    vpath = Path(video_path)
    opath = Path(output_path)
    opath.parent.mkdir(parents=True, exist_ok=True)

    src_w, src_h, src_fps, _dur = _probe_video(vpath)
    out_h = _even_int(output_height, minimum=64)
    if output_width is not None:
        out_w = _even_int(output_width, minimum=64)
    else:
        out_w = _even_int(out_h * (src_w / float(max(1, src_h))), minimum=64)

    target_aspect = float(out_w) / float(out_h)

    if trajectory is None:
        trajectory = compute_smooth_athlete_trajectory(
            vpath,
            sample_fps=sample_fps,
            ema_alpha=ema_alpha,
            margin_ratio=margin_ratio,
            start_sec=start_sec,
            end_sec=end_sec,
            target_aspect=target_aspect,
            prefer_ultralytics=prefer_ultralytics,
            person_detector=person_detector,
        )

    ffmpeg = resolve_binary("ffmpeg")
    dec_cmd = [ffmpeg, "-v", "error"]
    if start_sec > 0:
        dec_cmd.extend(["-ss", f"{start_sec:.3f}"])
    dec_cmd.extend(["-i", str(vpath)])
    if end_sec is not None and end_sec > start_sec:
        dec_cmd.extend(["-t", f"{end_sec - start_sec:.3f}"])
    dec_cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])

    enc_cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{src_fps:.4f}",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(opath),
    ]

    frame_bytes = src_w * src_h * 3
    frames_rendered = 0
    ref_inset_frames = 0
    ref_masked_frames = 0

    decoder = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    encoder = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        assert decoder.stdout is not None
        assert encoder.stdin is not None
        while True:
            buf = decoder.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break

            ts = start_sec + frames_rendered / float(max(1e-3, src_fps))
            smooth_box, active_roi, ref_box = _lookup_trajectory_at(trajectory, ts)
            full_rgb = np.frombuffer(buf, dtype=np.uint8).reshape((src_h, src_w, 3))

            work_rgb = full_rgb
            if ref_mode == "masked" and ref_box is not None:
                work_rgb, did_mask = _blur_standing_referee_upper_band(work_rgb, ref_box, active_roi)
                if did_mask:
                    ref_masked_frames += 1

            cx0 = max(0, min(src_w - 2, round(smooth_box[0] * src_w)))
            cy0 = max(0, min(src_h - 2, round(smooth_box[1] * src_h)))
            cx1 = max(cx0 + 2, min(src_w, round(smooth_box[2] * src_w)))
            cy1 = max(cy0 + 2, min(src_h, round(smooth_box[3] * src_h)))

            cropped_im = Image.fromarray(work_rgb[cy0:cy1, cx0:cx1], mode="RGB").resize(
                (out_w, out_h), Image.Resampling.BILINEAR
            )
            rendered_rgb = _apply_outer_perimeter_dimming(
                np.asarray(cropped_im, dtype=np.uint8),
                smooth_box,
                active_roi,
                bg_brightness=bg_brightness,
            )

            if ref_mode == "visible" and ref_box is not None:
                rendered_rgb, did_inset = _composite_referee_inset(
                    rendered_rgb,
                    full_rgb,
                    smooth_box,
                    ref_box,
                )
                if did_inset:
                    ref_inset_frames += 1

            encoder.stdin.write(rendered_rgb.tobytes())
            frames_rendered += 1

        encoder.stdin.close()
    finally:
        dec_stderr = decoder.stderr.read().decode("utf-8", errors="ignore") if decoder.stderr else ""
        enc_stderr = encoder.stderr.read().decode("utf-8", errors="ignore") if encoder.stderr else ""
        dec_rc = decoder.wait()
        enc_rc = encoder.wait()

    if dec_rc != 0:
        raise RuntimeError(f"ffmpeg decode failed ({dec_rc}): {dec_stderr.strip()}")
    if enc_rc != 0:
        raise RuntimeError(f"ffmpeg encode failed ({enc_rc}): {enc_stderr.strip()}")

    return TrackedVideoResult(
        input_path=vpath,
        output_path=opath,
        backend=trajectory.backend,
        ref_mode=ref_mode,
        output_width=out_w,
        output_height=out_h,
        output_fps=src_fps,
        frames_rendered=frames_rendered,
        ref_inset_frames=ref_inset_frames,
        ref_masked_frames=ref_masked_frames,
        trajectory=trajectory,
    )
