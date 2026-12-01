"""Referee hand-signal leakage diagnostics: pre-signal horizon cutoff and ref-masked ablation."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from rollmetrics.evals.scoreboard_bench.masking import _find_binary
from rollmetrics.evals.scoreboard_bench.metrics import match_score_events_f1
from rollmetrics.evals.scoreboard_bench.schema import (
    GroundTruthMatchLabel,
    MatchPredictionRecord,
    NormalizedBox,
)


class RefLeakageEvalReport(BaseModel):
    """Compares full-mat scoring accuracy against pre-referee-signal grappling-only accuracy."""

    match_id: str
    model_id: str
    lead_sec: float = 1.5
    full_mat_event_f1: float = 0.0
    pre_signal_event_f1: float = 0.0
    ref_signal_dependency_gap: float = 0.0
    total_predicted_events: int = 0
    events_before_signal: int = 0
    events_after_signal: int = 0
    ref_signal_timestamps: list[float] = Field(default_factory=list)


def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 1.0


def evaluate_pre_signal_cutoff(
    pred: MatchPredictionRecord,
    label: GroundTruthMatchLabel,
    *,
    ref_signal_times: list[float] | None = None,
    lead_sec: float = 1.5,
    fallback_scoreboard_lag_sec: float = 2.5,
) -> RefLeakageEvalReport:
    """Measures whether predicted score events rely on referee hand signals or precede them.

    For each ground-truth scoring event, if an explicit referee signal timestamp is available
    near it, the cutoff is `t_ref_signal - lead_sec`. Otherwise the cutoff falls back to
    `t_scoreboard_delta - fallback_scoreboard_lag_sec`. Any predicted event occurring after
    the cutoff for its nearest ground-truth event is excluded from `pre_signal_event_f1`.
    """
    full_tp, full_fp, full_fn = match_score_events_f1(label.events, pred.events)
    full_f1 = _f1_from_counts(full_tp, full_fp, full_fn)

    sig_times = sorted(float(t) for t in (ref_signal_times or []))

    # Compute per-GT-event cutoff timestamp
    gt_cutoffs: list[tuple[float, float]] = []
    for gt_ev in label.events:
        gt_t = float(gt_ev.match_elapsed_sec)
        nearby = [s for s in sig_times if abs(s - gt_t) <= 8.0]
        if nearby:
            cutoff = min(nearby) - lead_sec
        else:
            cutoff = gt_t - fallback_scoreboard_lag_sec
        gt_cutoffs.append((gt_t, cutoff))

    pre_events = []
    after_count = 0
    for pev in pred.events:
        pt = float(pev.match_elapsed_sec)
        if not gt_cutoffs:
            pre_events.append(pev)
            continue
        # Find nearest GT event in time
        _, cutoff = min(gt_cutoffs, key=lambda pair: abs(pair[0] - pt))
        if pt <= cutoff:
            pre_events.append(pev)
        else:
            after_count += 1

    pre_tp, pre_fp, pre_fn = match_score_events_f1(label.events, pre_events)
    pre_f1 = _f1_from_counts(pre_tp, pre_fp, pre_fn)

    return RefLeakageEvalReport(
        match_id=label.match_id,
        model_id=pred.model_id,
        lead_sec=lead_sec,
        full_mat_event_f1=round(full_f1, 4),
        pre_signal_event_f1=round(pre_f1, 4),
        ref_signal_dependency_gap=round(full_f1 - pre_f1, 4),
        total_predicted_events=len(pred.events),
        events_before_signal=len(pre_events),
        events_after_signal=after_count,
        ref_signal_timestamps=sig_times,
    )


def detect_standing_referee_box(frame_rgb: Image.Image) -> NormalizedBox | None:
    """Detects a standing dark-attire IBJJF referee silhouette in the upper/mid mat band.

    Designed for fast, deterministic referee-masked ablation on matside and broadcast footage.
    Returns None if no clear standing dark vertical silhouette is detected.
    """
    small = frame_rgb.convert("RGB").resize((160, 90))
    arr = np.asarray(small, dtype=np.float32)
    h, w, _ = arr.shape

    # IBJJF referees wear solid black shirts/pants; check low-luminance, low-saturation pixels
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)
    dark_mask = (lum < 48.0) & (sat < 35.0)

    # Restrict search to standing referee vertical band (exclude top ceiling and bottom scoreboard)
    band = np.zeros_like(dark_mask)
    band[int(0.08 * h) : int(0.80 * h), :] = dark_mask[int(0.08 * h) : int(0.80 * h), :]

    # Find vertical column window (width ~14% of frame) with strongest tall vertical dark mass
    win_w = max(8, int(0.14 * w))
    best_score = 0.0
    best_x0 = 0
    for x in range(0, w - win_w + 1, 2):
        slice_mask = band[:, x : x + win_w]
        row_hits = np.any(slice_mask, axis=1)
        vertical_span = float(np.sum(row_hits)) / h
        density = float(np.mean(slice_mask))
        score = vertical_span * density
        if vertical_span >= 0.30 and density >= 0.18 and score > best_score:
            best_score = score
            best_x0 = x

    if best_score <= 0.0:
        return None

    sub = band[:, best_x0 : best_x0 + win_w]
    ys, xs = np.where(sub)
    if len(ys) < 20:
        return None

    x0 = max(0.0, (best_x0 + float(np.min(xs))) / w - 0.02)
    x1 = min(1.0, (best_x0 + float(np.max(xs))) / w + 0.02)
    y0 = max(0.0, float(np.min(ys)) / h - 0.04)
    y1 = min(1.0, float(np.max(ys)) / h + 0.03)
    if x1 <= x0 + 0.03 or y1 <= y0 + 0.15:
        return None
    return NormalizedBox(x0=round(x0, 4), y0=round(y0, 4), x1=round(x1, 4), y1=round(y1, 4))


def render_ref_ablated_clip(
    src_video: Path,
    dst_video: Path,
    ref_box: NormalizedBox,
    *,
    mode: Literal["black", "blur"] = "black",
) -> Path:
    """Renders a referee-ablated MP4 clip by masking or heavily blurring the detected referee region."""
    ffmpeg = _find_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary is required for referee-ablated clip rendering.")
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    if mode == "black":
        vf = (
            f"drawbox=x='iw*{ref_box.x0:.4f}':y='ih*{ref_box.y0:.4f}':"
            f"w='iw*{(ref_box.x1 - ref_box.x0):.4f}':h='ih*{(ref_box.y1 - ref_box.y0):.4f}':"
            "color=black@1.0:t=fill"
        )
    else:
        cw = ref_box.x1 - ref_box.x0
        ch = ref_box.y1 - ref_box.y0
        vf = (
            f"split[base][ref];"
            f"[ref]crop=w='trunc(iw*{cw:.4f}/2)*2':h='trunc(ih*{ch:.4f}/2)*2':"
            f"x='trunc(iw*{ref_box.x0:.4f}/2)*2':y='trunc(ih*{ref_box.y0:.4f}/2)*2',"
            f"gblur=sigma=22[blurred];"
            f"[base][blurred]overlay=x='trunc(main_w*{ref_box.x0:.4f}/2)*2':y='trunc(main_h*{ref_box.y0:.4f}/2)*2'"
        )

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(src_video),
            "-vf" if mode == "black" else "-filter_complex",
            vf,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            str(dst_video),
        ],
        check=True,
        capture_output=True,
        timeout=600,
    )
    return dst_video
