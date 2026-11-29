"""Time and space segmentation (bout trimming + mat-ROI spatial cropping) for the IBJJF Match Encyclopedia."""

from __future__ import annotations

import itertools
import json
import logging
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rollmetrics.encyclopedia.gcs_vault import GCSVault
from rollmetrics.encyclopedia.schema import MatchAnnotationBundle, MatchRecord
from rollmetrics.encyclopedia.store import EncyclopediaStore
from rollmetrics.evals.scoreboard_bench.masking import create_masked_video_clip
from rollmetrics.evals.scoreboard_bench.schema import OVERLAY_PRESETS, NormalizedBox

logger = logging.getLogger(__name__)


def _ffmpeg_bin() -> str:
    env_path = f"/opt/homebrew/bin:/usr/local/bin:{os.environ.get('PATH', '')}"
    binary = shutil.which("ffmpeg", path=env_path)
    if not binary:
        raise FileNotFoundError("ffmpeg not found in PATH")
    return binary


def detect_active_bout_window(
    match: MatchRecord,
    *,
    ocr_label_json: str | None = None,
    annotation: MatchAnnotationBundle | None = None,
) -> tuple[float, float, str]:
    """Determines tight [start_sec, end_sec] active bout window from OCR, referee signals, or safe bounds."""
    dur = float(match.duration_sec or max(match.end_sec - match.start_sec, 60.0))
    clip_start = float(match.start_sec or 0.0)
    clip_end = float(match.end_sec if match.end_sec > clip_start else clip_start + dur)

    if ocr_label_json:
        try:
            ocr = json.loads(ocr_label_json)
            s = float(ocr.get("active_bout_start_sec", 0.0))
            e = float(ocr.get("active_bout_end_sec", 0.0))
            if e > s + 15.0:
                t0 = max(clip_start, round(s - 2.0, 2))
                t1 = min(clip_end, round(e + 3.0, 2))
                if t1 > t0 + 15.0:
                    return t0, t1, "ocr_scoreboard_clock"
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

    if annotation is not None:
        starts = [
            ev.video_sec
            for ev in annotation.vision_metadata.referee_signals
            if ev.signal_type == "start_combate"
        ]
        ends = [
            ev.video_sec
            for ev in annotation.vision_metadata.referee_signals
            if ev.signal_type == "winner_raise"
        ]
        all_ts = [
            *(e.video_sec for e in annotation.scoring_events),
            *(e.video_sec for e in annotation.technique_events),
        ]
        if starts or ends or len(all_ts) >= 2:
            t0 = max(clip_start, round((min(starts) if starts else min(all_ts)) - 4.0, 2))
            t1 = min(clip_end, round((max(ends) if ends else max(all_ts)) + 6.0, 2))
            if t1 > t0 + 20.0:
                return t0, t1, "annotation_referee_events"

    # Safe fallback: trim 3s walk-in / 3s outro on longer single-match videos
    if clip_end - clip_start >= 60.0:
        return round(clip_start + 3.0, 2), round(clip_end - 3.0, 2), "safe_margin_trim"
    return round(clip_start, 2), round(clip_end, 2), "full_clip"


def detect_mat_crop_box(
    video_path: Path,
    *,
    start_sec: float,
    end_sec: float,
    sample_count: int = 6,
) -> NormalizedBox:
    """Computes a tight, action-preserving spatial mat ROI crop box from frame-to-frame motion + mat plane."""
    ffmpeg = _ffmpeg_bin()
    dur = max(10.0, end_sec - start_sec)
    tmp_dir = video_path.parent / ".roi_probe"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []

    try:
        for i in range(sample_count):
            frac = 0.12 + (0.76 * i / max(1, sample_count - 1))
            ts = start_sec + frac * dur
            out_png = tmp_dir / f"f_{i}.jpg"
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=320:180",
                    str(out_png),
                ],
                check=False,
                capture_output=True,
                timeout=30,
            )
            if out_png.exists():
                with Image.open(out_png) as im:
                    frames.append(np.asarray(im.convert("RGB"), dtype=np.float32))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if len(frames) < 2:
        return NormalizedBox(x0=0.05, y0=0.10, x1=0.95, y1=0.92)

    # Frame-to-frame absolute motion energy highlights athletes + referee across the bout
    h, w, _ = frames[0].shape
    motion = np.zeros((h, w), dtype=np.float32)
    for a, b in itertools.pairwise(frames):
        motion += np.mean(np.abs(a - b), axis=2)
    motion /= max(1, len(frames) - 1)

    # Downweight extreme top (arena ceiling/bleachers) and bottom scoreboard strip
    motion[: int(0.06 * h), :] *= 0.2
    motion[int(0.84 * h) :, :] *= 0.2

    thresh = float(np.percentile(motion, 78))
    mask = motion >= max(thresh, 6.0)
    ys, xs = np.where(mask)
    if len(xs) < 25:
        return NormalizedBox(x0=0.05, y0=0.10, x1=0.95, y1=0.92)

    x0 = max(0.0, float(np.percentile(xs, 3)) / w - 0.08)
    x1 = min(1.0, float(np.percentile(xs, 97)) / w + 0.08)
    y0 = max(0.0, float(np.percentile(ys, 3)) / h - 0.10)
    y1 = min(1.0, float(np.percentile(ys, 97)) / h + 0.08)

    # Guarantee generous minimum framing (>= 60% width and height) so limbs and referee never clip
    if x1 - x0 < 0.62:
        cx = 0.5 * (x0 + x1)
        x0 = max(0.0, min(0.38, cx - 0.31))
        x1 = min(1.0, x0 + 0.62)
    if y1 - y0 < 0.58:
        cy = 0.5 * (y0 + y1)
        y0 = max(0.0, min(0.42, cy - 0.29))
        y1 = min(1.0, y0 + 0.58)

    return NormalizedBox(
        x0=round(x0, 4),
        y0=round(y0, 4),
        x1=round(x1, 4),
        y1=round(y1, 4),
    )


def render_matside_segmented_clip(
    src_video: Path,
    *,
    start_sec: float,
    end_sec: float,
    dst_video: Path,
    crop_box: NormalizedBox,
    target_height: int = 480,
) -> None:
    """Renders a time-trimmed, spatially cropped 480p MP4 for matside footage without broadcast overlays."""
    ffmpeg = _ffmpeg_bin()
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, end_sec - start_sec)
    cw = crop_box.x1 - crop_box.x0
    ch = crop_box.y1 - crop_box.y0
    vf = (
        f"crop=w='trunc(iw*{cw:.4f}/2)*2':h='trunc(ih*{ch:.4f}/2)*2':"
        f"x='trunc(iw*{crop_box.x0:.4f}/2)*2':y='trunc(ih*{crop_box.y0:.4f}/2)*2',"
        f"scale=-2:{target_height}"
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.2f}",
            "-t",
            f"{dur:.2f}",
            "-i",
            str(src_video),
            "-vf",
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


def segment_match_from_gcs(
    match: MatchRecord,
    *,
    store: EncyclopediaStore,
    vault: GCSVault,
    scratch_root: Path,
    db_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Downloads raw.mp4 from GCS, detects time + space bounds, renders segmented.mp4, uploads to GCS, purges tmp."""
    work_dir = scratch_root / f"seg_{match.match_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = work_dir / "raw.mp4"
    seg_mp4 = work_dir / "segmented.mp4"

    try:
        vault.download_file(f"clips/{match.match_id}/raw.mp4", raw_mp4)
        if db_lock:
            with db_lock:
                ocr_json = store.get_ocr_label_json(match.match_id)
                ann = store.get_annotation(match.match_id)
        else:
            ocr_json = store.get_ocr_label_json(match.match_id)
            ann = store.get_annotation(match.match_id)

        t0, t1, time_source = detect_active_bout_window(match, ocr_label_json=ocr_json, annotation=ann)
        crop_box = detect_mat_crop_box(raw_mp4, start_sec=t0, end_sec=t1)

        leakage_audit: dict[str, Any] | None = None
        is_broadcast = match.footage_type == "broadcast_scoreboard" and match.overlay_preset in OVERLAY_PRESETS
        if is_broadcast:
            leakage_audit = create_masked_video_clip(
                src_video=raw_mp4,
                start_sec=t0,
                end_sec=t1,
                dst_video=seg_mp4,
                preset_name=match.overlay_preset,
                target_height=480,
                crop_box=crop_box,
            )
        else:
            render_matside_segmented_clip(
                raw_mp4,
                start_sec=t0,
                end_sec=t1,
                dst_video=seg_mp4,
                crop_box=crop_box,
                target_height=480,
            )

        seg_uri, seg_size, seg_sha = vault.upload_file(seg_mp4, f"clips/{match.match_id}/segmented.mp4")
        crop_json = crop_box.model_dump_json()

        def _commit() -> None:
            store.record_gcs_asset(match.match_id, "segmented_video", seg_uri, seg_size, seg_sha)
            store.update_match_segmentation(
                match.match_id,
                active_bout_start_sec=t0,
                active_bout_end_sec=t1,
                crop_box_json=crop_json,
                gcs_segmented_uri=seg_uri,
            )

        if db_lock:
            with db_lock:
                _commit()
        else:
            _commit()

        return {
            "match_id": match.match_id,
            "status": "ok",
            "time_source": time_source,
            "active_bout_start_sec": t0,
            "active_bout_end_sec": t1,
            "crop_box": crop_box.model_dump(),
            "gcs_segmented_uri": seg_uri,
            "size_bytes": seg_size,
            "leakage_audit": leakage_audit,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def segment_cohort_parallel(
    cohort: list[MatchRecord],
    *,
    db_path: Path,
    vault: GCSVault,
    scratch_root: Path,
    workers: int = 3,
    backup_every: int = 25,
) -> list[dict[str, Any]]:
    """Runs time + space segmentation in parallel across GCS-ingested matches."""
    results: list[dict[str, Any]] = []
    db_lock = threading.Lock()
    completed = 0

    def _worker(m: MatchRecord) -> dict[str, Any]:
        with EncyclopediaStore(db_path) as local_store:
            try:
                return segment_match_from_gcs(
                    m,
                    store=local_store,
                    vault=vault,
                    scratch_root=scratch_root,
                    db_lock=db_lock,
                )
            except Exception as exc:  # noqa: BLE001
                return {"match_id": m.match_id, "status": "error", "error": str(exc)}

    max_workers = max(1, min(workers, len(cohort) or 1))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_worker, m) for m in cohort]
        for fut in as_completed(futs):
            results.append(fut.result())
            completed += 1
            if backup_every > 0 and completed % backup_every == 0:
                with db_lock:
                    try:
                        vault.backup_catalog(db_path)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Periodic catalog backup failed: %s", exc)
    return results
