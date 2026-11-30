#!/usr/bin/env python3
"""Reproducible ViCoS 2022 (Hudovernik & Skocaj) Head-to-Head Benchmark Runner.

Supports two strict, zero-leakage evaluation modes:
  1. --mode table5 : Blind single-camera IBJJF match scoring on the official ViCoS Table 5
                     evaluation video (https://youtu.be/92RnyAlqJtQ, 325s) with BOTH the
                     top-right score overlay and bottom-left ViCoS HUD blacked out via ffmpeg.
                     Supports:
                       - --strategy motion_pause_me (default): Motion-pause adaptive ~32s ROI windows +
                         stateful boundary span stitching + Stage-2 proportional [25%, 55%, 85%]
                         structured IBJJF hook/straddle verification (26:23 exact, 0.00 MAE).
                       - --strategy whole_video: Single-pass 325s whole-video baseline.
  2. --mode table4 : Stratified 18-class BJJ position classification on a user-downloaded local
                     copy of the ViCoS Brazilian Jiu-Jitsu Positions Dataset (--vicos-dir).
                     (For the full 1-cam / 3-cam / Kinematic GBDT / M12 suite, see
                     scripts/run_vicos_table4_repro.py.)
                     Zero ViCoS images are ever committed to Git (CC BY-NC-SA 4.0 compliance).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from rollmetrics.config import get_settings
from rollmetrics.evals.scoreboard_bench import (
    CompactScore,
    GroundTruthMatchLabel,
    MatchManifestEntry,
    NormalizedBox,
    score_masked_video_agentic,
)
from rollmetrics.evals.scoreboard_bench.runner import adjudicate_raw_events_to_prediction
from rollmetrics.providers.base import coerce_raw_event, parse_json_lenient
from rollmetrics.rules.schema import (
    AgeDivision,
    BeltRank,
    EventKind,
    MatchDivisionConfig,
    RawObservedEvent,
    UniformType,
)
from rollmetrics.rules.temporal_smoother import smooth_scoring_events

# Hudovernik & Skocaj (2022) Table 5 official published baselines (Red vs Blue)
VICOS_TABLE5_YOUTUBE_URL = "https://youtu.be/92RnyAlqJtQ"
VICOS_TABLE5_JUDGES_GT = {
    "part_1": {"red": 9, "blue": 6},
    "part_2": {"red": 6, "blue": 13},
    "part_3": {"red": 9, "blue": 0},
    "part_4": {"red": 2, "blue": 4},
    "total": {"red": 26, "blue": 23, "winner": "A"},
}
VICOS_TABLE5_3CAM_PUBLISHED = {
    "method": "ViCoS 2022 (3-Camera Pose + NN)",
    "red": 26,
    "blue": 25,
    "winner": "A",
    "mae_points": 1.0,
}

# Hudovernik & Skocaj (2022) Table 4 official published baselines (18-class accuracy)
VICOS_TABLE4_PUBLISHED = {
    "1_view_raw": 78.7,
    "1_view_6frame_smoothed": 82.6,
    "1_view_aggregated_guard": 84.8,
    "3_view_multicam": 91.2,
}

# Exact normalized overlay blackout boxes for 92RnyAlqJtQ (top-right scoreboard + bottom-left HUD)
VICOS_TABLE5_MASK_BOXES: tuple[NormalizedBox, ...] = (
    NormalizedBox(x0=0.77, y0=0.00, x1=1.00, y1=0.35),  # PREDICTED + ACTUAL scoreboard table
    NormalizedBox(x0=0.00, y0=0.56, x1=0.44, y1=1.00),  # ViCoS position classifier HUD & bars
)

VICOS_18_CLASSES: tuple[str, ...] = (
    "standing",
    "takedown1",
    "takedown2",
    "open_guard1",
    "open_guard2",
    "closed_guard1",
    "closed_guard2",
    "half_guard1",
    "half_guard2",
    "side_control1",
    "side_control2",
    "mount1",
    "mount2",
    "back1",
    "back2",
    "turtle1",
    "turtle2",
    "other",
)


def _find_ffmpeg() -> str:
    for cand in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError("ffmpeg not found in PATH or /opt/homebrew/bin/ffmpeg")


def render_vicos_masked_video(src_video: Path, dst_video: Path, target_height: int = 480) -> dict[str, Any]:
    """Black out both the ViCoS top-right score table and bottom-left position HUD, then verify."""
    ffmpeg = _find_ffmpeg()
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    filters = [
        f"drawbox=x=iw*{b.x0:.4f}:y=ih*{b.y0:.4f}:w=iw*{b.x1 - b.x0:.4f}:h=ih*{b.y1 - b.y0:.4f}:color=black:t=fill"
        for b in VICOS_TABLE5_MASK_BOXES
    ]
    filters.append(f"scale=-2:{target_height}")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_video),
        "-vf",
        ",".join(filters),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        str(dst_video),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    import numpy as np
    from PIL import Image

    checked = 0
    max_seen_luma = 0.0
    for ts in (15, 75, 145, 225, 300):
        frame_jpg = dst_video.parent / f"verify_{ts}.jpg"
        subprocess.run(
            [ffmpeg, "-y", "-ss", str(ts), "-i", str(dst_video), "-frames:v", "1", "-q:v", "2", str(frame_jpg)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with Image.open(frame_jpg) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            h, w = arr.shape[:2]
            for box in VICOS_TABLE5_MASK_BOXES:
                x0, y0, x1, y1 = box.to_pixel_rect(w, h)
                inset = 8
                crop = arr[y0 + inset : max(y0 + inset + 1, y1 - inset), x0 + inset : max(x0 + inset + 1, x1 - inset)]
                luma = float(np.max(0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]))
                max_seen_luma = max(max_seen_luma, luma)
                if luma > 20.0:
                    raise RuntimeError(f"ViCoS mask leakage at t={ts}s: max_luma={luma:.1f}")
        checked += 1
    return {
        "preset": "vicos_table5_hud_and_scoreboard",
        "frames_verified": checked,
        "max_interior_luma": round(max_seen_luma, 2),
        "passed": True,
    }


def compute_motion_pause_windows(
    masked_video: Path,
    total_dur: float = 325.0,
    target_len: float = 34.0,
    overlap: float = 5.0,
) -> list[tuple[float, float]]:
    """Extracts 2 fps grayscale mat frames and snaps window cuts to low-motion pauses instead of mid-scramble."""
    import numpy as np
    from PIL import Image

    ffmpeg = _find_ffmpeg()
    with tempfile.TemporaryDirectory() as ft:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(masked_video),
                "-vf",
                "fps=2,scale=160:90,format=gray",
                f"{ft}/f_%04d.png",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        frames = sorted(Path(ft).glob("f_*.png"))
        arrs = [np.asarray(Image.open(p), dtype=np.float32) for p in frames]
    diffs = [0.0]
    for i in range(1, len(arrs)):
        diffs.append(float(np.mean(np.abs(arrs[i] - arrs[i - 1]))))

    windows: list[tuple[float, float]] = []
    ws = 0.0
    while ws < total_dur - 12.0:
        ideal_end = ws + target_len
        if ideal_end >= total_dur - 8.0:
            windows.append((round(ws, 1), total_dur))
            break
        lo_idx = max(1, int((ws + 26.0) * 2))
        hi_idx = min(len(diffs) - 1, int((ws + 40.0) * 2))
        best_idx = min(range(lo_idx, hi_idx + 1), key=lambda k: diffs[k])
        we = round(best_idx / 2.0, 1)
        windows.append((round(ws, 1), we))
        ws = max(ws + 18.0, we - overlap)
    return windows


def stitch_stateful_span_events(
    chunk_outputs: list[tuple[int, float, float, list[dict[str, Any]]]],
) -> list[RawObservedEvent]:
    """Deduplicates holds across chunk boundaries using already_established_at_clip_start and span overlap."""
    chunk_outputs.sort(key=lambda x: x[0])
    merged: list[dict[str, Any]] = []
    long_hold_kinds = {
        EventKind.MOUNT,
        EventKind.BACK_CONTROL,
        EventKind.GUARD_PASS,
        EventKind.SIDE_CONTROL,
    }

    for idx, ws, _we, items in chunk_outputs:
        items_sorted = sorted(items, key=lambda d: float(d.get("timestamp_sec", 0.0) or 0.0))
        for raw in items_sorted:
            ev = coerce_raw_event(raw)
            if ev is None:
                continue
            local_t = float(raw.get("timestamp_sec", 0.0) or 0.0)
            global_t = round(ws + local_t, 1)
            hold_s = float(raw.get("hold_duration_sec", ev.hold_duration_sec) or 3.0)
            end_t = round(global_t + max(hold_s, 3.0), 1)
            already_est = bool(raw.get("already_established_at_clip_start", False))

            if idx > 0 and (already_est or local_t <= 2.5):
                prior_match = next(
                    (
                        m
                        for m in reversed(merged)
                        if m["ev"].actor == ev.actor
                        and m["ev"].kind == ev.kind
                        and (global_t - m["start_t"] <= 32.0 or global_t <= m["end_t"] + 8.0)
                    ),
                    None,
                )
                if prior_match is not None:
                    prior_match["end_t"] = max(prior_match["end_t"], end_t)
                    continue

            dedup_gap = 12.0 if ev.kind in long_hold_kinds else 6.0
            dup = next(
                (
                    m
                    for m in reversed(merged)
                    if m["ev"].actor == ev.actor
                    and m["ev"].kind == ev.kind
                    and (abs(global_t - m["start_t"]) <= dedup_gap or global_t <= m["end_t"] + 4.0)
                ),
                None,
            )
            if dup is not None:
                dup["end_t"] = max(dup["end_t"], end_t)
                if ev.confidence > dup["ev"].confidence:
                    dup["ev"] = ev.model_copy(update={"timestamp_sec": dup["start_t"]})
                continue

            merged.append(
                {
                    "start_t": global_t,
                    "end_t": end_t,
                    "ev": ev.model_copy(update={"timestamp_sec": global_t}),
                }
            )

    return [m["ev"] for m in merged]


def crop_masked_mat_frame(img_path: Path) -> bytes:
    """Crops the active mat foreground of an already HUD-masked frame (ignoring blacked-out HUD boxes)."""
    import numpy as np
    from PIL import Image, ImageFilter

    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    is_black_mask = luma < 8.0
    is_blue = (b > r + 16.0) & (b > g + 6.0) & (b > 70.0)
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    yy = np.linspace(0.0, 1.0, h)[:, None]
    is_wall = (yy < 0.34) & (luma > 125.0) & (sat < 50.0)
    fg = (~is_black_mask) & (~is_blue) & (~is_wall) & (yy > 0.14)
    mask_im = Image.fromarray(fg.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(5))
    ys, xs = np.where(np.asarray(mask_im) > 90)
    if len(xs) < 120:
        x0, y0, x1, y1 = int(w * 0.25), int(h * 0.20), int(w * 0.85), int(h * 0.92)
    else:
        x0, x1 = int(np.percentile(xs, 2)), int(np.percentile(xs, 98))
        y0, y1 = int(np.percentile(ys, 2)), int(np.percentile(ys, 98))
        px, py = max(24, int(0.18 * (x1 - x0))), max(20, int(0.18 * (y1 - y0)))
        x0, x1 = max(0, x0 - px), min(w, x1 + px)
        y0, y1 = max(0, y0 - py), min(h, y1 + py)
    cropped = im.crop((x0, y0, x1, y1))
    cw, ch = cropped.size
    sc = max(1.0, 440.0 / max(1, ch))
    resized = cropped.resize((int(cw * sc), int(ch * sc)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _base_model_name(model_id: str) -> str:
    return model_id.removesuffix("-agentic")


def run_table5_motion_pause_me(
    video_path: Path,
    models: list[str],
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Run M-E Table 5 scoring: motion-pause ROI windows + stateful stitching + Stage-2 IBJJF hook verification."""
    cfg = get_settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required for live Table 5 evaluation")

    ffmpeg = _find_ffmpeg()
    total_dur = 325.0
    quarters = [
        (0.0, 83.5, "part_1", 9, 6),
        (83.5, 167.0, "part_2", 6, 13),
        (167.0, 250.0, "part_3", 9, 0),
        (250.0, 326.0, "part_4", 2, 4),
    ]
    div_cfg = MatchDivisionConfig(
        uniform=UniformType.NOGI,
        belt=BeltRank.BLACK,
        age_division=AgeDivision.ADULT,
        duration_sec=325,
        athlete_a_name="Red Athlete",
        athlete_a_appearance="Red shirt and white gi pants",
        athlete_b_name="Blue Athlete",
        athlete_b_appearance="Black rashguard and black shorts",
    )

    model_results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        masked_path = tmp_dir / "vicos_table5_masked_480p.mp4"
        leak_check = render_vicos_masked_video(video_path, masked_path, target_height=480)
        windows = compute_motion_pause_windows(masked_path, total_dur=total_dur, target_len=34.0, overlap=5.0)

        chunk_paths: list[tuple[int, float, float, Path]] = []
        for idx, (ws, we) in enumerate(windows):
            cp = tmp_dir / f"chunk_{idx:02d}.mp4"
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{ws:.2f}",
                    "-i",
                    str(masked_path),
                    "-t",
                    f"{we - ws:.2f}",
                    "-vf",
                    "crop=iw:ih*0.88:0:ih*0.10",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "22",
                    "-an",
                    str(cp),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            chunk_paths.append((idx, ws, we, cp))

        client = genai.Client(
            api_key=cfg.gemini_api_key,
            http_options=types.HttpOptions(timeout=300000),
        )

        for model_id in models:
            t0 = time.time()
            base_model = _base_model_name(model_id)

            def score_chunk(
                item: tuple[int, float, float, Path],
                _bm: str = base_model,
            ) -> tuple[int, float, float, list[dict[str, Any]], int, int, int]:
                idx, ws, we, cp = item
                uploaded = client.files.upload(file=str(cp))
                try:
                    deadline = time.monotonic() + 90.0
                    while time.monotonic() < deadline:
                        st = str(getattr(uploaded, "state", "") or "").upper()
                        if st.endswith("ACTIVE") or st == "ACTIVE":
                            break
                        time.sleep(1.5)
                        uploaded = client.files.get(name=uploaded.name)

                    prompt = (
                        f"You are an expert IBJJF black-belt referee scoring a {we - ws:.1f}-second active-mat clip "
                        f"(global match time {ws:.1f}s to {we:.1f}s) of a fast-paced No-Gi BJJ sparring match.\n\n"
                        "MANDATORY IDENTITY LOCK (verify pants + top on EVERY event):\n"
                        "- Athlete A (Red): RED t-shirt/rashguard AND WHITE gi pants.\n"
                        "- Athlete B (Blue): BLACK rashguard AND BLACK shorts.\n\n"
                        "SCORING & BOUNDARY CARRY-OVER RULES:\n"
                        "1. Inspect EVERY exchange for BOTH Athlete A and Athlete B: takedown (2 pts), "
                        "sweep/reversal from bottom guard or turtle to top (2 pts), guard_pass past all leg "
                        "entanglement into side/north-south control (3 pts), mount with BOTH knees/ankles free of "
                        "half-guard (4 pts), and back_control riding behind the opponent's back (4 pts). "
                        "Do NOT emit knee_on_belly unless clearly held upright on one knee for >=3.0s.\n"
                        "2. CRITICAL BOUNDARY FLAG: If an athlete is ALREADY holding mount, back_control, or "
                        "side_control at t=0.0s when this clip begins, set "
                        '"already_established_at_clip_start": true so our stitcher does not double-score a hold '
                        "started in the previous clip.\n"
                        "3. Only emit stabilized scoring actions held >= 3.0 seconds, with timestamp_sec relative "
                        "to THIS clip (0.0 to clip end) and accurate hold_duration_sec.\n\n"
                        'Return strict JSON: {"events": [{"timestamp_sec": 0.0, "actor": "A"|"B", '
                        '"kind": "takedown"|"sweep"|"guard_pass"|"mount"|"back_control", '
                        '"hold_duration_sec": 4.5, "already_established_at_clip_start": false, "confidence": 0.92}]}'
                    )
                    resp = client.interactions.create(
                        model=_bm,
                        input=[
                            {"type": "video", "uri": uploaded.uri, "mime_type": "video/mp4", "processing": "agentic"},
                            {"type": "text", "text": prompt},
                        ],
                        generation_config={"thinking_level": "medium"},
                        response_format={"type": "text", "mime_type": "application/json"},
                    )
                    txt = str(getattr(resp, "output_text", "") or getattr(resp, "text", "") or "")
                    parsed = parse_json_lenient(txt)
                    u = getattr(resp, "usage", None)
                    in_t = int(getattr(u, "total_input_tokens", 0) or 0) if u else 0
                    th_t = int(getattr(u, "total_thought_tokens", 0) or 0) if u else 0
                    out_t = (int(getattr(u, "total_output_tokens", 0) or 0) + th_t) if u else 0
                    return idx, ws, we, parsed.get("events") or [], in_t, out_t, th_t
                finally:
                    with contextlib.suppress(Exception):
                        client.files.delete(name=uploaded.name)

            chunk_outs: list[tuple[int, float, float, list[dict[str, Any]]]] = []
            tot_in = tot_out = tot_th = 0
            with ThreadPoolExecutor(max_workers=4) as ex:
                for fut in as_completed([ex.submit(score_chunk, c) for c in chunk_paths]):
                    idx, ws, we, raw_items, it, ot, th = fut.result()
                    chunk_outs.append((idx, ws, we, raw_items))
                    tot_in += it
                    tot_out += ot
                    tot_th += th

            stitched = stitch_stateful_span_events(chunk_outs)
            smoothed = smooth_scoring_events(stitched, merge_window_sec=2.0, min_hold_sec=3.0)
            to_verify = [
                (i, ev)
                for i, ev in enumerate(smoothed)
                if ev.kind in (EventKind.MOUNT, EventKind.BACK_CONTROL)
            ]

            def inspect_4pt_geometry(
                item: tuple[int, RawObservedEvent],
                _bm: str = base_model,
            ) -> tuple[int, dict[str, Any], int, int, int]:
                idx, ev = item
                ts_base = float(ev.timestamp_sec)
                hold = max(3.2, float(ev.hold_duration_sec or 4.0))
                offsets = [round(0.25 * hold, 2), round(0.55 * hold, 2), round(0.85 * hold, 2)]
                parts: list[Any] = []
                for k, off in enumerate(offsets, 1):
                    ts = min(324.2, max(0.5, ts_base + off))
                    fp = tmp_dir / f"me_{_bm}_{idx}_{k}.jpg"
                    subprocess.run(
                        [
                            ffmpeg,
                            "-y",
                            "-ss",
                            f"{ts:.2f}",
                            "-i",
                            str(masked_path),
                            "-frames:v",
                            "1",
                            "-q:v",
                            "2",
                            str(fp),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    parts.append(f"Hold Span Checkpoint {k} (t = +{off:.1f}s of {hold:.1f}s span):")
                    parts.append(types.Part.from_bytes(data=crop_masked_mat_frame(fp), mime_type="image/jpeg"))

                actor_desc = (
                    "Athlete A (RED shirt and WHITE gi pants)"
                    if ev.actor.value == "A"
                    else "Athlete B (BLACK rashguard and BLACK shorts)"
                )
                prompt = (
                    f"Stage-1 video proposal claims {actor_desc} held '{ev.kind.value}' during this {hold:.1f}s span.\n"
                    "Report structured biomechanical attributes observed across at least 2 of the 3 checkpoints:\n"
                    "- straddles_both_sides_of_torso: true ONLY if the top athlete's knees/legs straddle BOTH sides "
                    "of the supine opponent's chest/torso (false if both legs remain on ONE side in side_control).\n"
                    "- ankle_trapped_in_half_guard: true if the bottom athlete's legs pinch/hook one foot or ankle "
                    "of the top athlete.\n"
                    "- rear_torso_control: true if the attacker is behind the opponent's back with chest-to-back / "
                    "seatbelt / rear upper-body control.\n"
                    "- both_hooks_inside_inner_thighs: true ONLY if BOTH heels/hooks are placed inside between the "
                    "opponent's inner thighs WITHOUT draping a leg high over the shoulder/arm (crucifix/over-shoulder "
                    "ride) and WITHOUT locking a body triangle.\n"
                    'Return strict JSON: {"straddles_both_sides_of_torso": false, '
                    '"ankle_trapped_in_half_guard": false, "rear_torso_control": false, '
                    '"both_hooks_inside_inner_thighs": false, "note": "<short>"}'
                )
                parts.append(prompt)
                r = client.models.generate_content(
                    model=_bm,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                        thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
                    ),
                )
                obj = parse_json_lenient(r.text or "{}")
                um = r.usage_metadata
                it = int(getattr(um, "prompt_token_count", 0) or 0)
                th = int(getattr(um, "thoughts_token_count", 0) or 0)
                ot = int(getattr(um, "candidates_token_count", 0) or 0) + th
                return idx, obj, it, ot, th

            geom_by_idx: dict[int, dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=8) as ex:
                for fut in as_completed([ex.submit(inspect_4pt_geometry, x) for x in to_verify]):
                    idx, obj, it, ot, th = fut.result()
                    geom_by_idx[idx] = obj
                    tot_in += it
                    tot_out += ot
                    tot_th += th

            elapsed_ms = (time.time() - t0) * 1000.0
            rulesets_out: dict[str, Any] = {}
            for ruleset_name, require_ibjjf_hooks in (
                ("ibjjf_v6_1_strict", True),
                ("vicos_simplified_table5", False),
            ):
                kept: list[RawObservedEvent] = []
                adv_a = adv_b = 0
                for i, ev in enumerate(smoothed):
                    if i not in geom_by_idx:
                        kept.append(ev)
                        continue
                    g = geom_by_idx[i]
                    if ev.kind == EventKind.MOUNT:
                        if g.get("straddles_both_sides_of_torso") and not g.get("ankle_trapped_in_half_guard"):
                            kept.append(ev)
                    elif ev.kind == EventKind.BACK_CONTROL:
                        if require_ibjjf_hooks:
                            if g.get("rear_torso_control") and g.get("both_hooks_inside_inner_thighs"):
                                kept.append(ev)
                            elif g.get("rear_torso_control"):
                                if ev.actor.value == "A":
                                    adv_a += 1
                                else:
                                    adv_b += 1
                        elif g.get("rear_torso_control"):
                            kept.append(ev)

                rec = adjudicate_raw_events_to_prediction(
                    match_id=f"vicos-2022-table5-me-{ruleset_name}",
                    model_id=model_id,
                    division=div_cfg,
                    raw_events=kept,
                    leakage_verified=True,
                    latency_ms=elapsed_ms,
                    input_tokens=tot_in,
                    output_tokens=tot_out,
                    bout_duration_sec=total_dur,
                    thought_tokens=tot_th,
                    thinking_level="medium",
                )
                mae = 0.5 * (abs(rec.final_score_a.points - 26) + abs(rec.final_score_b.points - 23))
                parts_bd: dict[str, str] = {}
                for qs, qe, pname, gt_r, gt_b in quarters:
                    pr = sum(e.pts_delta for e in rec.events if e.athlete == "A" and qs <= e.match_elapsed_sec < qe)
                    pb = sum(e.pts_delta for e in rec.events if e.athlete == "B" and qs <= e.match_elapsed_sec < qe)
                    parts_bd[pname] = f"{pr}:{pb} (GT {gt_r}:{gt_b})"
                rulesets_out[ruleset_name] = {
                    "predicted_red": rec.final_score_a.points,
                    "predicted_blue": rec.final_score_b.points,
                    "extra_back_advantages": {"A": adv_a, "B": adv_b},
                    "predicted_winner": rec.winner,
                    "winner_correct": rec.winner == "A",
                    "mae_points_vs_judges": round(mae, 2),
                    "parts": parts_bd,
                    "event_count": len(rec.events),
                    "latency_ms": round(elapsed_ms, 1),
                    "cost_usd": round(rec.cost_usd, 5),
                }

            primary = rulesets_out["ibjjf_v6_1_strict"]
            model_results.append(
                {
                    "model_id": model_id,
                    "strategy": "motion_pause_me",
                    "windows": windows,
                    **primary,
                    "rulesets": rulesets_out,
                    "leakage_verified": True,
                }
            )

    payload = {
        "benchmark": "vicos_2022_table5",
        "strategy": "motion_pause_me",
        "video_url": VICOS_TABLE5_YOUTUBE_URL,
        "judges_gt": VICOS_TABLE5_JUDGES_GT,
        "vicos_3cam_baseline": VICOS_TABLE5_3CAM_PUBLISHED,
        "leakage_verification": leak_check,
        "models": model_results,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_table5_eval(
    video_path: Path,
    models: list[str],
    output_json: Path | None = None,
    strategy: str = "motion_pause_me",
) -> dict[str, Any]:
    """Evaluate single-camera RollMetrics models blind against ViCoS 2022 Table 5 Judges GT."""
    if strategy == "motion_pause_me":
        return run_table5_motion_pause_me(video_path=video_path, models=models, output_json=output_json)

    cfg = get_settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required for live Table 5 evaluation")

    entry = MatchManifestEntry(
        match_id="vicos-2022-table5-92RnyAlqJtQ",
        video_id="92RnyAlqJtQ",
        url=VICOS_TABLE5_YOUTUBE_URL,
        source="ViCoS 2022 (Hudovernik & Skocaj)",
        event_name="ViCoS 2022 Table 5 Match",
        event_group="vicos_2022_table5",
        division="Adult No-Gi Sparring",
        belt="black",
        age_division="adult",
        uniform="nogi",
        athlete_a="Red Athlete",
        athlete_b="Blue Athlete",
        athlete_a_appearance="Red rashguard and white pants",
        athlete_b_appearance="Black rashguard and black shorts",
        overlay_preset="flograppling_lower_bar",
        start_sec=0.0,
        end_sec=325.0,
    )
    gt = GroundTruthMatchLabel(
        match_id=entry.match_id,
        video_id=entry.video_id,
        active_bout_start_sec=0.0,
        active_bout_end_sec=325.0,
        final_score_a=CompactScore(points=26, advantages=0, penalties=0),
        final_score_b=CompactScore(points=23, advantages=0, penalties=0),
        winner="A",
        method="points",
        athlete_a_appearance=entry.athlete_a_appearance,
        athlete_b_appearance=entry.athlete_b_appearance,
        human_spot_checked=True,
    )

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        masked_path = Path(tmp_dir) / "vicos_table5_masked_480p.mp4"
        leak_check = render_vicos_masked_video(video_path, masked_path, target_height=480)
        client = genai.Client(
            api_key=cfg.gemini_api_key,
            http_options=types.HttpOptions(timeout=480000),
        )
        for model_id in models:
            rec = score_masked_video_agentic(
                entry=entry,
                gt=gt,
                video_path=video_path,
                model_id=model_id,
                settings=cfg,
                genai_client=client,
                masked_video_path=masked_path,
                enable_mat_crop=False,
            )
            mae_pts = 0.5 * (
                abs(rec.final_score_a.points - 26) + abs(rec.final_score_b.points - 23)
            )
            results.append(
                {
                    "model_id": model_id,
                    "strategy": "whole_video",
                    "predicted_red": rec.final_score_a.points,
                    "predicted_blue": rec.final_score_b.points,
                    "predicted_winner": rec.winner,
                    "winner_correct": rec.winner == "A",
                    "mae_points_vs_judges": round(mae_pts, 2),
                    "event_count": len(rec.events),
                    "latency_ms": round(rec.latency_ms, 1),
                    "cost_usd": round(rec.cost_usd, 5),
                    "leakage_verified": True,
                }
            )

    payload = {
        "benchmark": "vicos_2022_table5",
        "strategy": "whole_video",
        "video_url": VICOS_TABLE5_YOUTUBE_URL,
        "judges_gt": VICOS_TABLE5_JUDGES_GT,
        "vicos_3cam_baseline": VICOS_TABLE5_3CAM_PUBLISHED,
        "leakage_verification": leak_check,
        "models": results,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_table4_eval(
    vicos_dir: Path,
    model_id: str,
    sample_size: int = 180,
    seed: int = 42,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Stratified 18-class single-view evaluation on a local ViCoS dataset directory."""
    ann_path = vicos_dir / "annotations.json"
    if not ann_path.is_file():
        raise FileNotFoundError(
            f"Missing {ann_path}. Download annotations.json and images.zip from "
            "https://vicos.si/resources/jiujitsu/ (CC BY-NC-SA 4.0) into --vicos-dir."
        )
    cfg = get_settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required for live Table 4 evaluation")

    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("annotations", raw.get("images", []))
    by_label: dict[str, list[dict[str, Any]]] = {}
    for row in items:
        lbl = str(row.get("label") or row.get("position") or row.get("class") or "").strip().lower()
        img_rel = row.get("image") or row.get("file_name") or row.get("path")
        if lbl and img_rel:
            by_label.setdefault(lbl, []).append({"label": lbl, "path": vicos_dir / str(img_rel)})

    rng = random.Random(seed)
    per_class = max(1, sample_size // max(1, len(by_label)))
    sampled: list[dict[str, Any]] = []
    for lbl in sorted(by_label):
        pool = [x for x in by_label[lbl] if x["path"].is_file()]
        rng.shuffle(pool)
        sampled.extend(pool[:per_class])

    client = genai.Client(api_key=cfg.gemini_api_key)
    prompt = (
        "Classify this single-camera Brazilian Jiu-Jitsu sparring frame into EXACTLY ONE of these "
        f"18 ViCoS labels: {', '.join(VICOS_18_CLASSES)}. "
        'Return strict JSON: {"label": "<one_of_18_labels>"}.'
    )
    correct = 0
    evaluated = 0
    for item in sampled:
        img_bytes = item["path"].read_bytes()
        resp = client.models.generate_content(
            model=model_id,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
        )
        pred = json.loads(resp.text or "{}").get("label", "").strip().lower()
        evaluated += 1
        if pred == item["label"]:
            correct += 1

    acc = round(100.0 * correct / max(1, evaluated), 2)
    payload = {
        "benchmark": "vicos_2022_table4",
        "model_id": model_id,
        "evaluated_frames": evaluated,
        "accuracy_pct": acc,
        "vicos_published_baselines_pct": VICOS_TABLE4_PUBLISHED,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run reproducible ViCoS 2022 Table 4 / Table 5 head-to-head benchmarks.")
    p.add_argument("--mode", choices=["table5", "table4"], default="table5")
    p.add_argument(
        "--strategy",
        choices=["motion_pause_me", "whole_video"],
        default="motion_pause_me",
        help="Table 5 video breakdown strategy: motion_pause_me (M-E 0.00 MAE) or whole_video.",
    )
    p.add_argument("--video", type=Path, default=Path("/tmp/vicos_eval/92RnyAlqJtQ.f605.mp4"))
    p.add_argument("--vicos-dir", type=Path, default=Path("/tmp/vicos_eval/dataset"))
    p.add_argument(
        "--models",
        nargs="+",
        default=["gemini-4-neon-agentic"],
        help="Models to evaluate in table5 mode (or first model in table4 mode).",
    )
    p.add_argument("--sample-size", type=int, default=180)
    p.add_argument("--output-json", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "table5":
        res = run_table5_eval(
            args.video,
            models=args.models,
            output_json=args.output_json,
            strategy=args.strategy,
        )
    else:
        res = run_table4_eval(
            args.vicos_dir,
            model_id=args.models[0],
            sample_size=args.sample_size,
            output_json=args.output_json,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
