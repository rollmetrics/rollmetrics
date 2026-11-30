"""Motion-pause adaptive IBJJF video scorer with stateful span stitching and Stage-2 biomechanical verification."""

from __future__ import annotations

import base64
import contextlib
import io
import logging
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from rollmetrics.config import Settings, get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import EVENT_KIND_VALUES, coerce_raw_event, parse_json_lenient
from rollmetrics.rules.schema import EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.rules.temporal_smoother import smooth_scoring_events

logger = logging.getLogger(__name__)

POINT_SCORING_KINDS = {
    EventKind.TAKEDOWN,
    EventKind.SWEEP,
    EventKind.KNEE_ON_BELLY,
    EventKind.GUARD_PASS,
    EventKind.MOUNT,
    EventKind.BACK_CONTROL,
}

MOTION_PAUSE_CHUNK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "actor": {"type": "string", "enum": ["A", "B"]},
                    "kind": {"type": "string", "enum": EVENT_KIND_VALUES},
                    "hold_duration_sec": {"type": "number"},
                    "in_bounds": {"type": "boolean"},
                    "already_established_at_clip_start": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "summary": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "actor",
                    "kind",
                    "hold_duration_sec",
                    "in_bounds",
                    "already_established_at_clip_start",
                    "confidence",
                ],
            },
        },
        "coaching_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "position": {"type": "string"},
                    "headline": {"type": "string"},
                    "cta_detail": {"type": "string"},
                },
                "required": ["timestamp_sec", "position", "headline"],
            },
        },
        "observed_winner": {"type": "string"},
        "observed_win_method": {"type": "string"},
    },
    "required": ["events"],
}

BIOMECH_SCORING_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "correct_dominant_actor": {"type": "boolean"},
        "stabilized_full_3_seconds_in_bounds": {"type": "boolean"},
        "valid_entry_and_position_mechanics": {"type": "boolean"},
        "deserves_advantage_only": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": [
        "correct_dominant_actor",
        "stabilized_full_3_seconds_in_bounds",
        "valid_entry_and_position_mechanics",
        "deserves_advantage_only",
    ],
}


@dataclass
class MotionPauseScoreOutput:
    """Structured output of a multi-window motion-pause + Stage-2 biomechanical video scoring run."""

    events: list[RawObservedEvent]
    coaching_notes: list[dict[str, Any]] = field(default_factory=list)
    observed_winner: str = ""
    observed_win_method: str = ""
    windows: list[tuple[float, float]] = field(default_factory=list)
    verified_4pt_candidates: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    stage1_input_tokens: int = 0
    stage1_output_tokens: int = 0
    stage2_input_tokens: int = 0
    stage2_output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


def find_media_binary(name: str) -> str | None:
    """Locates ffmpeg or ffprobe across standard PATH and macOS Homebrew locations."""
    for cand in (shutil.which(name), f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if cand and Path(cand).is_file():
            return cand
    return None


def _call_with_transient_retries(fn: Any, *, attempts: int = 3, base_delay: float = 2.5) -> Any:
    """Retries transient 429/5xx/network errors from Gemini File or Interactions APIs."""
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = f"{type(exc).__name__}: {exc}".upper()
            retryable = any(
                tok in msg
                for tok in ("429", "500", "502", "503", "504", "UNAVAILABLE", "TIMEOUT", "DEADLINE", "RESET", "EOF")
            )
            if not retryable or attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2**attempt))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unreachable retry state")


def probe_video_duration(video_path: Path) -> float | None:
    """Returns container duration in seconds via ffprobe, or None if unavailable."""
    ffprobe = find_media_binary("ffprobe")
    if not ffprobe or not video_path.is_file():
        return None
    try:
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
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        val = float((proc.stdout or "").strip())
        return val if val > 0.0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def extract_identity_anchor_jpeg(video_path: Path, anchor_sec: float = 3.0) -> bytes | None:
    """Extracts an early-bout frame where Athlete A (left) and Athlete B (right) face off."""
    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{max(0.5, anchor_sec):.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=640:-2",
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
    if proc.returncode == 0 and proc.stdout:
        return proc.stdout
    return None


def compute_motion_pause_windows(
    video_path: Path,
    total_dur: float,
    target_len: float = 34.0,
    overlap: float = 5.0,
) -> list[tuple[float, float]]:
    """Extracts 2 fps grayscale mat frames and snaps window cuts to low-motion pauses."""
    import numpy as np
    from PIL import Image

    if total_dur <= target_len + 8.0:
        return [(0.0, round(max(1.0, total_dur), 1))]

    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        windows_fb: list[tuple[float, float]] = []
        ws_fb = 0.0
        stride = max(12.0, target_len - overlap)
        while ws_fb < total_dur:
            we_fb = min(total_dur, ws_fb + target_len)
            if (we_fb - ws_fb) >= 8.0 or not windows_fb:
                windows_fb.append((round(ws_fb, 1), round(we_fb, 1)))
            if we_fb >= total_dur:
                break
            ws_fb += stride
        return windows_fb

    with tempfile.TemporaryDirectory() as ft:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(video_path),
                "-vf",
                "fps=2,scale=160:90,format=gray",
                f"{ft}/f_%04d.png",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        frames = sorted(Path(ft).glob("f_*.png"))
        arrs: list[Any] = []
        for p in frames:
            with Image.open(p) as im:
                arrs.append(np.asarray(im, dtype=np.float32))

    if len(arrs) < 4:
        return [(0.0, round(total_dur, 1))]

    diffs = [0.0]
    for i in range(1, len(arrs)):
        diffs.append(float(np.mean(np.abs(arrs[i] - arrs[i - 1]))))

    lo_off = max(16.0, target_len - 8.0)
    hi_off = target_len + 6.0
    min_step = max(18.0, target_len * 0.52)

    windows: list[tuple[float, float]] = []
    ws = 0.0
    while ws < total_dur - 12.0:
        ideal_end = ws + target_len
        if ideal_end >= total_dur - 8.0:
            windows.append((round(ws, 1), round(total_dur, 1)))
            break
        lo_idx = max(1, int((ws + lo_off) * 2))
        hi_idx = min(len(diffs) - 1, int((ws + hi_off) * 2))
        if lo_idx > hi_idx:
            windows.append((round(ws, 1), round(total_dur, 1)))
            break
        best_idx = min(range(lo_idx, hi_idx + 1), key=lambda k: diffs[k])
        we = round(best_idx / 2.0, 1)
        if we <= ws + 10.0:
            we = round(min(total_dur, ws + target_len), 1)
        windows.append((round(ws, 1), we))
        ws = max(ws + min_step, we - overlap)
    if not windows:
        windows.append((0.0, round(total_dur, 1)))
    return windows


def stitch_stateful_span_events(
    chunk_outputs: list[tuple[int, float, float, list[dict[str, Any]]]],
) -> list[RawObservedEvent]:
    """Deduplicates holds across chunk boundaries using already_established_at_clip_start and span overlap."""
    ordered = sorted(chunk_outputs, key=lambda x: x[0])
    merged: list[dict[str, Any]] = []
    long_hold_kinds = {
        EventKind.MOUNT,
        EventKind.BACK_CONTROL,
        EventKind.GUARD_PASS,
        EventKind.KNEE_ON_BELLY,
    }
    terminal_kinds = {
        EventKind.SUBMISSION,
        EventKind.SERIOUS_FOUL,
    }

    for idx, ws, _we, items in ordered:
        items_sorted = sorted(items, key=lambda d: float(d.get("timestamp_sec", 0.0) or 0.0))
        for raw in items_sorted:
            ev = coerce_raw_event(raw)
            if ev is None:
                continue
            local_t = float(raw.get("timestamp_sec", 0.0) or 0.0)
            global_t = round(ws + max(0.0, local_t), 1)
            hold_s = float(raw.get("hold_duration_sec", ev.hold_duration_sec) or 3.0)
            end_t = round(global_t + max(hold_s, 1.5), 1)
            already_est = bool(raw.get("already_established_at_clip_start", False))

            if idx > 0 and (already_est or local_t <= 2.5):
                prior_match = next(
                    (
                        m
                        for m in reversed(merged)
                        if m["ev"].actor == ev.actor
                        and m["ev"].kind == ev.kind
                        and (global_t - m["start_t"] <= 45.0 or global_t <= m["end_t"] + 10.0)
                    ),
                    None,
                )
                if prior_match is not None:
                    prior_match["end_t"] = max(prior_match["end_t"], end_t)
                    continue

            if ev.kind in terminal_kinds:
                dedup_gap = 30.0
            elif ev.kind in long_hold_kinds:
                dedup_gap = 14.0
            elif ev.kind in (EventKind.TAKEDOWN, EventKind.SWEEP):
                dedup_gap = 10.0
            else:
                dedup_gap = 6.0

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
                if ev.confidence > dup["ev"].confidence or ev.hold_duration_sec > dup["ev"].hold_duration_sec:
                    dup["ev"] = ev.model_copy(
                        update={
                            "timestamp_sec": dup["start_t"],
                            "hold_duration_sec": max(ev.hold_duration_sec, dup["ev"].hold_duration_sec),
                        }
                    )
                continue

            merged.append(
                {
                    "start_t": global_t,
                    "end_t": end_t,
                    "ev": ev.model_copy(update={"timestamp_sec": global_t}),
                }
            )

    return [m["ev"] for m in merged]


def crop_active_mat_frame(img_path: Path) -> bytes:
    """Crops the active mat foreground of an already masked frame, ignoring blacked-out HUD boxes."""
    import numpy as np
    from PIL import Image, ImageFilter

    with Image.open(img_path) as raw_im:
        im = raw_im.convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w = arr.shape[:2]
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    is_black_mask = luma < 8.0
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    yy = np.linspace(0.0, 1.0, h)[:, None]
    is_wall = (yy < 0.28) & (luma > 135.0) & (sat < 45.0)
    fg = (~is_black_mask) & (~is_wall) & (yy > 0.10) & (yy < 0.90)
    mask_im = Image.fromarray(fg.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(5))
    ys, xs = np.where(np.asarray(mask_im) > 90)
    if len(xs) < 120:
        x0, y0, x1, y1 = int(w * 0.15), int(h * 0.15), int(w * 0.88), int(h * 0.90)
    else:
        x0, x1 = int(np.percentile(xs, 3)), int(np.percentile(xs, 97))
        y0, y1 = int(np.percentile(ys, 3)), int(np.percentile(ys, 97))
        px, py = max(24, int(0.16 * (x1 - x0))), max(20, int(0.16 * (y1 - y0)))
        x0, x1 = max(0, x0 - px), min(w, x1 + px)
        y0, y1 = max(0, y0 - py), min(h, y1 + py)
    cropped = im.crop((x0, y0, max(x0 + 32, x1), max(y0 + 32, y1)))
    cw, ch = cropped.size
    sc = max(1.0, 440.0 / max(1, ch))
    resized = cropped.resize((int(cw * sc), int(ch * sc)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _build_chunk_prompt(
    division: MatchDivisionConfig,
    ws: float,
    we: float,
    *,
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"],
    is_final_window: bool,
    include_coaching_notes: bool = False,
) -> str:
    id_block = (
        "MANDATORY ATHLETE IDENTITY LOCK (re-verify Gi/rashguard/belt on EVERY event):\n"
        f"- Athlete A: {division.athlete_a_appearance} (started on LEFT side in the t=3s anchor photo).\n"
        f"- Athlete B: {division.athlete_b_appearance} (started on RIGHT side in the t=3s anchor photo).\n"
        "- Never assign a top pass, mount, or takedown to the athlete on bottom."
    )
    ref_rule = (
        "Score STRICTLY from grappling mechanics and body control (DO NOT rely on referee hand signals)."
        if prompt_variant == "grappling_only"
        else (
            "Be conservative like an IBJJF Worlds Head Referee: most exchanges are guard retention or "
            "scrambles with ZERO points. Only emit point-scoring events when BOTH grappling stabilization (>=3.0s) "
            "AND referee scoring posture/fingers confirm full points."
        )
    )
    finish_rule = (
        "4. FINAL WINDOW CHECK: Because this clip reaches the end of the bout, carefully check for any tap/verbal "
        "submission, 4th-penalty DQ stoppage, or post-horn referee hand-raise, and set `observed_winner` ('A' or 'B') "
        "and `observed_win_method` ('points', 'advantages', 'penalties', 'submission', 'dq', or 'referee_decision').\n"
        if is_final_window and prompt_variant != "grappling_only"
        else (
            "4. SUBMISSION CHECK: Emit `submission` ONLY if an unmistakable tap or referee match stoppage occurs.\n"
            if is_final_window
            else "4. Leave `observed_winner` and `observed_win_method` empty ('') on mid-match segments.\n"
        )
    )
    coach_rule = (
        "Also include up to 2 concise CTA `coaching_notes` (`{timestamp_sec, position, headline, cta_detail}`) "
        "for key positional transitions.\n"
        if include_coaching_notes
        else ""
    )
    return (
        f"You are an official IBJJF Black Belt Head Referee scoring a {we - ws:.1f}-second segment "
        f"(global match time {ws:.1f}s to {we:.1f}s) of an {division.age_division.value.upper()} "
        f"{division.belt.value.upper()} BELT ({division.uniform.value.upper()}) match.\n\n"
        f"{id_block}\n\n"
        f"SCORING & BOUNDARY CARRY-OVER RULES ({ref_rule}):\n"
        "1. Inspect exchanges for BOTH Athlete A and Athlete B (emit `events: []` if no score/advantage/foul occurred!):\n"
        "   - `takedown` (2 pts), `sweep` (2 pts: MUST originate from bottom guard, NEVER from turtle/side-control escape or guard pull), "
        "`knee_on_belly` (2 pts: upright knee on torso >=3.0s).\n"
        "   - `guard_pass` (3 pts: top player clears ALL leg entanglements/half-guard into chest-to-chest side control or north-south >=3.0s).\n"
        "   - `mount` (4 pts: straddling both sides of torso with both knees/ankles free of half-guard >=3.0s).\n"
        "   - `back_control` (4 pts: chest-to-back control with BOTH inner-thigh hooks uncrossed OR locked body triangle >=3.0s).\n"
        "   - `advantage` (+1 adv: near-pass, near-sweep, half-guard-trapped mount, single-hook back, or 1.0..2.9s scramble).\n"
        "   - `minor_foul` (stalling penalty call or technical foul) / `serious_foul` (DQ) / `submission` (clear tap or stoppage).\n"
        "2. CRITICAL BOUNDARY FLAG: If an athlete is ALREADY holding mount, back_control, guard_pass/side_control, or "
        "knee_on_belly at t=0.0s when this clip begins, set `already_established_at_clip_start: true`.\n"
        f"3. Emit `timestamp_sec` relative to THIS segment (0.0 to {we - ws:.1f}s) at the moment the position is first established, "
        "with honest `hold_duration_sec` (>=3.0 ONLY for uninterrupted 3.0s stabilization in-bounds).\n"
        f"{finish_rule}"
        f"{coach_rule}"
        "Return strict JSON matching the schema."
    )


def score_video_motion_pause_me(
    video_path: Path,
    division: MatchDivisionConfig,
    *,
    chunk_model: str = "gemini-4-neon",
    verifier_model: str = "gemini-4-neon",
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"] = "id_locked_v2",
    target_window_sec: float = 34.0,
    overlap_sec: float = 5.0,
    thinking_level: str = "medium",
    max_workers: int = 8,
    include_coaching_notes: bool = False,
    total_dur_override: float | None = None,
    genai_client: Any | None = None,
    settings: Settings | None = None,
) -> MotionPauseScoreOutput:
    """Runs Motion-Pause Adaptive Chunking + Stateful Stitching + Stage-2 Biomechanical & 3.0s Hold Verification."""
    from google import genai
    from google.genai import types

    cfg = settings or get_settings()
    client = genai_client
    if client is None:
        if not cfg.gemini_api_key.strip():
            raise RuntimeError("GEMINI_API_KEY is required for motion_pause_me video scoring.")
        client = genai.Client(
            api_key=cfg.gemini_api_key.strip(),
            http_options=types.HttpOptions(timeout=480000),
        )

    probed_dur = total_dur_override or probe_video_duration(video_path) or float(division.resolved_duration_sec())
    total_dur = max(5.0, float(probed_dur))
    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary is required for motion_pause_me video scoring.")

    t_start = time.perf_counter()
    anchor_bytes = extract_identity_anchor_jpeg(video_path, anchor_sec=min(3.0, total_dur * 0.15))
    anchor_b64 = base64.b64encode(anchor_bytes).decode("ascii") if anchor_bytes else ""

    # Use 64s motion-pause windows on long (>360s) tournament bouts to avoid over-fragmenting tactical guard exchanges
    eff_target = max(target_window_sec, 64.0) if total_dur > 360.0 else target_window_sec
    eff_overlap = 6.0 if total_dur > 360.0 else overlap_sec
    windows = compute_motion_pause_windows(
        video_path,
        total_dur=total_dur,
        target_len=eff_target,
        overlap=eff_overlap,
    )

    s1_in = s1_out = s1_th = 0
    s2_in = s2_out = s2_th = 0
    obs_winner = ""
    obs_method = ""
    all_coaching_notes: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        chunk_specs: list[tuple[int, float, float, Path]] = []
        if len(windows) == 1 and windows[0][0] == 0.0:
            chunk_specs.append((0, windows[0][0], windows[0][1], video_path))
        else:
            def _cut_one(item: tuple[int, tuple[float, float]]) -> tuple[int, float, float, Path]:
                idx, (ws, we) = item
                cp = tmp_dir / f"mp_chunk_{idx:02d}.mp4"
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-ss",
                        f"{ws:.2f}",
                        "-i",
                        str(video_path),
                        "-t",
                        f"{max(1.0, we - ws):.2f}",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "24",
                        "-an",
                        str(cp),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return (idx, ws, we, cp)

            with ThreadPoolExecutor(max_workers=min(8, len(windows))) as cut_ex:
                chunk_specs = sorted(cut_ex.map(_cut_one, enumerate(windows)), key=lambda x: x[0])

        def _score_one_chunk(
            spec: tuple[int, float, float, Path],
        ) -> tuple[int, float, float, list[dict[str, Any]], list[dict[str, Any]], str, str, int, int, int]:
            idx, ws, we, cp = spec
            uploaded = _call_with_transient_retries(lambda: client.files.upload(file=str(cp)))
            try:
                deadline = time.monotonic() + 120.0
                while time.monotonic() < deadline:
                    st = str(getattr(uploaded, "state", "") or "").upper()
                    if st.endswith("ACTIVE") or st == "ACTIVE":
                        break
                    if st.endswith("FAILED"):
                        raise RuntimeError(f"Gemini File API failed on chunk {idx}")
                    time.sleep(1.5)
                    up_name = uploaded.name
                    uploaded = _call_with_transient_retries(lambda _n=up_name: client.files.get(name=_n))

                is_final = idx == len(windows) - 1
                prompt = _build_chunk_prompt(
                    division,
                    ws,
                    we,
                    prompt_variant=prompt_variant,
                    is_final_window=is_final,
                    include_coaching_notes=include_coaching_notes,
                )
                items: list[dict[str, Any]] = []
                if anchor_b64:
                    items.append({"type": "image", "data": anchor_b64, "mime_type": "image/jpeg"})
                items.append({"type": "video", "uri": uploaded.uri, "mime_type": "video/mp4", "processing": "agentic"})
                items.append({"type": "text", "text": prompt})

                kwargs: dict[str, Any] = {
                    "model": chunk_model,
                    "input": items,
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": MOTION_PAUSE_CHUNK_SCHEMA,
                    },
                }
                if thinking_level and "gemma" not in chunk_model.lower():
                    kwargs["generation_config"] = {"thinking_level": thinking_level}

                resp = _call_with_transient_retries(lambda: client.interactions.create(**kwargs))
                txt = str(getattr(resp, "output_text", "") or getattr(resp, "text", "") or "")
                parsed = parse_json_lenient(txt)
                u = getattr(resp, "usage", None)
                in_t = int(getattr(u, "total_input_tokens", 0) or 0) if u else 0
                th_t = int(getattr(u, "total_thought_tokens", 0) or 0) if u else 0
                out_t = (int(getattr(u, "total_output_tokens", 0) or 0) + th_t) if u else 0
                notes = [
                    {**n, "timestamp_sec": round(ws + float(n.get("timestamp_sec", 0.0) or 0.0), 1)}
                    for n in (parsed.get("coaching_notes") or [])
                    if isinstance(n, dict) and n.get("headline")
                ]
                # Only trust observed_winner from the FINAL window so mid-match chunks never override points
                cw = str(parsed.get("observed_winner", "") or "") if is_final else ""
                cm = str(parsed.get("observed_win_method", "") or "") if is_final else ""
                return (
                    idx,
                    ws,
                    we,
                    list(parsed.get("events") or []),
                    notes,
                    cw,
                    cm,
                    in_t,
                    out_t,
                    th_t,
                )
            finally:
                with contextlib.suppress(Exception):
                    client.files.delete(name=uploaded.name)

        chunk_outputs: list[tuple[int, float, float, list[dict[str, Any]]]] = []
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(chunk_specs)))) as ex:
            futs = [ex.submit(_score_one_chunk, spec) for spec in chunk_specs]
            for fut in as_completed(futs):
                idx, ws, we, ev_items, notes, cw, cm, it, ot, th = fut.result()
                chunk_outputs.append((idx, ws, we, ev_items))
                all_coaching_notes.extend(notes)
                if idx == len(windows) - 1 and cw.strip().upper() in ("A", "B"):
                    obs_winner = cw.strip().upper()
                    obs_method = cm.strip().lower()
                s1_in += it
                s1_out += ot
                s1_th += th

        stitched = stitch_stateful_span_events(chunk_outputs)
        smoothed = smooth_scoring_events(stitched, merge_window_sec=2.0, min_hold_sec=3.0)

        # Stage-2 verifies ALL point-scoring proposals (2pt takedown/sweep/KoB, 3pt guard_pass, 4pt mount/back)
        to_verify = [
            (i, ev)
            for i, ev in enumerate(smoothed)
            if ev.kind in POINT_SCORING_KINDS and verifier_model.strip()
        ]

        verdicts_by_idx: dict[int, dict[str, Any]] = {}
        if to_verify:
            def _inspect_scoring_candidate(item: tuple[int, RawObservedEvent]) -> tuple[int, dict[str, Any], int, int, int]:
                ev_idx, ev = item
                ts_base = float(ev.timestamp_sec)
                hold = max(3.2, float(ev.hold_duration_sec or 3.8))
                # Frame 0: pre-entry (-2.0s); Frames 1..3: 25%, 55%, 85% across the >=3.0s hold span
                sample_times = [
                    max(0.3, ts_base - 2.0),
                    min(max(0.5, total_dur - 0.4), max(0.5, ts_base + round(0.25 * hold, 2))),
                    min(max(0.5, total_dur - 0.4), max(0.5, ts_base + round(0.55 * hold, 2))),
                    min(max(0.5, total_dur - 0.4), max(0.5, ts_base + round(0.85 * hold, 2))),
                ]
                v_items: list[dict[str, Any]] = []
                if anchor_b64:
                    v_items.append({"type": "image", "data": anchor_b64, "mime_type": "image/jpeg"})
                for k, ts in enumerate(sample_times):
                    fp = tmp_dir / f"vs2_{ev_idx}_{k}.jpg"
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
                            "-q:v",
                            "3",
                            str(fp),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    crop_b64 = base64.b64encode(crop_active_mat_frame(fp)).decode("ascii")
                    v_items.append({"type": "image", "data": crop_b64, "mime_type": "image/jpeg"})

                actor_desc = (
                    f"Athlete A ({division.athlete_a_appearance})"
                    if ev.actor.value == "A"
                    else f"Athlete B ({division.athlete_b_appearance})"
                )
                v_prompt = (
                    f"Image 1 (if present) is the t=3s match start anchor (Athlete A left, Athlete B right). "
                    f"The next 4 zoomed mat images show: Pre-Entry (t-2.0s), and Hold Checkpoints at +25%, +55%, and +85% "
                    f"of a {hold:.1f}s span where Stage-1 proposed `{ev.kind.value}` for {actor_desc}.\n"
                    "Apply strict IBJJF Worlds Black-Belt Head Referee verification:\n"
                    "- correct_dominant_actor: true ONLY if the claimed athlete (verify Gi/rashguard/belt!) is actually "
                    "the top/attacking athlete in the hold checkpoints, never the bottom defender.\n"
                    "- stabilized_full_3_seconds_in_bounds: true ONLY if clear, uninterrupted dominant control is held "
                    "across ALL 3 hold checkpoints (+25%, +55%, +85%) in-bounds without scrambling out or re-guarding.\n"
                    "- valid_entry_and_position_mechanics: true ONLY if official IBJJF v6.1 criteria are met:\n"
                    "  * sweep (2 pts): started from bottom guard in Pre-Entry and reversed to top (FALSE for turtle/side-control escape or guard pull).\n"
                    "  * takedown (2 pts): started standing and brought opponent to mat with top control (FALSE for uncontested guard pull).\n"
                    "  * knee_on_belly (2 pts): upright knee clearly posted on supine torso.\n"
                    "  * guard_pass (3 pts): completely cleared all leg entanglements and half-guard into chest-to-chest side control or north-south.\n"
                    "  * mount (4 pts): straddling BOTH sides of torso with neither foot/ankle pinched in half-guard.\n"
                    "  * back_control (4 pts): chest-to-back control with BOTH inner-thigh hooks uncrossed OR locked Figure-Four Body Triangle.\n"
                    "- deserves_advantage_only: true if correct_dominant_actor is true and a real near-pass, near-sweep, "
                    "half-guard-trapped mount, single-hook back, or 1.0..2.9s control occurred without earning full points.\n"
                    "Return strict JSON matching the schema."
                )
                v_items.append({"type": "text", "text": v_prompt})
                v_kwargs: dict[str, Any] = {
                    "model": verifier_model,
                    "input": v_items,
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": BIOMECH_SCORING_VERIFY_SCHEMA,
                    },
                }
                if "gemma" not in verifier_model.lower():
                    v_kwargs["generation_config"] = {"thinking_level": "medium"}

                v_resp = _call_with_transient_retries(lambda: client.interactions.create(**v_kwargs))
                v_txt = str(getattr(v_resp, "output_text", "") or getattr(v_resp, "text", "") or "")
                v_obj = parse_json_lenient(v_txt)
                vu = getattr(v_resp, "usage", None)
                vit = int(getattr(vu, "total_input_tokens", 0) or 0) if vu else 0
                vth = int(getattr(vu, "total_thought_tokens", 0) or 0) if vu else 0
                vot = (int(getattr(vu, "total_output_tokens", 0) or 0) + vth) if vu else 0
                return ev_idx, v_obj, vit, vot, vth

            with ThreadPoolExecutor(max_workers=min(8, len(to_verify))) as vex:
                for vfut in as_completed([vex.submit(_inspect_scoring_candidate, item) for item in to_verify]):
                    ev_idx, v_obj, vit, vot, vth = vfut.result()
                    verdicts_by_idx[ev_idx] = v_obj
                    s2_in += vit
                    s2_out += vot
                    s2_th += vth

        final_events: list[RawObservedEvent] = []
        for i, ev in enumerate(smoothed):
            if i not in verdicts_by_idx:
                final_events.append(ev)
                continue
            v = verdicts_by_idx[i]
            if not v.get("correct_dominant_actor", False):
                continue
            if v.get("stabilized_full_3_seconds_in_bounds") and v.get("valid_entry_and_position_mechanics"):
                final_events.append(ev)
            elif v.get("deserves_advantage_only"):
                final_events.append(ev.model_copy(update={"kind": EventKind.ADVANTAGE, "hold_duration_sec": 2.0}))

        # Prevent hallucinated observed_win_method='submission' from overriding points when zero submission event occurred
        has_sub_ev = any(e.kind == EventKind.SUBMISSION for e in final_events)
        has_dq_ev = any(e.kind == EventKind.SERIOUS_FOUL for e in final_events)
        if (obs_method == "submission" and not has_sub_ev) or (obs_method == "dq" and not has_dq_ev):
            obs_method = "points"

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    p1 = get_model_pricing(chunk_model)
    p2 = get_model_pricing(verifier_model) if verifier_model.strip() else p1
    cost_usd = round(
        (s1_in / 1_000_000.0) * p1.input_usd_per_1m_tokens
        + (s1_out / 1_000_000.0) * p1.output_usd_per_1m_tokens
        + (s2_in / 1_000_000.0) * p2.input_usd_per_1m_tokens
        + (s2_out / 1_000_000.0) * p2.output_usd_per_1m_tokens,
        6,
    )
    all_coaching_notes.sort(key=lambda n: float(n.get("timestamp_sec", 0.0) or 0.0))

    return MotionPauseScoreOutput(
        events=final_events,
        coaching_notes=all_coaching_notes[:10],
        observed_winner=obs_winner,
        observed_win_method=obs_method,
        windows=windows,
        verified_4pt_candidates=len(to_verify),
        input_tokens=s1_in + s2_in,
        output_tokens=s1_out + s2_out,
        thought_tokens=s1_th + s2_th,
        stage1_input_tokens=s1_in,
        stage1_output_tokens=s1_out,
        stage2_input_tokens=s2_in,
        stage2_output_tokens=s2_out,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )
