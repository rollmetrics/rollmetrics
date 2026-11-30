"""Idea 2 & 4: Deterministic rapid-event deduplication and 6-second 2-FPS zoom-in stabilization verifier."""

from __future__ import annotations

import base64
import io
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw
from pydantic import BaseModel

from rollmetrics.config import Settings, get_settings
from rollmetrics.evals.scoreboard_bench.masking import _find_binary
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.rules.schema import EventKind, MatchDivisionConfig, RawObservedEvent

logger = logging.getLogger(__name__)

POINT_SCORING_KINDS: frozenset[EventKind] = frozenset(
    {
        EventKind.TAKEDOWN,
        EventKind.SWEEP,
        EventKind.KNEE_ON_BELLY,
        EventKind.GUARD_PASS,
        EventKind.MOUNT,
        EventKind.BACK_CONTROL,
    }
)

ZOOM_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["confirm_points", "downgrade_advantage", "reject_scramble"],
        },
        "stabilized_full_3s": {"type": "boolean"},
        "consecutive_controlled_frames": {"type": "integer"},
        "actor_matches_proposal": {"type": "boolean"},
        "straddles_both_sides_of_torso": {"type": "boolean"},
        "ankle_trapped_in_half_guard": {"type": "boolean"},
        "both_hooks_inside_inner_thighs": {"type": "boolean"},
        "body_triangle_or_over_shoulder": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": [
        "verdict",
        "stabilized_full_3s",
        "consecutive_controlled_frames",
        "actor_matches_proposal",
    ],
}


class ZoomVerificationResult(BaseModel):
    verdict: Literal["confirm_points", "downgrade_advantage", "reject_scramble"]
    stabilized_full_3s: bool
    consecutive_controlled_frames: int
    actor_matches_proposal: bool = True
    straddles_both_sides_of_torso: bool = True
    ankle_trapped_in_half_guard: bool = False
    both_hooks_inside_inner_thighs: bool = True
    body_triangle_or_over_shoulder: bool = False
    reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


def dedupe_rapid_duplicate_events(
    raw_events: list[RawObservedEvent],
    *,
    cooldown_sec: float = 8.0,
) -> list[RawObservedEvent]:
    """Removes rapid duplicate point events for the same actor + event kind within cooldown_sec."""
    ordered = sorted(raw_events, key=lambda e: e.timestamp_sec)
    kept: list[RawObservedEvent] = []
    last_seen: dict[tuple[str, EventKind], float] = {}

    for ev in ordered:
        if ev.kind in POINT_SCORING_KINDS:
            key = (ev.actor.value, ev.kind)
            prev_t = last_seen.get(key)
            if prev_t is not None and (ev.timestamp_sec - prev_t) < cooldown_sec:
                continue
            last_seen[key] = ev.timestamp_sec
        kept.append(ev)
    return kept


def extract_6s_zoom_sheet(
    video_path: Path,
    *,
    center_sec: float,
    window_before_sec: float = 1.5,
    window_after_sec: float = 4.5,
    fps: float = 2.0,
    tile_w: int = 320,
    tile_h: int = 180,
) -> bytes | None:
    """Extracts a 6-second 2-FPS (12-frame) labeled 4x3 contact sheet around a candidate scoring event."""
    ffmpeg = _find_binary("ffmpeg")
    if not ffmpeg:
        return None
    start_s = max(0.0, center_sec - window_before_sec)
    dur_s = window_before_sec + window_after_sec
    n_frames = round(dur_s * fps)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        vf_str = (
            f"fps={fps:.2f},scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
            f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2"
        )
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{start_s:.2f}",
                "-t",
                f"{dur_s:.2f}",
                "-i",
                str(video_path),
                "-vf",
                vf_str,
                "-frames:v",
                str(n_frames),
                str(tmp / "z_%02d.jpg"),
            ],
            check=False,
            capture_output=True,
            timeout=45,
        )
        jpgs = sorted(tmp.glob("z_*.jpg"))
        if len(jpgs) < 4:
            return None

        cols, rows = 4, 3
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (12, 15, 20))
        draw = ImageDraw.Draw(sheet)
        for idx, jpg in enumerate(jpgs[: cols * rows]):
            r, c = divmod(idx, cols)
            x, y = c * tile_w, r * tile_h
            with Image.open(jpg) as im:
                sheet.paste(im.convert("RGB"), (x, y))
            rel_t = idx / fps
            abs_t = start_s + rel_t
            draw.rectangle([x + 4, y + 4, x + 132, y + 22], fill=(0, 0, 0))
            draw.text((x + 8, y + 7), f"+{rel_t:.1f}s (t={abs_t:.1f}s)", fill=(255, 255, 255))

        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def verify_event_6s_zoom(
    event: RawObservedEvent,
    *,
    video_path: Path,
    division: MatchDivisionConfig,
    verifier_model: str = "gemini-4-hydrogen",
    settings: Settings | None = None,
) -> ZoomVerificationResult:
    """Runs a dedicated 2-FPS 6-second zoom-in stabilization check on a single candidate point event."""
    from google import genai

    sheet = extract_6s_zoom_sheet(video_path, center_sec=event.timestamp_sec)
    if sheet is None:
        return ZoomVerificationResult(
            verdict="confirm_points",
            stabilized_full_3s=True,
            consecutive_controlled_frames=6,
            reason="sheet_unavailable_fallback",
        )

    cfg = settings or get_settings()
    client = genai.Client(api_key=cfg.gemini_api_key.strip())
    actor_app = division.athlete_a_appearance if event.actor.value == "A" else division.athlete_b_appearance
    opp_app = division.athlete_b_appearance if event.actor.value == "A" else division.athlete_a_appearance

    prompt = (
        "You are a strict IBJJF Black Belt 3.0-second stabilization judge.\n"
        f"Proposed event: Athlete {event.actor.value} ({actor_app}) scored `{event.kind.value}` "
        f"against opponent ({opp_app}) around t={event.timestamp_sec:.1f}s.\n"
        "Inspect this 12-frame chronological 2-FPS grid (0.5 seconds between consecutive frames).\n"
        "IBJJF RULE: Full points require CLEAR, UNCONTESTED CONTROL in-bounds for at least "
        "6 CONSECUTIVE FRAMES (3.0 full seconds) with the opponent's guard cleared / hips pinned / hooks in.\n"
        "- For `mount`: set `straddles_both_sides_of_torso=true` ONLY when knees/legs straddle BOTH sides of the "
        "torso (false for side_control), and set `ankle_trapped_in_half_guard=true` if the bottom athlete traps "
        "one foot or ankle in quarter/half guard (3/4 mount scores advantage, zero mount points).\n"
        "- For `back_control` (IBJJF Rule 2.5): set `both_hooks_inside_inner_thighs=true` ONLY when BOTH heels are "
        "inside the opponent's inner thighs, and set `body_triangle_or_over_shoulder=true` if a leg is draped over "
        "the shoulder/arm (crucifix/single-hook ride) or locked in a body triangle (advantage only).\n"
        "- If control is held cleanly for >= 6 consecutive frames: verdict = `confirm_points`.\n"
        "- If control is achieved briefly for 2..5 consecutive frames (1.0..2.5s) and the opponent scrambles "
        "or recovers guard: verdict = `downgrade_advantage`.\n"
        "- If it is a scramble, transition with no stabilized control, or nothing scored: verdict = `reject_scramble`.\n"
        "Also set `actor_matches_proposal=false` if the wrong Gi/rashguard color is attacking.\n"
        "Return strict JSON."
    )

    resp = client.interactions.create(
        model=verifier_model,
        input=[
            {"type": "image", "data": base64.b64encode(sheet).decode("ascii"), "mime_type": "image/jpeg"},
            {"type": "text", "text": prompt},
        ],
        generation_config={"thinking_level": "low"},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": ZOOM_VERIFY_SCHEMA,
        },
    )
    parsed = parse_json_lenient(extract_interaction_text(resp))
    u = getattr(resp, "usage", None)
    in_tok = int(getattr(u, "total_input_tokens", 0) or 0) if u else 0
    out_tok = int(getattr(u, "total_output_tokens", 0) or 0) if u else 0

    verdict = str(parsed.get("verdict") or "confirm_points")
    if verdict not in ("confirm_points", "downgrade_advantage", "reject_scramble"):
        verdict = "confirm_points"
    frames = int(parsed.get("consecutive_controlled_frames") or 0)
    stab = bool(parsed.get("stabilized_full_3s", verdict == "confirm_points"))
    straddles_torso = bool(parsed.get("straddles_both_sides_of_torso", True))
    ankle_trapped = bool(parsed.get("ankle_trapped_in_half_guard", False))
    both_hooks = bool(parsed.get("both_hooks_inside_inner_thighs", True))
    triangle_or_shoulder = bool(parsed.get("body_triangle_or_over_shoulder", False))

    # Enforce deterministic frame count guard: <6 consecutive 2-fps frames cannot be full 3.0s points
    if verdict == "confirm_points" and frames > 0 and frames < 6:
        verdict = "downgrade_advantage" if frames >= 2 else "reject_scramble"
        stab = False
    # Enforce deterministic IBJJF 4-point geometry guards (3/4 mount ankle pinch & Rule 2.5 inner-thigh hooks)
    if verdict == "confirm_points" and event.kind == EventKind.MOUNT and ((not straddles_torso) or ankle_trapped):
        verdict = "downgrade_advantage"
        stab = False
    if verdict == "confirm_points" and event.kind == EventKind.BACK_CONTROL and ((not both_hooks) or triangle_or_shoulder):
        verdict = "downgrade_advantage"
        stab = False

    return ZoomVerificationResult(
        verdict=verdict,  # type: ignore[arg-type]
        stabilized_full_3s=stab,
        consecutive_controlled_frames=frames,
        actor_matches_proposal=bool(parsed.get("actor_matches_proposal", True)),
        straddles_both_sides_of_torso=straddles_torso,
        ankle_trapped_in_half_guard=ankle_trapped,
        both_hooks_inside_inner_thighs=both_hooks,
        body_triangle_or_over_shoulder=triangle_or_shoulder,
        reason=str(parsed.get("reason") or ""),
        input_tokens=in_tok,
        output_tokens=out_tok,
    )


def apply_6s_zoom_verification(
    raw_events: list[RawObservedEvent],
    *,
    video_path: Path,
    division: MatchDivisionConfig,
    verifier_model: str = "gemini-4-hydrogen",
    settings: Settings | None = None,
) -> tuple[list[RawObservedEvent], dict[str, int]]:
    """Filters and calibrates candidate point events using 6-second 2-FPS zoom-in verification."""
    cleaned = dedupe_rapid_duplicate_events(raw_events, cooldown_sec=8.0)
    verified: list[RawObservedEvent] = []
    stats = {
        "input_events": len(raw_events),
        "after_dedupe": len(cleaned),
        "confirmed_points": 0,
        "downgraded_to_advantage": 0,
        "rejected_scrambles": 0,
        "swapped_actor": 0,
        "verifier_in_tokens": 0,
        "verifier_out_tokens": 0,
    }

    for ev in cleaned:
        if ev.kind not in POINT_SCORING_KINDS:
            verified.append(ev)
            continue
        try:
            res = verify_event_6s_zoom(
                ev,
                video_path=video_path,
                division=division,
                verifier_model=verifier_model,
                settings=settings,
            )
            stats["verifier_in_tokens"] += res.input_tokens
            stats["verifier_out_tokens"] += res.output_tokens
            if res.verdict == "reject_scramble":
                stats["rejected_scrambles"] += 1
                continue
            target_actor = ev.actor
            if not res.actor_matches_proposal:
                from rollmetrics.rules.schema import AthleteId

                target_actor = AthleteId("B") if ev.actor.value == "A" else AthleteId("A")
                stats["swapped_actor"] += 1

            if res.verdict == "downgrade_advantage":
                stats["downgraded_to_advantage"] += 1
                verified.append(
                    ev.model_copy(
                        update={
                            "actor": target_actor,
                            "kind": EventKind.ADVANTAGE,
                            "hold_duration_sec": min(2.0, max(1.0, res.consecutive_controlled_frames * 0.5)),
                        }
                    )
                )
            else:
                stats["confirmed_points"] += 1
                verified.append(
                    ev.model_copy(
                        update={
                            "actor": target_actor,
                            "hold_duration_sec": max(3.0, res.consecutive_controlled_frames * 0.5),
                        }
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Zoom verifier failed at t=%.1fs: %s", ev.timestamp_sec, exc)
            verified.append(ev)

    return verified, stats
