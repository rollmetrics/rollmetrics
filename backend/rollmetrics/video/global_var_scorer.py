"""Two-pass Global Timeline + Zoomed Active-Mat Video VAR IBJJF Scorer (global_var).

Architecture:
1. Stage 0 (Visual Identity & Wristband Grounder): Verifies Athlete A and Athlete B visual
   markers (Gi/rashguard, shorts, Green/Yellow competition belt or ankle band, hair/headgear)
   on early bout frames without assuming left/right starting side, and applies IBJJF Rulebook
   v6.1 Art. 1.3 referee Green/Yellow wristband mapping when applicable.
2. Stage 1 (Dual-Global Timeline Proposal): Uploads the full continuous match clip once and
   queries both `gemini-4-hydrogen` (low over-prediction bias) and `gemini-4-neon` (high multi-step
   recall) in parallel to propose candidate point transitions, advantages, penalties, and finishes.
3. Stage 2 (Zoomed Active-Mat Video VAR Adjudicator): Clusters candidate point and terminal events
   into zoomed 14-26s foreground-mat video clips (`[t_entry - 4s, t_award + 6s]`) and adjudicates
   each clip with `gemini-4-neon` against strict IBJJF v6.1 3.0s stabilization, cumulative
   transition rules (e.g. pass+mount = 7 pts, sweep+mount = 6 pts, body triangle = 4 pts), and
   physical tap vs `:00` regulation horn verification.
4. Stage 3 (Stateful Re-Score Guard & Consensus Advantage Filter): Filters impossible rapid
   re-scores of already-held positions and merges consensus/high-confidence advantages & penalties.
"""

from __future__ import annotations

import base64
import contextlib
import logging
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
from rollmetrics.providers.gemini_cloud import extract_interaction_text, extract_interaction_usage
from rollmetrics.rules.schema import EventKind, MatchDivisionConfig, RawObservedEvent
from rollmetrics.video.motion_pause_scorer import (
    POINT_SCORING_KINDS,
    _call_with_transient_retries,
    crop_active_mat_frame,
    find_media_binary,
    probe_video_duration,
)

logger = logging.getLogger(__name__)

STANDARD_REGULATION_SECS = (300.0, 360.0, 420.0, 480.0, 600.0)

IDENTITY_GROUNDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "athlete_a_frame1_side": {"type": "string", "enum": ["left", "right", "top", "bottom", "unclear"]},
        "athlete_a_visual_markers": {"type": "string"},
        "athlete_b_visual_markers": {"type": "string"},
        "green_yellow_athlete": {"type": "string", "enum": ["A", "B", "none"]},
    },
    "required": [
        "athlete_a_frame1_side",
        "athlete_a_visual_markers",
        "athlete_b_visual_markers",
        "green_yellow_athlete",
    ],
}

GLOBAL_PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entry_sec": {"type": "number"},
                    "timestamp_sec": {"type": "number"},
                    "actor": {"type": "string", "enum": ["A", "B"]},
                    "kind": {"type": "string", "enum": EVENT_KIND_VALUES},
                    "hold_duration_sec": {"type": "number"},
                    "in_bounds": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "summary": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "actor",
                    "kind",
                    "hold_duration_sec",
                    "in_bounds",
                    "confidence",
                ],
            },
        },
        "positional_dominance_leader": {"type": "string", "enum": ["A", "B", "even"]},
    },
    "required": ["events", "positional_dominance_leader"],
}

VIDEO_VAR_CLUSTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verified_events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "local_award_sec": {"type": "number"},
                    "actor": {"type": "string", "enum": ["A", "B"]},
                    "kind": {"type": "string", "enum": EVENT_KIND_VALUES},
                    "hold_duration_sec": {"type": "number"},
                    "in_bounds": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                    "identity_evidence": {"type": "string"},
                    "identity_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": [
                    "local_award_sec",
                    "actor",
                    "kind",
                    "hold_duration_sec",
                    "in_bounds",
                    "confidence",
                ],
            },
        },
        "confirmed_match_ending_tap_or_dq": {"type": "boolean"},
        "ended_by_regulation_horn_without_tap": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": [
        "verified_events",
        "confirmed_match_ending_tap_or_dq",
        "ended_by_regulation_horn_without_tap",
    ],
}


@dataclass
class IdentityAnchorCard:
    """Verified, non-contradictory athlete visual descriptors and IBJJF wristband mapping."""

    athlete_a_markers: str
    athlete_b_markers: str
    frame1_side_a: str = "unclear"
    green_yellow_athlete: str = "none"
    anchor_jpeg: bytes = b""
    composite_card_jpeg: bytes = b""
    user_confirmed: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0

    def pinned_image_bytes(self) -> bytes:
        return self.composite_card_jpeg or self.anchor_jpeg

    def format_prompt_block(self, *, allow_referee_signals: bool) -> str:
        lines = [
            "VERIFIED ATHLETE VISUAL IDENTITY (NEVER SWAP A AND B):",
            f"- Athlete A: {self.athlete_a_markers}",
            f"- Athlete B: {self.athlete_b_markers}",
        ]
        if self.composite_card_jpeg:
            lines.append(
                "- IMAGE 1 is the labeled ATHLETE IDENTITY CARD (LEFT white-bordered panel = ATHLETE A, "
                "RIGHT blue-bordered panel = ATHLETE B). Match every scoring action strictly against those portraits and markers."
            )
        lines.extend(
            [
                "- Do NOT assume Athlete A starts on the left or right; match strictly by uniform/belt/physical markers above.",
                "- Grappler causality check: ONLY the athlete achieving top control (takedown, sweep, knee_on_belly, guard_pass, mount) or rear hooks/body-triangle (back_control) can score 2/3/4 points.",
            ]
        )
        if allow_referee_signals and self.green_yellow_athlete in ("A", "B"):
            other = "B" if self.green_yellow_athlete == "A" else "A"
            lines.append(
                f"- IBJJF Art. 1.3 Wristband Rule: Athlete {self.green_yellow_athlete} wears the Green/Yellow competition belt or ankle band. "
                f"When the center referee signals points/advantages/penalties with his GREEN/YELLOW WRISTBAND (right hand), they belong to Athlete {self.green_yellow_athlete}; "
                f"signals with his BARE/UNBANDED (left) hand belong to Athlete {other}."
            )
        return "\n".join(lines)


@dataclass
class CandidateCluster:
    """A merged temporal window `[start_sec, end_sec]` containing candidate Stage-1 proposals for Video VAR."""

    start_sec: float
    end_sec: float
    is_terminal_window: bool
    proposals: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


@dataclass
class GlobalVarScoreOutput:
    """Output of the two-pass Global Timeline + Zoomed Video VAR scoring pipeline."""

    events: list[RawObservedEvent]
    tiebreak_leader: str = "even"
    var_clusters_inspected: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    uncertainty_flags: list[dict[str, Any]] = field(default_factory=list)
    cv_vlm_disagreements: list[dict[str, Any]] = field(default_factory=list)


def _detect_green_yellow_from_text(app_a: str, app_b: str) -> str:
    la = (app_a or "").lower()
    lb = (app_b or "").lower()
    a_gy = "green" in la or "yellow" in la
    b_gy = "green" in lb or "yellow" in lb
    if a_gy and not b_gy:
        return "A"
    if b_gy and not a_gy:
        return "B"
    return "none"


def _is_near_standard_regulation(total_dur: float, tol_sec: float = 16.0) -> bool:
    return any(abs(total_dur - reg) <= tol_sec for reg in STANDARD_REGULATION_SECS)


def _extract_cropped_frame(video_path: Path, ts: float, tmp_dir: Path, tag: str) -> bytes | None:
    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
    fp = tmp_dir / f"id_{tag}.jpg"
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{max(0.2, ts):.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(fp),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=25,
    )
    if proc.returncode != 0 or not fp.is_file():
        return None
    try:
        return crop_active_mat_frame(fp)
    except Exception:  # noqa: BLE001
        return fp.read_bytes()


def _have_distinct_uniform_colors(app_a: str, app_b: str) -> bool:
    def _base_color(s: str) -> str:
        low = (s or "").lower()
        for col in ("blue", "white", "black", "red", "purple", "grey", "gray"):
            if col in low:
                return col
        return ""

    ca, cb = _base_color(app_a), _base_color(app_b)
    return bool(ca and cb and ca != cb)


def ground_athlete_identities(
    video_path: Path,
    division: MatchDivisionConfig,
    *,
    total_dur: float,
    model_id: str,
    client: Any,
    tmp_dir: Path,
) -> IdentityAnchorCard:
    """Grounds Athlete A and Athlete B visual markers (fast bypass when uniform colors are already distinct)."""
    base_gy = _detect_green_yellow_from_text(division.athlete_a_appearance, division.athlete_b_appearance)
    if _have_distinct_uniform_colors(division.athlete_a_appearance, division.athlete_b_appearance):
        return IdentityAnchorCard(
            athlete_a_markers=division.athlete_a_appearance,
            athlete_b_markers=division.athlete_b_appearance,
            green_yellow_athlete=base_gy,
        )

    f1 = _extract_cropped_frame(video_path, min(14.0, total_dur * 0.15), tmp_dir, "f1")
    f2 = _extract_cropped_frame(video_path, min(32.0, total_dur * 0.30), tmp_dir, "f2")
    if not f1:
        return IdentityAnchorCard(
            athlete_a_markers=division.athlete_a_appearance,
            athlete_b_markers=division.athlete_b_appearance,
            green_yellow_athlete=base_gy,
        )

    items: list[dict[str, Any]] = [
        {"type": "image", "data": base64.b64encode(f1).decode("ascii"), "mime_type": "image/jpeg"},
    ]
    if f2:
        items.append({"type": "image", "data": base64.b64encode(f2).decode("ascii"), "mime_type": "image/jpeg"})
    prompt = (
        "These 1-2 active grappling images show two BJJ athletes wearing similar-colored uniforms.\n"
        f"- Official Athlete A registration: {division.athlete_a_appearance}\n"
        f"- Official Athlete B registration: {division.athlete_b_appearance}\n"
        "Match Athlete A and Athlete B carefully using any Green/Yellow belt or ankle band, sleeve length, hair/bald/beard/headgear, or patches (NEVER assume left/right starting side).\n"
        "Return concise non-contradictory visual markers for each athlete in strict JSON."
    )
    items.append({"type": "text", "text": prompt})
    try:
        kwargs: dict[str, Any] = {
            "model": model_id,
            "input": items,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": IDENTITY_GROUNDING_SCHEMA,
            },
        }
        if "gemma" not in model_id.lower():
            kwargs["generation_config"] = {"thinking_level": "medium"}
        resp = _call_with_transient_retries(lambda: client.interactions.create(**kwargs))
        txt = extract_interaction_text(resp)
        parsed = parse_json_lenient(txt)
        in_t, out_t, th_t = extract_interaction_usage(resp)

        a_mark = str(parsed.get("athlete_a_visual_markers") or "").strip()
        b_mark = str(parsed.get("athlete_b_visual_markers") or "").strip()
        gy = str(parsed.get("green_yellow_athlete") or "none").strip()
        if base_gy in ("A", "B"):
            gy = base_gy
        return IdentityAnchorCard(
            athlete_a_markers=f"{division.athlete_a_appearance} ({a_mark})" if a_mark else division.athlete_a_appearance,
            athlete_b_markers=f"{division.athlete_b_appearance} ({b_mark})" if b_mark else division.athlete_b_appearance,
            frame1_side_a=str(parsed.get("athlete_a_frame1_side") or "unclear"),
            green_yellow_athlete=gy if gy in ("A", "B") else "none",
            anchor_jpeg=f1,
            input_tokens=in_t,
            output_tokens=out_t,
            thought_tokens=th_t,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Identity grounder fallback: %s", exc)
        return IdentityAnchorCard(
            athlete_a_markers=division.athlete_a_appearance,
            athlete_b_markers=division.athlete_b_appearance,
            green_yellow_athlete=base_gy,
            anchor_jpeg=f1,
        )


def _build_global_proposal_prompt(
    division: MatchDivisionConfig,
    anchor: IdentityAnchorCard,
    total_dur: float,
    *,
    allow_referee_signals: bool,
    cv_anchor_block: str = "",
) -> str:
    ref_instructions = (
        "REFEREE & GRAPPLING EVIDENCE (FOREGROUND MAT ONLY):\n"
        "- Ignore any distant referees or athletes on background mats!\n"
        "- Combine grappling mechanics with the foreground center referee's official IBJJF signals:\n"
        "  * 2 fingers raised above shoulder = +2 pts (`takedown`, `sweep`, or `knee_on_belly` held >=3.0s).\n"
        "  * 3 fingers raised above shoulder = +3 pts (`guard_pass` held >=3.0s).\n"
        "  * 4 fingers raised above shoulder = +4 pts (`mount` or `back_control` with both inner-thigh hooks OR locked Figure-Four Body Triangle held >=3.0s).\n"
        "  * Arm extended HORIZONTALLY to the side (shoulder height) = +1 `advantage` (NEVER points!).\n"
        "  * Circular hand wave + point = `minor_foul` (+1 penalty) or `double_stalling` (+1 penalty each).\n"
        if allow_referee_signals
        else (
            "PURE GRAPPLING MECHANICS ONLY (NO REFEREE SIGNALS):\n"
            "- Score strictly from 3.0-second uninterrupted dominant control in-bounds:\n"
            "  * `takedown` (2 pts), `sweep` (2 pts from bottom guard to top), `knee_on_belly` (2 pts >=3.0s).\n"
            "  * `guard_pass` (3 pts: clearing all leg/ankle entanglements into side control or north-south >=3.0s).\n"
            "  * `mount` (4 pts: straddling torso with neither foot trapped in quarter-guard >=3.0s).\n"
            "  * `back_control` (4 pts: chest-to-back with BOTH uncrossed inner-thigh hooks OR locked Figure-Four Body Triangle >=3.0s).\n"
            "  * `advantage`: near-pass, near-sweep, quarter-guard mount, single-hook back, or 1.0..2.9s control.\n"
        )
    )
    return (
        f"You are an IBJJF Black Belt Head Referee tracking an entire {total_dur:.1f}-second "
        f"{division.age_division.value.upper()} {division.belt.value.upper()} BELT ({division.uniform.value.upper()}) match "
        "(broadcast scoreboard blacked out).\n\n"
        f"{anchor.format_prompt_block(allow_referee_signals=allow_referee_signals)}\n\n"
        f"{(cv_anchor_block + chr(10) + chr(10)) if cv_anchor_block else ''}"
        f"{ref_instructions}\n"
        "CRITICAL IBJJF RULES FOR ACCURATE TIMELINES:\n"
        "1. CUMULATIVE TRANSITIONS: Passing guard directly into stabilized Mount scores BOTH `guard_pass` (3) AND `mount` (4) = 7 pts. "
        "Sweeping from bottom guard directly into stabilized Mount scores BOTH `sweep` (2) AND `mount` (4) = 6 pts. Emit each stage!\n"
        "2. NO DOUBLE-COUNTING HELD POSITIONS: Once an athlete scores `guard_pass`, `mount`, or `back_control`, do NOT emit it again while they remain on top unless the opponent first recovered guard or escaped.\n"
        "3. EXACT TIMESTAMPING: Set `entry_sec` to when the transition begins, and set `timestamp_sec` to the EXACT second the 3.0s stabilization completes (or referee signals).\n"
        "4. ANTI-HALLUCINATION SUBMISSION RULE: NEVER emit `submission` on mid-match out-of-bounds resets ('Parou!') or when the `:00` regulation horn ends the match! "
        "Emit `submission` ONLY if an unmistakable physical tap or match-ending choke/joint stoppage permanently ends the bout. "
        "Always inspect the final 60 seconds closely for late submissions (armbar, choke, leg lock, kimura) happening right before athletes stand up, re-tie belts, or receive the referee hand raise, since tournament videos often include 20 to 35 seconds of post-tapout wrap-up at the end.\n"
        "5. PENALTY CASCADE RULE: On a 2nd or 3rd stalling/foul penalty, emit ONLY `minor_foul` (or `double_stalling`) on the penalized athlete; NEVER emit a separate `takedown`/`sweep`/`advantage` for the automatic referee penalty-bonus signal.\n"
        "6. Set `positional_dominance_leader` ('A' or 'B') ONLY if one athlete clearly initiated more real attacks across regulation; otherwise set 'even'.\n"
        "Return strict JSON matching the schema."
    )


def compute_foreground_mat_crop_box(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    tmp_dir: Path,
    tag: str,
) -> tuple[int, int, int, int] | None:
    """Computes a stable foreground mat crop `(x, y, w, h)` preserving standing referee raised hands."""
    import numpy as np
    from PIL import Image

    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None

    mid_times = [
        start_sec + 0.20 * (end_sec - start_sec),
        start_sec + 0.50 * (end_sec - start_sec),
        start_sec + 0.80 * (end_sec - start_sec),
    ]
    boxes: list[tuple[int, int, int, int]] = []
    full_w = full_h = 0
    for i, ts in enumerate(mid_times):
        fp = tmp_dir / f"crop_{tag}_{i}.jpg"
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{max(0.1, ts):.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(fp),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        if proc.returncode != 0 or not fp.is_file():
            continue
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            full_w, full_h = rgb.size
            arr = np.asarray(rgb, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        non_black = luma > 10.0
        ys, xs = np.where(non_black)
        if len(xs) > 200:
            boxes.append((int(np.min(xs)), int(np.min(ys)), int(np.max(xs)), int(np.max(ys))))
        fp.unlink(missing_ok=True)

    if not boxes or full_w < 160 or full_h < 120:
        return None

    # Trim outer 8% horizontal arena crowd margins while keeping full top headroom for referee signals
    x0 = max(0, int(full_w * 0.07))
    x1 = min(full_w, int(full_w * 0.93))
    y0 = max(0, int(full_h * 0.03))
    y1 = min(full_h, max(b[3] for b in boxes))
    cw = ((x1 - x0) // 2) * 2
    ch = ((y1 - y0) // 2) * 2
    if cw < 160 or ch < 120:
        return None
    return (x0, y0, cw, ch)


def cv_events_to_anchor_proposals(
    cv_events: list[Any] | None,
    *,
    allow_referee_signals: bool = True,
) -> list[dict[str, Any]]:
    """Converts $0.00 local CV referee gesture events into Stage-2 Video VAR candidate seeds."""
    if not allow_referee_signals or not cv_events:
        return []
    kind_map = {
        "two_fingers_vertical": "takedown",
        "three_fingers_vertical": "guard_pass",
        "four_fingers_vertical": "mount",
        "match_end_x_arms": "submission",
        "vertical_arm_uncounted": "takedown",
    }
    proposals: list[dict[str, Any]] = []
    for ev in cv_events:
        if isinstance(ev, dict):
            kind = str(ev.get("kind") or "")
            t0 = float(ev.get("t_start", ev.get("timestamp_sec", 0.0)) or 0.0)
            t1 = float(ev.get("t_end", t0) or t0)
            arm = str(ev.get("arm") or "none")
            conf = float(ev.get("confidence", 0.8) or 0.8)
        else:
            kind = str(getattr(ev, "kind", "") or "")
            if hasattr(kind, "value"):
                kind = str(kind.value)
            t0 = float(getattr(ev, "t_start", getattr(ev, "timestamp_sec", 0.0)) or 0.0)
            t1 = float(getattr(ev, "t_end", t0) or t0)
            arm = str(getattr(ev, "arm", "none") or "none")
            conf = float(getattr(ev, "confidence", 0.8) or 0.8)
        mapped = kind_map.get(kind)
        if not mapped:
            continue
        proposals.append(
            {
                "entry_sec": round(max(0.0, t0 - 3.5), 1),
                "timestamp_sec": round(0.5 * (t0 + t1), 1),
                "actor": "A",
                "kind": mapped,
                "hold_duration_sec": 3.0,
                "in_bounds": True,
                "confidence": round(conf, 3),
                "summary": f"CV $0.00 gesture anchor ({kind}, arm={arm})",
            }
        )
    return proposals


def cluster_candidate_windows(
    model_events: list[tuple[str, list[dict[str, Any]]]],
    *,
    total_dur: float,
    force_terminal_check: bool,
) -> list[CandidateCluster]:
    """Merges candidate point-scoring and terminal finish proposals into zoomed VAR windows."""
    intervals: list[tuple[float, float, str, dict[str, Any]]] = []
    terminal_cutoff = max(0.0, total_dur - 55.0)

    all_grappling_ts: list[float] = []
    for _m_tag, evs in model_events:
        for raw in evs:
            c_ev = coerce_raw_event(raw)
            if c_ev is not None and c_ev.kind not in (EventKind.SUBMISSION, EventKind.SERIOUS_FOUL):
                all_grappling_ts.append(max(0.0, min(total_dur, float(raw.get("timestamp_sec", c_ev.timestamp_sec) or 0.0))))

    for model_tag, evs in model_events:
        for raw in evs:
            coerced = coerce_raw_event(raw)
            if coerced is None:
                continue
            ts = max(0.0, min(total_dur, float(raw.get("timestamp_sec", coerced.timestamp_sec) or 0.0)))
            entry_raw = raw.get("entry_sec")
            entry_t = (
                max(0.0, min(ts, float(entry_raw)))
                if isinstance(entry_raw, (int, float)) and float(entry_raw) > 0.0
                else max(0.0, ts - 5.0)
            )
            if coerced.kind in POINT_SCORING_KINDS:
                w0 = max(0.0, min(entry_t - 3.0, ts - 8.5))
                w1 = min(total_dur, ts + 6.0)
                if w1 - w0 < 13.0:
                    w0 = max(0.0, w1 - 13.0)
                intervals.append((round(w0, 1), round(w1, 1), model_tag, raw))
            elif coerced.kind in (EventKind.SUBMISSION, EventKind.SERIOUS_FOUL):
                has_later_grappling = any(gt > ts + 14.0 for gt in all_grappling_ts)
                if ts >= terminal_cutoff or not has_later_grappling:
                    w0 = max(0.0, min(entry_t - 3.5, ts - 9.0))
                    w1 = total_dur if ts >= total_dur - 18.0 else min(total_dur, ts + 8.5)
                    if w1 - w0 < 14.0:
                        w0 = max(0.0, w1 - 14.0)
                    intervals.append((round(w0, 1), round(w1, 1), model_tag, raw))

    if force_terminal_check and total_dur >= 20.0:
        last_grapple_ts = max(all_grappling_ts) if all_grappling_ts else 0.0
        has_late_grapple = (total_dur - 55.0) <= last_grapple_ts <= (total_dur - 6.0)
        if has_late_grapple:
            w0_term = round(max(0.0, min(last_grapple_ts - 4.0, total_dur - 48.0)), 1)
            w1_term = round(total_dur, 1)
            if w1_term - w0_term > 50.0:
                w0_term = round(w1_term - 50.0, 1)
            has_term = any(
                w0 <= last_grapple_ts + 2.0 and w1 >= total_dur - 4.0 for w0, w1, _m, _r in intervals
            )
            probe_ts = round(min(w1_term - 1.0, last_grapple_ts + 8.0), 1)
        else:
            w0_term = round(max(0.0, total_dur - 48.0), 1)
            w1_term = round(total_dur, 1)
            has_term = any(
                w0 <= max(0.0, total_dur - 36.0) and w1 >= total_dur - 4.0
                for w0, w1, _m, _r in intervals
            )
            probe_ts = round(max(w0_term + 1.0, total_dur - 20.0), 1)
        if not has_term:
            intervals.append(
                (
                    w0_term,
                    w1_term,
                    "terminal_probe",
                    {
                        "timestamp_sec": probe_ts,
                        "actor": "A",
                        "kind": "submission",
                        "hold_duration_sec": 1.0,
                        "in_bounds": True,
                        "confidence": 0.5,
                        "summary": "End-of-bout submission and stoppage verification",
                    },
                )
            )

    if not intervals:
        return []

    intervals.sort(key=lambda x: (x[0], x[1]))
    clusters: list[CandidateCluster] = []
    for w0, w1, m_tag, raw in intervals:
        if clusters and w0 <= clusters[-1].end_sec + 5.0 and (max(clusters[-1].end_sec, w1) - clusters[-1].start_sec) <= 28.0:
            clusters[-1].end_sec = round(max(clusters[-1].end_sec, w1), 1)
            clusters[-1].proposals.append((m_tag, raw))
        else:
            clusters.append(
                CandidateCluster(
                    start_sec=w0,
                    end_sec=w1,
                    is_terminal_window=False,
                    proposals=[(m_tag, raw)],
                )
            )

    for idx, cl in enumerate(clusters):
        is_last = idx == (len(clusters) - 1)
        has_later_grappling = any(gt > cl.end_sec + 10.0 for gt in all_grappling_ts)
        cl.is_terminal_window = (cl.end_sec >= terminal_cutoff) or (is_last and not has_later_grappling)
    return clusters


def enforce_ibjjf_rescore_rules(
    events: list[RawObservedEvent],
    *,
    bout_duration_sec: float,
) -> list[RawObservedEvent]:
    """Enforces IBJJF position re-score invariants and rejects impossible mid-bout submissions."""
    del bout_duration_sec
    ordered = sorted(events, key=lambda e: float(e.timestamp_sec))
    cleaned: list[RawObservedEvent] = []
    last_point_by_actor_kind: dict[tuple[str, EventKind], float] = {}
    last_adv_by_actor: dict[str, float] = {}
    last_pen_by_actor: dict[str, float] = {}
    last_any_stalling_sec: float | None = None

    for ev in ordered:
        t = float(ev.timestamp_sec)
        actor = ev.actor.value

        # 1. Impossible mid-bout submission/DQ guard: if grappling continues >12s later, match did not end
        if ev.kind in (EventKind.SUBMISSION, EventKind.SERIOUS_FOUL):
            later_action = any(
                float(other.timestamp_sec) > t + 12.0
                for other in ordered
                if other is not ev
            )
            if later_action:
                # Escaped submission threat -> +1 IBJJF advantage, never match end
                if ev.kind == EventKind.SUBMISSION:
                    ev = ev.model_copy(update={"kind": EventKind.ADVANTAGE, "hold_duration_sec": 2.0})
                else:
                    continue

        # 2. Prevent re-scoring an already-held dominant pin/back/pass without an intervening reset/escape
        if ev.kind in POINT_SCORING_KINDS:
            cooldown = (
                38.0
                if ev.kind in (EventKind.GUARD_PASS, EventKind.MOUNT, EventKind.BACK_CONTROL)
                else 14.0
            )
            prev_t = last_point_by_actor_kind.get((actor, ev.kind))
            if prev_t is not None and (t - prev_t) < cooldown:
                # Allow re-score only if opponent scored a sweep/takedown in between (proving position reset)
                opp = "B" if actor == "A" else "A"
                intervening_reset = any(
                    prev_t < float(prev_ev.timestamp_sec) < t
                    and prev_ev.actor.value == opp
                    and prev_ev.kind in (EventKind.SWEEP, EventKind.TAKEDOWN)
                    for prev_ev in cleaned
                )
                if not intervening_reset:
                    continue
            last_point_by_actor_kind[(actor, ev.kind)] = t
            cleaned.append(ev)
            continue

        if ev.kind == EventKind.ADVANTAGE:
            prev_adv = last_adv_by_actor.get(actor)
            if prev_adv is not None and (t - prev_adv) < 10.0:
                continue
            last_adv_by_actor[actor] = t
            cleaned.append(ev)
            continue

        if ev.kind in (EventKind.MINOR_FOUL, EventKind.DOUBLE_STALLING):
            # IBJJF Art. 6.3.2 enforces a 20.0s stalling clock; suppress duplicate/cross-actor stalling calls <24s
            if last_any_stalling_sec is not None and (t - last_any_stalling_sec) < 24.0 and (
                ev.kind == EventKind.DOUBLE_STALLING or actor in last_pen_by_actor
            ):
                continue
            prev_pen = last_pen_by_actor.get(actor)
            if prev_pen is not None and (t - prev_pen) < 22.0:
                continue
            last_any_stalling_sec = t
            if ev.kind == EventKind.DOUBLE_STALLING:
                last_pen_by_actor["A"] = t
                last_pen_by_actor["B"] = t
            else:
                last_pen_by_actor[actor] = t
            cleaned.append(ev)
            continue

        cleaned.append(ev)

    return cleaned


def merge_non_var_advantages_and_penalties(
    hydro_events: list[dict[str, Any]],
    neon_events: list[dict[str, Any]],
    clusters: list[CandidateCluster],
) -> list[RawObservedEvent]:
    """Collects consensus or high-confidence advantages and penalties outside Stage-2 VAR windows."""

    def _in_cluster(ts: float) -> bool:
        return any((c.start_sec + 1.5) <= ts <= (c.end_sec - 1.5) for c in clusters)

    non_pt_kinds = {EventKind.ADVANTAGE, EventKind.MINOR_FOUL, EventKind.DOUBLE_STALLING}
    h_parsed = [
        ev
        for raw in hydro_events
        if (ev := coerce_raw_event(raw)) is not None
        and ev.kind in non_pt_kinds
        and not _in_cluster(float(ev.timestamp_sec))
    ]
    n_parsed = [
        ev
        for raw in neon_events
        if (ev := coerce_raw_event(raw)) is not None
        and ev.kind in non_pt_kinds
        and not _in_cluster(float(ev.timestamp_sec))
    ]

    kept: list[RawObservedEvent] = []
    used_h: set[int] = set()
    pen_kinds = {EventKind.MINOR_FOUL, EventKind.DOUBLE_STALLING}
    for nev in n_parsed:
        nt = float(nev.timestamp_sec)
        match_idx = next(
            (
                hi
                for hi, hev in enumerate(h_parsed)
                if hi not in used_h
                and (
                    hev.kind == nev.kind
                    or (hev.kind in pen_kinds and nev.kind in pen_kinds)
                )
                and (
                    EventKind.DOUBLE_STALLING in (hev.kind, nev.kind)
                    or hev.actor == nev.actor
                )
                and abs(float(hev.timestamp_sec) - nt) <= 15.0
            ),
            None,
        )
        if match_idx is not None:
            used_h.add(match_idx)
            avg_t = round(0.5 * (nt + float(h_parsed[match_idx].timestamp_sec)), 1)
            chosen = h_parsed[match_idx] if h_parsed[match_idx].kind == EventKind.DOUBLE_STALLING else nev
            kept.append(chosen.model_copy(update={"timestamp_sec": avg_t}))
        elif nev.kind == EventKind.ADVANTAGE and float(nev.confidence) >= 0.90:
            kept.append(nev)

    return kept


def score_video_global_var(
    video_path: Path,
    division: MatchDivisionConfig,
    *,
    primary_model: str = "gemini-4-neon",
    companion_model: str = "gemini-4-hydrogen",
    var_model: str = "gemini-4-neon",
    prompt_variant: Literal["standard_ref_aware", "grappling_only", "id_locked_v2"] = "id_locked_v2",
    thinking_level: str = "medium",
    max_var_workers: int = 6,
    total_dur_override: float | None = None,
    genai_client: Any | None = None,
    settings: Settings | None = None,
    precomputed_anchor: IdentityAnchorCard | None = None,
    cv_events: list[Any] | None = None,
    frame_states: list[Any] | None = None,
    state_transitions: list[Any] | None = None,
    cv_uncertainty_flags: list[Any] | None = None,
) -> GlobalVarScoreOutput:
    """Runs Stage 0 Identity Grounding + Stage 1 Dual-Global Proposal + Stage 2 Video VAR + Stage 3 IBJJF Guards."""
    from google import genai
    from google.genai import types

    cfg = settings or get_settings()
    client = genai_client
    if client is None:
        if not cfg.gemini_api_key.strip():
            raise RuntimeError("GEMINI_API_KEY is required for global_var video scoring.")
        client = genai.Client(
            api_key=cfg.gemini_api_key.strip(),
            http_options=types.HttpOptions(timeout=480000),
        )

    ffmpeg = find_media_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary is required for global_var video scoring.")

    probed_dur = total_dur_override or probe_video_duration(video_path) or float(division.resolved_duration_sec())
    total_dur = max(5.0, float(probed_dur))
    allow_ref = prompt_variant != "grappling_only"
    cv_u_codes: list[str] = []
    norm_cv_flags: list[dict[str, Any]] = []
    for uf in cv_uncertainty_flags or []:
        if isinstance(uf, dict):
            norm_cv_flags.append(dict(uf))
            c = str(uf.get("code") or "")
        elif hasattr(uf, "model_dump"):
            d_uf = uf.model_dump()
            norm_cv_flags.append(d_uf)
            c = str(d_uf.get("code") or "")
        else:
            c = str(getattr(uf, "code", uf) or "")
            norm_cv_flags.append({"code": c, "scope": "bout", "detail": str(uf)})
        if c and c not in cv_u_codes:
            cv_u_codes.append(c)

    cv_anchor_block = ""
    if (allow_ref and cv_events) or frame_states or state_transitions:
        from rollmetrics.video.ref_gesture_detector import format_cv_gesture_anchors_for_gemini

        cv_anchor_block = format_cv_gesture_anchors_for_gemini(
            cv_events,
            allow_referee_signals=allow_ref,
            frame_states=frame_states,
            state_transitions=state_transitions,
            uncertainty_codes=cv_u_codes,
        )
    t_start = time.perf_counter()

    total_cost = 0.0
    tot_in = tot_out = tot_th = 0

    def _add_cost(m_id: str, in_t: int, out_t: int, th_t: int) -> None:
        nonlocal total_cost, tot_in, tot_out, tot_th
        pr = get_model_pricing(m_id)
        total_cost += (in_t / 1_000_000.0) * pr.input_usd_per_1m_tokens + (out_t / 1_000_000.0) * pr.output_usd_per_1m_tokens
        tot_in += in_t
        tot_out += out_t
        tot_th += th_t

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        def _upload_video_file(target_path: Path) -> Any:
            up = _call_with_transient_retries(lambda: client.files.upload(file=str(target_path)))
            deadline = time.monotonic() + 150.0
            while time.monotonic() < deadline:
                st = str(getattr(up, "state", "") or "").upper()
                if st.endswith("ACTIVE") or st == "ACTIVE":
                    return up
                if st.endswith("FAILED"):
                    raise RuntimeError(f"Gemini File API failed on video upload {target_path.name}")
                time.sleep(1.5)
                up_name = up.name
                up = _call_with_transient_retries(lambda _n=up_name: client.files.get(name=_n))
            return up

        use_windowed_reanchor = bool(precomputed_anchor is not None and total_dur > 360.0)
        uploaded_main = None

        if precomputed_anchor is not None:
            anchor_card = precomputed_anchor
            if not use_windowed_reanchor:
                uploaded_main = _upload_video_file(video_path)
        else:
            with ThreadPoolExecutor(max_workers=2) as boot_ex:
                fut_up = boot_ex.submit(_upload_video_file, video_path)
                fut_id = boot_ex.submit(
                    ground_athlete_identities,
                    video_path,
                    division,
                    total_dur=total_dur,
                    model_id=primary_model,
                    client=client,
                    tmp_dir=tmp_dir,
                )
                uploaded_main = fut_up.result()
                anchor_card = fut_id.result()

        _add_cost(primary_model, anchor_card.input_tokens, anchor_card.output_tokens, anchor_card.thought_tokens)

        try:
            # Stage 1: Global Timeline Proposal (or overlapping 4-min re-anchored windows for >6 min rolls)
            pinned_bytes = anchor_card.pinned_image_bytes()
            anchor_b64 = base64.b64encode(pinned_bytes).decode("ascii") if pinned_bytes else ""

            stage1_models = [primary_model]
            if (
                companion_model.strip()
                and companion_model.strip() != primary_model
                and not (use_windowed_reanchor and total_dur > 480.0)
            ):
                stage1_models.append(companion_model.strip())

            model_proposals: list[tuple[str, list[dict[str, Any]]]] = []
            dom_votes: list[str] = []

            if use_windowed_reanchor:
                win_len = 240.0
                overlap = 15.0
                windows: list[tuple[float, float, float]] = []
                w_start = 0.0
                while w_start < total_dur - 1.0:
                    w_end = min(total_dur, w_start + win_len + overlap)
                    own_end = min(total_dur, w_start + win_len)
                    windows.append((w_start, w_end, own_end))
                    if w_end >= total_dur:
                        break
                    w_start += win_len

                merged_by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in stage1_models}
                for w_idx, (ws, we, own_end) in enumerate(windows):
                    seg_path = tmp_dir / f"reanchor_win_{w_idx}.mp4"
                    seg_dur = max(2.0, we - ws)
                    cut_proc = subprocess.run(
                        [
                            ffmpeg,
                            "-y",
                            "-ss",
                            f"{ws:.2f}",
                            "-t",
                            f"{seg_dur:.2f}",
                            "-i",
                            str(video_path),
                            "-c",
                            "copy",
                            "-avoid_negative_ts",
                            "make_zero",
                            str(seg_path),
                        ],
                        capture_output=True,
                        check=False,
                        timeout=45,
                    )
                    if cut_proc.returncode != 0 or not seg_path.is_file() or seg_path.stat().st_size < 1024:
                        continue
                    up_seg = _upload_video_file(seg_path)
                    try:
                        win_prompt = _build_global_proposal_prompt(
                            division,
                            anchor_card,
                            seg_dur,
                            allow_referee_signals=allow_ref,
                            cv_anchor_block=cv_anchor_block,
                        )
                        for m_id in stage1_models:
                            items: list[dict[str, Any]] = []
                            if anchor_b64:
                                items.append({"type": "image", "data": anchor_b64, "mime_type": "image/jpeg"})
                            items.append({"type": "video", "uri": up_seg.uri, "mime_type": "video/mp4", "processing": "agentic"})
                            items.append({"type": "text", "text": win_prompt})
                            kwargs: dict[str, Any] = {
                                "model": m_id,
                                "input": items,
                                "response_format": {
                                    "type": "text",
                                    "mime_type": "application/json",
                                    "schema": GLOBAL_PROPOSAL_SCHEMA,
                                },
                            }
                            if thinking_level and "gemma" not in m_id.lower():
                                kwargs["generation_config"] = {"thinking_level": thinking_level}
                            resp = _call_with_transient_retries(lambda _kw=kwargs: client.interactions.create(**_kw))
                            parsed = parse_json_lenient(extract_interaction_text(resp))
                            it, ot, th = extract_interaction_usage(resp)
                            _add_cost(m_id, it, ot, th)
                            dom = str(parsed.get("positional_dominance_leader") or "even").strip()
                            if dom in ("A", "B"):
                                dom_votes.append(dom)
                            is_last = w_idx == len(windows) - 1
                            for raw_ev in list(parsed.get("events") or []):
                                if not isinstance(raw_ev, dict):
                                    continue
                                g_ts = round(ws + max(0.0, float(raw_ev.get("timestamp_sec", 0.0) or 0.0)), 1)
                                if g_ts < ws or (not is_last and g_ts >= own_end):
                                    continue
                                g_entry = round(ws + max(0.0, float(raw_ev.get("entry_sec", raw_ev.get("timestamp_sec", 0.0)) or 0.0)), 1)
                                merged_by_model[m_id].append({**raw_ev, "timestamp_sec": g_ts, "entry_sec": g_entry})
                    finally:
                        with contextlib.suppress(Exception):
                            client.files.delete(name=up_seg.name)
                for m_id in stage1_models:
                    model_proposals.append((m_id, merged_by_model[m_id]))
            else:
                global_prompt = _build_global_proposal_prompt(
                    division,
                    anchor_card,
                    total_dur,
                    allow_referee_signals=allow_ref,
                    cv_anchor_block=cv_anchor_block,
                )

                def _run_global_model(m_id: str) -> tuple[str, list[dict[str, Any]], str, int, int, int]:
                    items: list[dict[str, Any]] = []
                    if anchor_b64:
                        items.append({"type": "image", "data": anchor_b64, "mime_type": "image/jpeg"})
                    items.append({"type": "video", "uri": uploaded_main.uri, "mime_type": "video/mp4", "processing": "agentic"})
                    items.append({"type": "text", "text": global_prompt})
                    kwargs: dict[str, Any] = {
                        "model": m_id,
                        "input": items,
                        "response_format": {
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": GLOBAL_PROPOSAL_SCHEMA,
                        },
                    }
                    if thinking_level and "gemma" not in m_id.lower():
                        kwargs["generation_config"] = {"thinking_level": thinking_level}
                    resp = _call_with_transient_retries(lambda: client.interactions.create(**kwargs))
                    txt = extract_interaction_text(resp)
                    parsed = parse_json_lenient(txt)
                    in_t, out_t, th_t = extract_interaction_usage(resp)
                    dom = str(parsed.get("positional_dominance_leader") or "even").strip()
                    return m_id, list(parsed.get("events") or []), dom, in_t, out_t, th_t

                with ThreadPoolExecutor(max_workers=len(stage1_models)) as s1_ex:
                    for fut in as_completed([s1_ex.submit(_run_global_model, m) for m in stage1_models]):
                        m_id, ev_list, dom, it, ot, th = fut.result()
                        model_proposals.append((m_id, ev_list))
                        if dom in ("A", "B"):
                            dom_votes.append(dom)
                        _add_cost(m_id, it, ot, th)
        finally:
            if uploaded_main is not None:
                with contextlib.suppress(Exception):
                    client.files.delete(name=uploaded_main.name)

        # Determine positional dominance leader ONLY when all Stage-1 models unanimously agree
        tiebreak_leader = "even"
        if len(dom_votes) == len(stage1_models) and len(set(dom_votes)) == 1:
            tiebreak_leader = dom_votes[0]

        # Stage 2: Cluster candidate windows + Zoomed Active-Mat Video VAR
        cluster_inputs = list(model_proposals)
        cv_proposals = cv_events_to_anchor_proposals(cv_events, allow_referee_signals=allow_ref)
        if cv_proposals:
            cluster_inputs.append(("cv_anchor", cv_proposals))
        clusters = cluster_candidate_windows(
            cluster_inputs,
            total_dur=total_dur,
            force_terminal_check=(total_dur >= 20.0),
        )
        if use_windowed_reanchor and len(clusters) > 12:
            clusters = [*clusters[:11], clusters[-1]]

        var_verified_events: list[RawObservedEvent] = []
        if clusters and var_model.strip():
            crop_box = compute_foreground_mat_crop_box(video_path, 0.0, total_dur, tmp_dir, "mat")

            def _verify_one_cluster(c_idx_and_cluster: tuple[int, CandidateCluster]) -> tuple[list[RawObservedEvent], int, int, int]:
                c_idx, cl = c_idx_and_cluster
                clip_dur = max(4.0, cl.end_sec - cl.start_sec)
                var_mp4 = tmp_dir / f"var_{c_idx:02d}.mp4"
                vf_parts = []
                if crop_box is not None:
                    cx, cy, cw, ch = crop_box
                    vf_parts.append(f"crop={cw}:{ch}:{cx}:{cy}")
                vf_parts.append("scale=-2:720" if cl.is_terminal_window else "scale=-2:540")
                vf_arg = ",".join(vf_parts)

                var_cmd = [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{cl.start_sec:.2f}",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{clip_dur:.2f}",
                    "-vf",
                    vf_arg,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "21" if cl.is_terminal_window else "20",
                ]
                if cl.is_terminal_window:
                    var_cmd.extend(["-map", "0:v:0", "-map", "0:a:0?", "-c:a", "aac", "-b:a", "64k"])
                else:
                    var_cmd.append("-an")
                var_cmd.append(str(var_mp4))
                subprocess.run(
                    var_cmd,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                )

                up_var = _call_with_transient_retries(lambda: client.files.upload(file=str(var_mp4)))
                try:
                    deadline = time.monotonic() + 90.0
                    while time.monotonic() < deadline:
                        st = str(getattr(up_var, "state", "") or "").upper()
                        if st.endswith("ACTIVE") or st == "ACTIVE":
                            break
                        if st.endswith("FAILED"):
                            raise RuntimeError(f"VAR clip upload failed on cluster {c_idx}")
                        time.sleep(1.0)
                        up_n = up_var.name
                        up_var = _call_with_transient_retries(lambda _n=up_n: client.files.get(name=_n))

                    prop_lines = []
                    for m_tag, p_raw in cl.proposals:
                        p_t = round(float(p_raw.get("timestamp_sec", 0.0) or 0.0) - cl.start_sec, 1)
                        prop_lines.append(
                            f"  - [{m_tag}] local t={p_t:.1f}s (global {float(p_raw.get('timestamp_sec', 0.0) or 0.0):.1f}s): "
                            f"Athlete {p_raw.get('actor')} -> `{p_raw.get('kind')}` ({p_raw.get('summary', '')})"
                        )
                    props_block = "\n".join(prop_lines)

                    distinct_models = {m_tag for m_tag, _ in cl.proposals if m_tag != "terminal_probe"}
                    is_terminal_probe_only = cl.is_terminal_window and not distinct_models
                    is_consensus_cluster = len(distinct_models) >= 2 or len(stage1_models) == 1
                    if is_terminal_probe_only:
                        consensus_header = (
                            "END-OF-BOUT VERIFICATION WINDOW (closing sequence through stoppage and referee hand raise): "
                            "Inspect both video and audio carefully to detect any late scoring transition, "
                            "locked submission (armbar, choke, leg lock, kimura) with a tapout and referee stoppage, "
                            "or a regulation horn finish."
                        )
                    elif is_consensus_cluster:
                        consensus_header = (
                            "CONSENSUS SCORING WINDOW (BOTH independent global models detected a score here): "
                            "Determine the exact dominant actor (A vs B) and exact IBJJF point value (2, 3, 4, or cumulative 3+4=7 / 2+4=6); "
                            "downgrade to `advantage` ONLY if you clearly observe <3.0s escape, trapped quarter-guard/single-hook, or horizontal-only referee advantage signal."
                        )
                    else:
                        consensus_header = (
                            "SINGLE-MODEL CANDIDATE WINDOW (high false-positive risk - the companion model saw 0 points here): "
                            "Award 2/3/4 points ONLY if you clearly verify >=3.0s uninterrupted top/back stabilization free of leg entanglement "
                            "(or an explicit 2/3/4-finger foreground referee signal); reject guard pulls and scrambles (`verified_events: []`)."
                        )

                    ref_var_rule = (
                        "- Check BOTH 3.0s grappling stabilization in-bounds AND any visible foreground center referee signal:\n"
                        "  * 2 fingers raised = 2 pts (`takedown`, `sweep`, `knee_on_belly`); 3 fingers = 3 pts (`guard_pass`); 4 fingers = 4 pts (`mount`, `back_control`).\n"
                        "  * Horizontal side-extended arm = +1 `advantage` ONLY (never points!).\n"
                        "  * Note: the referee may stand outside the crop or signal slightly after the clip ends, so DO NOT reject clear >=3.0s stabilized grappling solely because the referee is off-camera.\n"
                        "  * Ignore any referees on distant background mats.\n"
                        if allow_ref
                        else "- Score STRICTLY from 3.0s uninterrupted grappling stabilization in-bounds (ignore any referee gestures).\n"
                    )
                    terminal_rule = (
                        f"TERMINAL FINISH CHECK (clip ends at global {cl.end_sec:.1f}s / total bout {total_dur:.1f}s):\n"
                        "- Inspect BOTH video and audio. Set `confirmed_match_ending_tap_or_dq: true` and emit `submission` (or `serious_foul`) ONLY if an athlete "
                        "is caught in a submission and visibly or audibly taps (repeated hand/foot pat, verbal tap, or limp stoppage) or receives a 4th-penalty/DQ wave-off AND both athletes permanently stop competing (stand-up/belt adjustment/referee hand raise).\n"
                        "- Set `ended_by_regulation_horn_without_tap: true` and DO NOT emit `submission` ONLY if the athletes stop without a locked submission or tap because the `:00` regulation buzzer ended time, or reset in the center to continue grappling.\n"
                        if cl.is_terminal_window
                        else "- Mid-match clip (match continues afterward): NEVER emit `submission` or `serious_foul`! An escaped deep submission attempt is `advantage`.\n"
                    )

                    var_prompt = (
                        f"IBJJF Instant-Replay Video VAR Review: zoomed {clip_dur:.1f}s foreground-mat clip "
                        f"(local 0.0s to {clip_dur:.1f}s = global {cl.start_sec:.1f}s to {cl.end_sec:.1f}s).\n\n"
                        f"{anchor_card.format_prompt_block(allow_referee_signals=allow_ref)}\n\n"
                        f"{(cv_anchor_block + chr(10) + chr(10)) if cv_anchor_block else ''}"
                        f"{consensus_header}\n"
                        f"Stage-1 candidate proposals in this window:\n{props_block}\n\n"
                        "Adjudicate the exact IBJJF v6.1 events that truly occurred in this clip:\n"
                        f"{ref_var_rule}"
                        "- Emit a 2/3/4-point kind (`takedown`, `sweep`, `knee_on_belly`, `guard_pass`, `mount`, `back_control`) with `hold_duration_sec >= 3.0` ONLY when stabilized >=3.0s in-bounds; if escaped in 1.0..2.9s or trapped in quarter-guard/single-hook, emit `kind: 'advantage'` with `hold_duration_sec: 2.0`.\n"
                        "- GUARD-PULL VS TAKEDOWN/SWEEP (IBJJF Art. 4.1): If an athlete voluntarily sits/pulls guard without the opponent having ALREADY initiated a clear takedown lift/trip/ankle-pick BEFORE the sit-down, coming on top of a guard pull scores 0 points (`verified_events: []`).\n"
                        "- `sweep` (2 pts) MUST start from bottom guard and reverse to top >=3.0s free of leg entanglement (standing up from guard without sweeping or escaping side-control/turtle is 0 pts).\n"
                        "- `guard_pass` (3 pts) requires clearing ALL leg/ankle/knee-shield/50-50 traps into chest-to-chest side control or north-south >=3.0s (half-guard or quarter-guard = `advantage` only, 0 pass/mount pts).\n"
                        "- `mount` (4 pts) requires straddling torso >=3.0s free of half-guard. Passing directly into stabilized Mount awards BOTH `guard_pass` AND `mount` (3+4 = 7 pts); sweeping directly into Mount awards BOTH `sweep` AND `mount` (2+4 = 6 pts).\n"
                        "- `back_control` (4 pts) requires chest-to-back control >=3.0s with BOTH inner-thigh hooks uncrossed OR a locked Figure-Four Body Triangle around the trunk (IBJJF v6.1: locked Body Triangle = FULL 4 PTS; single hook = `advantage`).\n"
                        "- Set `local_award_sec` (0.0 to clip end) to the exact second the 3.0s hold completes / referee awards the score.\n"
                        "- For every verified event, set `identity_evidence` (citing the exact visual marker from IMAGE 1 proving A vs B) and `identity_confidence` ('high', 'medium', or 'low').\n"
                        f"{terminal_rule}"
                        "Return strict JSON (`verified_events: []` if nothing scored)."
                    )

                    v_items: list[dict[str, Any]] = []
                    if anchor_b64:
                        v_items.append({"type": "image", "data": anchor_b64, "mime_type": "image/jpeg"})
                    var_vid_item: dict[str, Any] = {
                        "type": "video",
                        "uri": up_var.uri,
                        "mime_type": "video/mp4",
                    }
                    if not cl.is_terminal_window:
                        var_vid_item["processing"] = "agentic"
                    v_items.append(var_vid_item)
                    v_items.append({"type": "text", "text": var_prompt})

                    v_kwargs: dict[str, Any] = {
                        "model": var_model,
                        "input": v_items,
                        "response_format": {
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": VIDEO_VAR_CLUSTER_SCHEMA,
                        },
                    }
                    if "gemma" not in var_model.lower():
                        v_kwargs["generation_config"] = {"thinking_level": "medium"}

                    v_resp = _call_with_transient_retries(lambda: client.interactions.create(**v_kwargs))
                    v_txt = extract_interaction_text(v_resp)
                    v_obj = parse_json_lenient(v_txt)
                    vit, vot, vth = extract_interaction_usage(v_resp)

                    confirmed_finish = bool(v_obj.get("confirmed_match_ending_tap_or_dq", False))
                    horn_stop = bool(v_obj.get("ended_by_regulation_horn_without_tap", False))
                    out_evs: list[RawObservedEvent] = []
                    sb_lag = 1.0 if allow_ref else 0.0
                    for raw_ve in v_obj.get("verified_events") or []:
                        local_sec = max(0.0, min(clip_dur, float(raw_ve.get("local_award_sec", 0.0) or 0.0)))
                        glob_sec = round(min(total_dur, cl.start_sec + local_sec + sb_lag), 1)
                        raw_hold = raw_ve.get("hold_duration_sec")
                        hold_val = (
                            float(raw_hold)
                            if isinstance(raw_hold, (int, float)) and float(raw_hold) > 0.0
                            else (3.2 if str(raw_ve.get("kind")) in {k.value for k in POINT_SCORING_KINDS} else 2.0)
                        )
                        coerced_ve = coerce_raw_event(
                            {
                                "timestamp_sec": glob_sec,
                                "actor": raw_ve.get("actor", "A"),
                                "kind": raw_ve.get("kind", "advantage"),
                                "hold_duration_sec": hold_val,
                                "in_bounds": bool(raw_ve.get("in_bounds", True)),
                                "confidence": float(raw_ve.get("confidence", 0.9) or 0.9),
                                "summary": str(raw_ve.get("reason") or ""),
                                "identity_evidence": str(raw_ve.get("identity_evidence") or ""),
                                "identity_confidence": str(raw_ve.get("identity_confidence") or "high"),
                            }
                        )
                        if coerced_ve is None:
                            continue
                        if coerced_ve.kind in (EventKind.SUBMISSION, EventKind.SERIOUS_FOUL) and (
                            not cl.is_terminal_window or horn_stop or not confirmed_finish
                        ):
                            continue
                        out_evs.append(coerced_ve)
                    return out_evs, vit, vot, vth
                finally:
                    with contextlib.suppress(Exception):
                        client.files.delete(name=up_var.name)

            with ThreadPoolExecutor(max_workers=max(1, min(max_var_workers, len(clusters)))) as var_ex:
                futs = [var_ex.submit(_verify_one_cluster, (i, c)) for i, c in enumerate(clusters)]
                for vfut in as_completed(futs):
                    c_evs, vit, vot, vth = vfut.result()
                    var_verified_events.extend(c_evs)
                    _add_cost(var_model, vit, vot, vth)

        # Stage 3: Merge non-VAR consensus advantages/penalties + IBJJF stateful re-score guard
        by_model_dict = dict(model_proposals)
        prim_raw = by_model_dict.get(primary_model, [])
        comp_raw = by_model_dict.get(companion_model, prim_raw)
        non_var_evs = merge_non_var_advantages_and_penalties(comp_raw, prim_raw, clusters)

        combined = enforce_ibjjf_rescore_rules(
            [*var_verified_events, *non_var_evs],
            bout_duration_sec=total_dur,
        )

    from rollmetrics.video.ref_gesture_detector import detect_cv_vlm_disagreements

    disagreements = detect_cv_vlm_disagreements(cv_events, combined) if (allow_ref and cv_events) else []
    merged_flags = [*norm_cv_flags, *disagreements]
    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    return GlobalVarScoreOutput(
        events=combined,
        tiebreak_leader=tiebreak_leader,
        var_clusters_inspected=len(clusters),
        input_tokens=tot_in,
        output_tokens=tot_out,
        thought_tokens=tot_th,
        latency_ms=latency_ms,
        cost_usd=round(total_cost, 6),
        uncertainty_flags=merged_flags,
        cv_vlm_disagreements=disagreements,
    )
