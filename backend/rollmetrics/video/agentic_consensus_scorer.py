"""Self-Consistency Agentic Video Scorer with Targeted Carbon Biomechanical Tie-Breaker.

Architecture:
1. Stage 0 (Identity Grounding + Single File Upload): Grounds Athlete A and Athlete B visual
   markers via `IdentityAnchorCard` and uploads the full match clip once to the Gemini File API
   (always deleted in a `finally:` block).
2. Stage 1 (k=3 Parallel Agentic Neon Passes): Runs `k=3` independent `gemini-4-neon` passes
   (`processing="agentic"`, `thinking_level="medium"`, `temperature=0.25`, `background=True`
   polling) over the uploaded video URI with the clean IBJJF prompt and `IdentityAnchorCard`.
3. Stage 2 (Consensus Clustering + Targeted Carbon Tie-Breaker): Clusters proposed point and
   terminal events across the `k=3` passes (same `actor`, same `kind`, within `16.0s`, max one
   vote per pass):
   - Unanimous `3/3` agreement locks immediately with zero extra inference.
   - Disputed `1/3` or `2/3` splits send ONLY the disputed `[-10s, +10s]` interval via
     `StaticMediaProcessing(start_offset, end_offset, fps=4.0)` + `resolution="high"` on the
     same uploaded file URI to `gemini-4-carbon` (`thinking_level="high"`, `background=True`)
     with ViCoS-style biomechanical booleans and the running list of already-locked events.
4. Stage 3 (Consensus Non-VAR Merge + IBJJF Re-Score Guards): Merges advantages and penalties
   with 24.0s IBJJF Art. 6.3.2 stalling-clock deduplication (requiring `>= 2/3` agreement on
   penalties to prevent phantom 3rd-penalty `+2` flips) and applies `enforce_ibjjf_rescore_rules`.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rollmetrics.config import Settings, get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import EVENT_KIND_VALUES, coerce_raw_event, parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text, extract_interaction_usage
from rollmetrics.rules.schema import (
    AthleteId,
    EventKind,
    MatchDivisionConfig,
    RawObservedEvent,
    UniformType,
)
from rollmetrics.video.global_var_scorer import (
    GLOBAL_PROPOSAL_SCHEMA,
    IdentityAnchorCard,
    enforce_ibjjf_rescore_rules,
    ground_athlete_identities,
)
from rollmetrics.video.mat_tracker import render_tracked_mat_video
from rollmetrics.video.motion_pause_scorer import (
    POINT_SCORING_KINDS,
    _call_with_transient_retries,
    probe_video_duration,
)
from rollmetrics.video.ref_gesture_detector import (
    RefGestureKind,
    RefWristbandAnchor,
    detect_cv_vlm_disagreements,
    format_cv_gesture_anchors_for_gemini,
    format_ibjjf_ref_gesture_prompt_block,
    ground_referee_wristband_mapping,
    parse_ref_gesture_signal,
    reconcile_gesture_and_biomechanics,
)
from rollmetrics.video.som_overlay import needs_som_overlay, render_som_replay_clip

logger = logging.getLogger(__name__)

CONSENSUS_EVENT_KINDS: frozenset[EventKind] = frozenset(
    set(POINT_SCORING_KINDS) | {EventKind.SUBMISSION, EventKind.SERIOUS_FOUL}
)

_TERMINAL_POLL_STATUSES: frozenset[str] = frozenset(
    {"failed", "cancelled", "incomplete", "budget_exceeded"}
)

CARBON_TIEBREAKER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["confirm", "downgrade_advantage", "reject"]},
        "confirmed_actor": {"type": "string", "enum": ["A", "B"]},
        "confirmed_kind": {"type": "string", "enum": EVENT_KIND_VALUES},
        "timestamp_sec": {"type": "number"},
        "hold_duration_sec": {"type": "number"},
        "in_bounds": {"type": "boolean"},
        "confidence": {"type": "number"},
        "legs_cleared_for_3s": {"type": "boolean"},
        "both_hooks_or_body_triangle_for_3s": {"type": "boolean"},
        "bottom_had_active_guard_before_sweep": {"type": "boolean"},
        "already_past_guard_before_window": {"type": "boolean"},
        "is_physical_tap_not_horn": {"type": "boolean"},
        "takedown_initiated_before_guard_pull": {"type": "boolean"},
        "stabilized_3s_in_bounds": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": [
        "verdict",
        "confirmed_actor",
        "confirmed_kind",
        "timestamp_sec",
        "hold_duration_sec",
        "in_bounds",
        "confidence",
        "legs_cleared_for_3s",
        "both_hooks_or_body_triangle_for_3s",
        "bottom_had_active_guard_before_sweep",
        "already_past_guard_before_window",
        "is_physical_tap_not_horn",
        "takedown_initiated_before_guard_pull",
        "stabilized_3s_in_bounds",
    ],
}

REF_AUTH_TIEBREAKER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **CARBON_TIEBREAKER_SCHEMA["properties"],
        "referee_upper_body_visible": {"type": "boolean"},
        "ref_gesture_kind": {
            "type": "string",
            "enum": [k.value for k in RefGestureKind],
        },
        "ref_signaling_arm": {
            "type": "string",
            "enum": ["wristband", "bare", "right", "left", "both", "none"],
        },
        "ref_finger_count": {"type": "integer"},
        "ref_gesture_confidence": {"type": "number"},
    },
    "required": [
        *CARBON_TIEBREAKER_SCHEMA["required"],
        "referee_upper_body_visible",
        "ref_gesture_kind",
        "ref_signaling_arm",
        "ref_finger_count",
        "ref_gesture_confidence",
    ],
}


@dataclass
class ConsensusEventCluster:
    """Cluster of matching candidate events across `k` self-consistency passes."""

    actor: AthleteId
    kind: EventKind
    pass_indices: set[int] = field(default_factory=set)
    events: list[RawObservedEvent] = field(default_factory=list)

    @property
    def vote_count(self) -> int:
        return len(self.pass_indices)

    @property
    def center_sec(self) -> float:
        return round(float(statistics.median(float(e.timestamp_sec) for e in self.events)), 1)

    @property
    def representative_event(self) -> RawObservedEvent:
        median_hold = round(
            float(statistics.median(float(e.hold_duration_sec) for e in self.events)),
            2,
        )
        mean_conf = round(
            sum(float(e.confidence) for e in self.events) / max(1, len(self.events)),
            3,
        )
        in_bounds_votes = sum(1 for e in self.events if bool(e.in_bounds))
        base = min(
            self.events,
            key=lambda e: abs(float(e.timestamp_sec) - self.center_sec),
        )
        return base.model_copy(
            update={
                "timestamp_sec": self.center_sec,
                "hold_duration_sec": median_hold,
                "in_bounds": in_bounds_votes >= ((len(self.events) + 1) // 2),
                "confidence": mean_conf,
            }
        )


@dataclass
class AgenticConsensusOutput:
    """Output telemetry and adjudicated events from the `agentic_consensus` pipeline."""

    events: list[RawObservedEvent]
    tiebreak_leader: str = "even"
    num_passes: int = 3
    unanimous_clusters: int = 0
    disputed_clusters: int = 0
    carbon_calls: int = 0
    mat_tracker_applied: bool = False
    som_overlay_clips: int = 0
    wristband_locked: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    uncertainty_flags: list[dict[str, Any]] = field(default_factory=list)
    cv_vlm_disagreements: list[dict[str, Any]] = field(default_factory=list)


def should_apply_mat_tracker(division: MatchDivisionConfig) -> bool:
    """Returns True for No-Gi or same/similar-color Gi bouts where zoom tracking helps most."""
    if division.uniform == UniformType.NOGI:
        return True
    return needs_som_overlay(
        division.athlete_a_appearance,
        division.athlete_b_appearance,
        is_disputed=False,
    )


def should_apply_som_overlay(
    division: MatchDivisionConfig,
    anchor: IdentityAnchorCard,
    cluster: ConsensusEventCluster,
    *,
    hard_bouts_only: bool = False,
) -> bool:
    """Returns True when a disputed window should get [A] Cyan / [B] Amber SoM overlay."""
    if division.uniform == UniformType.NOGI:
        return True
    if needs_som_overlay(anchor.athlete_a_markers, anchor.athlete_b_markers, is_disputed=False):
        return True
    if hard_bouts_only:
        return False
    return cluster.vote_count == 1


def suppress_cross_kind_duplicates(
    events: list[RawObservedEvent],
    *,
    td_sweep_window_sec: float = 8.0,
    mount_back_window_sec: float = 4.0,
) -> list[RawObservedEvent]:
    """Suppresses same-actor mutually exclusive double-scores (takedown+sweep, mount+back)."""
    ordered = sorted(events, key=lambda e: float(e.timestamp_sec))
    kept: list[RawObservedEvent] = []
    td_sweep = frozenset({EventKind.TAKEDOWN, EventKind.SWEEP})
    mount_back = frozenset({EventKind.MOUNT, EventKind.BACK_CONTROL})

    for ev in ordered:
        conflict_idx: int | None = None
        for idx, prev in enumerate(kept):
            if prev.actor != ev.actor or prev.kind == ev.kind:
                continue
            dt = abs(float(ev.timestamp_sec) - float(prev.timestamp_sec))
            pair = frozenset({prev.kind, ev.kind})
            if (pair == td_sweep and dt <= td_sweep_window_sec) or (
                pair == mount_back and dt <= mount_back_window_sec
            ):
                conflict_idx = idx
                break
        if conflict_idx is None:
            kept.append(ev)
        else:
            prev = kept[conflict_idx]
            ev_rank = (float(ev.confidence), float(ev.hold_duration_sec))
            prev_rank = (float(prev.confidence), float(prev.hold_duration_sec))
            if ev_rank > prev_rank:
                kept[conflict_idx] = ev

    kept.sort(key=lambda e: float(e.timestamp_sec))
    return kept


def _interaction_field(interaction: Any, key: str) -> Any:
    if isinstance(interaction, dict):
        return interaction.get(key)
    return getattr(interaction, key, None)


def _create_and_poll_interaction(
    client: Any,
    kwargs: dict[str, Any],
    *,
    background: bool = True,
    poll_interval_sec: float = 2.0,
    poll_timeout_sec: float = 420.0,
) -> Any:
    """Submits an interaction (optionally `background=True` with polling) until completion."""
    req_kwargs = dict(kwargs)
    if background:
        req_kwargs["background"] = True
    interaction = _call_with_transient_retries(lambda: client.interactions.create(**req_kwargs))

    status = str(_interaction_field(interaction, "status") or "").strip().lower()
    interaction_id = str(_interaction_field(interaction, "id") or "").strip()
    if not status or status == "completed" or not interaction_id:
        if status in _TERMINAL_POLL_STATUSES:
            raise RuntimeError(f"Gemini interaction {interaction_id or 'unknown'} ended with status={status}")
        return interaction

    deadline = time.monotonic() + max(1.0, float(poll_timeout_sec))
    while True:
        if status == "completed":
            return interaction
        if status in _TERMINAL_POLL_STATUSES:
            raise RuntimeError(f"Gemini interaction {interaction_id} ended with status={status}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out polling Gemini interaction {interaction_id} (last status={status})")
        if poll_interval_sec > 0.0:
            time.sleep(poll_interval_sec)
        interaction = _call_with_transient_retries(
            lambda _iid=interaction_id: client.interactions.get(id=_iid)
        )
        status = str(_interaction_field(interaction, "status") or "").strip().lower()


def _upload_and_wait_active(
    client: Any,
    video_path: Path,
    *,
    poll_interval_sec: float = 1.5,
    timeout_sec: float = 150.0,
) -> Any:
    """Uploads `video_path` once to Gemini File API and waits until state becomes ACTIVE."""
    uploaded = _call_with_transient_retries(lambda: client.files.upload(file=str(video_path)))
    deadline = time.monotonic() + max(1.0, float(timeout_sec))
    while True:
        st = str(getattr(uploaded, "state", "") or "").upper()
        if st.endswith("ACTIVE") or st == "ACTIVE" or not st:
            return uploaded
        if st.endswith(("FAILED", "ERROR")):
            raise RuntimeError(f"Gemini File API processing failed for {video_path.name} (state={st})")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for Gemini File {getattr(uploaded, 'name', video_path.name)} ACTIVE")
        if poll_interval_sec > 0.0:
            time.sleep(poll_interval_sec)
        up_name = uploaded.name
        uploaded = _call_with_transient_retries(lambda _n=up_name: client.files.get(name=_n))


def build_clean_ibjjf_consensus_prompt(
    division: MatchDivisionConfig,
    anchor: IdentityAnchorCard,
    total_dur: float,
    *,
    allow_referee_signals: bool,
    wristband_anchor: RefWristbandAnchor | None = None,
    ref_authority_mode: bool = False,
    cv_anchor_block: str = "",
) -> str:
    """Builds the clean IBJJF v6.1 full-match scoring prompt for Stage-1 self-consistency passes."""
    if allow_referee_signals:
        if ref_authority_mode:
            gesture_block = format_ibjjf_ref_gesture_prompt_block(
                wristband_anchor,
                allow_referee_signals=True,
            )
            evidence_block = (
                f"{gesture_block}\n"
                "ASYMMETRIC REFEREE-OCCLUSION RULE (CRITICAL):\n"
                "- Broadcast cameras frequently crop the standing referee above the waist or out of frame.\n"
                "- NEVER skip or downgrade a clear >=3.0s biomechanical score just because the referee's hands are off-frame or cropped.\n"
                "- Use visible foreground referee gestures to confirm, attribute, or add points; when the referee's upper body/hands are not clearly visible, score strictly from grappling biomechanics.\n"
            )
        else:
            evidence_block = (
                "REFEREE AND GRAPPLING EVIDENCE (BIOMECHANICAL-FIRST, FOREGROUND MAT ONLY):\n"
                "- Score EVERY clear >=3.0s dominant grappling transition directly from body control even if the referee is off-camera, occluded, or late to signal.\n"
                "- Ignore distant referees or athletes on background mats.\n"
                "- When the foreground center referee is visible, use his IBJJF signals to corroborate control:\n"
                "  * 2 fingers raised above shoulder = +2 pts (`takedown`, `sweep`, `knee_on_belly` held >=3.0s).\n"
                "  * 3 fingers raised above shoulder = +3 pts (`guard_pass` held >=3.0s).\n"
                "  * 4 fingers raised above shoulder = +4 pts (`mount`, `back_control` with both hooks or locked body triangle held >=3.0s).\n"
                "  * Horizontal side-extended arm = +1 `advantage` (never points).\n"
                "  * Circular hand wave + point = `minor_foul` or `double_stalling`.\n"
            )
    else:
        evidence_block = (
            "PURE GRAPPLING MECHANICS ONLY (REFEREE MASKED / DISABLED):\n"
            "- Score strictly from uninterrupted 3.0-second dominant grappling control in-bounds:\n"
            "  * `takedown` (2 pts), `sweep` (2 pts from bottom guard to top), `knee_on_belly` (2 pts >=3.0s).\n"
            "  * `guard_pass` (3 pts: clearing all legs/ankles into side control or north-south >=3.0s).\n"
            "  * `mount` (4 pts: straddling torso free of quarter-guard >=3.0s).\n"
            "  * `back_control` (4 pts: chest-to-back with both inner-thigh hooks or locked body triangle >=3.0s).\n"
            "  * `advantage`: near-pass, near-sweep, quarter-guard mount, single-hook back, or 1.0..2.9s control.\n"
        )

    return (
        f"You are an IBJJF Black Belt Head Referee scoring an entire {total_dur:.1f}-second "
        f"{division.age_division.value.upper()} {division.belt.value.upper()} BELT ({division.uniform.value.upper()}) match "
        "(broadcast scoreboard blacked out).\n\n"
        f"{anchor.format_prompt_block(allow_referee_signals=allow_referee_signals)}\n\n"
        f"{(cv_anchor_block + chr(10) + chr(10)) if cv_anchor_block else ''}"
        f"{evidence_block}\n"
        "IBJJF V6.1 SCORING RULES:\n"
        "1. CUMULATIVE TRANSITIONS: Passing guard directly to stabilized Mount scores both `guard_pass` (3) and `mount` (4) = 7 pts. "
        "Sweeping from bottom guard directly to stabilized Mount scores both `sweep` (2) and `mount` (4) = 6 pts. Emit each stage.\n"
        "2. NO RE-SCORING HELD POSITIONS: Once an athlete scores `guard_pass`, `mount`, or `back_control`, do not emit it again unless the opponent first recovered guard or escaped.\n"
        "3. GUARD PULL VS TAKEDOWN: Voluntarily sitting to guard without an already-initiated takedown lift/trip/ankle-pick scores 0 pts.\n"
        "4. ACCURATE HOLD DURATION AND TIMESTAMPS: Set `entry_sec` to when the transition starts, `timestamp_sec` to when stabilization completes, "
        "and `hold_duration_sec` to the observed stabilized hold duration in seconds.\n"
        "5. SUBMISSIONS: Emit `submission` only on an unmistakable physical tap, verbal tap, or match-ending stoppage, never on out-of-bounds resets or the regulation horn.\n"
        "6. PENALTIES: Emit `minor_foul` or `double_stalling` on the penalized athlete only; never emit a separate point/advantage event for automatic penalty bonuses.\n"
        "7. Set `positional_dominance_leader` to 'A' or 'B' only if one athlete clearly initiated more attacks; otherwise set 'even'.\n"
        "Return strict JSON matching the schema."
    )


def cluster_consensus_point_events(
    pass_events: list[list[RawObservedEvent]],
    *,
    cluster_window_sec: float = 16.0,
) -> list[ConsensusEventCluster]:
    """Clusters point and terminal events across `k` passes by `(actor, kind)` within `cluster_window_sec`."""
    candidates: list[tuple[float, int, RawObservedEvent]] = []
    for pass_idx, evs in enumerate(pass_events):
        for ev in evs:
            if ev.kind in CONSENSUS_EVENT_KINDS:
                candidates.append((float(ev.timestamp_sec), pass_idx, ev))

    candidates.sort(key=lambda item: (item[0], item[1]))
    clusters: list[ConsensusEventCluster] = []

    for ts, pass_idx, ev in candidates:
        best_cluster: ConsensusEventCluster | None = None
        best_dist = float("inf")
        for cl in clusters:
            if cl.actor != ev.actor or cl.kind != ev.kind:
                continue
            if pass_idx in cl.pass_indices:
                continue
            dist = abs(ts - cl.center_sec)
            if dist <= cluster_window_sec and dist < best_dist:
                best_dist = dist
                best_cluster = cl

        if best_cluster is not None:
            best_cluster.pass_indices.add(pass_idx)
            best_cluster.events.append(ev)
        else:
            clusters.append(
                ConsensusEventCluster(
                    actor=ev.actor,
                    kind=ev.kind,
                    pass_indices={pass_idx},
                    events=[ev],
                )
            )

    clusters.sort(key=lambda cl: cl.center_sec)
    return clusters


def _format_locked_events_context(locked_events: list[RawObservedEvent]) -> str:
    if not locked_events:
        return "None yet."
    ordered = sorted(locked_events, key=lambda e: float(e.timestamp_sec))
    lines = [
        f"- t={float(e.timestamp_sec):.1f}s: Athlete {e.actor.value} -> `{e.kind.value}` "
        f"(hold={float(e.hold_duration_sec):.1f}s)"
        for e in ordered
    ]
    return "\n".join(lines)


def build_carbon_tiebreaker_prompt(
    cluster: ConsensusEventCluster,
    *,
    start_sec: float,
    end_sec: float,
    num_passes: int,
    locked_events: list[RawObservedEvent],
    anchor: IdentityAnchorCard,
    division: MatchDivisionConfig,
    allow_referee_signals: bool,
    som_overlay_active: bool = False,
    wristband_anchor: RefWristbandAnchor | None = None,
    ref_authority_mode: bool = False,
    cv_anchor_block: str = "",
) -> str:
    """Builds the ViCoS-style biomechanical tie-breaker prompt for a disputed split event."""
    prop_lines = [
        f"  - t={float(e.timestamp_sec):.1f}s: Athlete {e.actor.value} -> `{e.kind.value}` "
        f"(hold={float(e.hold_duration_sec):.1f}s, conf={float(e.confidence):.2f}) {e.summary}"
        for e in cluster.events
    ]
    ref_line = (
        "- Foreground center referee signals may corroborate control, but verify biomechanical stabilization directly. Ignore background mats.\n"
        if allow_referee_signals
        else "- Score strictly from biomechanical grappling control (ignore any referee gestures).\n"
    )
    ref_auth_block = ""
    if allow_referee_signals and ref_authority_mode:
        gesture_block = format_ibjjf_ref_gesture_prompt_block(
            wristband_anchor,
            allow_referee_signals=True,
        )
        ref_auth_block = (
            f"{gesture_block}\n"
            "REFEREE-AUTHORITY FIELDS (REQUIRED):\n"
            "- `referee_upper_body_visible`: true ONLY if the foreground center referee's upper body/raised hand is clearly visible in frame (false if off-frame or cropped above the waist).\n"
            "- `ref_gesture_kind`, `ref_signaling_arm`, `ref_finger_count` (0..5), `ref_gesture_confidence` (0..1): report the exact visible gesture if `referee_upper_body_visible=true`, else `ref_occluded` / `none` / `0` / `0.0`.\n"
            "- CRITICAL ASYMMETRIC RULE: If `referee_upper_body_visible=false`, NEVER downgrade or reject a clear biomechanical score for lack of a referee signal; judge strictly on grappling biomechanics.\n\n"
        )
    som_block = (
        "SET-OF-MARK TRACKING OVERLAY ACTIVE:\n"
        "- Translucent Cyan [A] and Amber [B] contours and torso badges track the two foreground athletes continuously across this clipped replay (legend: '[A] Cyan | [B] Amber').\n"
        "- Follow the continuous contours through scrambles, and cross-check [A]/[B] against the VERIFIED ATHLETE VISUAL IDENTITY card above before setting `confirmed_actor`.\n\n"
        if som_overlay_active
        else ""
    )
    return (
        f"IBJJF Biomechanical Tie-Breaker Review ({division.age_division.value.upper()} {division.belt.value.upper()} "
        f"{division.uniform.value.upper()}).\n"
        f"You are viewing ONLY the high-resolution 4 fps window [{start_sec:.1f}s, {end_sec:.1f}s] of the full match.\n\n"
        f"{anchor.format_prompt_block(allow_referee_signals=allow_referee_signals)}\n\n"
        f"{(cv_anchor_block + chr(10) + chr(10)) if cv_anchor_block else ''}"
        f"{ref_auth_block}"
        f"{som_block}"
        f"ALREADY-LOCKED UNANIMOUS EVENTS IN THIS MATCH (DO NOT RE-SCORE ALREADY-HELD POSITIONS):\n"
        f"{_format_locked_events_context(locked_events)}\n\n"
        f"DISPUTED CANDIDATE EVENT ({cluster.vote_count}/{num_passes} passes agreed):\n"
        f"Proposed: Athlete {cluster.actor.value} -> `{cluster.kind.value}` around global t={cluster.center_sec:.1f}s\n"
        + "\n".join(prop_lines)
        + "\n\n"
        "BIOMECHANICAL VERIFICATION CHECKLIST (ANSWER EVERY BOOLEAN TRUTHFULLY):\n"
        f"{ref_line}"
        "1. `legs_cleared_for_3s`: Did the top athlete completely clear all legs/shins/ankles/quarter-guard into chest-to-chest side control, north-south, or mount for >=3.0 full seconds in-bounds?\n"
        "2. `both_hooks_or_body_triangle_for_3s`: Did the attacking athlete hold chest-to-back control with BOTH uncrossed inner-thigh hooks OR a locked Figure-Four Body Triangle for >=3.0 full seconds in-bounds?\n"
        "3. `bottom_had_active_guard_before_sweep`: Before reversing to top control, did the sweeping athlete clearly start from an active bottom guard (legs between/entangled with opponent), rather than escaping bottom side control, mount, or turtle?\n"
        "4. `already_past_guard_before_window`: Was the attacking athlete ALREADY past the opponent's guard in side control/mount/back before this window began without an intervening guard recovery?\n"
        "5. `is_physical_tap_not_horn`: For a submission call, was there an unmistakable physical/verbal tap or referee choke/joint stoppage that permanently ended the match (false if regulation horn or out-of-bounds reset)?\n"
        "6. `takedown_initiated_before_guard_pull`: For a takedown call, did the top athlete clearly initiate a takedown lift, trip, throw, or ankle-pick BEFORE the bottom athlete sat to guard (false if opponent voluntarily pulled guard)?\n"
        "7. `stabilized_3s_in_bounds`: For any 2/3/4-point scoring position, did the scoring athlete maintain uninterrupted top/back control in-bounds for >=3.0 full seconds (false if <3.0s or opponent escaped/scrambled out)?\n\n"
        "VERDICT RULES:\n"
        "- `confirm`: Full IBJJF points (or valid submission/DQ) truly occurred and stabilized >=3.0s in-bounds. Set `confirmed_actor`, `confirmed_kind`, and global `timestamp_sec` within "
        f"[{start_sec:.1f}, {end_sec:.1f}].\n"
        "- `downgrade_advantage`: Near-score, single-hook back, quarter-guard mount, or 1.0..2.9s control that did not reach 3.0s stabilization.\n"
        "- `reject`: Guard pull, scramble with no control, already-held position re-score, or regulation horn.\n"
        "Return strict JSON matching the schema."
    )


def resolve_carbon_tiebreaker_verdict(
    parsed: dict[str, Any],
    cluster: ConsensusEventCluster,
    *,
    start_sec: float,
    end_sec: float,
    num_passes: int = 3,
    allow_referee_signals: bool = False,
    wristband_anchor: RefWristbandAnchor | None = None,
    ref_authority_mode: bool = False,
) -> RawObservedEvent | None:
    """Applies structured ViCoS-style biomechanical boolean guards and optional referee-authority override."""
    verdict = str(parsed.get("verdict") or "reject").strip().lower()
    actor_str = str(parsed.get("confirmed_actor") or cluster.actor.value).strip().upper()
    if actor_str not in ("A", "B"):
        actor_str = cluster.actor.value

    raw_ts = parsed.get("timestamp_sec")
    ts = float(raw_ts) if isinstance(raw_ts, (int, float)) else cluster.center_sec
    ts = round(max(start_sec, min(end_sec, ts)), 1)

    raw_hold = parsed.get("hold_duration_sec")
    hold_sec = float(raw_hold) if isinstance(raw_hold, (int, float)) and float(raw_hold) > 0.0 else 0.0
    in_bounds = bool(parsed.get("in_bounds", True))
    raw_conf = parsed.get("confidence")
    conf = float(raw_conf) if isinstance(raw_conf, (int, float)) else 0.85
    reason = str(parsed.get("reason") or "Tie-breaker review").strip()

    # Referee-Authority override: when the center ref's upper body/hands are visibly signaling
    # 2/3/4 vertical fingers at high confidence (>= 0.78), trust the referee over biomechanical doubt.
    if (
        ref_authority_mode
        and allow_referee_signals
        and bool(parsed.get("referee_upper_body_visible", False))
    ):
        gesture = parse_ref_gesture_signal(
            {
                "referee_visible": True,
                "gesture_kind": parsed.get("ref_gesture_kind", "none"),
                "signaling_arm": parsed.get("ref_signaling_arm", "none"),
                "finger_count": parsed.get("ref_finger_count"),
                "confidence": parsed.get("ref_gesture_confidence", conf),
                "timestamp_sec": ts,
                "assigned_actor": actor_str,
                "notes": reason,
            },
            wristband_anchor=wristband_anchor,
            allow_referee_signals=True,
        )
        if (
            gesture.kind
            in (
                RefGestureKind.TWO_FINGERS_VERTICAL,
                RefGestureKind.THREE_FINGERS_VERTICAL,
                RefGestureKind.FOUR_FINGERS_VERTICAL,
            )
            and gesture.confidence >= 0.78
        ):
            base_cand = cluster.representative_event.model_copy(
                update={
                    "timestamp_sec": ts,
                    "hold_duration_sec": max(3.2, hold_sec),
                    "in_bounds": True,
                    "summary": reason,
                }
            )
            reconciled = reconcile_gesture_and_biomechanics(
                base_cand,
                gesture,
                wristband_anchor=wristband_anchor,
                allow_referee_signals=True,
            )
            if reconciled.used_referee_signal and reconciled.event is not None:
                return reconciled.event

    if verdict == "reject":
        return None

    if verdict == "downgrade_advantage":
        return coerce_raw_event(
            {
                "timestamp_sec": ts,
                "actor": actor_str,
                "kind": EventKind.ADVANTAGE.value,
                "hold_duration_sec": hold_sec if hold_sec > 0.0 else 2.0,
                "in_bounds": in_bounds,
                "confidence": conf,
                "summary": reason,
            }
        )

    kind_str = str(parsed.get("confirmed_kind") or cluster.kind.value).strip().lower()
    coerced = coerce_raw_event(
        {
            "timestamp_sec": ts,
            "actor": actor_str,
            "kind": kind_str,
            "hold_duration_sec": hold_sec if hold_sec > 0.0 else (
                3.2 if kind_str in {k.value for k in POINT_SCORING_KINDS} else 2.0
            ),
            "in_bounds": in_bounds,
            "confidence": conf,
            "summary": reason,
        }
    )
    if coerced is None or coerced.kind not in (CONSENSUS_EVENT_KINDS | {EventKind.ADVANTAGE}):
        return None

    legs_cleared = bool(parsed.get("legs_cleared_for_3s", True))
    hooks_3s = bool(parsed.get("both_hooks_or_body_triangle_for_3s", True))
    active_guard = bool(parsed.get("bottom_had_active_guard_before_sweep", True))
    already_past = bool(parsed.get("already_past_guard_before_window", False))
    physical_tap = bool(parsed.get("is_physical_tap_not_horn", True))
    takedown_initiated = bool(parsed.get("takedown_initiated_before_guard_pull", True))
    stabilized_3s = bool(parsed.get("stabilized_3s_in_bounds", True))

    if coerced.kind == EventKind.TAKEDOWN and not takedown_initiated:
        return None
    if coerced.kind == EventKind.GUARD_PASS:
        if already_past:
            return None
        if not legs_cleared:
            return coerced.model_copy(
                update={"kind": EventKind.ADVANTAGE, "hold_duration_sec": min(float(coerced.hold_duration_sec), 2.5)}
            )
    elif coerced.kind == EventKind.BACK_CONTROL and not hooks_3s:
        return coerced.model_copy(
            update={"kind": EventKind.ADVANTAGE, "hold_duration_sec": min(float(coerced.hold_duration_sec), 2.5)}
        )
    elif (coerced.kind == EventKind.SWEEP and not active_guard) or (
        coerced.kind == EventKind.SUBMISSION and not physical_tap
    ):
        return None
    # In ref_authority_mode, protect >=2/3 majority clusters from stabilized_3s_in_bounds over-downgrades
    apply_stabilized_veto = (not ref_authority_mode) or (cluster.vote_count * 2 < num_passes)
    if coerced.kind in POINT_SCORING_KINDS and not stabilized_3s and apply_stabilized_veto:
        return coerced.model_copy(
            update={"kind": EventKind.ADVANTAGE, "hold_duration_sec": min(float(coerced.hold_duration_sec), 2.5)}
        )

    return coerced


def merge_consensus_advantages_and_penalties(
    pass_events: list[list[RawObservedEvent]],
    *,
    num_passes: int,
    existing_events: list[RawObservedEvent] | None = None,
    stalling_dedup_window_sec: float = 24.0,
    advantage_cluster_window_sec: float = 15.0,
    single_pass_adv_confidence: float = 0.90,
) -> list[RawObservedEvent]:
    """Merges non-VAR advantages and penalties across passes with 24s stalling-clock dedup.

    Penalties (`minor_foul`, `double_stalling`) require `>= 2/3` agreement when `num_passes >= 2`
    so a single hallucinated pass cannot trigger a phantom 3rd-penalty `+2` point flip.
    """
    min_penalty_votes = 1 if num_passes <= 1 else max(2, (num_passes + 1) // 2)
    min_adv_votes = 1 if num_passes <= 1 else max(2, (num_passes + 1) // 2)
    existing = list(existing_events or [])

    kept: list[RawObservedEvent] = []

    # 1. Penalties: 24.0s IBJJF Art. 6.3.2 stalling-clock clustering, requiring >= min_penalty_votes
    pen_candidates: list[tuple[float, int, RawObservedEvent]] = []
    for p_idx, evs in enumerate(pass_events):
        for ev in evs:
            if ev.kind in (EventKind.MINOR_FOUL, EventKind.DOUBLE_STALLING):
                pen_candidates.append((float(ev.timestamp_sec), p_idx, ev))
    pen_candidates.sort(key=lambda item: (item[0], item[1]))

    pen_clusters: list[tuple[set[int], list[RawObservedEvent]]] = []
    for ts, p_idx, ev in pen_candidates:
        matched = False
        for p_set, ev_list in pen_clusters:
            if p_idx in p_set:
                continue
            center = float(statistics.median(float(x.timestamp_sec) for x in ev_list))
            if abs(ts - center) > stalling_dedup_window_sec:
                continue
            has_double = ev.kind == EventKind.DOUBLE_STALLING or any(
                x.kind == EventKind.DOUBLE_STALLING for x in ev_list
            )
            same_actor = any(x.actor == ev.actor for x in ev_list)
            if has_double or same_actor:
                p_set.add(p_idx)
                ev_list.append(ev)
                matched = True
                break
        if not matched:
            pen_clusters.append(({p_idx}, [ev]))

    for p_set, ev_list in pen_clusters:
        if len(p_set) < min_penalty_votes:
            continue
        med_ts = round(float(statistics.median(float(x.timestamp_sec) for x in ev_list)), 1)
        double_votes = sum(1 for x in ev_list if x.kind == EventKind.DOUBLE_STALLING)
        if double_votes >= min_penalty_votes:
            base = next(x for x in ev_list if x.kind == EventKind.DOUBLE_STALLING)
            kept.append(base.model_copy(update={"timestamp_sec": med_ts}))
        else:
            a_votes = sum(1 for x in ev_list if x.actor == AthleteId.ATHLETE_A)
            b_votes = sum(1 for x in ev_list if x.actor == AthleteId.ATHLETE_B)
            target_actor = AthleteId.ATHLETE_A if a_votes >= b_votes else AthleteId.ATHLETE_B
            base = next((x for x in ev_list if x.actor == target_actor), ev_list[0])
            kept.append(
                base.model_copy(
                    update={
                        "actor": target_actor,
                        "kind": EventKind.MINOR_FOUL,
                        "timestamp_sec": med_ts,
                    }
                )
            )

    # 2. Advantages: same-actor clustering within 15.0s; keep if >= 2/3 votes or single pass >= 0.90 conf
    adv_candidates: list[tuple[float, int, RawObservedEvent]] = []
    for p_idx, evs in enumerate(pass_events):
        for ev in evs:
            if ev.kind == EventKind.ADVANTAGE:
                adv_candidates.append((float(ev.timestamp_sec), p_idx, ev))
    adv_candidates.sort(key=lambda item: (item[0], item[1]))

    adv_clusters: list[tuple[AthleteId, set[int], list[RawObservedEvent]]] = []
    for ts, p_idx, ev in adv_candidates:
        matched = False
        for actor, p_set, ev_list in adv_clusters:
            if actor != ev.actor or p_idx in p_set:
                continue
            center = float(statistics.median(float(x.timestamp_sec) for x in ev_list))
            if abs(ts - center) <= advantage_cluster_window_sec:
                p_set.add(p_idx)
                ev_list.append(ev)
                matched = True
                break
        if not matched:
            adv_clusters.append((ev.actor, {p_idx}, [ev]))

    for actor, p_set, ev_list in adv_clusters:
        med_ts = round(float(statistics.median(float(x.timestamp_sec) for x in ev_list)), 1)
        # Avoid duplicating an advantage already emitted by Carbon tie-breaker near this timestamp
        near_existing_adv = any(
            ex.kind == EventKind.ADVANTAGE
            and ex.actor == actor
            and abs(float(ex.timestamp_sec) - med_ts) <= 10.0
            for ex in existing
        )
        if near_existing_adv:
            continue
        max_conf = max(float(x.confidence) for x in ev_list)
        if len(p_set) >= min_adv_votes or max_conf >= single_pass_adv_confidence:
            base = max(ev_list, key=lambda x: float(x.confidence))
            kept.append(base.model_copy(update={"timestamp_sec": med_ts}))

    return kept


def _resolve_tiebreak_leader(dom_votes: list[str], *, num_passes: int) -> str:
    min_votes = 1 if num_passes <= 1 else max(2, (num_passes + 1) // 2)
    a_votes = sum(1 for v in dom_votes if v == "A")
    b_votes = sum(1 for v in dom_votes if v == "B")
    if a_votes >= min_votes and a_votes > b_votes:
        return "A"
    if b_votes >= min_votes and b_votes > a_votes:
        return "B"
    return "even"


def score_video_agentic_consensus(
    video_path: Path,
    division: MatchDivisionConfig,
    *,
    primary_model: str = "gemini-4-neon",
    tiebreaker_model: str = "gemini-4-carbon",
    num_passes: int = 3,
    thinking_level: str = "medium",
    temperature: float = 0.25,
    tiebreaker_thinking_level: str = "medium",
    tiebreaker_fps: float = 4.0,
    tiebreaker_window_half_sec: float = 10.0,
    cluster_window_sec: float = 16.0,
    allow_referee_signals: bool = True,
    use_mat_tracker: bool = False,
    mat_tracker_hard_bouts_only: bool = True,
    use_som_overlay: bool = False,
    som_hard_bouts_only: bool = False,
    mixed_grappling_pass: bool = False,
    ref_authority_mode: bool = False,
    tiebreaker_background: bool = True,
    max_tiebreaker_workers: int = 4,
    poll_interval_sec: float = 2.0,
    poll_timeout_sec: float = 420.0,
    total_dur_override: float | None = None,
    genai_client: Any | None = None,
    settings: Settings | None = None,
    cv_events: list[Any] | None = None,
    frame_states: list[Any] | None = None,
    state_transitions: list[Any] | None = None,
    cv_uncertainty_flags: list[Any] | None = None,
) -> AgenticConsensusOutput:
    """Runs k=3 parallel agentic Neon self-consistency + targeted Carbon 4fps tie-breaker."""
    from google import genai
    from google.genai import types

    cfg = settings or get_settings()
    client = genai_client
    if client is None:
        if not cfg.gemini_api_key.strip():
            raise RuntimeError("GEMINI_API_KEY is required for agentic_consensus video scoring.")
        client = genai.Client(
            api_key=cfg.gemini_api_key.strip(),
            http_options=types.HttpOptions(timeout=480000),
        )

    probed_dur = total_dur_override or probe_video_duration(video_path) or float(division.resolved_duration_sec())
    total_dur = max(5.0, float(probed_dur))
    k_passes = max(1, int(num_passes))
    t_start = time.perf_counter()

    total_cost = 0.0
    tot_in = tot_out = tot_th = 0

    def _add_cost(m_id: str, in_t: int, out_t: int, th_t: int) -> None:
        nonlocal total_cost, tot_in, tot_out, tot_th
        pr = get_model_pricing(m_id)
        total_cost += (
            (in_t / 1_000_000.0) * pr.input_usd_per_1m_tokens
            + (out_t / 1_000_000.0) * pr.output_usd_per_1m_tokens
        )
        tot_in += in_t
        tot_out += out_t
        tot_th += th_t

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        # Optional Stage 0a: Smooth foreground-athlete crop/zoom tracking
        active_video_path = video_path
        mat_tracker_applied = False
        if use_mat_tracker and (not mat_tracker_hard_bouts_only or should_apply_mat_tracker(division)):
            tracked_path = tmp_dir / "tracked_720p.mp4"
            try:
                render_tracked_mat_video(
                    video_path,
                    tracked_path,
                    ref_mode="visible" if allow_referee_signals else "masked",
                )
                if tracked_path.is_file():
                    active_video_path = tracked_path
                    mat_tracker_applied = True
            except (RuntimeError, OSError, ValueError) as exc:
                logger.warning("mat_tracker failed for %s; falling back to source clip: %s", video_path.name, exc)

        # Stage 0: Upload video once + ground athlete identities in parallel
        with ThreadPoolExecutor(max_workers=2) as boot_ex:
            fut_up = boot_ex.submit(
                _upload_and_wait_active,
                client,
                active_video_path,
                poll_interval_sec=min(1.5, poll_interval_sec),
            )
            fut_id = boot_ex.submit(
                ground_athlete_identities,
                active_video_path,
                division,
                total_dur=total_dur,
                model_id=primary_model,
                client=client,
                tmp_dir=tmp_dir,
            )
            uploaded_main = fut_up.result()
            anchor_card = fut_id.result()

        _add_cost(primary_model, anchor_card.input_tokens, anchor_card.output_tokens, anchor_card.thought_tokens)

        wristband_anchor: RefWristbandAnchor | None = None
        if ref_authority_mode and allow_referee_signals:
            wristband_anchor = ground_referee_wristband_mapping(
                division,
                identity_anchor=anchor_card,
                video_path=active_video_path,
                total_dur=total_dur,
                model_id=primary_model,
                client=client,
                tmp_dir=tmp_dir,
                allow_referee_signals=True,
            )
            _add_cost(
                primary_model,
                wristband_anchor.input_tokens,
                wristband_anchor.output_tokens,
                wristband_anchor.thought_tokens,
            )

        try:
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
            cv_anchor_block = format_cv_gesture_anchors_for_gemini(
                cv_events,
                wristband_anchor=wristband_anchor,
                allow_referee_signals=allow_referee_signals,
                frame_states=frame_states,
                state_transitions=state_transitions,
                uncertainty_codes=cv_u_codes,
            )
            # Stage 1: k=3 parallel agentic Neon passes sharing uploaded_main.uri
            consensus_prompt = build_clean_ibjjf_consensus_prompt(
                division,
                anchor_card,
                total_dur,
                allow_referee_signals=allow_referee_signals,
                wristband_anchor=wristband_anchor,
                ref_authority_mode=ref_authority_mode,
                cv_anchor_block=cv_anchor_block,
            )
            pure_grappling_prompt = (
                build_clean_ibjjf_consensus_prompt(
                    division,
                    anchor_card,
                    total_dur,
                    allow_referee_signals=False,
                )
                if (allow_referee_signals and mixed_grappling_pass and k_passes >= 3)
                else consensus_prompt
            )
            anchor_b64 = base64.b64encode(anchor_card.anchor_jpeg).decode("ascii") if anchor_card.anchor_jpeg else ""

            def _run_stage1_pass(pass_idx: int) -> tuple[int, list[RawObservedEvent], str, int, int, int]:
                pass_prompt = (
                    pure_grappling_prompt
                    if (allow_referee_signals and mixed_grappling_pass and k_passes >= 3 and pass_idx == k_passes - 1)
                    else consensus_prompt
                )
                items: list[dict[str, Any]] = []
                if anchor_b64:
                    items.append({"type": "image", "data": anchor_b64, "mime_type": "image/jpeg"})
                items.append(
                    {
                        "type": "video",
                        "uri": uploaded_main.uri,
                        "mime_type": "video/mp4",
                        "processing": "agentic",
                    }
                )
                items.append({"type": "text", "text": pass_prompt})

                gen_cfg: dict[str, Any] = {"temperature": float(temperature)}
                if thinking_level and "gemma" not in primary_model.lower():
                    gen_cfg["thinking_level"] = thinking_level

                kwargs: dict[str, Any] = {
                    "model": primary_model,
                    "input": items,
                    "generation_config": gen_cfg,
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": GLOBAL_PROPOSAL_SCHEMA,
                    },
                }
                resp = _create_and_poll_interaction(
                    client,
                    kwargs,
                    poll_interval_sec=poll_interval_sec,
                    poll_timeout_sec=poll_timeout_sec,
                )
                txt = extract_interaction_text(resp)
                parsed = parse_json_lenient(txt)
                in_t, out_t, th_t = extract_interaction_usage(resp)
                raw_list = [
                    ev
                    for raw in (parsed.get("events") or [])
                    if (ev := coerce_raw_event(raw)) is not None
                ]
                dom = str(parsed.get("positional_dominance_leader") or "even").strip()
                return pass_idx, raw_list, dom, in_t, out_t, th_t

            pass_events_by_idx: dict[int, list[RawObservedEvent]] = {}
            dom_votes: list[str] = []
            with ThreadPoolExecutor(max_workers=k_passes) as s1_ex:
                futs = [s1_ex.submit(_run_stage1_pass, idx) for idx in range(k_passes)]
                for fut in as_completed(futs):
                    p_idx, ev_list, dom, it, ot, th = fut.result()
                    pass_events_by_idx[p_idx] = ev_list
                    if dom in ("A", "B"):
                        dom_votes.append(dom)
                    _add_cost(primary_model, it, ot, th)

            ordered_pass_events = [pass_events_by_idx.get(i, []) for i in range(k_passes)]

            # Stage 2: Cluster point/terminal events across passes; lock 3/3, tie-break splits with Carbon
            clusters = cluster_consensus_point_events(
                ordered_pass_events,
                cluster_window_sec=cluster_window_sec,
            )
            locked_events: list[RawObservedEvent] = []
            disputed_clusters: list[ConsensusEventCluster] = []
            for cl in clusters:
                if cl.vote_count >= k_passes:
                    locked_events.append(cl.representative_event)
                else:
                    disputed_clusters.append(cl)

            unanimous_count = len(locked_events)
            carbon_calls = 0
            som_overlay_clips = 0

            if disputed_clusters and tiebreaker_model.strip():
                def _run_carbon_tiebreaker(
                    cl_idx: int,
                    cl: ConsensusEventCluster,
                ) -> tuple[RawObservedEvent | None, int, int, int, bool]:
                    start_sec = round(
                        max(0.0, min(total_dur - 2.0, cl.center_sec - tiebreaker_window_half_sec)),
                        1,
                    )
                    end_sec = round(min(total_dur, cl.center_sec + tiebreaker_window_half_sec), 1)
                    if end_sec <= start_sec:
                        end_sec = round(min(total_dur, start_sec + 2.0), 1)

                    uploaded_som: Any | None = None
                    som_active = False
                    if use_som_overlay and should_apply_som_overlay(
                        division,
                        anchor_card,
                        cl,
                        hard_bouts_only=som_hard_bouts_only,
                    ):
                        som_path = tmp_dir / f"som_cl{cl_idx}_{cl.actor.value}_{cl.kind.value}.mp4"
                        try:
                            render_som_replay_clip(
                                active_video_path,
                                som_path,
                                start_sec=start_sec,
                                end_sec=end_sec,
                            )
                            if som_path.is_file():
                                uploaded_som = _upload_and_wait_active(
                                    client,
                                    som_path,
                                    poll_interval_sec=min(1.5, poll_interval_sec),
                                )
                                som_active = True
                        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
                            logger.warning(
                                "som_overlay failed for cluster %s [%.1fs..%.1fs]; using raw URI: %s",
                                cl_idx,
                                start_sec,
                                end_sec,
                                exc,
                            )

                    try:
                        tb_prompt = build_carbon_tiebreaker_prompt(
                            cl,
                            start_sec=start_sec,
                            end_sec=end_sec,
                            num_passes=k_passes,
                            locked_events=locked_events,
                            anchor=anchor_card,
                            division=division,
                            allow_referee_signals=allow_referee_signals,
                            som_overlay_active=som_active,
                            wristband_anchor=wristband_anchor,
                            ref_authority_mode=ref_authority_mode,
                            cv_anchor_block=cv_anchor_block,
                        )
                        tb_items: list[dict[str, Any]] = []
                        if anchor_b64:
                            tb_items.append({"type": "image", "data": anchor_b64, "mime_type": "image/jpeg"})
                        if som_active and uploaded_som is not None:
                            tb_items.append(
                                {
                                    "type": "video",
                                    "uri": uploaded_som.uri,
                                    "mime_type": "video/mp4",
                                    "processing": {
                                        "type": "static",
                                        "fps": float(tiebreaker_fps),
                                    },
                                    "resolution": "high",
                                }
                            )
                        else:
                            tb_items.append(
                                {
                                    "type": "video",
                                    "uri": uploaded_main.uri,
                                    "mime_type": "video/mp4",
                                    "processing": {
                                        "type": "static",
                                        "start_offset": f"{start_sec:.1f}s",
                                        "end_offset": f"{end_sec:.1f}s",
                                        "fps": float(tiebreaker_fps),
                                    },
                                    "resolution": "high",
                                }
                            )
                        tb_items.append({"type": "text", "text": tb_prompt})

                        tb_schema = (
                            REF_AUTH_TIEBREAKER_SCHEMA
                            if (ref_authority_mode and allow_referee_signals)
                            else CARBON_TIEBREAKER_SCHEMA
                        )
                        tb_kwargs: dict[str, Any] = {
                            "model": tiebreaker_model,
                            "input": tb_items,
                            "response_format": {
                                "type": "text",
                                "mime_type": "application/json",
                                "schema": tb_schema,
                            },
                        }
                        if tiebreaker_thinking_level and "gemma" not in tiebreaker_model.lower():
                            tb_kwargs["generation_config"] = {"thinking_level": tiebreaker_thinking_level}

                        tb_resp = _create_and_poll_interaction(
                            client,
                            tb_kwargs,
                            background=tiebreaker_background,
                            poll_interval_sec=poll_interval_sec,
                            poll_timeout_sec=poll_timeout_sec,
                        )
                        tb_txt = extract_interaction_text(tb_resp)
                        tb_parsed = parse_json_lenient(tb_txt)
                        it, ot, th = extract_interaction_usage(tb_resp)
                        resolved = resolve_carbon_tiebreaker_verdict(
                            tb_parsed,
                            cl,
                            start_sec=start_sec,
                            end_sec=end_sec,
                            num_passes=k_passes,
                            allow_referee_signals=allow_referee_signals,
                            wristband_anchor=wristband_anchor,
                            ref_authority_mode=ref_authority_mode,
                        )
                        return resolved, it, ot, th, som_active
                    finally:
                        if uploaded_som is not None:
                            with contextlib.suppress(Exception):
                                client.files.delete(name=uploaded_som.name)

                workers = max(1, min(int(max_tiebreaker_workers), len(disputed_clusters)))
                with ThreadPoolExecutor(max_workers=workers) as tb_ex:
                    tb_futs = {
                        tb_ex.submit(_run_carbon_tiebreaker, idx, cl): cl
                        for idx, cl in enumerate(disputed_clusters)
                    }
                    for tfut in as_completed(tb_futs):
                        cl = tb_futs[tfut]
                        try:
                            resolved_ev, it, ot, th, used_som = tfut.result()
                            carbon_calls += 1
                            if used_som:
                                som_overlay_clips += 1
                            _add_cost(tiebreaker_model, it, ot, th)
                            if resolved_ev is not None:
                                locked_events.append(resolved_ev)
                        except (TimeoutError, RuntimeError, ValueError, OSError):
                            # Graceful fallback on tie-breaker timeout/API error: keep Neon majority (>=2/3)
                            if cl.vote_count * 2 >= k_passes:
                                locked_events.append(cl.representative_event)
        finally:
            with contextlib.suppress(Exception):
                client.files.delete(name=uploaded_main.name)

    # Stage 3: Suppress cross-kind double-scores + merge non-VAR adv/pen + IBJJF re-score guards
    deduped_locked = suppress_cross_kind_duplicates(locked_events)
    non_var_events = merge_consensus_advantages_and_penalties(
        ordered_pass_events,
        num_passes=k_passes,
        existing_events=deduped_locked,
        stalling_dedup_window_sec=24.0,
    )
    final_events = enforce_ibjjf_rescore_rules(
        [*deduped_locked, *non_var_events],
        bout_duration_sec=total_dur,
    )
    tiebreak_leader = _resolve_tiebreak_leader(dom_votes, num_passes=k_passes)
    disagreements = (
        detect_cv_vlm_disagreements(cv_events, final_events)
        if (allow_referee_signals and cv_events)
        else []
    )
    merged_flags = [*norm_cv_flags, *disagreements]
    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    return AgenticConsensusOutput(
        events=final_events,
        tiebreak_leader=tiebreak_leader,
        num_passes=k_passes,
        unanimous_clusters=unanimous_count,
        disputed_clusters=len(disputed_clusters),
        carbon_calls=carbon_calls,
        mat_tracker_applied=mat_tracker_applied,
        som_overlay_clips=som_overlay_clips,
        wristband_locked=bool(wristband_anchor and wristband_anchor.is_locked),
        input_tokens=tot_in,
        output_tokens=tot_out,
        thought_tokens=tot_th,
        latency_ms=latency_ms,
        cost_usd=round(total_cost, 6),
        uncertainty_flags=merged_flags,
        cv_vlm_disagreements=disagreements,
    )
