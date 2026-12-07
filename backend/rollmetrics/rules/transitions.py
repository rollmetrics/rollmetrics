"""Canonical BJJ positional state-transition graph and curriculum transition matcher.

Models every match timeline as a directed state-to-state graph:
    Standing --(guard_pull)--> Closed Guard --(sweep)--> Mount --(submission)--> Submission

And extracts matching (from_state, actor_role, transition_type, to_state) signatures
from coaching curriculum lessons so match moments link to the exact positional
transition rather than bag-of-words keyword overlap.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from rollmetrics.knowledge.schema import canonicalize_position

ActorSide = Literal["A", "B", "both"]
ActorRole = Literal["top", "bottom", "neutral"]

STATE_LABELS: dict[str, str] = {
    "standing": "Standing",
    "scramble": "Scramble",
    "closed_guard": "Closed Guard",
    "open_guard": "Open Guard",
    "de_la_riva": "De La Riva",
    "half_guard": "Half Guard",
    "butterfly_guard": "Butterfly Guard",
    "turtle": "Turtle",
    "side_control": "Side Control",
    "knee_on_belly": "Knee on Belly",
    "mount": "Mount",
    "back_control": "Back Control",
    "submission": "Submission",
}

GUARD_STATES: frozenset[str] = frozenset(
    {"closed_guard", "open_guard", "de_la_riva", "half_guard", "butterfly_guard"}
)
TOP_DOMINANT_STATES: frozenset[str] = frozenset(
    {"side_control", "knee_on_belly", "mount", "back_control"}
)

MIN_TRANSITION_MATCH_SCORE = 0.42
MIN_FOUL_MATCH_SCORE = 0.55

_STATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("de_la_riva", re.compile(r"\b(de\s+la\s+riva|dlr|rdlr|reverse\s+de\s+la\s+riva)\b", re.IGNORECASE)),
    ("closed_guard", re.compile(r"\b(closed\s+guard|full\s+guard)\b", re.IGNORECASE)),
    ("half_guard", re.compile(r"\b(half\s+guard|deep\s+half|knee\s+shield|z[\s-]?guard)\b", re.IGNORECASE)),
    ("butterfly_guard", re.compile(r"\b(butterfly|shin[\s-]to[\s-]shin|single\s+leg\s+x|slx|x[\s-]?guard)\b", re.IGNORECASE)),
    ("open_guard", re.compile(r"\b(open\s+guard|spider|lasso|collar\s+sleeve|worm\s+guard|lapel\s+guard|sit[\s-]?up\s+guard)\b", re.IGNORECASE)),
    ("back_control", re.compile(r"\b(back\s+control|back\s+take|back\s+mount|rear\s+mount|hooks?\s+in|seatbelt|chair\s+sit)\b", re.IGNORECASE)),
    ("knee_on_belly", re.compile(r"\b(knee\s+on\s+belly|kob)\b", re.IGNORECASE)),
    ("mount", re.compile(r"\b(mount|s[\s-]?mount|technical\s+mount|high\s+mount)\b", re.IGNORECASE)),
    ("side_control", re.compile(r"\b(side\s+control|crossface|north[\s-]?south|kesa|scarf\s+hold)\b", re.IGNORECASE)),
    ("turtle", re.compile(r"\b(turtle)\b", re.IGNORECASE)),
    ("scramble", re.compile(r"\b(scramble|scrambling)\b", re.IGNORECASE)),
    ("standing", re.compile(r"\b(standing|takedown|single\s+leg|double\s+leg|bodylock|osoto|seoi|uchimata|collar\s+drag|ankle\s+pick|snap\s+down|guard\s+pull)\b", re.IGNORECASE)),
]

_FOUL_RE = re.compile(
    r"\b(pen|penalty|dq|illegal|cuff\s+grip|sleeve\s+grip|inside\s+sleeve|fingers?\s+inside|stalling|fleeing|reap|reaping|slam|talking|out\s+of\s+bounds|uniform)\b",
    re.IGNORECASE,
)
_STALLING_RE = re.compile(r"\b(stalling|lack\s+of\s+combativity|fleeing)\b", re.IGNORECASE)
_SUBMISSION_RE = re.compile(
    r"\b(sub|submission|tap|armbar|arm\s+lock|triangle|kimura|americana|omoplata|choke|rnc|rear\s+naked|bow\s+and\s+arrow|collar\s+choke|cross\s+choke|ezekiel|guillotine|darce|anaconda|loop\s+choke|wrist\s+lock|ankle\s+lock|toe\s+hold|kneebar|heel\s+hook|lapel\s+choke)\b",
    re.IGNORECASE,
)
_PASS_RE = re.compile(
    r"\b(pass|passing|knee\s+cut|knee\s+slice|toreando|torreando|leg\s+drag|over[\s-]?under|stack\s+pass|smash\s+pass|bodylock\s+pass|guard\s+open|opening\s+the\s+closed\s+guard|open\s+closed\s+guard|break\s+closed\s+guard)\b",
    re.IGNORECASE,
)
_SWEEP_RE = re.compile(
    r"\b(sweep|reversal|pendulum|scissor|hip\s+bump|flower\s+sweep|lumberjack|double\s+ankle|tripod|sickle|berimbolo|waiter|overhead\s+sweep|butterfly\s+sweep|x[\s-]?guard\s+sweep|wrestle[\s-]?up)\b",
    re.IGNORECASE,
)
_TAKEDOWN_RE = re.compile(
    r"\b(takedown|single\s+leg|double\s+leg|bodylock\s+takedown|throw|osoto|seoi|uchimata|foot\s+sweep|collar\s+drag|ankle\s+pick|snap\s+down|kouchi|ouchi)\b",
    re.IGNORECASE,
)
_GUARD_PULL_RE = re.compile(r"\b(guard\s+pull|pull\s+guard|pulled\s+guard|pulling\s+guard)\b", re.IGNORECASE)
_ESCAPE_RE = re.compile(
    r"\b(escape|escaping|reguard|re-guard|retention|retaining|defense|defend|counter|shrimp|elbow[\s-]?knee|upa|bridge\s+and\s+roll|framing|recovery)\b",
    re.IGNORECASE,
)
_BACK_TAKE_RE = re.compile(r"\b(back\s+take|take\s+the\s+back|taking\s+the\s+back|back\s+control|back\s+mount)\b", re.IGNORECASE)
_MOUNT_ADV_RE = re.compile(r"\b(mount|mounted|taking\s+mount)\b", re.IGNORECASE)
_KOB_RE = re.compile(r"\b(knee\s+on\s+belly|kob)\b", re.IGNORECASE)
_SCRAMBLE_RE = re.compile(r"\b(scramble|scrambling|neutral\s+exchange)\b", re.IGNORECASE)
_GRIP_FOUL_LESSON_RE = re.compile(
    r"\b(grip\s+break|breaking\s+grips?|strip\s+grips?|cuff\s+grip|sleeve\s+grip|stalling|illegal|reaping|penalty|disqualification|rule)\b",
    re.IGNORECASE,
)


def state_label(state: str) -> str:
    return STATE_LABELS.get(state, state.replace("_", " ").title())


def _detect_state_mentions(text: str) -> list[str]:
    """Return ordered unique canonical states mentioned in text."""
    hits: list[tuple[int, str]] = []
    for state, pat in _STATE_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append((m.start(), state))
    hits.sort(key=lambda pair: pair[0])
    ordered: list[str] = []
    for _, st in hits:
        if st not in ordered:
            ordered.append(st)
    return ordered


class StateTransition(BaseModel):
    """Single directed state-to-state transition for a match moment."""

    event_id: str = ""
    timestamp_sec: float = 0.0
    actor: ActorSide = "A"
    actor_role: ActorRole = "neutral"
    from_state: str = "standing"
    to_state: str = "standing"
    transition_type: str = "control"
    is_foul: bool = False
    detail: str = ""
    call: str = ""
    narrative: str = ""


class MatchTransitionGraph(BaseModel):
    """Directed positional narrative and state-transition graph for a match."""

    match_id: str = ""
    nodes: list[str] = Field(default_factory=list)
    edges: list[StateTransition] = Field(default_factory=list)
    narrative_summary: str = ""


def _build_moment_narrative(
    *,
    actor_name: str,
    from_state: str,
    to_state: str,
    transition_type: str,
    detail: str,
    call: str,
) -> str:
    from_lbl = state_label(from_state)
    to_lbl = state_label(to_state)
    clean_detail = detail.strip()
    if transition_type == "guard_pull":
        return f"{actor_name} pulled {to_lbl} from {from_lbl}"
    if transition_type in ("grip_foul", "stalling"):
        return f"{actor_name} penalized ({clean_detail or call}) in {from_lbl}"
    if transition_type == "takedown":
        return f"{actor_name} scored takedown ({clean_detail or 'Takedown'}) to {to_lbl}"
    if transition_type == "sweep":
        return f"{actor_name} swept from {from_lbl} to {to_lbl}"
    if transition_type == "pass":
        return f"{actor_name} passed {from_lbl} to {to_lbl}"
    if transition_type == "back_take":
        return f"{actor_name} took {to_lbl} from {from_lbl}"
    if transition_type == "mount_advance":
        return f"{actor_name} advanced from {from_lbl} to {to_lbl}"
    if transition_type == "knee_on_belly":
        return f"{actor_name} established {to_lbl} from {from_lbl}"
    if transition_type == "submission":
        return f"{actor_name} finished {clean_detail or 'Submission'} from {from_lbl}"
    if transition_type == "scramble":
        return f"{actor_name} scrambled from {from_lbl}" if from_state != "scramble" else f"{actor_name} scrambled"
    if from_state != to_state:
        return f"{actor_name} transitioned from {from_lbl} to {to_lbl}"
    return f"{actor_name} {clean_detail or call} in {from_lbl}"


def build_match_transition_graph(
    events: list[dict[str, Any]],
    *,
    match_id: str = "",
    athlete_a_name: str = "Athlete A",
    athlete_b_name: str = "Athlete B",
) -> MatchTransitionGraph:
    """Deterministically builds a directed positional transition graph from match events."""
    current_state = "standing"
    top_actor: str | None = None
    nodes: list[str] = ["standing"]
    edges: list[StateTransition] = []

    def _other(side: str) -> str:
        return "B" if side == "A" else "A"

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            continue
        ev_id = str(ev.get("id") or ev.get("event_id") or f"ev-{idx + 1}")
        ts = float(ev.get("video_sec") or ev.get("timestamp_sec") or 0.0)
        raw_actor = str(ev.get("actor") or "A").strip()
        actor: ActorSide = "B" if raw_actor == "B" else ("both" if raw_actor.lower() == "both" else "A")
        call = str(ev.get("call") or "").strip()
        detail = str(ev.get("detail") or "").strip()
        combined = f"{call} {detail}".strip()
        mentions = _detect_state_mentions(combined)

        from_state = current_state
        to_state = current_state
        transition_type = "control"
        is_foul = False

        if top_actor is None or actor == "both":
            actor_role: ActorRole = "neutral"
        elif actor == top_actor:
            actor_role = "top"
        else:
            actor_role = "bottom"

        # 1) Fouls / penalties do not change positional state
        if _FOUL_RE.search(call) or ("PEN" in call.upper()) or ("DQ" in call.upper()) or _STALLING_RE.search(combined):
            is_foul = True
            transition_type = "stalling" if _STALLING_RE.search(combined) else "grip_foul"
            to_state = from_state
        # 2) Guard pull
        elif _GUARD_PULL_RE.search(combined):
            transition_type = "guard_pull"
            guard_target = next((s for s in mentions if s in GUARD_STATES), "closed_guard")
            to_state = guard_target
            actor_role = "bottom"
            if actor in ("A", "B"):
                top_actor = _other(actor)
        # 3) Submission finish or attempt
        elif "SUB" in call.upper() or "WIN" in call.upper() or _SUBMISSION_RE.search(combined):
            transition_type = "submission"
            if "SUB" in call.upper() or "WIN" in call.upper():
                to_state = "submission"
            else:
                to_state = from_state
        # 4) Sweep (bottom -> top reversal)
        elif _SWEEP_RE.search(combined):
            transition_type = "sweep"
            actor_role = "bottom"
            to_state = next((s for s in mentions if s in TOP_DOMINANT_STATES), "mount")
            if actor in ("A", "B"):
                top_actor = actor
        # 5) Guard pass (top -> dominant pin)
        elif _PASS_RE.search(combined) or ("+3" in call and from_state in GUARD_STATES):
            transition_type = "pass"
            actor_role = "top"
            to_state = next((s for s in mentions if s in TOP_DOMINANT_STATES), "side_control")
            if actor in ("A", "B"):
                top_actor = actor
        # 6) Back take
        elif _BACK_TAKE_RE.search(combined):
            transition_type = "back_take"
            to_state = "back_control"
            if actor in ("A", "B"):
                top_actor = actor
        # 7) Mount advance
        elif _MOUNT_ADV_RE.search(combined) and ("+4" in call or from_state != "mount"):
            transition_type = "mount_advance"
            actor_role = "top"
            to_state = "mount"
            if actor in ("A", "B"):
                top_actor = actor
        # 8) Knee on belly
        elif _KOB_RE.search(combined):
            transition_type = "knee_on_belly"
            actor_role = "top"
            to_state = "knee_on_belly"
            if actor in ("A", "B"):
                top_actor = actor
        # 9) Takedown
        elif _TAKEDOWN_RE.search(combined) or ("+2" in call and from_state == "standing"):
            transition_type = "takedown"
            actor_role = "neutral"
            to_state = next((s for s in mentions if s != "standing"), "side_control")
            if actor in ("A", "B"):
                top_actor = actor
        # 10) Escape / guard recovery
        elif _ESCAPE_RE.search(combined):
            transition_type = "escape"
            actor_role = "bottom"
            to_state = next((s for s in mentions if s in GUARD_STATES or s == "standing"), "open_guard")
        # 11) Scramble
        elif _SCRAMBLE_RE.search(combined):
            transition_type = "scramble"
            actor_role = "neutral"
            to_state = "scramble"
            top_actor = None
        else:
            # Generic positional mention
            if mentions:
                target = mentions[0]
                if target != from_state:
                    to_state = target

        actor_name = athlete_b_name if actor == "B" else (athlete_a_name if actor == "A" else "Both")
        narrative = _build_moment_narrative(
            actor_name=actor_name,
            from_state=from_state,
            to_state=to_state,
            transition_type=transition_type,
            detail=detail,
            call=call,
        )

        edges.append(
            StateTransition(
                event_id=ev_id,
                timestamp_sec=ts,
                actor=actor,
                actor_role=actor_role,
                from_state=from_state,
                to_state=to_state,
                transition_type=transition_type,
                is_foul=is_foul,
                detail=detail,
                call=call,
                narrative=narrative,
            )
        )

        current_state = to_state
        if not nodes or nodes[-1] != to_state:
            nodes.append(to_state)

    narrative_summary = " -> ".join(state_label(n) for n in nodes) if nodes else "Standing"
    return MatchTransitionGraph(
        match_id=match_id,
        nodes=nodes,
        edges=edges,
        narrative_summary=narrative_summary,
    )


def extract_curriculum_transition(
    title: str,
    text: str = "",
    position: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically extracts the taught (from_state, actor_role, transition_type, to_state) of a lesson."""
    clean_title = (title or "").strip()
    tags_str = " ".join(tags or [])
    header_text = f"{clean_title} {tags_str}".strip()
    full_text = f"{header_text} {(text or '')[:320]}".strip()

    # Detect explicit parenthetical module position in CTA titles, e.g. "CTA (Closed Guard): ..."
    module_pos = ""
    m_mod = re.match(r"^CTA(?:\s+Online)?\s*\(([^)]+)\)", clean_title, re.IGNORECASE)
    if m_mod:
        mod_states = _detect_state_mentions(m_mod.group(1))
        if mod_states:
            module_pos = mod_states[0]

    can_pos = canonicalize_position(position) if position else "all"
    if can_pos == "all":
        can_pos = ""
    title_states = _detect_state_mentions(header_text)
    full_states = _detect_state_mentions(full_text)

    from_state = module_pos or (title_states[0] if title_states else "") or can_pos or (
        full_states[0] if full_states else "standing"
    )
    to_state = from_state
    actor_role: ActorRole = "neutral"
    transition_type = "control"
    is_foul_relevant = bool(_GRIP_FOUL_LESSON_RE.search(header_text))

    # Classify taught transition intent from title/tags first (highest precision), then transcript
    if _GUARD_PULL_RE.search(header_text) and _SWEEP_RE.search(header_text):
        transition_type = "sweep"
        from_state = "standing"
        to_state = "mount"
        actor_role = "bottom"
    elif _PASS_RE.search(header_text):
        transition_type = "pass"
        actor_role = "top"
        to_state = next((s for s in title_states if s in TOP_DOMINANT_STATES), "side_control")
    elif _SWEEP_RE.search(header_text):
        transition_type = "sweep"
        actor_role = "bottom"
        to_state = next((s for s in title_states if s in TOP_DOMINANT_STATES), "mount")
    elif _SUBMISSION_RE.search(header_text):
        transition_type = "submission"
        to_state = "submission"
        actor_role = "bottom" if from_state in GUARD_STATES else "top"
    elif _ESCAPE_RE.search(header_text):
        transition_type = "escape"
        actor_role = "bottom"
        to_state = "open_guard" if from_state in TOP_DOMINANT_STATES else from_state
    elif _BACK_TAKE_RE.search(header_text):
        transition_type = "back_take"
        actor_role = "top" if from_state in TOP_DOMINANT_STATES else "bottom"
        to_state = "back_control"
    elif _TAKEDOWN_RE.search(header_text):
        transition_type = "takedown"
        actor_role = "bottom" if from_state in GUARD_STATES else "neutral"
        to_state = "side_control"
    elif _GUARD_PULL_RE.search(header_text):
        transition_type = "guard_pull"
        actor_role = "bottom"
        from_state = "standing"
        to_state = next((s for s in title_states if s in GUARD_STATES), "closed_guard")
    elif _PASS_RE.search(full_text):
        transition_type = "pass"
        actor_role = "top"
        to_state = "side_control"
    elif _SWEEP_RE.search(full_text):
        transition_type = "sweep"
        actor_role = "bottom"
        to_state = "mount"
    elif _SUBMISSION_RE.search(full_text):
        transition_type = "submission"
        to_state = "submission"
        actor_role = "bottom" if from_state in GUARD_STATES else "top"
    elif _ESCAPE_RE.search(full_text):
        transition_type = "escape"
        actor_role = "bottom"
        to_state = "open_guard"

    return {
        "from_state": from_state,
        "to_state": to_state,
        "actor_role": actor_role,
        "transition_type": transition_type,
        "is_foul_relevant": is_foul_relevant,
    }


def build_transition_search_query(transition: StateTransition) -> str:
    """Builds a transition-focused search query for candidate curriculum retrieval."""
    parts: list[str] = []
    if transition.detail:
        parts.append(transition.detail)
    if transition.from_state:
        parts.append(state_label(transition.from_state))
    if transition.transition_type and transition.transition_type not in ("control", "grip_foul"):
        parts.append(transition.transition_type.replace("_", " "))
    if transition.to_state and transition.to_state != transition.from_state:
        parts.append(state_label(transition.to_state))
    if transition.actor_role != "neutral":
        parts.append(transition.actor_role)
    return " ".join(dict.fromkeys(p for p in parts if p)).strip()


def score_transition_match(
    moment: StateTransition,
    lesson_transition: dict[str, Any],
    *,
    lexical_score: float = 0.0,
) -> float:
    """Scores how well a curriculum lesson's taught transition matches a match moment."""
    l_from = str(lesson_transition.get("from_state") or "")
    l_to = str(lesson_transition.get("to_state") or "")
    l_role = str(lesson_transition.get("actor_role") or "neutral")
    l_type = str(lesson_transition.get("transition_type") or "control")
    l_foul = bool(lesson_transition.get("is_foul_relevant"))

    # Normalize lexical/semantic score into [0, 1]
    lex_norm = max(0.0, min(1.0, float(lexical_score) / 10.0 if lexical_score > 1.0 else float(lexical_score)))

    # Strict foul gate: pure fouls/penalties must not match unrelated sweeps/passes
    if moment.is_foul:
        if not l_foul:
            return round(0.15 * lex_norm, 4)
        score = 0.55 + (0.25 if l_from == moment.from_state else 0.0) + (0.20 * lex_norm)
        return round(score, 4)

    score = 0.0

    # 1) Starting position alignment (strongest structural anchor)
    if l_from == moment.from_state:
        score += 0.36
    elif moment.from_state in GUARD_STATES and l_from in GUARD_STATES:
        score += 0.16
    elif moment.to_state in GUARD_STATES and l_from == moment.to_state:
        # e.g., Guard Pull to Closed Guard matches Closed Guard lessons
        score += 0.28

    # 2) Transition type alignment
    if l_type == moment.transition_type:
        score += 0.34
    elif moment.transition_type == "guard_pull" and l_type in ("sweep", "submission", "control") and l_from == moment.to_state:
        # Guard pull into a guard legitimately links to attacks/sweeps from that guard
        score += 0.22
    elif moment.transition_type in ("pass", "mount_advance") and l_type in ("pass", "escape"):
        score += 0.12

    # 3) Role alignment (top vs bottom)
    if moment.actor_role != "neutral" and l_role != "neutral":
        if l_role == moment.actor_role:
            score += 0.20
        else:
            score -= 0.22

    # 4) Destination state alignment
    if l_to and l_to == moment.to_state:
        score += 0.14

    # 5) Lexical / semantic technique specificity tie-breaker
    score += 0.22 * lex_norm
    return round(max(0.0, score), 4)
