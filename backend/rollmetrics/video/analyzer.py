"""Pre-recorded BJJ match analyzer combining vision, IBJJF state machine, and CTA knowledge."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Any, Literal

from rollmetrics.config import Settings, get_settings
from rollmetrics.providers.factory import get_vision_provider
from rollmetrics.rules.base import get_ruleset_engine
from rollmetrics.rules.schema import (
    AdjudicatedEvent,
    AthleteId,
    EventKind,
    MatchDivisionConfig,
    RawObservedEvent,
    ScoreboardSnapshot,
)
from rollmetrics.video.ingest import (
    canonical_youtube_url,
    fetch_youtube_oembed,
    ingest_video_source,
)

FALLBACK_CTA_BY_POSITION: dict[str, list[dict[str, Any]]] = {
    "closed guard": [
        {
            "title": "Closed Guard Overhook & Shoulder Clamp System",
            "position": "Closed Guard",
            "text": (
                "Break posture with knees pulling to chest first, wrap deep cross-collar or overhook "
                "clamp, cut 45-degree hip angle to isolate the trapped shoulder for choke, triangle, "
                "or pendulum-to-armbar transition."
            ),
            "source_url": "local://bjj-curricula/ibjjf-adult-gi/closed_guard/overhook_shoulder_clamp",
        },
        {
            "title": "Closed Guard Posture Defense & Safe Opening",
            "position": "Closed Guard",
            "text": (
                "Frame hands on biceps and hip bones with spine aligned, stand square to stagger-step "
                "knees between tailbone, and open at the ankles before initiating knee-cut or torreando."
            ),
            "source_url": "local://bjj-curricula/ibjjf-adult-gi/closed_guard/posture_defense_opening",
        },
    ],
    "half guard": [
        {
            "title": "Knee-Shield Half Guard Frame & Underhook Recovery",
            "position": "Half Guard",
            "text": (
                "Stay on your side off flat shoulders, frame cross-shoulder with top forearm, "
                "shoot deep far-side underhook to waist, and drive knee-tap or dogfight sweep."
            ),
            "source_url": "local://bjj-curricula/ibjjf-adult-gi/half_guard/knee_shield_underhook",
        }
    ],
    "side control": [
        {
            "title": "Side Control Hip-Knee Frame Escape",
            "position": "Side Control",
            "text": (
                "Establish forearm frames at near hip and cross neck-line, bridge slightly to create "
                "wedge space, shrimp hips back, and thread bottom knee across hip line to closed guard."
            ),
            "source_url": "local://bjj-curricula/ibjjf-adult-gi/side_control/hip_knee_frame_escape",
        }
    ],
    "mount": [
        {
            "title": "High Mount Arm Isolation & Cross Choke / Armbar",
            "position": "Mount",
            "text": (
                "Walk knees up into armpits as opponent frames, pinch knees tight, hug elbow across "
                "centerline, and keep heels heavy downward on S-mount armbar."
            ),
            "source_url": "local://bjj-curricula/ibjjf-adult-gi/mount/high_mount_arm_isolation",
        }
    ],
    "back control": [
        {
            "title": "Seatbelt Back Control & Weak-Side Choke Mechanics",
            "position": "Back Control",
            "text": (
                "Glue chest between shoulder blades with ear-to-ear head position, trap choking-side "
                "wrist before falling to underhook side, and finish sliding collar or RNC."
            ),
            "source_url": "local://bjj-curricula/ibjjf-adult-gi/back_control/seatbelt_weak_side_choke",
        }
    ],
    "standing": [
        {
            "title": "Grip Fighting & Structured Guard Pull Entry",
            "position": "Standing",
            "text": (
                "Win inside sleeve and collar grip before sitting; place same-side foot on hip with "
                "live tension to off-balance immediately into closed guard or collar-sleeve."
            ),
            "source_url": "local://bjj-curricula/ibjjf-adult-gi/standing/grip_fighting_guard_pull",
        }
    ],
}


RECOVERABLE_KB_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    sqlite3.Error,
)


def load_optional_retriever(settings: Settings) -> Any | None:
    """Lazy-loads KnowledgeRetriever from rollmetrics.knowledge.retriever when available."""
    try:
        from rollmetrics.knowledge.retriever import KnowledgeRetriever

        return KnowledgeRetriever(
            knowledge_dir=settings.knowledge_dir,
            version=settings.active_index_version,
            settings=settings,
        )
    except RECOVERABLE_KB_ERRORS:
        return None


def lookup_cta_recommendations(
    retriever: Any | None,
    position: str,
    situation: str,
    belt: str,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    if retriever is not None:
        with contextlib.suppress(*RECOVERABLE_KB_ERRORS):
            recs = retriever.recommend_cta_for_position(
                position=position,
                situation=situation,
                belt=belt,
                top_k=top_k,
            )
            if recs:
                return list(recs)

    pos_key = (position or "standing").strip().lower()
    for candidate_key, items in FALLBACK_CTA_BY_POSITION.items():
        if candidate_key in pos_key or pos_key in candidate_key:
            return [dict(item) for item in items[:top_k]]
    return [dict(FALLBACK_CTA_BY_POSITION["standing"][0])]


def lookup_ibjjf_citations(
    retriever: Any | None,
    query: str,
    fallback_article: str,
    fallback_reason: str,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    if retriever is not None:
        with contextlib.suppress(*RECOVERABLE_KB_ERRORS):
            cites = retriever.cite_ibjjf_rule(query, top_k=top_k)
            if cites:
                return list(cites)

    return [
        {
            "title": fallback_article or "IBJJF Official Rules",
            "section_or_belt": fallback_article,
            "text": fallback_reason,
            "source_url": "https://ibjjf.com/books-videos",
        }
    ]


class MatchAnalyzer:
    """Runs pre-recorded video and structured event timelines through IBJJF & CTA pipelines."""

    def __init__(self, settings: Settings | None = None, retriever: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._explicit_retriever = retriever
        self._lazy_retriever_loaded = False
        self._lazy_retriever: Any | None = None

    @property
    def retriever(self) -> Any | None:
        if self._explicit_retriever is not None:
            return self._explicit_retriever
        if not self._lazy_retriever_loaded:
            self._lazy_retriever = load_optional_retriever(self.settings)
            self._lazy_retriever_loaded = True
        return self._lazy_retriever

    def _build_coaching_summary(
        self,
        snap: ScoreboardSnapshot,
        locked: AthleteId,
        extra_vision_notes: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        locked_name = (
            snap.division.athlete_a_name if locked == AthleteId.ATHLETE_A else snap.division.athlete_b_name
        )
        my_score = snap.athlete_a if locked == AthleteId.ATHLETE_A else snap.athlete_b
        opp_score = snap.athlete_b if locked == AthleteId.ATHLETE_A else snap.athlete_a

        summary_cards: list[dict[str, Any]] = [
            {
                "category": "Match Outcome & Scoreline",
                "athlete": locked_name,
                "position": snap.current_position,
                "headline": (
                    f"{locked_name} ({locked.value}): {my_score.points} pts, "
                    f"{my_score.advantages} adv, {my_score.penalties} pen vs "
                    f"{opp_score.points} pts, {opp_score.advantages} adv, {opp_score.penalties} pen "
                    f"[{snap.win_method or snap.winner}]"
                ),
                "cta_detail": (
                    "Prioritize 3.0s chest-to-chest or hook stabilization in-bounds on every transition "
                    "so advantages convert into full IBJJF board points."
                ),
                "cta_links": [],
            }
        ]

        seen_positions: list[str] = []
        for adj in snap.timeline:
            # Extract tactical lessons from penalties, unstabilized advantages, and key exchanges
            is_mine = adj.actor == locked
            if adj.awarded_penalties > 0 and is_mine:
                recs = lookup_cta_recommendations(
                    self.retriever,
                    position=snap.current_position,
                    situation=f"avoid penalty {adj.ruling_reason}",
                    belt=snap.division.belt.value,
                    top_k=2,
                )
                summary_cards.append(
                    {
                        "category": "Rule Discipline Fix",
                        "timestamp_sec": adj.timestamp_sec,
                        "match_clock_str": adj.match_clock_str,
                        "position": snap.current_position,
                        "headline": f"Eliminate penalty at {adj.match_clock_str}: {adj.rule_article}",
                        "cta_detail": (
                            "Establish clean sleeve/collar grips before sitting and maintain active "
                            "hip-angle attacks every 10-15s to stay clear of IBJJF Art. 6.3 penalties."
                        ),
                        "cta_links": recs,
                    }
                )
            elif (
                adj.awarded_advantages > 0
                and adj.raw_kind
                in (
                    EventKind.TAKEDOWN,
                    EventKind.SWEEP,
                    EventKind.GUARD_PASS,
                    EventKind.MOUNT,
                    EventKind.BACK_CONTROL,
                    EventKind.KNEE_ON_BELLY,
                )
                and is_mine
            ):
                recs = lookup_cta_recommendations(
                    self.retriever,
                    position=adj.raw_kind.value.replace("_", " "),
                    situation="stabilize 3 seconds heavy pressure",
                    belt=snap.division.belt.value,
                    top_k=2,
                )
                summary_cards.append(
                    {
                        "category": "3-Second Stabilization Conversion",
                        "timestamp_sec": adj.timestamp_sec,
                        "match_clock_str": adj.match_clock_str,
                        "position": adj.raw_kind.value.replace("_", " ").title(),
                        "headline": (
                            f"Convert {adj.raw_kind.value} advantage at {adj.match_clock_str} into full points"
                        ),
                        "cta_detail": adj.ruling_reason,
                        "cta_links": recs,
                    }
                )
            elif not is_mine and (adj.awarded_points > 0 or adj.raw_kind == EventKind.SUBMISSION):
                pos_label = adj.raw_kind.value.replace("_", " ").title()
                if pos_label not in seen_positions:
                    seen_positions.append(pos_label)
                    recs = lookup_cta_recommendations(
                        self.retriever,
                        position=pos_label,
                        situation=f"early frame defense escape {adj.raw_kind.value}",
                        belt=snap.division.belt.value,
                        top_k=2,
                    )
                    summary_cards.append(
                        {
                            "category": "Defensive Frame & Retention Priority",
                            "timestamp_sec": adj.timestamp_sec,
                            "match_clock_str": adj.match_clock_str,
                            "position": pos_label,
                            "headline": f"Deny opponent {adj.raw_kind.value} at {adj.match_clock_str}",
                            "cta_detail": (
                                "Build knee-elbow connection and inside bicep/collar frames before "
                                "opponent settles chest weight for the 3-second count."
                            ),
                            "cta_links": recs,
                        }
                    )

        if len(summary_cards) == 1:
            base_pos = snap.current_position or "Closed Guard"
            recs = lookup_cta_recommendations(
                self.retriever,
                position=base_pos,
                situation="chain attack finishing mechanics",
                belt=snap.division.belt.value,
                top_k=3,
            )
            summary_cards.append(
                {
                    "category": "CTA Curriculum Study Prescription",
                    "position": base_pos,
                    "headline": f"Sharpen {base_pos} offensive chains for {locked_name}",
                    "cta_detail": (
                        "Drill angle creation, posture control, and secondary submission transitions "
                        "from your primary scoring position."
                    ),
                    "cta_links": recs,
                }
            )

        for v_note in extra_vision_notes or []:
            if isinstance(v_note, dict) and v_note.get("headline"):
                pos = str(v_note.get("position", snap.current_position))
                recs = lookup_cta_recommendations(
                    self.retriever,
                    position=pos,
                    situation=str(v_note.get("headline", "")),
                    belt=snap.division.belt.value,
                    top_k=2,
                )
                summary_cards.append(
                    {
                        "category": "Video Technical Note",
                        "timestamp_sec": v_note.get("timestamp_sec", 0.0),
                        "position": pos,
                        "headline": str(v_note["headline"]),
                        "cta_detail": str(v_note.get("cta_detail", "")),
                        "cta_links": recs,
                    }
                )

        for card in summary_cards:
            card.setdefault("title", card.get("headline", "CTA Coaching Note"))
            card.setdefault("text", card.get("cta_detail", ""))
            links = card.get("cta_links") or []
            if links and isinstance(links[0], dict) and links[0].get("source_url"):
                card.setdefault("source_url", links[0]["source_url"])

        return summary_cards

    def reconcile_cv_tally_with_events(
        self,
        events: list[RawObservedEvent],
        cv_tally: Any,
        *,
        wristband_athlete_a_arm: str = "right",
        allow_referee_signals: bool = True,
    ) -> tuple[list[RawObservedEvent], dict[str, Any]]:
        """Reconciles $0.00 local CV referee cascade gestures with vision timeline events."""
        if not allow_referee_signals or cv_tally is None:
            return list(events), {"cv_anchoring_applied": False}

        from rollmetrics.video.ref_gesture_detector import (
            RefGestureKind,
            RefGestureSignal,
            RefWristbandAnchor,
            detect_cv_vlm_disagreements,
            reconcile_gesture_and_biomechanics,
        )

        wb_arm = wristband_athlete_a_arm if wristband_athlete_a_arm in ("right", "left") else "right"
        bare_arm = "left" if wb_arm == "right" else "right"
        anchor = RefWristbandAnchor(
            wristband_arm=wb_arm,  # type: ignore[arg-type]
            wristband_athlete="A",
            bare_arm=bare_arm,  # type: ignore[arg-type]
            bare_arm_athlete="B",
            confidence=0.90,
            source="identity_card",
        )
        cv_events = list(getattr(cv_tally, "events", []) or [])
        disagreements = detect_cv_vlm_disagreements(cv_events, events)
        out_events = list(events)
        reconciled_count = 0
        promoted_count = 0
        for cv_ev in cv_events:
            kind_str = str(getattr(cv_ev, "kind", "") or "")
            try:
                g_kind = RefGestureKind(kind_str)
            except ValueError:
                continue
            if g_kind in (RefGestureKind.NONE, RefGestureKind.REF_OCCLUDED, RefGestureKind.PAROU_STOP):
                continue
            t_mid = 0.5 * (float(getattr(cv_ev, "t_start", 0.0)) + float(getattr(cv_ev, "t_end", 0.0)))
            arm = str(getattr(cv_ev, "arm", "none") or "none")
            conf = float(getattr(cv_ev, "confidence", 0.85) or 0.85)
            sig = RefGestureSignal(
                kind=g_kind,
                timestamp_sec=round(t_mid, 2),
                signaling_arm=arm if arm in ("right", "left", "both", "wristband", "bare") else "none",  # type: ignore[arg-type]
                confidence=conf,
                notes=f"CV cascade anchor ({kind_str}, arm={arm})",
            )
            match_idx = next(
                (
                    i
                    for i, ev in enumerate(out_events)
                    if abs(float(ev.timestamp_sec) - t_mid) <= 10.0
                ),
                None,
            )
            if match_idx is not None:
                res = reconcile_gesture_and_biomechanics(
                    out_events[match_idx],
                    sig,
                    wristband_anchor=anchor,
                    allow_referee_signals=True,
                )
                if res.used_referee_signal and res.event is not None:
                    out_events[match_idx] = res.event
                    reconciled_count += 1
            else:
                res = reconcile_gesture_and_biomechanics(
                    None,
                    sig,
                    wristband_anchor=anchor,
                    allow_referee_signals=True,
                )
                if res.used_referee_signal and res.event is not None:
                    out_events.append(res.event)
                    promoted_count += 1
        out_events.sort(key=lambda e: float(e.timestamp_sec))
        raw_u_flags = list(getattr(cv_tally, "uncertainty_flags", []) or [])
        ser_flags = [
            f.model_dump() if hasattr(f, "model_dump") else dict(f)
            for f in raw_u_flags
            if isinstance(f, dict) or hasattr(f, "model_dump")
        ]
        ser_flags.extend(disagreements)
        u_codes = sorted({str(f.get("code") or "") for f in ser_flags if f.get("code")})
        raw_states = list(getattr(cv_tally, "frame_states", []) or [])
        ser_states = [
            s.model_dump() if hasattr(s, "model_dump") else dict(s)
            for s in raw_states
            if isinstance(s, dict) or hasattr(s, "model_dump")
        ]
        state_transitions = list(getattr(cv_tally, "state_transitions", []) or [])
        return out_events, {
            "cv_anchoring_applied": (reconciled_count + promoted_count) > 0,
            "cv_reconciled_count": reconciled_count,
            "cv_promoted_count": promoted_count,
            "cv_ref_visible_pct": float(getattr(cv_tally, "ref_visible_pct", 0.0) or 0.0),
            "cv_vlm_disagreements": disagreements,
            "uncertainty_flags": ser_flags,
            "uncertainty_codes": u_codes,
            "frame_states": ser_states,
            "state_transitions": state_transitions,
        }

    def analyze_event_stream(
        self,
        events: list[RawObservedEvent] | list[dict[str, Any]],
        division: MatchDivisionConfig | dict[str, Any],
        source_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Deterministically scores an event stream and attaches IBJJF citations + CTA coaching."""
        div = MatchDivisionConfig.model_validate(division) if isinstance(division, dict) else division
        parsed_events = [RawObservedEvent.model_validate(e) if isinstance(e, dict) else e for e in events]
        ordered_events = sorted(parsed_events, key=lambda item: item.timestamp_sec)

        engine = get_ruleset_engine(
            div.ruleset,
            division=div,
            index_version=self.settings.active_index_version,
        )
        locked = div.locked_athlete or AthleteId.ATHLETE_A
        rule_citations_by_event: dict[str, list[dict[str, Any]]] = {}

        enriched_timeline: list[AdjudicatedEvent] = []
        for ev in ordered_events:
            adj = engine.ingest_event(ev)
            pos_context = ev.position_after or engine.current_position or "Standing"
            role_hint = (
                f"offense finish {ev.kind.value} {ev.technique_slug}".strip()
                if ev.actor == locked
                else f"defense counter escape {ev.kind.value}".strip()
            )
            cta_recs = lookup_cta_recommendations(
                self.retriever,
                position=pos_context,
                situation=role_hint,
                belt=div.belt.value,
                top_k=2,
            )
            ibjjf_cites = lookup_ibjjf_citations(
                self.retriever,
                query=f"{adj.rule_article} {adj.raw_kind.value} {ev.technique_slug}".strip(),
                fallback_article=adj.rule_article,
                fallback_reason=adj.ruling_reason,
                top_k=2,
            )
            rule_citations_by_event[adj.event_id] = ibjjf_cites
            adj_enriched = adj.model_copy(
                update={
                    "cta_recommendations": cta_recs,
                    "identity_evidence": ev.identity_evidence,
                    "identity_confidence": ev.identity_confidence,
                }
            )
            enriched_timeline.append(adj_enriched)

        engine.timeline = enriched_timeline
        snap = engine.finalize_regulation()
        extra_notes = (source_meta or {}).get("vision_coaching_notes")
        coaching_summary = self._build_coaching_summary(
            snap,
            locked=locked,
            extra_vision_notes=extra_notes if isinstance(extra_notes, list) else None,
        )
        snap = snap.model_copy(update={"coaching_summary": coaching_summary})

        dumped = snap.model_dump(mode="json")
        meta_dict = source_meta or {}
        vid_meta = meta_dict.get("video_metadata") if isinstance(meta_dict.get("video_metadata"), dict) else {}
        max_ev_ts = max((float(ev.timestamp_sec) for ev in enriched_timeline), default=0.0)
        total_dur = max(
            float(div.duration_sec or 300.0),
            float(vid_meta.get("duration_sec") or 0.0),
            max_ev_ts + 5.0,
        )
        pos_frames = meta_dict.get("position_frames")
        if isinstance(pos_frames, list) and pos_frames:
            from rollmetrics.video.position_timeline import decode_position_timeline

            pos_res = decode_position_timeline(pos_frames, duration_sec=total_dur)
            pos_segments = pos_res["position_segments"]
            pos_summary = pos_res["position_summary"]
        else:
            from rollmetrics.rules.transitions import build_match_transition_graph
            from rollmetrics.video.position_timeline import derive_position_segments_from_events

            t_dicts = list(dumped.get("timeline") or [])
            graph = build_match_transition_graph(
                t_dicts,
                match_id=str(meta_dict.get("match_id") or ""),
                athlete_a_name=div.athlete_a_name,
                athlete_b_name=div.athlete_b_name,
            )
            segs, summary = derive_position_segments_from_events(
                t_dicts,
                duration_sec=total_dur,
                transition_graph=graph,
            )
            pos_segments = [s.model_dump() for s in segs]
            pos_summary = summary.model_dump()

        scoring_mode_label = str(meta_dict.get("scoring_mode") or meta_dict.get("provider_profile") or "auto")
        scoring_breakdown = {
            "scoring_mode": scoring_mode_label,
            "points_a": snap.athlete_a.points,
            "points_b": snap.athlete_b.points,
            "advantages_a": snap.athlete_a.advantages,
            "advantages_b": snap.athlete_b.advantages,
            "penalties_a": snap.athlete_a.penalties,
            "penalties_b": snap.athlete_b.penalties,
            "submission_detected": any(
                ev.raw_kind == EventKind.SUBMISSION and ev.ended_match for ev in enriched_timeline
            )
            or ("sub" in str(snap.win_method or "").lower()),
            "win_method": snap.win_method,
            "winner": snap.winner,
        }
        return {
            **dumped,
            "ruleset": engine.ruleset_id,
            "scoreboard": dumped,
            "rule_citations": rule_citations_by_event,
            "locked_athlete": locked.value,
            "source_meta": meta_dict,
            "position_segments": pos_segments,
            "position_summary": pos_summary,
            "scoring_breakdown": scoring_breakdown,
        }

    async def analyze_video(
        self,
        source: str | Path,
        division: MatchDivisionConfig | dict[str, Any],
        profile: str | None = None,
        sample_fps: float = 0.5,
        use_agentic_loop: bool = True,
        identity_anchor: Any | None = None,
        scoring_mode: Literal["auto", "full_var", "fast_hybrid", "pure_cv"] = "auto",
    ) -> dict[str, Any]:
        """Ingests a local file or URL, runs the selected vision provider, and scores the match."""
        div = MatchDivisionConfig.model_validate(division) if isinstance(division, dict) else division
        active_profile = (profile or self.settings.profile or "local").strip().lower()
        yt_canonical = canonical_youtube_url(source)
        if scoring_mode == "pure_cv" and not yt_canonical:
            return self.analyze_video_pure_cv(source, division=div)
        provider = get_vision_provider(profile=active_profile, settings=self.settings)

        yt_fallback_from_403 = False
        if yt_canonical and active_profile == "cloud" and hasattr(provider, "analyze_youtube_url"):
            try:
                vision_res = await provider.analyze_youtube_url(
                    youtube_url=yt_canonical,
                    division=div,
                )
                oembed = fetch_youtube_oembed(yt_canonical)
                max_event_ts = max((float(ev.timestamp_sec) for ev in vision_res.events), default=0.0)
                source_meta: dict[str, Any] = {
                    "provider_profile": active_profile,
                    "scoring_mode": scoring_mode,
                    "model_used": vision_res.model_used,
                    "model_id": vision_res.model_id,
                    "adjudicator_model_used": vision_res.adjudicator_model_used,
                    "latency_ms": vision_res.latency_ms,
                    "input_tokens": vision_res.input_tokens,
                    "output_tokens": vision_res.output_tokens,
                    "telemetry": vision_res.telemetry,
                    "agentic_windows_inspected": vision_res.telemetry.get("agentic_windows_inspected", []),
                    "vision_summary": vision_res.summary,
                    "dispute_rulings": vision_res.dispute_rulings,
                    "vision_coaching_notes": vision_res.coaching_notes,
                    "video_path": "",
                    "youtube_url": yt_canonical,
                    "youtube_title": str(oembed.get("title") or ""),
                    "youtube_author": str(oembed.get("author_name") or ""),
                    "poster_url": str(oembed.get("thumbnail_url") or ""),
                    "video_metadata": {
                        "duration_sec": max(float(div.duration_sec or 300.0), max_event_ts + 5.0),
                        "source_kind": "url",
                        "original_source": yt_canonical,
                    },
                }
                return self.analyze_event_stream(
                    events=vision_res.events,
                    division=div,
                    source_meta=source_meta,
                )
            except Exception as yt_exc:
                err_low = f"{type(yt_exc).__name__}: {yt_exc}".lower()
                is_perm_denied = (
                    "permission_denied" in err_low
                    or "permissiondeniederror" in err_low
                    or "does not have permission" in err_low
                    or getattr(yt_exc, "status_code", None) == 403
                )
                if not is_perm_denied:
                    raise
                yt_fallback_from_403 = True

        ingest_dir = self.settings.runtime_dir / "ingest"
        meta = ingest_video_source(yt_canonical or source, work_dir=ingest_dir, normalize=True)
        if active_profile == "local" and hasattr(provider, "analyze_video_agentic"):
            vision_res = await provider.analyze_video(
                video_path=meta.path,
                division=div,
                sample_fps=sample_fps,
                use_agentic_loop=use_agentic_loop,
            )
        elif (
            active_profile == "cloud"
            and hasattr(provider, "analyze_video_global_var")
            and (scoring_mode == "full_var" or self.settings.full_video_strategy == "global_var")
            and float(meta.duration_sec or 0.0) >= 40.0
        ):
            vision_res = await provider.analyze_video_global_var(
                video_path=meta.path,
                division=div,
                identity_anchor=identity_anchor,
            )
        elif (
            active_profile == "cloud"
            and hasattr(provider, "analyze_video_motion_pause_me")
            and self.settings.full_video_strategy in ("motion_pause_me", "motion_pause_hybrid")
            and float(meta.duration_sec or 0.0) >= 40.0
        ):
            vision_res = await provider.analyze_video_motion_pause_me(
                video_path=meta.path,
                division=div,
                strategy=self.settings.full_video_strategy,  # type: ignore[arg-type]
            )
        else:
            vision_res = await provider.analyze_video(
                video_path=meta.path,
                division=div,
                sample_fps=sample_fps,
            )

        source_meta: dict[str, Any] = {
            "provider_profile": active_profile,
            "scoring_mode": scoring_mode,
            "model_used": vision_res.model_used,
            "model_id": vision_res.model_id,
            "adjudicator_model_used": vision_res.adjudicator_model_used,
            "latency_ms": vision_res.latency_ms,
            "input_tokens": vision_res.input_tokens,
            "output_tokens": vision_res.output_tokens,
            "telemetry": vision_res.telemetry,
            "agentic_windows_inspected": vision_res.telemetry.get("agentic_windows_inspected", []),
            "vision_summary": vision_res.summary,
            "dispute_rulings": vision_res.dispute_rulings,
            "vision_coaching_notes": vision_res.coaching_notes,
            "video_path": str(meta.path),
            "video_metadata": meta.model_dump(mode="json"),
        }
        if yt_canonical:
            oembed = fetch_youtube_oembed(yt_canonical)
            source_meta["youtube_url"] = yt_canonical
            source_meta["youtube_title"] = str(oembed.get("title") or "")
            source_meta["youtube_author"] = str(oembed.get("author_name") or "")
            source_meta["poster_url"] = str(oembed.get("thumbnail_url") or "")
            if yt_fallback_from_403:
                source_meta["unlisted_youtube_fallback"] = True
        return self.analyze_event_stream(
            events=vision_res.events,
            division=div,
            source_meta=source_meta,
        )

    def analyze_video_pure_cv(
        self,
        source: str | Path,
        division: MatchDivisionConfig | dict[str, Any],
        *,
        model_path: str | Path | None = None,
        device: str = "auto",
        target_fps: float = 6.0,
        wristband_athlete_a_arm: str = "right",
        decoder_settings: Any | None = None,
        models: Any | None = None,
    ) -> dict[str, Any]:
        """Scores a raw/masked video or cached `features.npz` with $0.00 pure-CV and runs IBJJF rules."""
        from rollmetrics.video.pure_cv_scorer import (
            pure_cv_result_to_raw_events,
            score_video_pure_cv,
        )

        div = MatchDivisionConfig.model_validate(division) if isinstance(division, dict) else division
        cv_result = score_video_pure_cv(
            source,
            model_path=model_path,
            settings=decoder_settings,
            device=device,
            target_fps=target_fps,
            models=models,
        )
        raw_events = pure_cv_result_to_raw_events(
            cv_result,
            wristband_athlete_a_arm=wristband_athlete_a_arm,
        )
        source_meta: dict[str, Any] = {
            "provider_profile": "pure_cv",
            "scorer_mode": cv_result.scorer_mode,
            "api_cost_usd": 0.0,
            "wall_sec": cv_result.wall_sec,
            "extraction_sec": cv_result.extraction_sec,
            "decoder_sec": cv_result.decoder_sec,
            "model_path": cv_result.model_path,
            "model_meta": cv_result.model_meta,
            "source": str(source),
            "pure_cv_tally": cv_result.model_dump(mode="json"),
            "state_transitions": list(cv_result.state_transitions),
        }
        return self.analyze_event_stream(
            events=raw_events,
            division=div,
            source_meta=source_meta,
        )
