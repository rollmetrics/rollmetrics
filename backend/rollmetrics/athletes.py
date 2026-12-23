"""Longitudinal athlete profile aggregation across RollMetrics matches.

Aggregates win/loss records, IBJJF/ADCC points, advantages, penalties,
submission outcomes, scoring-event breakdowns, and 11-state BJJ position
time-shares from a user's visible matches.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from rollmetrics.video.position_timeline import (
    position_category,
    position_label,
)

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_GENERIC_NAMES = {"", "athlete a", "athlete b", "opponent", "unknown", "tbd"}


def normalize_athlete_slug(name: str) -> str:
    """Return a stable URL-safe slug for an athlete display name."""
    cleaned = _SLUG_RE.sub("-", str(name or "").strip().lower()).strip("-")
    return cleaned or "athlete"


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _match_scores(match: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    """Extract final (points, advantages, penalties) for side A and side B."""
    final = match.get("final_score")
    if isinstance(final, dict):
        sa = final.get("A") if isinstance(final.get("A"), dict) else {}
        sb = final.get("B") if isinstance(final.get("B"), dict) else {}
        if sa or sb:
            return (
                {
                    "points": _safe_int(sa.get("points")),
                    "advantages": _safe_int(sa.get("advantages")),
                    "penalties": _safe_int(sa.get("penalties")),
                },
                {
                    "points": _safe_int(sb.get("points")),
                    "advantages": _safe_int(sb.get("advantages")),
                    "penalties": _safe_int(sb.get("penalties")),
                },
            )

    events = match.get("events")
    if isinstance(events, list) and events:
        last_ev = events[-1]
        if isinstance(last_ev, dict):
            sa = last_ev.get("score_a") if isinstance(last_ev.get("score_a"), dict) else {}
            sb = last_ev.get("score_b") if isinstance(last_ev.get("score_b"), dict) else {}
            if sa or sb:
                return (
                    {
                        "points": _safe_int(sa.get("points")),
                        "advantages": _safe_int(sa.get("advantages")),
                        "penalties": _safe_int(sa.get("penalties")),
                    },
                    {
                        "points": _safe_int(sb.get("points")),
                        "advantages": _safe_int(sb.get("advantages")),
                        "penalties": _safe_int(sb.get("penalties")),
                    },
                )

    empty = {"points": 0, "advantages": 0, "penalties": 0}
    return dict(empty), dict(empty)


def _match_winner_and_sub(
    match: dict[str, Any],
    score_a: dict[str, int],
    score_b: dict[str, int],
) -> tuple[str | None, bool]:
    """Return (winner_side 'A'|'B'|None, ended_by_submission)."""
    events = match.get("events") if isinstance(match.get("events"), list) else []
    sub_winner: str | None = None
    for ev in events:
        if not isinstance(ev, dict):
            continue
        call = str(ev.get("call") or "").lower()
        detail = str(ev.get("detail") or "").lower()
        kind = str(ev.get("kind") or "").lower()
        if "sub" in call or "submission" in kind or "tap" in detail or "choke" in detail or "armbar" in detail:
            actor = str(ev.get("actor") or "").upper()
            if actor in {"A", "B"}:
                sub_winner = actor
    if sub_winner:
        return sub_winner, True

    winner = str(match.get("winner") or "").strip().upper()
    if winner in {"A", "B"}:
        return winner, False

    if score_a["points"] != score_b["points"]:
        return ("A" if score_a["points"] > score_b["points"] else "B"), False
    if score_a["advantages"] != score_b["advantages"]:
        return ("A" if score_a["advantages"] > score_b["advantages"] else "B"), False
    if score_a["penalties"] != score_b["penalties"]:
        return ("A" if score_a["penalties"] < score_b["penalties"] else "B"), False
    return None, False


def _extract_event_technique(ev: dict[str, Any]) -> str | None:
    """Bucket a scoring event into a clean technique label for athlete breakdown."""
    call = str(ev.get("call") or "").upper()
    detail = str(ev.get("detail") or "").lower()
    if not ("PTS" in call or "ADV" in call or "SUB" in call):
        return None
    if "SUB" in call or "choke" in detail or "armbar" in detail or "triangle" in detail or "heel" in detail:
        return "Submission"
    if "ADV" in call:
        return "Advantage"
    if "takedown" in detail or "throw" in detail:
        return "Takedown"
    if "sweep" in detail:
        return "Sweep"
    if "pass" in detail:
        return "Guard Pass"
    if "knee" in detail:
        return "Knee on Belly"
    if "mount" in detail:
        return "Mount"
    if "back" in detail:
        return "Back Control"
    return "Scoring Exchange"


def build_athlete_profiles(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate longitudinal athlete profiles from a list of visible matches."""
    buckets: dict[str, dict[str, Any]] = {}

    for match in matches:
        if not isinstance(match, dict):
            continue
        match_id = str(match.get("id") or "")
        if not match_id:
            continue

        ath_a = match.get("athlete_a") if isinstance(match.get("athlete_a"), dict) else {}
        ath_b = match.get("athlete_b") if isinstance(match.get("athlete_b"), dict) else {}
        name_a = str(ath_a.get("name") or "").strip()
        name_b = str(ath_b.get("name") or "").strip()
        score_a, score_b = _match_scores(match)
        winner_side, by_sub = _match_winner_and_sub(match, score_a, score_b)

        pos_summary = match.get("position_summary") if isinstance(match.get("position_summary"), dict) else None
        pos_shares = pos_summary.get("time_shares") if isinstance(pos_summary, dict) else None
        total_pos_dur = _safe_float(pos_summary.get("total_duration_sec")) if isinstance(pos_summary, dict) else 0.0
        events = match.get("events") if isinstance(match.get("events"), list) else []

        sides = [
            ("A", name_a, name_b or "Opponent", ath_a, score_a, score_b),
            ("B", name_b, name_a or "Opponent", ath_b, score_b, score_a),
        ]
        for side, name, opp_name, ath_meta, s_for, s_against in sides:
            if name.lower() in _GENERIC_NAMES:
                continue
            slug = normalize_athlete_slug(name)
            entry = buckets.get(slug)
            if entry is None:
                entry = {
                    "slug": slug,
                    "name": name,
                    "belt_label": str(match.get("belt_label") or ""),
                    "avatar_url": str(ath_meta.get("avatar_url") or ""),
                    "match_count": 0,
                    "wins": 0,
                    "losses": 0,
                    "draws": 0,
                    "points_scored": 0,
                    "points_conceded": 0,
                    "advantages_scored": 0,
                    "advantages_conceded": 0,
                    "penalties_received": 0,
                    "submissions_won": 0,
                    "submissions_lost": 0,
                    "_pos_sec": defaultdict(float),
                    "_pos_total_sec": 0.0,
                    "_top_weighted_sum": 0.0,
                    "_top_weight_total": 0.0,
                    "_techniques": defaultdict(int),
                    "recent_matches": [],
                }
                buckets[slug] = entry

            if not entry["avatar_url"] and ath_meta.get("avatar_url"):
                entry["avatar_url"] = str(ath_meta.get("avatar_url") or "")
            if not entry["belt_label"] and match.get("belt_label"):
                entry["belt_label"] = str(match.get("belt_label") or "")

            entry["match_count"] += 1
            entry["points_scored"] += s_for["points"]
            entry["points_conceded"] += s_against["points"]
            entry["advantages_scored"] += s_for["advantages"]
            entry["advantages_conceded"] += s_against["advantages"]
            entry["penalties_received"] += s_for["penalties"]

            if winner_side == side:
                entry["wins"] += 1
                result = "W"
                if by_sub:
                    entry["submissions_won"] += 1
            elif winner_side is not None:
                entry["losses"] += 1
                result = "L"
                if by_sub:
                    entry["submissions_lost"] += 1
            else:
                entry["draws"] += 1
                result = "D"

            if isinstance(pos_shares, list) and pos_shares:
                for share in pos_shares:
                    if not isinstance(share, dict):
                        continue
                    st = str(share.get("state") or "").strip()
                    sec = _safe_float(share.get("duration_sec"))
                    if st and sec > 0:
                        entry["_pos_sec"][st] += sec
                        entry["_pos_total_sec"] += sec

            if isinstance(pos_summary, dict) and total_pos_dur > 0:
                top_key = "top_control_pct_a" if side == "A" else "top_control_pct_b"
                top_pct = _safe_float(pos_summary.get(top_key), -1.0)
                if top_pct >= 0:
                    entry["_top_weighted_sum"] += top_pct * total_pos_dur
                    entry["_top_weight_total"] += total_pos_dur

            for ev in events:
                if not isinstance(ev, dict):
                    continue
                if str(ev.get("actor") or "").upper() != side:
                    continue
                tech = _extract_event_technique(ev)
                if tech:
                    entry["_techniques"][tech] += 1

            entry["recent_matches"].append(
                {
                    "id": match_id,
                    "title": str(match.get("title") or f"{name} vs. {opp_name}"),
                    "opponent_name": opp_name,
                    "result": result,
                    "ended_by_submission": bool(by_sub and winner_side is not None),
                    "points_for": s_for["points"],
                    "points_against": s_against["points"],
                    "advantages_for": s_for["advantages"],
                    "advantages_against": s_against["advantages"],
                    "belt_label": str(match.get("belt_label") or ""),
                    "ruleset": str(match.get("ruleset") or "ibjjf_v6"),
                    "created_at": str(match.get("created_at") or ""),
                }
            )

    profiles: list[dict[str, Any]] = []
    for entry in buckets.values():
        pos_total = entry.pop("_pos_total_sec")
        pos_sec: dict[str, float] = entry.pop("_pos_sec")
        top_sum = entry.pop("_top_weighted_sum")
        top_weight = entry.pop("_top_weight_total")
        techniques: dict[str, int] = entry.pop("_techniques")

        position_time_shares = []
        if pos_total > 0:
            for st, sec in sorted(pos_sec.items(), key=lambda kv: kv[1], reverse=True):
                position_time_shares.append(
                    {
                        "state": st,
                        "label": position_label(st),
                        "category": position_category(st),
                        "duration_sec": round(sec, 2),
                        "pct": round(100.0 * sec / pos_total, 1),
                    }
                )

        scoring_breakdown = [
            {"label": label, "count": count}
            for label, count in sorted(techniques.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        entry["top_control_pct"] = round(top_sum / top_weight, 1) if top_weight > 0 else 0.0
        entry["position_time_shares"] = position_time_shares
        entry["scoring_breakdown"] = scoring_breakdown
        profiles.append(entry)

    profiles.sort(key=lambda p: (-int(p["match_count"]), -int(p["wins"]), str(p["name"]).lower()))
    return profiles


def get_athlete_profile(matches: list[dict[str, Any]], slug: str) -> dict[str, Any] | None:
    """Return a single aggregated athlete profile by slug, or None if not found."""
    target = normalize_athlete_slug(slug)
    for profile in build_athlete_profiles(matches):
        if profile["slug"] == target:
            return profile
    return None
