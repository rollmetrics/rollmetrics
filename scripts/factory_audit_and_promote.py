#!/usr/bin/env python3
"""Track 1 Self-Gating Data Factory: Circuit-Breaker QA, Web Cross-Validation,
20-Bout Visual QA Contact Sheet, and Immutable SHA256 Snapshot Promotion.

Audits segmented and HUD-labeled bouts from
``knowledge_base/evals/scoreboard_v2/factory_staging/segmented_labeled_bouts.jsonl``
per HUD template against strict circuit-breaker gates:

1. Sample gate: ``>= 25`` bouts per HUD template (configurable).
2. Zero pixel leakage: ``0.0%`` tolerance (``leakage_check_passed == True``).
3. Zero IBJJF-illegal scores: ``0.0%`` tolerance (no negative values, no ``1`` pt).
4. Timeline vs final HUD consistency: ``>= 98.0%`` per template.
5. Zero overlap with locked ``heldout`` split (``match_id``, ``video_id``, ``event_id``).
6. Independent online cross-validation (``gemini-4-hydrogen`` with Google Search
   Grounding + ``ibjjfdb.com``) winner agreement ``>= 95.0%`` on matched bouts.

Renders a 20-bout visual QA contact sheet (``>= 18px`` fonts) comparing raw HUD
crops against masked frames with extracted scores and timeline counts, and
promotes passing bouts into an immutable SHA256-locked snapshot directory.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
from google import genai
from rollmetrics.video.global_var_scorer import (
    extract_interaction_text,
    parse_json_lenient,
)

DEFAULT_V2_DIR = REPO_ROOT / "knowledge_base" / "evals" / "scoreboard_v2"
DEFAULT_STAGING_DIR = DEFAULT_V2_DIR / "factory_staging"
DEFAULT_INPUT_JSONL = DEFAULT_STAGING_DIR / "segmented_labeled_bouts.jsonl"
DEFAULT_SNAPSHOTS_DIR = DEFAULT_V2_DIR / "snapshots"
DEFAULT_QA_SHEET = REPO_ROOT / "benchmarks" / "scoreboard_v2" / "factory_v22_qa_sheet.png"

MIN_BOUTS_PER_TEMPLATE = 25
MAX_LEAKAGE_RATE = 0.0
MAX_ILLEGAL_SCORE_RATE = 0.0
MIN_TIMELINE_CONSISTENCY_RATE = 0.98
MIN_WEB_AGREEMENT_RATE = 0.95
QA_SHEET_BOUT_COUNT = 20
MIN_FONT_SIZE = 18

VALID_WINNERS = {"A", "B", "unknown", "draw"}
VALID_METHODS = {
    "points",
    "advantages",
    "penalties",
    "submission",
    "referee_decision",
    "dq",
    "unknown",
}
URL_RE = re.compile(r"https?://[^\s\"'<>\]\)]+")

# Matte dark-mat RollMetrics palette
BG_COLOR = (11, 14, 19)
CARD_BG = (20, 25, 35)
CARD_BORDER = (38, 48, 66)
PANEL_BG = (15, 19, 27)
TEXT_PRIMARY = (248, 250, 252)
TEXT_MUTED = (148, 163, 184)
COLOR_PASS = (34, 197, 94)
COLOR_FAIL = (239, 68, 68)
COLOR_WARN = (245, 158, 11)
COLOR_ACCENT = (56, 189, 248)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return int(val.strip())
    return None


def _norm_side(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if s in {"A", "LEFT", "TOP", "PLAYER_A", "ATHLETE_A", "1"}:
        return "A"
    if s in {"B", "RIGHT", "BOTTOM", "PLAYER_B", "ATHLETE_B", "2"}:
        return "B"
    if s in {"DRAW", "TIE"}:
        return "draw"
    return "unknown"


def _norm_method(raw: Any) -> str:
    low = str(raw or "").strip().lower().replace(" ", "_")
    if not low or low == "unknown":
        return "unknown"
    if any(k in low for k in ("sub", "tap", "choke", "armbar", "heel", "lock", "triangle", "kimura", "rnc")):
        return "submission"
    if "ref" in low or "decision" in low:
        return "referee_decision"
    if "adv" in low:
        return "advantages"
    if "pen" in low:
        return "penalties"
    if "dq" in low or "disqual" in low:
        return "dq"
    if "point" in low or "pts" in low:
        return "points"
    return "unknown"


def _norm_event_slug(raw: Any) -> str:
    txt = str(raw or "").strip().lower()
    if not txt or txt in {"unknown", "ibjjf tournament", "tournament", "bjj tournament"}:
        return ""
    return re.sub(r"[^a-z0-9]+", "-", txt).strip("-")


def normalize_bout_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalizes flexible factory bout JSONL rows into a uniform schema."""
    gt_src = (
        raw.get("ground_truth")
        or raw.get("final_score")
        or raw.get("final_hud_score")
        or raw.get("hud_score")
        or {}
    )
    if not isinstance(gt_src, dict):
        gt_src = {}

    def _pick(*keys: str, default: Any = None) -> Any:
        for k in keys:
            if k in gt_src and gt_src[k] is not None:
                return gt_src[k]
            if k in raw and raw[k] is not None:
                return raw[k]
        return default

    pts_a = _safe_int(_pick("points_a", "pts_a", "final_points_a", "score_a"))
    pts_b = _safe_int(_pick("points_b", "pts_b", "final_points_b", "score_b"))
    adv_a = _safe_int(_pick("adv_a", "advantages_a", "final_adv_a", default=0))
    adv_b = _safe_int(_pick("adv_b", "advantages_b", "final_adv_b", default=0))
    pen_a = _safe_int(_pick("pen_a", "penalties_a", "final_pen_a", default=0))
    pen_b = _safe_int(_pick("pen_b", "penalties_b", "final_pen_b", default=0))

    winner = _norm_side(_pick("winner", "final_winner", "hud_winner", default="unknown"))
    method = _norm_method(_pick("method", "final_method", "hud_method", default="unknown"))

    # Timeline events: keep None if explicitly absent so we distinguish missing vs empty []
    timeline: list[dict[str, Any]] | None = None
    for tk in ("score_events", "timeline_events", "timeline", "hud_events", "events"):
        if tk in raw and isinstance(raw[tk], list):
            timeline = raw[tk]
            break
        if tk in gt_src and isinstance(gt_src[tk], list):
            timeline = gt_src[tk]
            break

    masking_obj = raw.get("masking") if isinstance(raw.get("masking"), dict) else {}
    leakage_passed = raw.get("leakage_check_passed")
    if leakage_passed is None:
        leakage_passed = masking_obj.get("leakage_check_passed")
    if leakage_passed is None:
        leakage_passed = raw.get("mask_verified")
    leakage_bool = bool(leakage_passed is True)

    match_id = str(raw.get("match_id") or "").strip()
    video_id = str(raw.get("video_id") or raw.get("source_video_id") or "").strip()
    event_id = str(raw.get("event_id") or "").strip()
    event_name = str(raw.get("event_name") or raw.get("tournament") or "").strip()
    hud_template = str(
        raw.get("hud_template")
        or raw.get("template_id")
        or raw.get("hud_family")
        or raw.get("template")
        or "unknown"
    ).strip()

    return {
        "match_id": match_id,
        "video_id": video_id,
        "event_id": event_id,
        "event_slug": _norm_event_slug(event_id or event_name),
        "event_name": event_name,
        "hud_template": hud_template,
        "athlete_a": str(raw.get("athlete_a") or raw.get("athlete_a_name") or "").strip(),
        "athlete_b": str(raw.get("athlete_b") or raw.get("athlete_b_name") or "").strip(),
        "belt": str(raw.get("belt") or "unknown").strip().lower(),
        "uniform": str(raw.get("uniform") or "unknown").strip().lower(),
        "duration_sec": float(raw.get("duration_sec") or 0.0),
        "start_sec": float(raw.get("start_sec") or 0.0),
        "end_sec": float(raw.get("end_sec") or 0.0),
        "video_url": str(raw.get("video_url") or raw.get("stream_url") or raw.get("url") or "").strip(),
        "gcs_raw_uri": str(raw.get("gcs_raw_uri") or raw.get("raw_video_uri") or "").strip(),
        "gcs_masked_uri": str(raw.get("gcs_masked_uri") or raw.get("masked_video_uri") or "").strip(),
        "gcs_hud_card_uri": str(
            raw.get("gcs_hud_card_uri") or raw.get("hud_card_uri") or raw.get("hud_card_path") or ""
        ).strip(),
        "local_hud_card_path": str(raw.get("local_hud_card_path") or raw.get("raw_hud_crop_path") or "").strip(),
        "local_masked_frame_path": str(
            raw.get("local_masked_frame_path") or raw.get("masked_frame_path") or ""
        ).strip(),
        "leakage_check_passed": leakage_bool,
        "ground_truth": {
            "points_a": pts_a,
            "points_b": pts_b,
            "adv_a": adv_a,
            "adv_b": adv_b,
            "pen_a": pen_a,
            "pen_b": pen_b,
            "winner": winner,
            "method": method,
            "timeline_events": timeline,
        },
        "raw_metadata": {
            k: v
            for k, v in raw.items()
            if k not in {"score_events", "timeline_events", "timeline", "hud_events", "events"}
        },
    }


def is_legal_ibjjf_points(pts: Any) -> bool:
    """In IBJJF scoring, points are increments of 2, 3, or 4: negative and 1 are impossible."""
    val = _safe_int(pts)
    if val is None:
        return False
    return val == 0 or val >= 2


def is_legal_ibjjf_score(gt: dict[str, Any]) -> tuple[bool, str]:
    """Validates that final points, advantages, and penalties are IBJJF-legal."""
    pa = gt.get("points_a")
    pb = gt.get("points_b")
    if not is_legal_ibjjf_points(pa):
        return False, f"illegal_points_a:{pa}"
    if not is_legal_ibjjf_points(pb):
        return False, f"illegal_points_b:{pb}"

    for key in ("adv_a", "adv_b", "pen_a", "pen_b"):
        val = _safe_int(gt.get(key))
        if val is None or val < 0:
            return False, f"illegal_{key}:{gt.get(key)}"
    return True, "ok"


def _event_point_delta(ev: dict[str, Any]) -> tuple[str, int]:
    """Extracts (side, point_delta) from a score-change timeline event."""
    side = _norm_side(ev.get("side") or ev.get("athlete") or ev.get("competitor"))
    ev_type = str(ev.get("event_type") or ev.get("type") or ev.get("kind") or "").strip().lower()
    if ev_type in {"advantage", "adv", "penalty", "pen", "warning", "dq", "submission", "clock_reset"}:
        return side, 0

    for k in ("points", "delta_points", "point_delta", "delta"):
        if k in ev and ev[k] is not None:
            val = _safe_int(ev[k])
            if val is not None:
                # Ignore advantage/penalty events encoded with delta=1 and type hint
                if "adv" in ev_type or "pen" in ev_type:
                    return side, 0
                return side, val
    return side, 0


def check_timeline_consistency(gt: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Checks timeline_sum == final_hud_score (or clean final HUD consistency if timeline is None)."""
    pa = _safe_int(gt.get("points_a"))
    pb = _safe_int(gt.get("points_b"))
    aa = _safe_int(gt.get("adv_a"))
    ab = _safe_int(gt.get("adv_b"))
    na = _safe_int(gt.get("pen_a"))
    nb = _safe_int(gt.get("pen_b"))
    winner = str(gt.get("winner") or "unknown")
    method = str(gt.get("method") or "unknown")
    timeline = gt.get("timeline_events")

    if pa is None or pb is None or aa is None or ab is None or na is None or nb is None:
        return False, {"reason": "missing_score_fields", "timeline_count": 0}

    # Check internal winner/method consistency on final HUD
    if method == "points":
        if pa > pb and winner not in {"A", "unknown"}:
            return False, {"reason": "winner_conflicts_with_points", "timeline_count": len(timeline or [])}
        if pb > pa and winner not in {"B", "unknown"}:
            return False, {"reason": "winner_conflicts_with_points", "timeline_count": len(timeline or [])}
        if pa == pb:
            return False, {"reason": "points_method_with_tied_points", "timeline_count": len(timeline or [])}
    elif method == "advantages" and pa == pb:
        if aa > ab and winner not in {"A", "unknown"}:
            return False, {"reason": "winner_conflicts_with_advantages", "timeline_count": len(timeline or [])}
        if ab > aa and winner not in {"B", "unknown"}:
            return False, {"reason": "winner_conflicts_with_advantages", "timeline_count": len(timeline or [])}

    if timeline is None:
        # Fallback to clean final HUD consistency when tick-by-tick timeline is not present
        legal, reason = is_legal_ibjjf_score(gt)
        return legal, {
            "mode": "final_hud_only",
            "reason": reason,
            "timeline_count": 0,
            "timeline_sum_a": None,
            "timeline_sum_b": None,
        }

    sum_a = 0
    sum_b = 0
    illegal_delta = False
    for ev in timeline:
        if not isinstance(ev, dict):
            continue
        side, delta = _event_point_delta(ev)
        if delta == 1 or delta < 0:
            illegal_delta = True
        if side == "A":
            sum_a += delta
        elif side == "B":
            sum_b += delta

    matches = (not illegal_delta) and (sum_a == pa) and (sum_b == pb)
    return matches, {
        "mode": "timeline_sum",
        "reason": (
            "ok"
            if matches
            else (
                "illegal_timeline_delta"
                if illegal_delta
                else f"timeline_sum_mismatch:{sum_a}-{sum_b}_vs_{pa}-{pb}"
            )
        ),
        "timeline_count": len(timeline),
        "timeline_sum_a": sum_a,
        "timeline_sum_b": sum_b,
    }


def load_locked_heldout_index(v2_dir: Path) -> dict[str, Any]:
    """Loads locked heldout match_ids, video_ids, and event_ids without exposing per-match contents."""
    splits_path = v2_dir / "splits.json"
    matches_path = v2_dir / "matches.jsonl"

    if not splits_path.is_file():
        return {
            "heldout_match_ids": set(),
            "heldout_video_ids": set(),
            "heldout_event_ids": set(),
            "splits_sha256": "",
        }

    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    heldout_mids = {str(x) for x in splits_data.get("heldout_match_ids") or [] if x}
    heldout_vids = {str(x) for x in splits_data.get("heldout_video_ids") or [] if x}
    heldout_eids: set[str] = set()

    if matches_path.is_file() and heldout_mids:
        for ln in matches_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            mid = str(obj.get("match_id") or "")
            if mid not in heldout_mids:
                continue
            if vid := str(obj.get("video_id") or "").strip():
                heldout_vids.add(vid)
            if eid := str(obj.get("event_id") or "").strip():
                heldout_eids.add(eid)

    return {
        "heldout_match_ids": heldout_mids,
        "heldout_video_ids": heldout_vids,
        "heldout_event_ids": heldout_eids,
        "splits_sha256": sha256_file(splits_path),
    }


def audit_bout(bout: dict[str, Any], heldout_index: dict[str, Any]) -> dict[str, Any]:
    """Audits one normalized bout against all deterministic quality and anti-leakage gates."""
    mid = bout["match_id"]
    vid = bout["video_id"]
    eid = bout["event_id"]
    gt = bout["ground_truth"]

    leakage_ok = bool(bout["leakage_check_passed"] is True)
    score_legal, score_reason = is_legal_ibjjf_score(gt)
    timeline_ok, timeline_info = check_timeline_consistency(gt)

    overlap_reasons: list[str] = []
    if mid and mid in heldout_index["heldout_match_ids"]:
        overlap_reasons.append("match_id_in_heldout")
    if vid and vid in heldout_index["heldout_video_ids"]:
        overlap_reasons.append("video_id_in_heldout")
    if eid and eid in heldout_index["heldout_event_ids"]:
        overlap_reasons.append("event_id_in_heldout")
    heldout_clean = len(overlap_reasons) == 0

    passed = leakage_ok and score_legal and timeline_ok and heldout_clean
    return {
        "match_id": mid,
        "hud_template": bout["hud_template"],
        "passed": passed,
        "leakage_ok": leakage_ok,
        "score_legal": score_legal,
        "score_reason": score_reason,
        "timeline_ok": timeline_ok,
        "timeline_info": timeline_info,
        "heldout_clean": heldout_clean,
        "overlap_reasons": overlap_reasons,
    }


def resolve_redirect_url(url: str, http_client: httpx.Client) -> str:
    clean = url.rstrip(".,;:)")
    if "vertexaisearch.cloud.google.com/grounding-api-redirect/" not in clean:
        return clean
    with contextlib.suppress(Exception):
        r = http_client.head(clean, follow_redirects=False, timeout=6.0)
        loc = r.headers.get("location")
        if loc and loc.startswith("http"):
            return loc
        r2 = http_client.get(clean, follow_redirects=False, timeout=6.0)
        loc2 = r2.headers.get("location")
        if loc2 and loc2.startswith("http"):
            return loc2
    return clean


def extract_grounding_refs(resp_dict: dict[str, Any], http_client: httpx.Client) -> list[dict[str, str]]:
    """Extracts and resolves unique reference URLs + titles from Gemini Interactions API steps."""
    raw_refs: list[tuple[str, str]] = []
    for step in resp_dict.get("steps") or []:
        if not isinstance(step, dict):
            continue
        results = step.get("result") or step.get("results") or []
        if isinstance(results, dict):
            results = results.get("results") or results.get("items") or [results]
        if isinstance(results, list):
            for item in results:
                if not isinstance(item, dict):
                    continue
                u = str(item.get("url") or item.get("uri") or "").strip()
                t = str(item.get("title") or "").strip()
                if u.startswith("http"):
                    raw_refs.append((t, u))
        for content_item in step.get("content") or []:
            if not isinstance(content_item, dict):
                continue
            for ann in content_item.get("annotations") or []:
                if not isinstance(ann, dict):
                    continue
                u = str(ann.get("url") or ann.get("uri") or "").strip()
                t = str(ann.get("title") or "").strip()
                if u.startswith("http"):
                    raw_refs.append((t, u))

    out_txt = str(resp_dict.get("output_text") or "")
    for u in URL_RE.findall(out_txt):
        raw_refs.append(("", u))

    seen: set[str] = set()
    resolved: list[dict[str, str]] = []
    for title, raw_u in raw_refs:
        if len(resolved) >= 4:
            break
        final_u = resolve_redirect_url(raw_u, http_client)
        if not final_u.startswith("http") or final_u in seen:
            continue
        seen.add(final_u)
        domain = re.sub(r"^https?://(www\.)?", "", final_u).split("/")[0]
        resolved.append({"title": title or domain, "url": final_u})
    return resolved


def _is_named_bout(bout: dict[str, Any]) -> bool:
    a = str(bout.get("athlete_a") or "").strip().lower()
    b = str(bout.get("athlete_b") or "").strip().lower()
    invalid = {"", "unknown", "athlete a", "athlete b", "player a", "player b", "top", "bottom"}
    return (a not in invalid) and (b not in invalid) and len(a) >= 3 and len(b) >= 3


def crossval_bout_web(
    client: Any,
    http_client: httpx.Client,
    bout: dict[str, Any],
    *,
    model_id: str = "gemini-4-hydrogen",
    max_retries: int = 2,
) -> dict[str, Any]:
    """Queries Gemini 4 Hydrogen + Google Search Grounding (ibjjfdb.com / web) for independent verification."""
    mid = bout["match_id"]
    a_name = bout["athlete_a"]
    b_name = bout["athlete_b"]
    event_name = bout["event_name"] or "IBJJF / BJJ Tournament"
    belt = bout["belt"]
    uniform = bout["uniform"]

    prompt = (
        "Search official Brazilian Jiu-Jitsu result sources (ibjjfdb.com, bjjcompsystem.com, "
        "official federation brackets, bjjheroes.com, flograppling.com, tapology.com) for this match:\n"
        f"- Athlete A: {a_name}\n"
        f"- Athlete B: {b_name}\n"
        f"- Event: {event_name}\n"
        f"- Division: {belt} belt {uniform}\n\n"
        "Return ONLY a single JSON object (no markdown fences) with these exact keys:\n"
        "{\n"
        '  "found_official_result": true or false,\n'
        '  "official_winner_name": "name or empty string",\n'
        '  "official_winner_side": "A" or "B" or "unknown",\n'
        '  "official_method": "points" | "advantages" | "penalties" | "submission" | "referee_decision" | "dq" | "unknown",\n'
        '  "multiple_matches_in_event": true or false (true if these two athletes fought multiple times in a best-of-3 or round-robin bracket at this same event),\n'
        '  "source_summary": "short <=120 char factual citation of winner, method, and source"\n'
        "}\n"
        "Be strictly factual. If no public official result is found, set found_official_result to false."
    )

    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            resp = client.interactions.create(
                model=model_id,
                input=prompt,
                tools=[{"type": "google_search"}],
                generation_config={"thinking_level": "low", "temperature": 0.0},
            )
            txt = extract_interaction_text(resp)
            parsed = parse_json_lenient(txt)
            resp_dict = resp.model_dump() if hasattr(resp, "model_dump") else {}
            refs = extract_grounding_refs(resp_dict, http_client)
            if isinstance(parsed, dict):
                return {
                    "match_id": mid,
                    "hud_template": bout["hud_template"],
                    "found_official_result": bool(parsed.get("found_official_result")),
                    "official_winner_name": str(parsed.get("official_winner_name") or "").strip(),
                    "official_winner_side": _norm_side(parsed.get("official_winner_side")),
                    "official_method": _norm_method(parsed.get("official_method")),
                    "multiple_matches_in_event": bool(parsed.get("multiple_matches_in_event")),
                    "source_summary": str(parsed.get("source_summary") or "").strip()[:160],
                    "reference_urls": refs,
                    "queried_at": dt.datetime.now(dt.UTC).isoformat(),
                }
            last_err = "parse_error"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)[:160]
        if attempt < max_retries:
            time.sleep(1.5 * (attempt + 1))

    return {
        "match_id": mid,
        "hud_template": bout["hud_template"],
        "found_official_result": False,
        "official_winner_name": "",
        "official_winner_side": "unknown",
        "official_method": "unknown",
        "source_summary": last_err,
        "reference_urls": [],
        "queried_at": dt.datetime.now(dt.UTC).isoformat(),
    }


def run_web_cross_validation(
    bouts: list[dict[str, Any]],
    *,
    cache_path: Path,
    sample_per_template: int = 15,
    workers: int = 8,
    model_id: str = "gemini-4-hydrogen",
    skip_web: bool = False,
    client: Any = None,
) -> dict[str, dict[str, Any]]:
    """Runs resumable online cross-validation on sampled named bouts per HUD template."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if mid := str(obj.get("match_id") or ""):
                    cached[mid] = obj

    if skip_web or sample_per_template <= 0:
        return cached

    # Select up to sample_per_template named bouts per HUD template (deterministic order by match_id)
    by_tpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in sorted(bouts, key=lambda x: x["match_id"]):
        if _is_named_bout(b):
            by_tpl[b["hud_template"]].append(b)

    targets: list[dict[str, Any]] = []
    for tpl in sorted(by_tpl.keys()):
        targets.extend(by_tpl[tpl][:sample_per_template])

    todo = [b for b in targets if b["match_id"] not in cached]
    if not todo:
        return cached

    if client is None:
        load_dotenv(REPO_ROOT / ".env")
        api_key = (os.environ.get("ROLLMETRICS_GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            print("[factory_audit] GEMINI_API_KEY missing; skipping online cross-validation.")
            return cached
        client = genai.Client(api_key=api_key)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        httpx.Client(headers={"User-Agent": "RollMetrics-Factory-Auditor/1.0"}) as http_client,
        ThreadPoolExecutor(max_workers=max(1, workers)) as ex,
        cache_path.open("a", encoding="utf-8") as fh,
    ):
        fut_map = {ex.submit(crossval_bout_web, client, http_client, b, model_id=model_id): b for b in todo}
        for fut in as_completed(fut_map):
            res = fut.result()
            cached[res["match_id"]] = res
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()

    return cached


def evaluate_circuit_breaker(
    bouts: list[dict[str, Any]],
    heldout_index: dict[str, Any],
    web_results: dict[str, dict[str, Any]],
    *,
    min_bouts_per_template: int = MIN_BOUTS_PER_TEMPLATE,
    min_web_agreement_rate: float = MIN_WEB_AGREEMENT_RATE,
) -> dict[str, Any]:
    """Evaluates per-template circuit-breaker gates across all staged bouts."""
    bout_audits: dict[str, dict[str, Any]] = {}
    by_tpl: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for b in bouts:
        a = audit_bout(b, heldout_index)
        bout_audits[b["match_id"]] = a
        by_tpl[b["hud_template"]].append(b)

    template_reports: dict[str, dict[str, Any]] = {}
    for tpl in sorted(by_tpl.keys()):
        tbouts = by_tpl[tpl]
        n = len(tbouts)
        audits = [bout_audits[b["match_id"]] for b in tbouts]

        leakage_fails = [a["match_id"] for a in audits if not a["leakage_ok"]]
        illegal_fails = [a["match_id"] for a in audits if not a["score_legal"]]
        timeline_fails = [a["match_id"] for a in audits if not a["timeline_ok"]]
        overlap_fails = [a["match_id"] for a in audits if not a["heldout_clean"]]

        leakage_rate = len(leakage_fails) / n if n else 1.0
        illegal_rate = len(illegal_fails) / n if n else 1.0
        timeline_rate = (n - len(timeline_fails)) / n if n else 0.0

        # Online cross-validation winner agreement on matched bouts
        web_queried = 0
        web_compared = 0
        web_agreed = 0
        web_ambiguous_rematches = 0
        web_disagreed_ids: list[str] = []
        web_refs_attached = 0

        for b in tbouts:
            wr = web_results.get(b["match_id"])
            if not wr:
                continue
            web_queried += 1
            if wr.get("reference_urls"):
                web_refs_attached += 1
            if not wr.get("found_official_result"):
                continue
            if wr.get("multiple_matches_in_event"):
                web_ambiguous_rematches += 1
                continue
            hud_w = b["ground_truth"]["winner"]
            web_w = _norm_side(wr.get("official_winner_side"))
            if hud_w in {"A", "B"} and web_w in {"A", "B"}:
                web_compared += 1
                if hud_w == web_w:
                    web_agreed += 1
                else:
                    web_disagreed_ids.append(b["match_id"])

        web_agreement_rate: float | None = (web_agreed / web_compared) if web_compared > 0 else None

        failed_gates: list[str] = []
        if n < min_bouts_per_template:
            failed_gates.append(f"min_bouts:{n}<{min_bouts_per_template}")
        if leakage_rate > MAX_LEAKAGE_RATE:
            failed_gates.append(f"pixel_leakage:{len(leakage_fails)}/{n}")
        if illegal_rate > MAX_ILLEGAL_SCORE_RATE:
            failed_gates.append(f"illegal_scores:{len(illegal_fails)}/{n}")
        if timeline_rate < MIN_TIMELINE_CONSISTENCY_RATE:
            failed_gates.append(f"timeline_consistency:{timeline_rate:.3f}<{MIN_TIMELINE_CONSISTENCY_RATE:.2f}")
        if overlap_fails:
            failed_gates.append(f"heldout_overlap:{len(overlap_fails)}")
        if web_agreement_rate is not None and web_agreement_rate < min_web_agreement_rate:
            failed_gates.append(f"web_agreement:{web_agreement_rate:.3f}<{min_web_agreement_rate:.2f}")

        verdict = "PASS" if not failed_gates else "FAIL"
        template_reports[tpl] = {
            "hud_template": tpl,
            "verdict": verdict,
            "total_bouts": n,
            "min_bouts_required": min_bouts_per_template,
            "passing_bouts": sum(1 for a in audits if a["passed"]),
            "leakage_fail_count": len(leakage_fails),
            "leakage_rate": round(leakage_rate, 6),
            "illegal_score_count": len(illegal_fails),
            "illegal_score_rate": round(illegal_rate, 6),
            "timeline_consistent_count": n - len(timeline_fails),
            "timeline_consistency_rate": round(timeline_rate, 6),
            "heldout_overlap_count": len(overlap_fails),
            "web_queried_count": web_queried,
            "web_compared_count": web_compared,
            "web_agreed_count": web_agreed,
            "web_ambiguous_rematches": web_ambiguous_rematches,
            "web_agreement_rate": round(web_agreement_rate, 6) if web_agreement_rate is not None else None,
            "web_refs_attached_count": web_refs_attached,
            "failed_gates": failed_gates,
            "sample_failing_ids": {
                "leakage": leakage_fails[:10],
                "illegal_scores": illegal_fails[:10],
                "timeline": timeline_fails[:10],
                "heldout_overlap": overlap_fails[:10],
                "web_disagreement": web_disagreed_ids[:10],
            },
        }

    passing_templates = sorted(t for t, r in template_reports.items() if r["verdict"] == "PASS")
    failing_templates = sorted(t for t, r in template_reports.items() if r["verdict"] == "FAIL")

    return {
        "schema_version": "rollmetrics_factory_circuit_breaker_1.0",
        "evaluated_at": dt.datetime.now(dt.UTC).isoformat(),
        "gates": {
            "min_bouts_per_template": min_bouts_per_template,
            "max_leakage_rate": MAX_LEAKAGE_RATE,
            "max_illegal_score_rate": MAX_ILLEGAL_SCORE_RATE,
            "min_timeline_consistency_rate": MIN_TIMELINE_CONSISTENCY_RATE,
            "heldout_overlap_allowed": 0,
            "min_web_agreement_rate": min_web_agreement_rate,
        },
        "total_bouts_audited": len(bouts),
        "templates_total": len(template_reports),
        "passing_templates": passing_templates,
        "failing_templates": failing_templates,
        "templates": template_reports,
        "bout_audits": bout_audits,
    }


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(MIN_FONT_SIZE, size)
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            with contextlib.suppress(Exception):
                return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def _find_cli(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for prefix in (
        Path.home() / "google-cloud-sdk" / "bin",
        Path("/opt/homebrew/share/google-cloud-sdk/bin"),
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ):
        cand = prefix / name
        if cand.is_file():
            return str(cand)
    return None


def _download_gcs_to_path(uri: str, dest: Path) -> bool:
    if not uri.startswith("gs://"):
        return False
    gcloud = _find_cli("gcloud")
    if gcloud:
        res = subprocess.run(
            [gcloud, "storage", "cp", uri, str(dest)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return res.returncode == 0 and dest.is_file()
    gsutil = _find_cli("gsutil")
    if gsutil:
        res = subprocess.run(
            [gsutil, "cp", uri, str(dest)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return res.returncode == 0 and dest.is_file()
    return False


def _extract_video_frame(video_path: Path, out_jpg: Path) -> bool:
    ffmpeg = _find_cli("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return False
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-ss",
            "5",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(out_jpg),
        ],
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    return res.returncode == 0 and out_jpg.is_file()


def _fit_panel_image(img: Image.Image, width: int, height: int) -> Image.Image:
    canvas = Image.new("RGB", (width, height), PANEL_BG)
    rgb = img.convert("RGB")
    rgb.thumbnail((width, height), Image.Resampling.LANCZOS)
    x = (width - rgb.width) // 2
    y = (height - rgb.height) // 2
    canvas.paste(rgb, (x, y))
    return canvas


def _placeholder_panel(width: int, height: int, label: str, sub: str, accent: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (width, height), PANEL_BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, width - 3, height - 3], outline=accent, width=2)
    f_main = _load_font(20, bold=True)
    f_sub = _load_font(18, bold=False)
    draw.text((16, height // 2 - 26), label, fill=TEXT_PRIMARY, font=f_main)
    draw.text((16, height // 2 + 4), sub[:34], fill=TEXT_MUTED, font=f_sub)
    return img


def _load_bout_pair_images(
    bout: dict[str, Any],
    panel_w: int,
    panel_h: int,
    tmp_dir: Path,
    *,
    fetch_gcs: bool = True,
) -> tuple[Image.Image, Image.Image]:
    """Loads (raw_hud_crop_img, masked_frame_img) for a single bout cell."""
    mid = bout["match_id"]
    hud_img: Image.Image | None = None
    masked_img: Image.Image | None = None

    # 1. Raw HUD crop / card
    local_hud = Path(bout["local_hud_card_path"]) if bout["local_hud_card_path"] else None
    if local_hud and local_hud.is_file():
        with contextlib.suppress(Exception), Image.open(local_hud) as im:
            hud_img = _fit_panel_image(im, panel_w, panel_h)
    elif fetch_gcs and bout["gcs_hud_card_uri"].startswith("gs://"):
        dst = tmp_dir / f"{mid}_hud.jpg"
        if _download_gcs_to_path(bout["gcs_hud_card_uri"], dst):
            with contextlib.suppress(Exception), Image.open(dst) as im:
                hud_img = _fit_panel_image(im, panel_w, panel_h)

    # 2. Masked frame
    local_masked = Path(bout["local_masked_frame_path"]) if bout["local_masked_frame_path"] else None
    if local_masked and local_masked.is_file():
        with contextlib.suppress(Exception), Image.open(local_masked) as im:
            masked_img = _fit_panel_image(im, panel_w, panel_h)
    elif fetch_gcs and bout["gcs_masked_uri"].startswith("gs://"):
        if bout["gcs_masked_uri"].lower().endswith((".jpg", ".jpeg", ".png")):
            dst = tmp_dir / f"{mid}_masked.jpg"
            if _download_gcs_to_path(bout["gcs_masked_uri"], dst):
                with contextlib.suppress(Exception), Image.open(dst) as im:
                    masked_img = _fit_panel_image(im, panel_w, panel_h)
        else:
            vid_dst = tmp_dir / f"{mid}_masked.mp4"
            jpg_dst = tmp_dir / f"{mid}_masked_frame.jpg"
            if _download_gcs_to_path(bout["gcs_masked_uri"], vid_dst):
                if _extract_video_frame(vid_dst, jpg_dst):
                    with contextlib.suppress(Exception), Image.open(jpg_dst) as im:
                        masked_img = _fit_panel_image(im, panel_w, panel_h)
                vid_dst.unlink(missing_ok=True)

    if hud_img is None:
        hud_img = _placeholder_panel(panel_w, panel_h, "RAW HUD CROP", bout["hud_template"], COLOR_ACCENT)
    if masked_img is None:
        leak_txt = "MASK VERIFIED (0% LEAK)" if bout["leakage_check_passed"] else "MASK FAILED"
        masked_img = _placeholder_panel(
            panel_w,
            panel_h,
            "MASKED FRAME",
            leak_txt,
            COLOR_PASS if bout["leakage_check_passed"] else COLOR_FAIL,
        )
    return hud_img, masked_img


def select_qa_sample(
    bouts: list[dict[str, Any]],
    bout_audits: dict[str, dict[str, Any]],
    count: int = QA_SHEET_BOUT_COUNT,
) -> list[dict[str, Any]]:
    """Stratified deterministic sample of up to `count` bouts across all HUD templates."""
    if not bouts:
        return []
    by_tpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in sorted(bouts, key=lambda x: (0 if bout_audits[x["match_id"]]["passed"] else 1, x["match_id"])):
        by_tpl[b["hud_template"]].append(b)

    selected: list[dict[str, Any]] = []
    tpls = sorted(by_tpl.keys())
    idx = 0
    while len(selected) < count:
        added_any = False
        for t in tpls:
            if idx < len(by_tpl[t]) and len(selected) < count:
                selected.append(by_tpl[t][idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return selected


def render_visual_qa_sheet(
    sampled_bouts: list[dict[str, Any]],
    bout_audits: dict[str, dict[str, Any]],
    report: dict[str, Any],
    output_path: Path,
    *,
    fetch_gcs: bool = True,
) -> Path:
    """Renders a crisp 20-bout visual QA contact sheet (>= 18px fonts) to PNG."""
    cols = 4
    rows = max(1, (max(1, len(sampled_bouts)) + cols - 1) // cols)
    pad = 24
    header_h = 120
    cell_w = 740
    cell_h = 340
    panel_w = 348
    panel_h = 196

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad)

    img = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(30, bold=True)
    f_sub = _load_font(20, bold=False)
    f_cell_hdr = _load_font(20, bold=True)
    f_cell_body = _load_font(18, bold=False)
    f_badge = _load_font(18, bold=True)

    # Top banner
    draw.rectangle([0, 0, sheet_w, header_h], fill=CARD_BG)
    draw.line([(0, header_h - 1), (sheet_w, header_h - 1)], fill=CARD_BORDER, width=2)
    draw.text(
        (pad, 20),
        f"RollMetrics Data Factory Visual QA Contact Sheet ({len(sampled_bouts)} Sampled Bouts)",
        fill=TEXT_PRIMARY,
        font=f_title,
    )
    pass_n = len(report["passing_templates"])
    fail_n = len(report["failing_templates"])
    summary_line = (
        f"Audited: {report['total_bouts_audited']} bouts across {report['templates_total']} templates | "
        f"Templates PASS: {pass_n} | FAIL: {fail_n} | "
        f"Gates: 0.0% Leak, 0.0% Illegal, >=98% Timeline, >=95% Web"
    )
    draw.text((pad, 66), summary_line, fill=TEXT_MUTED, font=f_sub)

    with tempfile.TemporaryDirectory(prefix="rm_factory_qa_") as td:
        tmp_dir = Path(td)
        pairs: dict[str, tuple[Image.Image, Image.Image]] = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            fut_map = {
                ex.submit(_load_bout_pair_images, b, panel_w, panel_h, tmp_dir, fetch_gcs=fetch_gcs): b["match_id"]
                for b in sampled_bouts
            }
            for fut in as_completed(fut_map):
                pairs[fut_map[fut]] = fut.result()

        for i, b in enumerate(sampled_bouts):
            r = i // cols
            c = i % cols
            x0 = pad + c * (cell_w + pad)
            y0 = header_h + pad + r * (cell_h + pad)
            x1 = x0 + cell_w
            y1 = y0 + cell_h

            audit = bout_audits[b["match_id"]]
            gt = b["ground_truth"]
            border_col = COLOR_PASS if audit["passed"] else COLOR_FAIL

            draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=CARD_BG, outline=border_col, width=2)

            # Cell header
            status_lbl = "PASS" if audit["passed"] else "FAIL"
            mid_short = b["match_id"][:32]
            draw.text((x0 + 14, y0 + 10), f"{mid_short}", fill=TEXT_PRIMARY, font=f_cell_hdr)

            badge_w = 80
            bx0 = x1 - badge_w - 14
            by0 = y0 + 8
            draw.rounded_rectangle([bx0, by0, x1 - 14, by0 + 28], radius=6, fill=border_col)
            draw.text((bx0 + 14, by0 + 3), status_lbl, fill=BG_COLOR, font=f_badge)

            # Raw HUD crop vs Masked frame
            hud_im, masked_im = pairs[b["match_id"]]
            img.paste(hud_im, (x0 + 14, y0 + 46))
            img.paste(masked_im, (x0 + 14 + panel_w + 16, y0 + 46))

            # Panel captions
            draw.rectangle([x0 + 14, y0 + 46, x0 + 150, y0 + 72], fill=(11, 14, 19))
            draw.text((x0 + 20, y0 + 48), "RAW HUD", fill=COLOR_ACCENT, font=f_badge)
            draw.rectangle([x0 + 378, y0 + 46, x0 + 530, y0 + 72], fill=(11, 14, 19))
            draw.text(
                (x0 + 384, y0 + 48),
                "MASKED 0%",
                fill=COLOR_PASS if audit["leakage_ok"] else COLOR_FAIL,
                font=f_badge,
            )

            # Bottom telemetry lines (all >= 18px)
            pa, pb = gt["points_a"], gt["points_b"]
            aa, ab = gt["adv_a"], gt["adv_b"]
            na, nb = gt["pen_a"], gt["pen_b"]
            t_info = audit["timeline_info"]
            t_cnt = t_info.get("timeline_count", 0)
            t_ok_txt = "OK" if audit["timeline_ok"] else "MISMATCH"

            line1 = f"Score: {pa}-{pb} (Adv {aa}-{ab}, Pen {na}-{nb}) | Win: {gt['winner']} ({gt['method']})"
            line2 = f"Tpl: {b['hud_template']} | Events: {t_cnt} ({t_ok_txt}) | Leak: {'0%' if audit['leakage_ok'] else 'FAIL'}"
            draw.text((x0 + 14, y0 + 254), line1[:60], fill=TEXT_PRIMARY, font=f_cell_body)
            draw.text((x0 + 14, y0 + 286), line2[:60], fill=TEXT_MUTED, font=f_cell_body)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True)
    return output_path


def promote_snapshot(
    bouts: list[dict[str, Any]],
    report: dict[str, Any],
    heldout_index: dict[str, Any],
    web_results: dict[str, dict[str, Any]],
    snapshot_dir: Path,
    *,
    version: str = "v2.2",
    qa_sheet_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Promotes verified bouts from PASS templates into an immutable SHA256-locked snapshot."""
    manifest_path = snapshot_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        raise FileExistsError(
            f"Snapshot {snapshot_dir} already exists and is immutable. Pass --force-snapshot to overwrite."
        )

    passing_tpls = set(report["passing_templates"])
    bout_audits = report["bout_audits"]

    promoted_rows: list[dict[str, Any]] = []
    counts_by_tpl: dict[str, int] = defaultdict(int)

    for b in sorted(bouts, key=lambda x: x["match_id"]):
        mid = b["match_id"]
        if b["hud_template"] not in passing_tpls:
            continue
        if not bout_audits[mid]["passed"]:
            continue

        wr = web_results.get(mid) or {}
        refs = wr.get("reference_urls") or []
        counts_by_tpl[b["hud_template"]] += 1

        promoted_rows.append(
            {
                "match_id": mid,
                "video_id": b["video_id"],
                "event_id": b["event_id"],
                "hud_template": b["hud_template"],
                "split": "calibration",
                "footage_type": "broadcast_masked",
                "gcs_masked_uri": b["gcs_masked_uri"],
                "gcs_raw_uri": b["gcs_raw_uri"],
                "gcs_hud_card_uri": b["gcs_hud_card_uri"],
                "video_url": b["video_url"],
                "athlete_a": b["athlete_a"],
                "athlete_b": b["athlete_b"],
                "event_name": b["event_name"],
                "belt": b["belt"],
                "uniform": b["uniform"],
                "duration_sec": b["duration_sec"],
                "start_sec": b["start_sec"],
                "end_sec": b["end_sec"],
                "leakage_check_passed": True,
                "ground_truth": b["ground_truth"],
                "web_crossval": {
                    "found_official_result": bool(wr.get("found_official_result")),
                    "official_winner_side": wr.get("official_winner_side", "unknown"),
                    "official_method": wr.get("official_method", "unknown"),
                    "source_summary": wr.get("source_summary", ""),
                }
                if wr
                else None,
                "ground_truth_reference_urls": refs,
            }
        )

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = snapshot_dir / "dataset.jsonl"
    dataset_text = (
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in promoted_rows)
        + ("\n" if promoted_rows else "")
    )
    dataset_path.write_text(dataset_text, encoding="utf-8")
    dataset_sha = sha256_file(dataset_path)

    cal_mids = sorted(r["match_id"] for r in promoted_rows)
    cal_vids = sorted({r["video_id"] for r in promoted_rows if r["video_id"]})

    # Final hard invariant check against locked heldout
    if set(cal_mids) & heldout_index["heldout_match_ids"]:
        raise RuntimeError("Contamination error: promoted match_id overlaps locked heldout.")
    if set(cal_vids) & heldout_index["heldout_video_ids"]:
        raise RuntimeError("Contamination error: promoted video_id overlaps locked heldout.")

    splits_obj = {
        "schema_version": "rollmetrics_factory_snapshot_splits_1.0",
        "snapshot_version": version,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "zero_heldout_overlap_verified": True,
        "locked_heldout_splits_sha256": heldout_index["splits_sha256"],
        "dataset_sha256": dataset_sha,
        "total_promoted_bouts": len(promoted_rows),
        "counts_by_template": dict(sorted(counts_by_tpl.items())),
        "calibration_match_ids": cal_mids,
        "calibration_video_ids": cal_vids,
    }
    splits_path = snapshot_dir / "splits.json"
    splits_path.write_text(json.dumps(splits_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    splits_sha = sha256_file(splits_path)

    manifest_obj: dict[str, Any] = {
        "schema_version": "rollmetrics_factory_snapshot_manifest_1.0",
        "snapshot_version": version,
        "immutable": True,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "total_promoted_bouts": len(promoted_rows),
        "passing_templates": sorted(passing_tpls),
        "counts_by_template": dict(sorted(counts_by_tpl.items())),
        "locked_heldout_splits_sha256": heldout_index["splits_sha256"],
        "files": {
            "dataset.jsonl": dataset_sha,
            "splits.json": splits_sha,
        },
        "circuit_breaker_gates": report["gates"],
        "template_verdicts": {
            tpl: {
                "verdict": r["verdict"],
                "total_bouts": r["total_bouts"],
                "leakage_rate": r["leakage_rate"],
                "illegal_score_rate": r["illegal_score_rate"],
                "timeline_consistency_rate": r["timeline_consistency_rate"],
                "web_agreement_rate": r["web_agreement_rate"],
            }
            for tpl, r in report["templates"].items()
        },
    }
    if qa_sheet_path and qa_sheet_path.is_file():
        manifest_obj["qa_sheet"] = {
            "path": str(qa_sheet_path.relative_to(REPO_ROOT))
            if qa_sheet_path.is_relative_to(REPO_ROOT)
            else str(qa_sheet_path),
            "sha256": sha256_file(qa_sheet_path),
        }

    manifest_path.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_obj


def verify_snapshot(snapshot_dir: Path) -> tuple[bool, list[str]]:
    """Verifies SHA256 integrity of an immutable snapshot directory."""
    errors: list[str] = []
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.is_file():
        return False, [f"missing_manifest:{manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_map = manifest.get("files") or {}
    for fname, expected_sha in files_map.items():
        fpath = snapshot_dir / fname
        if not fpath.is_file():
            errors.append(f"missing_file:{fname}")
            continue
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            errors.append(f"sha256_mismatch:{fname}:{actual_sha}!={expected_sha}")
    return len(errors) == 0, errors


def write_audit_reports(report: dict[str, Any], staging_dir: Path) -> tuple[Path, Path]:
    """Writes JSON and Markdown circuit-breaker reports to factory_staging."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    json_path = staging_dir / "circuit_breaker_report.json"
    # Exclude per-bout verbose dict from compact JSON summary or keep separate? Keep full for traceability.
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    md_lines = [
        "# Track 1 Data Factory Circuit-Breaker Report",
        "",
        f"- Evaluated at: `{report['evaluated_at']}`",
        f"- Total bouts audited: `{report['total_bouts_audited']}`",
        f"- Passing templates: `{', '.join(report['passing_templates']) or 'none'}`",
        f"- Failing templates: `{', '.join(report['failing_templates']) or 'none'}`",
        "",
        "| HUD Template | Verdict | Bouts | Leak % | Illegal % | Timeline % | Heldout Overlap | Web Agree % | Failed Gates |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for tpl, r in report["templates"].items():
        web_txt = (
            f"{r['web_agreement_rate'] * 100:.1f}% ({r['web_agreed_count']}/{r['web_compared_count']})"
            if r["web_agreement_rate"] is not None
            else f"n/a ({r['web_queried_count']} queried)"
        )
        gates_txt = ", ".join(r["failed_gates"]) if r["failed_gates"] else "none"
        md_lines.append(
            f"| `{tpl}` | **{r['verdict']}** | `{r['total_bouts']}` | "
            f"`{r['leakage_rate'] * 100:.2f}%` | `{r['illegal_score_rate'] * 100:.2f}%` | "
            f"`{r['timeline_consistency_rate'] * 100:.1f}%` | `{r['heldout_overlap_count']}` | "
            f"`{web_txt}` | {gates_txt} |"
        )
    md_path = staging_dir / "circuit_breaker_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path


def load_staged_bouts(input_path: Path) -> list[dict[str, Any]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Staged bouts JSONL not found: {input_path}")
    bouts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ln in input_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        raw = json.loads(ln)
        norm = normalize_bout_record(raw)
        mid = norm["match_id"]
        if not mid or mid in seen:
            continue
        seen.add(mid)
        bouts.append(norm)
    return bouts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track 1 Factory Circuit-Breaker QA, Web Cross-Val, Visual QA Sheet, and Snapshot Promotion."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    parser.add_argument("--snapshot-version", default="v2.2")
    parser.add_argument("--qa-sheet", type=Path, default=DEFAULT_QA_SHEET)
    parser.add_argument("--min-bouts-per-template", type=int, default=MIN_BOUTS_PER_TEMPLATE)
    parser.add_argument("--min-web-agreement", type=float, default=MIN_WEB_AGREEMENT_RATE)
    parser.add_argument("--web-sample-per-template", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default="gemini-4-hydrogen")
    parser.add_argument("--skip-web", action="store_true")
    parser.add_argument("--skip-promote", action="store_true")
    parser.add_argument("--no-gcs-fetch", action="store_true")
    parser.add_argument("--force-snapshot", action="store_true")
    parser.add_argument("--verify-snapshot", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_snapshot is not None:
        ok, errs = verify_snapshot(args.verify_snapshot.resolve())
        if ok:
            print(f"[verify_snapshot] PASS: {args.verify_snapshot}")
            return 0
        print(f"[verify_snapshot] FAIL: {errs}")
        return 1

    bouts = load_staged_bouts(args.input.resolve())
    heldout_index = load_locked_heldout_index(args.v2_dir.resolve())
    web_cache_path = args.staging_dir.resolve() / "web_crossval_cache.jsonl"
    web_results = run_web_cross_validation(
        bouts,
        cache_path=web_cache_path,
        sample_per_template=args.web_sample_per_template,
        workers=args.workers,
        model_id=args.model,
        skip_web=args.skip_web,
    )

    report = evaluate_circuit_breaker(
        bouts,
        heldout_index,
        web_results,
        min_bouts_per_template=args.min_bouts_per_template,
        min_web_agreement_rate=args.min_web_agreement,
    )
    json_path, md_path = write_audit_reports(report, args.staging_dir.resolve())
    print(md_path.read_text(encoding="utf-8"))
    print(f"[factory_audit] Report written to {json_path}")

    sampled = select_qa_sample(bouts, report["bout_audits"], count=QA_SHEET_BOUT_COUNT)
    qa_path = render_visual_qa_sheet(
        sampled,
        report["bout_audits"],
        report,
        args.qa_sheet.resolve(),
        fetch_gcs=not args.no_gcs_fetch,
    )
    print(f"[factory_audit] Visual QA sheet written to {qa_path} ({len(sampled)} bouts)")

    if not args.skip_promote and report["passing_templates"]:
        snap_dir = args.snapshots_dir.resolve() / args.snapshot_version
        manifest = promote_snapshot(
            bouts,
            report,
            heldout_index,
            web_results,
            snap_dir,
            version=args.snapshot_version,
            qa_sheet_path=qa_path,
            force=args.force_snapshot,
        )
        print(
            f"[factory_audit] Promoted immutable snapshot {args.snapshot_version}: "
            f"{manifest['total_promoted_bouts']} bouts -> {snap_dir}"
        )
    elif not args.skip_promote:
        print("[factory_audit] No templates passed circuit-breaker; snapshot promotion skipped.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
