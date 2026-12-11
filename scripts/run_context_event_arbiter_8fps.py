#!/usr/bin/env python3
"""Wave 3b: Context-Aware Single-Event 8fps Composite Referee-Zoom Adjudicator.

Strictly on Cal v2.4 (216) inside train_cal (ZERO Dec10_Data_Pin heldout access):
1. Clusters all cached multi-voter candidate events (`|dt| <= 6.0s`) via
   `rollmetrics.video.event_meta_combiner`.
2. Strictly causally selects and ranks disputed event clusters:
   - Type A (Keep/Drop + Anti-Duplicate): VLM voter splits, VLM vs CV splits,
     same-side candidate events within 15s of a prior score (re-signal risk),
     or multi-voter rescue candidates outside the current stack.
   - Type B (Exact Finger Value Dispute): confirmed events where voters disagree
     on +2 vs +3 vs +4 fingers.
3. Renders a tight 8-second ([t-4.0s, t+4.0s]) 8fps (64-frame) 1280x512 Composite
   Split-Screen Referee-Zoom clip (Left: 512x512 2.5x EMA referee zoom; Right:
   768x512 full masked mat; audio stripped `-an`; strictly masked_v2.mp4).
4. Adjudicates each single disputed event with `gemini-4-neon`
   (`processing={"fps": 8.0, "content_layers": ["frames"]}`, `resolution="medium"`,
   `thinking_level="medium"`, `max_output_tokens=4096`) using a context-aware
   anti-duplicate + exact finger count prompt showing surrounding match events.
5. Enforces hard $7.50 pricing.py cap (automatically throttling to concurrency=1
   at $6.50), deletes all temp MP4s and Gemini Files in `finally:`, caches every
   verdict atomically under `benchmarks/scoreboard_v2/overnight_sub030_goal/cache/event_arbiter_8fps/`,
   and evaluates strictly nested 12-Fold LOVO and 4-Fold LOFO impact on top of
   M1-Direct (0.4583) and Wave 2a (0.4398).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_v71_adaptive_var import _build_backbone_context, _load_json_dir
from eval_wave2_meta_combiner import (
    DEFAULT_CHUNKED_DIR,
    DEFAULT_D1_V1_DIR,
    DEFAULT_D1_V2_DIR,
    DEFAULT_DATASET,
    DEFAULT_DUAL_DIR,
    DEFAULT_FMRZ3_DIR,
    DEFAULT_FX_V5,
    DEFAULT_HF5_DIR,
    DEFAULT_NEON_DIR,
    DEFAULT_STATES,
    DEFAULT_T3_EXP_DIR,
    DEFAULT_T3_ORIG_DIR,
    DEFAULT_V5_SHARDS,
    DEFAULT_V7_OOF,
    DEFAULT_V8_OOF,
    DEFAULT_V71_DIR,
    DEFAULT_WMRZ2_DIR,
    DEFAULT_ZOOM8_DIR,
    _align_events_to_pts,
    _build_bundles,
    _evaluate_predictions,
    _load_oof_map,
    _load_ref_vis_series,
)
from rollmetrics.config import get_settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import (
    extract_interaction_text,
    extract_interaction_usage,
)
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    VALID_POINT_VALUES,
    BudgetExceededError,
    CVMatchEvidence,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    compute_match_score_metrics,
    download_masked_gcs_video,
    format_mmss,
    load_clean_v24_calibration_records,
    load_fx2_referee_boxes,
    render_composite_refzoom_reel_5fps,
    sum_event_points,
)
from rollmetrics.video.event_meta_combiner import (
    EventCluster,
    MatchVoterBundle,
)
from run_dispute_arbitration_v8 import (
    ReservedPricingBudgetGuard,
    assert_strict_cal_masked,
)
from run_fullmatch_refzoom_var import _build_v71_base_stack
from run_wholematch_refzoom_var import fuse_wholematch_refzoom_with_stack

logger = logging.getLogger(__name__)

OUT_ROOT = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal"
ARBITER_CACHE = OUT_ROOT / "cache/event_arbiter_8fps"
EVAL_PREFIX = OUT_ROOT / "wave3b_event_arbiter_eval"

VLM_VOTERS: tuple[str, ...] = ("mode_b", "carbon", "wmrz2", "fmrz3", "v71", "cvar2")
CV_VOTERS: tuple[str, ...] = ("v5", "v7", "v8")

SINGLE_EVENT_ARBITER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": [
                "score_new",
                "duplicate_resignal",
                "advantage_only",
                "penalty_only",
                "reset_or_non_scoring",
                "no_gesture_visible",
            ],
        },
        "points": {"type": "integer", "enum": [0, 2, 3, 4]},
        "exact_fingers_seen": {
            "type": "string",
            "enum": ["0", "1", "2", "3", "4", "unclear"],
        },
        "grappling_action": {
            "type": "string",
            "enum": [
                "takedown",
                "sweep",
                "knee_on_belly",
                "guard_pass",
                "mount",
                "back_control",
                "none",
            ],
        },
        "ref_arm": {"type": "string", "enum": ["left", "right", "none"]},
        "confidence": {"type": "number"},
        "evidence": {"type": "string"},
    },
    "required": [
        "verdict",
        "points",
        "exact_fingers_seen",
        "grappling_action",
        "ref_arm",
        "confidence",
        "evidence",
    ],
}


def _make_client() -> genai.Client:
    cfg = get_settings()
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in settings/environment.")
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))


def make_cluster_key(match_id: str, cl: EventCluster) -> str:
    t10 = round(float(cl.timestamp_sec) * 10.0)
    return f"{match_id}__c{int(cl.cluster_id):02d}_{cl.athlete}_{t10:05d}"


# ---------------------------------------------------------------------------
# Strictly Causal Disputed Cluster Selection & Context Builder
# ---------------------------------------------------------------------------


def select_disputed_clusters_causal(
    bundles: list[MatchVoterBundle],
) -> list[dict[str, Any]]:
    """Strictly causally selects & ranks Type A (Keep/Drop + Anti-Dup) and Type B (Value) clusters."""
    cands: list[dict[str, Any]] = []

    for b in bundles:
        by_ath: dict[str, list[EventCluster]] = defaultdict(list)
        for cl in b.clusters:
            by_ath[cl.athlete].append(cl)

        all_tots = [
            sum(p)
            for k, p in b.match_points_by_voter.items()
            if k in (*VLM_VOTERS, *CV_VOTERS)
        ]
        match_spread = (max(all_tots) - min(all_tots)) if all_tots else 0

        # Build concise match timeline context for every cluster in this match
        timeline_summary: list[dict[str, Any]] = []
        for c_other in b.clusters:
            v_summary = {
                vn: int(c_other.voters[vn].points)
                for vn in (*VLM_VOTERS, *CV_VOTERS)
                if vn in c_other.voters
            }
            if not v_summary:
                continue
            timeline_summary.append(
                {
                    "cluster_id": int(c_other.cluster_id),
                    "timestamp_sec": round(float(c_other.timestamp_sec), 1),
                    "athlete": c_other.athlete,
                    "pred_points": int(c_other.pred_points),
                    "in_m1": "m1" in c_other.voters,
                    "in_wmrz2": "wmrz2" in c_other.voters,
                    "voters": v_summary,
                }
            )

        for cl in b.clusters:
            raw_vlm = [v for v in VLM_VOTERS if v in b.available_voters]
            vlm_yes = [v for v in raw_vlm if v in cl.voters]
            vlm_no = [v for v in raw_vlm if v not in cl.voters]
            cv_yes = [v for v in CV_VOTERS if v in cl.voters]

            vlm_pts = {int(cl.voters[v].points) for v in VLM_VOTERS if v in cl.voters}
            raw_pts = {
                int(cl.voters[v].points)
                for v in (*VLM_VOTERS, *CV_VOTERS)
                if v in cl.voters
            }
            in_m1 = "m1" in cl.voters
            in_wm = "wmrz2" in cl.voters
            in_active = in_m1 or in_wm

            near_prior = [
                other
                for other in by_ath[cl.athlete]
                if other.cluster_id != cl.cluster_id
                and 0.0 < (cl.timestamp_sec - other.timestamp_sec) <= 15.0
                and ("m1" in other.voters or "mode_b" in other.voters or "wmrz2" in other.voters)
            ]
            has_near_prior = bool(near_prior)
            d1_pnz = (
                float(cl.d1_v2.get("p_non_zero", 0.5))
                if cl.d1_v2 is not None
                else None
            )
            d1_low = d1_pnz is not None and d1_pnz < 0.68
            d1_uncertain = d1_pnz is not None and (0.25 < d1_pnz < 0.78)

            kd_vlm_split = bool(vlm_yes) and bool(vlm_no)
            val_vlm_split = len(vlm_pts) >= 2 and in_active
            val_any_split = len(raw_pts) >= 2 and in_active

            kind: str | None = None
            prio = 0.0

            if in_active and (
                kd_vlm_split
                or (bool(vlm_yes) and len(cv_yes) == 0)
                or (has_near_prior and (kd_vlm_split or len(cv_yes) <= 1 or match_spread >= 4))
            ):
                kind = "type_a_fp_risk"
                prio = 10.5
                if kd_vlm_split:
                    prio += 3.0 * min(len(vlm_no), 3) / max(1, len(raw_vlm))
                if len(cv_yes) == 0:
                    prio += 2.6
                elif len(cv_yes) == 1:
                    prio += 1.0
                if has_near_prior:
                    prio += 2.2
                if d1_low:
                    prio += 1.8
                elif d1_uncertain:
                    prio += 0.8
                if match_spread >= 4:
                    prio += 1.6
                if val_vlm_split:
                    prio += 1.2
                if cl.zoom8 is None:
                    prio += 1.5
            elif val_vlm_split:
                kind = "type_b_vlm_value_split"
                prio = 11.2
                if len(raw_pts) >= 3:
                    prio += 1.2
                if match_spread >= 2:
                    prio += 1.0
                if cl.zoom8 is None:
                    prio += 1.2
            elif (not in_active) and (
                len(vlm_yes) >= 2
                or (len(vlm_yes) >= 1 and len(cv_yes) >= 2)
                or len(cv_yes) == 3
            ):
                kind = "type_a_fn_rescue"
                prio = 9.8
                prio += 1.2 * len(vlm_yes) + 0.8 * len(cv_yes)
                if "wmrz2" in vlm_yes or "fmrz3" in vlm_yes or "v71" in vlm_yes:
                    prio += 1.5
                if cl.zoom8 is None:
                    prio += 1.2
            elif val_any_split:
                kind = "type_b_cv_vlm_value_split"
                prio = 9.4
                if len(raw_pts) >= 3:
                    prio += 1.0
                if cl.zoom8 is None:
                    prio += 1.2
            elif in_active and has_near_prior and match_spread >= 2:
                kind = "type_a_dup_check"
                prio = 9.2
                if d1_low:
                    prio += 1.5
                if cl.zoom8 is None:
                    prio += 1.0

            if kind is None:
                continue

            ckey = make_cluster_key(b.match_id, cl)
            voter_pts_map = {
                vn: int(cl.voters[vn].points)
                for vn in (*VLM_VOTERS, *CV_VOTERS, "m1", "base_v71")
                if vn in cl.voters
            }
            cands.append(
                {
                    "cluster_key": ckey,
                    "match_id": b.match_id,
                    "cluster_id": int(cl.cluster_id),
                    "timestamp_sec": round(float(cl.timestamp_sec), 2),
                    "duration_sec": round(float(b.duration_sec), 2),
                    "athlete": cl.athlete,
                    "ref_arm_expected": "right" if cl.athlete == "A" else "left",
                    "pred_points": int(cl.pred_points),
                    "dispute_kind": kind,
                    "priority": round(prio, 4),
                    "in_m1": in_m1,
                    "in_wmrz2": in_wm,
                    "vlm_yes": vlm_yes,
                    "vlm_no": vlm_no,
                    "cv_yes": cv_yes,
                    "voter_points": voter_pts_map,
                    "has_near_prior_15s": has_near_prior,
                    "match_spread": int(match_spread),
                    "d1_v2_p_non_zero": d1_pnz,
                    "had_track2_zoom8": cl.zoom8 is not None,
                    "timeline_context": timeline_summary,
                }
            )

    cands.sort(key=lambda x: (-float(x["priority"]), x["match_id"], float(x["timestamp_sec"])))
    return cands


def build_context_single_event_prompt(
    cv_ev: CVMatchEvidence,
    cand: dict[str, Any],
    identity_header: dict[str, str],
    t0: float,
    t1: float,
) -> str:
    """Context-aware anti-duplicate + exact finger count prompt for one 8s 8fps clip."""
    a_attire = identity_header.get("athlete_a_attire") or "Athlete A (referee right arm / wristband side)"
    b_attire = identity_header.get("athlete_b_attire") or "Athlete B (referee left arm / bare wrist side)"
    wb_arm = identity_header.get("wristband_arm") or "right"
    ts = float(cand["timestamp_sec"])
    ath = str(cand["athlete"])
    exp_arm = str(cand["ref_arm_expected"])

    nearby_lines: list[str] = []
    for item in cand.get("timeline_context") or []:
        cid = int(item["cluster_id"])
        ots = float(item["timestamp_sec"])
        oath = str(item["athlete"])
        opts = int(item["pred_points"])
        dt = ots - ts
        if cid == int(cand["cluster_id"]):
            tag = "<<< TARGET UNDER ADJUDICATION"
        elif abs(dt) <= 45.0:
            tag = f"(dt={dt:+.1f}s)"
        else:
            tag = "(earlier/later in bout)"
        v_s = ", ".join(f"{k}=+{v}" for k, v in sorted((item.get("voters") or {}).items()))
        nearby_lines.append(
            f"  * t={ots:5.1f}s ({format_mmss(ots)}) Ath {oath} ~+{opts} [{v_s}] {tag}"
        )
    if not nearby_lines:
        nearby_lines.append("  * No other candidate events detected in this bout.")

    return (
        f"You are the Chief IBJJF Black-Belt Video Assistant Referee (VAR) adjudicating ONE specific "
        f"candidate moment at match time t={ts:.1f}s ({format_mmss(ts)}) shown from {t0:.1f}s to {t1:.1f}s "
        f"at 8 fps (125ms frame spacing, 64 frames) in a masked {cv_ev.uniform} BJJ match "
        f"(full bout duration {cv_ev.duration_sec:.1f}s).\n\n"
        "SPLIT-SCREEN VIDEO LAYOUT:\n"
        "- LEFT PANEL (512x512): 2.5x zoomed tracking view centered on the foreground referee's upper body and hands.\n"
        "- RIGHT PANEL (768x512): Full masked mat showing both athletes' grappling positions and 3.0s stabilizations.\n"
        "- Top-left yellow banner `W0 t=XXX.Xs` shows exact GLOBAL match seconds.\n\n"
        "LOCKED ATHLETE IDENTITY:\n"
        f"- Athlete A: {a_attire}\n"
        f"- Athlete B: {b_attire}\n"
        f"- Referee arm mapping: Athlete A = foreground referee's ANATOMICAL RIGHT ARM (wristband arm: {wb_arm}); "
        "Athlete B = foreground referee's ANATOMICAL LEFT ARM (bare wrist).\n"
        f"- Candidate under review: Athlete {ath} (expected referee {exp_arm.upper()} arm) near t={ts:.1f}s.\n\n"
        "CONTEXT OF OTHER CANDIDATE EVENTS IN THIS MATCH (USE TO DETECT DUPLICATE RE-SIGNALS):\n"
        + "\n".join(nearby_lines[:18])
        + "\n\nSTRICT ADJUDICATION INSTRUCTIONS:\n"
        "1. Inspect the LEFT zoomed referee panel frame-by-frame at 125ms resolution AND cross-check the RIGHT mat panel.\n"
        "2. Determine `verdict`:\n"
        "   - `score_new`: foreground center referee clearly raises ONE arm ABOVE shoulder height with 2, 3, or 4 "
        "distinct separated fingers held steady for a BRAND-NEW 3.0s stabilized IBJJF scoring transition.\n"
        "   - `duplicate_resignal`: referee is merely repeating/re-showing a prior call from the last 15-25s toward "
        "the scoring table without a brand-new 3.0s positional transition, OR holding the same score continuously.\n"
        "   - `advantage_only`: arm extended horizontally out to the side at shoulder height (open palm or thumb, 0 pts).\n"
        "   - `penalty_only`: closed fist or pointing at an athlete for a 1st/2nd penalty (0 pts).\n"
        "   - `reset_or_non_scoring`: out-of-bounds center reset push (flat open palm), boundary/gi fix pointing down/out, "
        "Parou stop (crossed/downward palms), horizontal waving hand cancelling points, or winner hand-raise.\n"
        "   - `no_gesture_visible`: no foreground center referee scoring gesture visible (or only a background-mat referee).\n"
        "3. `points` MUST be `0` unless `verdict == \"score_new\"`! If `verdict == \"score_new\"`, set `points` to 2, 3, or 4.\n"
        "4. `exact_fingers_seen`: count the EXACT separated fingers visible on the raised hand (`2` = V-sign takedown/sweep/knee_on_belly, "
        "`3` = three fingers guard_pass, `4` = four fingers thumb tucked mount/back_control; `0`/`1`/`unclear` if non-scoring or unclear).\n"
        "   Be EXTRA careful distinguishing 2 vs 3 vs 4 fingers: verify BOTH finger count on the LEFT panel AND the actual "
        "grappling position on the RIGHT panel!\n"
        "5. `ref_arm`: foreground referee's ANATOMICAL arm raised (`right` = Athlete A, `left` = Athlete B, `none` if no score).\n"
        "6. Do NOT blindly follow any detector vote listed in the context above; judge strictly from the 8fps video evidence.\n\n"
        "Return strict JSON matching the schema."
    )


def _adjudicate_one_cluster(
    client: Any,
    src_mp4: Path,
    safe_uri: str,
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    ref_tracks: Any,
    cand: dict[str, Any],
    *,
    cache_dir: Path,
    budget_guard: ReservedPricingBudgetGuard,
    model: str = "gemini-4-neon",
    fps: int = 8,
    media_resolution: str = "medium",
    thinking_level: str = "medium",
    max_output_tokens: int = 8192,
) -> dict[str, Any]:
    """Renders 8s 8fps 1280x512 composite clip for one cluster, calls Neon, cleans up in finally."""
    ckey = str(cand["cluster_key"])
    mid = str(cand["match_id"])
    cache_path = cache_dir / f"{ckey}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    res_amt = budget_guard.reserve(0.055)
    recorded = False
    t_start = time.perf_counter()

    dur = float(cand["duration_sec"])
    ts = float(cand["timestamp_sec"])
    t0 = max(0.0, round(ts - 4.0, 2))
    t1 = min(dur, round(max(t0 + 3.0, ts + 4.0), 2))
    windows = [{"t0": t0, "t1": t1}]

    try:
        with tempfile.TemporaryDirectory(prefix=f"rm_w3b_{ckey[:14]}_") as tmp_str:
            reel_mp4 = Path(tmp_str) / "event_8fps_noaudio.mp4"
            up_name = ""
            try:
                reel_meta = render_composite_refzoom_reel_5fps(
                    src_mp4,
                    reel_mp4,
                    windows,
                    ref_tracks,
                    fps=fps,
                    left_size=512,
                    right_width=768,
                )
                prompt = build_context_single_event_prompt(
                    cv_ev, cand, identity_header, t0, t1
                )

                t_api0 = time.perf_counter()
                uploaded = _upload_wait_active(client, reel_mp4)
                up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
                up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

                kwargs: dict[str, Any] = {
                    "model": model,
                    "input": [
                        {
                            "type": "video",
                            "uri": up_uri,
                            "mime_type": "video/mp4",
                            "processing": {"fps": float(fps), "content_layers": ["frames"]},
                            "resolution": media_resolution,
                        },
                        {"type": "text", "text": prompt},
                    ],
                    "generation_config": {
                        "temperature": 0.1,
                        "thinking_level": thinking_level,
                        "max_output_tokens": int(max_output_tokens),
                    },
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": SINGLE_EVENT_ARBITER_SCHEMA,
                    },
                    "background": True,
                }

                inter = _call_with_retries(lambda: client.interactions.create(**kwargs))
                st = str(_interaction_field(inter, "status") or "").strip().lower()
                cur_id = str(_interaction_field(inter, "id") or "").strip()
                dl = time.monotonic() + 480.0
                while st and st != "completed" and cur_id:
                    if st in _TERMINAL_POLL_STATUSES:
                        raise RuntimeError(f"Wave3b interaction {cur_id} terminated status={st}")
                    if time.monotonic() >= dl:
                        raise TimeoutError(f"Wave3b interaction {cur_id} timed out")
                    time.sleep(2.5)
                    inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
                    st = str(_interaction_field(inter, "status") or "").strip().lower()

                api_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
                raw_text = extract_interaction_text(inter)
                parsed = parse_json_lenient(raw_text)
                in_tok, out_tok, th_tok = extract_interaction_usage(inter)
                costs = budget_guard.record_model(
                    model,
                    in_tok,
                    out_tok,
                    th_tok,
                    service_tier="standard",
                    reserved_usd=res_amt,
                )
                recorded = True

                verdict = str(parsed.get("verdict") or "no_gesture_visible").strip()
                raw_pts = int(parsed.get("points", 0) or 0)
                points = raw_pts if (verdict == "score_new" and raw_pts in VALID_POINT_VALUES) else 0
                if verdict == "score_new" and points == 0:
                    verdict = "no_gesture_visible"
                ref_arm = str(parsed.get("ref_arm") or "none").strip().lower()
                arb_ath = "A" if ref_arm == "right" else ("B" if ref_arm == "left" else "none")

                result = {
                    "cluster_key": ckey,
                    "match_id": mid,
                    "cluster_id": int(cand["cluster_id"]),
                    "timestamp_sec": ts,
                    "t0": t0,
                    "t1": t1,
                    "athlete_expected": str(cand["athlete"]),
                    "dispute_kind": str(cand["dispute_kind"]),
                    "priority": float(cand["priority"]),
                    "pred_points_before": int(cand["pred_points"]),
                    "voter_points": dict(cand["voter_points"]),
                    "gcs_masked_uri": safe_uri,
                    "model": model,
                    "fps": int(fps),
                    "media_resolution": media_resolution,
                    "thinking_level": thinking_level,
                    "max_output_tokens": int(max_output_tokens),
                    "reel_meta": reel_meta,
                    "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "api_latency_ms": api_ms,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thought_tokens": th_tok,
                    "estimated_cost_usd": costs["estimated_cost_usd"],
                    "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
                    "verdict": verdict,
                    "points": points,
                    "exact_fingers_seen": str(parsed.get("exact_fingers_seen") or "unclear"),
                    "grappling_action": str(parsed.get("grappling_action") or "none"),
                    "ref_arm": ref_arm,
                    "athlete_verdict": arb_ath,
                    "confidence": round(float(parsed.get("confidence", 0.5) or 0.5), 4),
                    "evidence": str(parsed.get("evidence") or "")[:400],
                    "from_cache": False,
                }
                _atomic_write_json(cache_path, result)
                return result
            finally:
                if up_name:
                    with contextlib.suppress(Exception):
                        client.files.delete(name=up_name)
                with contextlib.suppress(OSError):
                    reel_mp4.unlink(missing_ok=True)
    finally:
        if not recorded:
            budget_guard.release(res_amt)


def run_wave3b_batch(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ranked_cands: list[dict[str, Any]],
    *,
    fx_dir: Path = DEFAULT_FX_V5,
    cache_dir: Path = ARBITER_CACHE,
    max_budget_usd: float = 7.50,
    throttle_at_usd: float = 6.50,
    concurrency: int = 4,
    max_output_tokens: int = 8192,
    limit: int | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Adjudicates ranked disputed clusters, downloading each match once and throttling at $6.50."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = _load_json_dir(cache_dir, "cluster_key")
    prior_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in existing.values())
    prior_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in existing.values())
    guard = ReservedPricingBudgetGuard(
        max_budget_usd=max_budget_usd,
        initial_spent_tbl=prior_tbl,
        initial_spent_cons=prior_cons,
    )
    guard.call_count = len(existing)

    rec_by_id = {str(r["match_id"]): r for r in records}
    selected = ranked_cands[:limit] if limit else ranked_cands
    pending = [c for c in selected if c["cluster_key"] not in existing]
    logger.info(
        "Wave 3b Event Arbiter: %d cached, %d pending / %d selected | prior_tbl=$%.4f / cap=$%.2f (throttle@$%.2f)",
        len(existing),
        len(pending),
        len(selected),
        prior_tbl,
        max_budget_usd,
        throttle_at_usd,
    )
    if not pending:
        return existing, guard.snapshot()

    # Group pending clusters by match_id while preserving highest-priority match ordering
    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    match_order: list[str] = []
    for c in pending:
        mid = str(c["match_id"])
        if mid not in by_match:
            match_order.append(mid)
        by_match[mid].append(c)

    client = _make_client()
    results = dict(existing)
    res_lock = threading.Lock()
    done_cnt = 0
    total_pending = len(pending)

    def _run_match_group(mid: str, m_cands: list[dict[str, Any]], *, single_thread: bool = False) -> bool:
        """Returns False if budget cap was hit so outer loop can halt cleanly."""
        nonlocal done_cnt
        rec = rec_by_id[mid]
        safe_uri = assert_strict_cal_masked(rec)
        cv_ev = ctx_v5["cv_by_id"][mid]
        id_hdr = ctx_v5["id_header_by_id"][mid]
        ref_tracks = load_fx2_referee_boxes(mid, fx_dir)

        with tempfile.TemporaryDirectory(prefix=f"rm_w3b_m_{mid[:12]}_") as tmp_str:
            src_mp4 = Path(tmp_str) / "masked_src.mp4"
            try:
                download_masked_gcs_video(safe_uri, src_mp4)
                for cand in m_cands:
                    if not single_thread and guard.spent_pricing_table_usd >= throttle_at_usd:
                        # Defer remaining clusters in this match to single-threaded tail!
                        return True
                    try:
                        res = _adjudicate_one_cluster(
                            client,
                            src_mp4,
                            safe_uri,
                            cv_ev,
                            id_hdr,
                            ref_tracks,
                            cand,
                            cache_dir=cache_dir,
                            budget_guard=guard,
                            max_output_tokens=max_output_tokens,
                        )
                    except BudgetExceededError as exc:
                        logger.warning("Wave 3b budget cap hit before %s: %s", cand["cluster_key"], exc)
                        return False
                    except Exception:
                        logger.exception("Wave 3b single-cluster error on %s; continuing match.", cand["cluster_key"])
                        continue
                    with res_lock:
                        results[res["cluster_key"]] = res
                        done_cnt += 1
                        cur_n = done_cnt
                    logger.info(
                        "[3b %3d/%3d %-19s] %s t=%5.1fs Ath %s (%d->%d) -> %s +%d (f=%s, %s, arm=%s, c=%.2f) "
                        "in=%d out=%d th=%d tbl=$%.4f tot=$%.2f/$%.2f lat=%.1fs",
                        cur_n,
                        total_pending,
                        cand["dispute_kind"],
                        mid,
                        float(cand["timestamp_sec"]),
                        cand["athlete"],
                        int(cand["pred_points"]),
                        int(res["points"]),
                        res["verdict"],
                        int(res["points"]),
                        res["exact_fingers_seen"],
                        res["grappling_action"],
                        res["ref_arm"],
                        float(res["confidence"]),
                        int(res["input_tokens"]),
                        int(res["output_tokens"]),
                        int(res["thought_tokens"]),
                        float(res["pricing_table_cost_usd"]),
                        guard.spent_pricing_table_usd,
                        max_budget_usd,
                        float(res["latency_ms"]) / 1000.0,
                    )
                return True
            finally:
                with contextlib.suppress(OSError):
                    src_mp4.unlink(missing_ok=True)

    # Phase 1: Parallel workers while spend < throttle_at_usd ($6.50)
    idx_ptr = 0
    ptr_lock = threading.Lock()
    stop_flag = threading.Event()

    def _parallel_worker() -> None:
        nonlocal idx_ptr
        while not stop_flag.is_set():
            if guard.spent_pricing_table_usd >= throttle_at_usd:
                return
            with ptr_lock:
                if idx_ptr >= len(match_order):
                    return
                mid = match_order[idx_ptr]
                idx_ptr += 1
            m_cands = [c for c in by_match[mid] if c["cluster_key"] not in results]
            if not m_cands:
                continue
            try:
                ok = _run_match_group(mid, m_cands, single_thread=False)
                if not ok:
                    stop_flag.set()
                    return
            except Exception:
                logger.exception("Wave 3b worker error on %s", mid)

    if guard.spent_pricing_table_usd < throttle_at_usd and concurrency > 1:
        with ThreadPoolExecutor(max_workers=int(concurrency)) as pool:
            futs = [pool.submit(_parallel_worker) for _ in range(int(concurrency))]
            for fut in as_completed(futs):
                fut.result()

    # Phase 2: Strict concurrency=1 tail from $6.50 up to $7.50 hard cap (zero overshoot!)
    remaining_by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rem_order: list[str] = []
    for c in pending:
        if c["cluster_key"] not in results:
            mid = str(c["match_id"])
            if mid not in remaining_by_match:
                rem_order.append(mid)
            remaining_by_match[mid].append(c)

    if remaining_by_match and not stop_flag.is_set():
        logger.info(
            "Wave 3b entering strict concurrency=1 budget tail: spent=$%.4f / cap=$%.2f | %d clusters remaining",
            guard.spent_pricing_table_usd,
            max_budget_usd,
            sum(len(v) for v in remaining_by_match.values()),
        )
        for mid in rem_order:
            if guard.spent_pricing_table_usd + 0.055 > max_budget_usd:
                logger.info("Wave 3b stopping cleanly before cap: spent=$%.4f / cap=$%.2f", guard.spent_pricing_table_usd, max_budget_usd)
                break
            try:
                ok = _run_match_group(mid, remaining_by_match[mid], single_thread=True)
                if not ok:
                    break
            except Exception:
                logger.exception("Wave 3b tail worker error on %s", mid)

    return results, guard.snapshot()


# ---------------------------------------------------------------------------
# Strictly Nested 12-Fold LOVO & 4-Fold LOFO Evaluation
# ---------------------------------------------------------------------------


def _apply_arbiter_to_match(
    bundle: MatchVoterBundle,
    ev5: CVMatchEvidence,
    traj: Any,
    base_pts: tuple[int, int],
    base_evs: list[dict[str, Any]],
    arb_by_key: dict[str, dict[str, Any]],
    *,
    allow_veto: bool = True,
    veto_min_conf: float = 0.90,
    veto_max_vlm_yes: int = 2,
    veto_min_ref_vis: float = 0.70,
    veto_max_side_pts: int = 10,
    allow_val_upgrade: bool = True,
    val_min_conf: float = 0.92,
    val_upgrade_to_4_only: bool = False,
    allow_blowout_rescue: bool = True,
    rescue_min_conf: float = 0.94,
    rescue_min_side_pts: int = 12,
) -> tuple[int, int]:
    """Applies context-aware 8fps single-event arbiter verdicts cleanly without corrupting blowouts."""
    del ev5, traj  # Never re-run conservative v5 state graph on already-legal M1/Wave2a event lists!
    mid = bundle.match_id
    cl_verdicts: list[tuple[EventCluster, dict[str, Any]]] = []
    for cl in bundle.clusters:
        ckey = make_cluster_key(mid, cl)
        if ckey in arb_by_key:
            cl_verdicts.append((cl, arb_by_key[ckey]))
    if not cl_verdicts:
        return base_pts

    evs = [dict(e) for e in base_evs]
    if sum_event_points(evs) != base_pts:
        return base_pts

    # 1-to-1 nearest matching between existing events and adjudicated clusters (strict dt <= 4.5s)
    used_ev_idxs: set[int] = set()
    ev_to_arb: dict[int, tuple[EventCluster, dict[str, Any]]] = {}
    pairs: list[tuple[float, int, EventCluster, dict[str, Any]]] = []
    for ei, e in enumerate(evs):
        ath = str(e["athlete"])
        ts = float(e["timestamp_sec"])
        for cl, av in cl_verdicts:
            if cl.athlete != ath:
                continue
            dt = abs(float(cl.timestamp_sec) - ts)
            if dt <= 4.5:
                pairs.append((dt, ei, cl, av))
    pairs.sort(key=lambda x: x[0])
    used_cl_ids: set[int] = set()
    for _dt, ei, cl, av in pairs:
        if ei in used_ev_idxs or cl.cluster_id in used_cl_ids:
            continue
        used_ev_idxs.add(ei)
        used_cl_ids.add(cl.cluster_id)
        ev_to_arb[ei] = (cl, av)

    # 1. Surgical Veto & Corroborated Value Upgrade on matched existing events
    out_evs: list[dict[str, Any]] = []
    changed = False
    for ei, e in enumerate(evs):
        ath = str(e["athlete"])
        cur_p = int(e["points"])
        side_i = 0 if ath == "A" else 1
        hit = ev_to_arb.get(ei)
        if hit is not None:
            cl, av = hit
            verd = str(av["verdict"])
            apts = int(av["points"])
            aconf = float(av["confidence"])
            vlm_yes_cnt = sum(1 for k in VLM_VOTERS if k in cl.voters)
            cv_yes_cnt = sum(1 for k in CV_VOTERS if k in cl.voters)

            # Surgical anti-FP veto: only on low/mid sides with weak VLM support and visible referee
            if allow_veto and (verd != "score_new" or apts == 0) and aconf >= veto_min_conf:
                strong_consensus = (vlm_yes_cnt > veto_max_vlm_yes) or (
                    vlm_yes_cnt >= 2 and cv_yes_cnt == 3
                )
                ref_ok = float(cl.ref_vis_at_t) >= veto_min_ref_vis
                side_ok = int(base_pts[side_i]) <= veto_max_side_pts
                if (not strong_consensus) and ref_ok and side_ok:
                    changed = True
                    continue

            # Surgical corroborated finger value upgrade (e.g. +2/+3 -> +4 mount/back_control)
            if (
                allow_val_upgrade
                and verd == "score_new"
                and apts in VALID_POINT_VALUES
                and apts > cur_p
                and ((not val_upgrade_to_4_only) or apts == 4)
                and aconf >= val_min_conf
                and str(av.get("exact_fingers_seen") or "") == str(apts)
            ):
                corrob_val = any(
                    int(cl.voters[k].points) == apts
                    for k in (*VLM_VOTERS, *CV_VOTERS)
                    if k in cl.voters
                )
                arb_ath = str(av.get("athlete_verdict") or ath)
                if corrob_val and arb_ath in (ath, "none"):
                    e_copy = dict(e)
                    e_copy["points"] = apts
                    e_copy["arb_source"] = "wave3b_val_upgrade"
                    out_evs.append(e_copy)
                    changed = True
                    continue

        out_evs.append(e)

    # 2. Surgical Blowout Rescue: only on deep high-scoring sides where dual ref-zoom VLMs (wmrz2 + fmrz3) agree
    if allow_blowout_rescue:
        for cl, av in cl_verdicts:
            if cl.cluster_id in used_cl_ids:
                continue
            if str(av["verdict"]) != "score_new":
                continue
            apts = int(av["points"])
            aconf = float(av["confidence"])
            if apts not in VALID_POINT_VALUES or aconf < rescue_min_conf:
                continue
            ath = cl.athlete
            side_i = 0 if ath == "A" else 1
            if int(base_pts[side_i]) < rescue_min_side_pts:
                continue
            if not ("wmrz2" in cl.voters and "fmrz3" in cl.voters):
                continue
            ts = float(cl.timestamp_sec)
            already = any(
                str(e["athlete"]) == ath and abs(float(e["timestamp_sec"]) - ts) <= 5.0
                for e in out_evs
            )
            if already:
                continue
            out_evs.append(
                {
                    "timestamp_sec": ts,
                    "athlete": ath,
                    "ref_arm": "right" if ath == "A" else "left",
                    "event_type": str(av.get("grappling_action") or "back_control"),
                    "points": apts,
                    "referee_confirmed": True,
                    "confidence": aconf,
                    "arb_source": "wave3b_blowout_rescue",
                }
            )
            changed = True

    if not changed:
        return base_pts
    pa, pb = sum_event_points(out_evs)
    return int(pa), int(pb)


def _nested_oof_select(
    bundles: list[MatchVoterBundle],
    gt_by_id: dict[str, tuple[int, int]],
    cand_preds: dict[str, dict[str, tuple[int, int]]],
    group_key: str,
) -> dict[str, Any]:
    strategies = list(cand_preds.keys())
    groups = sorted({str(getattr(b, group_key)) for b in bundles})

    def _tie_rank(name: str) -> int:
        if name.startswith("w3b_full_"):
            return 0
        if name.startswith("w3b_"):
            return 1
        return 2

    oof: dict[str, tuple[int, int]] = {}
    fold_picks: dict[str, str] = {}
    for g in groups:
        tr_ids = [b.match_id for b in bundles if str(getattr(b, group_key)) != g]
        te_ids = [b.match_id for b in bundles if str(getattr(b, group_key)) == g]

        best_s = min(
            strategies,
            key=lambda s: (
                round(
                    sum(
                        float(
                            compute_match_score_metrics(
                                gt_by_id[m][0],
                                gt_by_id[m][1],
                                cand_preds[s][m][0],
                                cand_preds[s][m][1],
                            )["err_best"]
                        )
                        for m in tr_ids
                    ),
                    6,
                ),
                _tie_rank(s),
                s,
            ),
        )
        fold_picks[g] = best_s
        for m in te_ids:
            oof[m] = cand_preds[best_s][m]

    eval_res = _evaluate_predictions(bundles, gt_by_id, oof)
    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "fold_picks": fold_picks,
        "oof_preds": {k: list(v) for k, v in oof.items()},
        **{k: v for k, v in eval_res.items() if k != "rows"},
        "rows": eval_res["rows"],
    }


def _build_wave2a_base_stack(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    bundles: list[MatchVoterBundle],
    base_pts_map: dict[str, tuple[int, int]],
    base_evs_map: dict[str, list[dict[str, Any]]],
    wmrz2_all: dict[str, dict[str, Any]],
    carbon_all: dict[str, dict[str, Any]] | None = None,
    mode: str = "wm_refzoom_upgrade_plus_veto",
) -> tuple[dict[str, tuple[int, int]], dict[str, list[dict[str, Any]]]]:
    bundle_by_id = {b.match_id: b for b in bundles}
    out_pts: dict[str, tuple[int, int]] = {}
    out_evs: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        mid = str(r["match_id"])
        bpts = base_pts_map[mid]
        bevs = list(base_evs_map[mid])
        if mid in wmrz2_all:
            c_evs = None
            if carbon_all and mid in carbon_all:
                c_evs = list(carbon_all[mid].get("sanitized_events") or [])
            ev5 = ctx_v5["cv_by_id"][mid]
            v7_p = bundle_by_id[mid].match_points_by_voter.get("v7", (ev5.cv_pts_a, ev5.cv_pts_b))
            t2_vote = {
                "cv_bk_pts": [int(ev5.cv_pts_a), int(ev5.cv_pts_b)],
                "cv_other_pts": [int(v7_p[0]), int(v7_p[1])],
            }
            npts, wm_evs = fuse_wholematch_refzoom_with_stack(
                ev5,
                bpts,
                bevs,
                wmrz2_all[mid],
                ctx_v5["neon_san_by_id"][mid],
                c_evs,
                ctx_v5["traj_by_id"][mid],
                mode=mode,
                t2_vote=t2_vote,
            )
            pa, pb = int(npts[0]), int(npts[1])
            out_pts[mid] = (pa, pb)
            # Build side-consistent event list matching (pa, pb) exactly
            side_evs: list[dict[str, Any]] = []
            for side_ath, tgt_p, old_p in (("A", pa, bpts[0]), ("B", pb, bpts[1])):
                if tgt_p == 0:
                    continue
                if tgt_p == old_p:
                    side_evs.extend(dict(e) for e in bevs if str(e.get("athlete")) == side_ath)
                else:
                    w_side = [dict(e) for e in wm_evs if str(e.get("athlete")) == side_ath]
                    if sum(int(e.get("points", 0) or 0) for e in w_side) == tgt_p:
                        side_evs.extend(w_side)
                    else:
                        side_evs.extend(dict(e) for e in bevs if str(e.get("athlete")) == side_ath)
            out_evs[mid] = _align_events_to_pts(side_evs, (pa, pb))
        else:
            out_pts[mid] = bpts
            out_evs[mid] = bevs
    return out_pts, out_evs


def run_wave3b_evaluation(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    bundles: list[MatchVoterBundle],
    t2_pts_map: dict[str, tuple[int, int]],
    t2_evs_map: dict[str, list[dict[str, Any]]],
    wmrz2_all: dict[str, dict[str, Any]],
    carbon_all: dict[str, dict[str, Any]],
    arb_by_key: dict[str, dict[str, Any]],
    ranked_cands: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluates Wave 3b strictly under Nested 12-Fold LOVO & Strict 4-Fold LOFO."""
    gt_by_id = {
        str(r["match_id"]): (
            int(r["in_clip_verified_points_a"]),
            int(r["in_clip_verified_points_b"]),
        )
        for r in records
    }

    # Build the 3 strong reference stacks:
    # 1. M1-Direct (0.4583)
    # 2. Wave 2a on Track 2 (0.4398 / 0.4329)
    # 3. M1-Direct + Wave 2a (Track 2 + Track 1 + Track 4 + WM 2-3fps)
    m1_pts_map = {b.match_id: b.m1_points for b in bundles}
    m1_evs_map = {
        b.match_id: [
            {
                "timestamp_sec": float(ev.timestamp_sec),
                "athlete": ev.athlete,
                "points": int(ev.points),
                "confidence": float(ev.confidence),
                "referee_confirmed": bool(ev.referee_confirmed),
                **dict(ev.extra),
            }
            for ev in b.events_by_voter.get("m1", [])
        ]
        for b in bundles
    }
    w2a_t2_pts, w2a_t2_evs = _build_wave2a_base_stack(
        records, ctx_v5, bundles, t2_pts_map, t2_evs_map, wmrz2_all, carbon_all, mode="wm_refzoom_upgrade_plus_veto"
    )
    w2a_m1_pts, w2a_m1_evs = _build_wave2a_base_stack(
        records, ctx_v5, bundles, m1_pts_map, m1_evs_map, wmrz2_all, carbon_all, mode="wm_refzoom_upgrade_plus_veto"
    )

    # Verdict breakdown stats
    verdict_counts = Counter(str(v.get("verdict") or "unknown") for v in arb_by_key.values())
    val_corrections = sum(
        1
        for v in arb_by_key.values()
        if str(v.get("verdict")) == "score_new"
        and int(v.get("points", 0)) in VALID_POINT_VALUES
        and int(v.get("points", 0)) != int(v.get("pred_points_before", 0))
    )
    spend_tbl = round(sum(float(v.get("pricing_table_cost_usd", 0.0)) for v in arb_by_key.values()), 6)
    spend_cons = round(sum(float(v.get("estimated_cost_usd", 0.0)) for v in arb_by_key.values()), 6)

    policy_grid: dict[str, dict[str, Any]] = {
        "noop_keep_base": {},
        "w3b_veto_phantom_side_le4": {
            "allow_veto": True, "veto_min_conf": 0.90, "veto_max_vlm_yes": 1, "veto_max_side_pts": 4,
            "allow_val_upgrade": False, "allow_blowout_rescue": False,
        },
        "w3b_veto_lowmid_le10": {
            "allow_veto": True, "veto_min_conf": 0.90, "veto_max_vlm_yes": 1, "veto_max_side_pts": 10,
            "allow_val_upgrade": False, "allow_blowout_rescue": False,
        },
        "w3b_val_upgrade_4pt_only": {
            "allow_veto": False,
            "allow_val_upgrade": True, "val_min_conf": 0.92, "val_upgrade_to_4_only": True,
            "allow_blowout_rescue": False,
        },
        "w3b_blowout_rescue_only": {
            "allow_veto": False,
            "allow_val_upgrade": False,
            "allow_blowout_rescue": True, "rescue_min_conf": 0.94, "rescue_min_side_pts": 12,
        },
        "w3b_full_phantom_le4_4pt_rescue": {
            "allow_veto": True, "veto_min_conf": 0.90, "veto_max_vlm_yes": 1, "veto_max_side_pts": 4,
            "allow_val_upgrade": True, "val_min_conf": 0.92, "val_upgrade_to_4_only": True,
            "allow_blowout_rescue": True, "rescue_min_conf": 0.94, "rescue_min_side_pts": 12,
        },
        "w3b_full_lowmid_le10_all_upgrade": {
            "allow_veto": True, "veto_min_conf": 0.90, "veto_max_vlm_yes": 1, "veto_max_side_pts": 10,
            "allow_val_upgrade": True, "val_min_conf": 0.92, "val_upgrade_to_4_only": False,
            "allow_blowout_rescue": True, "rescue_min_conf": 0.94, "rescue_min_side_pts": 12,
        },
    }

    stacks_out: dict[str, Any] = {}
    for stack_key, stack_label, s_pts, s_evs in (
        ("m1_direct", "M1-Direct (0.4583)", m1_pts_map, m1_evs_map),
        ("wave2a_track2", "Wave 2a on Track 2 (0.4398)", w2a_t2_pts, w2a_t2_evs),
        ("m1_plus_wave2a", "M1-Direct + Wave 2a Combined", w2a_m1_pts, w2a_m1_evs),
    ):
        cand_preds: dict[str, dict[str, tuple[int, int]]] = {}
        for pname, pkw in policy_grid.items():
            if pname == "noop_keep_base":
                cand_preds[pname] = dict(s_pts)
                continue
            pmap: dict[str, tuple[int, int]] = {}
            for b in bundles:
                mid = b.match_id
                pmap[mid] = _apply_arbiter_to_match(
                    b,
                    ctx_v5["cv_by_id"][mid],
                    ctx_v5["traj_by_id"][mid],
                    s_pts[mid],
                    s_evs[mid],
                    arb_by_key,
                    **pkw,
                )
            cand_preds[pname] = pmap

        base_eval = _evaluate_predictions(bundles, gt_by_id, s_pts)
        lovo = _nested_oof_select(bundles, gt_by_id, cand_preds, "video_id")
        lofo = _nested_oof_select(bundles, gt_by_id, cand_preds, "hud_template")

        diag_policies: dict[str, Any] = {}
        for pname, pmap in cand_preds.items():
            ev_p = _evaluate_predictions(bundles, gt_by_id, pmap)
            diag_policies[pname] = {k: v for k, v in ev_p.items() if k != "rows"}

        # Improved vs regressed on Nested LOVO
        base_by_mid = {r["match_id"]: r for r in base_eval["rows"]}
        lovo_by_mid = {r["match_id"]: r for r in lovo["rows"]}
        imp, reg = [], []
        for b in bundles:
            mid = b.match_id
            bo, nl = base_by_mid[mid], lovo_by_mid[mid]
            eo, en = float(bo["err_best"]), float(nl["err_best"])
            item = {
                "match_id": mid,
                "hud_template": b.hud_template,
                "gt_pts": bo["gt_pts"],
                "old_pts": bo["pred_pts"],
                "new_pts": nl["pred_pts"],
                "err_old": eo,
                "err_new": en,
                "delta": round(en - eo, 2),
            }
            if en < eo - 1e-9:
                imp.append(item)
            elif en > eo + 1e-9:
                reg.append(item)
        imp.sort(key=lambda x: (x["delta"], -x["err_old"]))
        reg.sort(key=lambda x: (-x["delta"], -x["err_new"]))

        stacks_out[stack_key] = {
            "label": stack_label,
            "baseline": {k: v for k, v in base_eval.items() if k != "rows"},
            "lovo_12fold": {k: v for k, v in lovo.items() if k != "rows"},
            "lofo_4fold": {k: v for k, v in lofo.items() if k != "rows"},
            "diagnostic_policies": diag_policies,
            "improved_vs_base_lovo": imp,
            "regressed_vs_base_lovo": reg,
        }

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET),
        "n_matches": len(records),
        "n_ranked_candidates": len(ranked_cands),
        "n_adjudicated_clusters": len(arb_by_key),
        "n_adjudicated_matches": len({str(v["match_id"]) for v in arb_by_key.values()}),
        "spend": {
            "pricing_table_usd": spend_tbl,
            "conservative_usd": spend_cons,
            "cap_usd": 7.50,
            "mean_cost_per_cluster_usd": round(spend_tbl / max(1, len(arb_by_key)), 5),
        },
        "verdict_breakdown": {
            **dict(sorted(verdict_counts.items())),
            "value_correction": val_corrections,
        },
        "stacks": stacks_out,
    }

    json_path = Path(f"{EVAL_PREFIX}.json")
    md_path = Path(f"{EVAL_PREFIX}.md")
    _atomic_write_json(json_path, report)
    md_path.write_text(render_wave3b_markdown(report), encoding="utf-8")
    logger.info("Saved Wave 3b evaluation to %s and %s", json_path, md_path)
    return report


def render_wave3b_markdown(report: dict[str, Any]) -> str:
    sp = report["spend"]
    vb = report["verdict_breakdown"]
    lines: list[str] = [
        "# Wave 3b: Context-Aware Single-Event 8fps Composite Referee-Zoom Adjudicator (Cal v2.4 216)",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        "",
        "## Execution Counts, Verdict Breakdown & Spend Audit",
        f"- **Adjudicated Clusters**: `{report['n_adjudicated_clusters']}` disputed clusters across `{report['n_adjudicated_matches']}` matches (from `{report['n_ranked_candidates']}` strictly causal candidates).",
        f"- **Exact Incremental Spend (`pricing.py`)**: **${sp['pricing_table_usd']:.4f}** (cap `$7.50`, mean `${sp['mean_cost_per_cluster_usd']:.4f}`/cluster; conservative `${sp['conservative_usd']:.4f}`).",
        "- **Zero-Leakage & Cleanup**: Strictly `Cal v2.4 (216)` (`train_cal` only, zero `Heldout-103` access), 100% masked `-an` `1280x512` 8fps composite video, all temp MP4s and Gemini Files deleted in `finally:`.",
        "",
        "### Adjudicator Verdict Breakdown",
        "",
        "| Verdict / Action | Count |",
        "| --- | ---: |",
    ]
    for k in (
        "score_new",
        "duplicate_resignal",
        "advantage_only",
        "penalty_only",
        "reset_or_non_scoring",
        "no_gesture_visible",
        "value_correction",
    ):
        lines.append(f"| `{k}` | {int(vb.get(k, 0))} |")

    lines.extend(
        [
            "",
            "## Head-to-Head Summary (Nested 12-Fold LOVO & Strict 4-Fold LOFO on Cal v2.4 216)",
            "",
            "| Stack & Protocol | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    def _b(buckets: dict[str, Any], key: str) -> float:
        return float((buckets.get(key) or {}).get("mean_mae_best", 0.0))

    def _row(label: str, m: dict[str, Any]) -> str:
        bk = m["buckets"]
        return (
            f"| {label} | **{m['mean_mae_best']:.4f}** | {m['mean_mae_exact_side']:.4f} | "
            f"{m['exact_match_pct']:.1f}% | {m['le_1pt_pct']:.1f}% | {m['le_2pt_pct']:.1f}% | "
            f"{m['gt_2pt_count']} | **{_b(bk, 'low_0_2'):.3f}** | **{_b(bk, 'mid_3_7'):.3f}** | "
            f"**{_b(bk, 'mid_8_9'):.3f}** | {_b(bk, 'high_10_14'):.3f} | {_b(bk, 'blowout_15p'):.3f} |"
        )

    for skey in ("m1_direct", "wave2a_track2", "m1_plus_wave2a"):
        blk = report["stacks"][skey]
        lbl = blk["label"]
        lines.append(_row(f"{lbl} | Baseline", blk["baseline"]))
        lines.append(_row(f"**{lbl} | + Wave 3b (Nested 12-Fold LOVO)**", blk["lovo_12fold"]))
        lines.append(_row(f"**{lbl} | + Wave 3b (Strict 4-Fold LOFO)**", blk["lofo_4fold"]))

    for skey in ("m1_direct", "wave2a_track2", "m1_plus_wave2a"):
        blk = report["stacks"][skey]
        lbl = blk["label"]
        lines.extend(
            [
                "",
                f"## {lbl}: Diagnostic Policy Table & Match Diffs",
                "",
                "| Policy | Mean MAE | Exact % | <=1 pt | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pname, pm in blk["diagnostic_policies"].items():
            bk = pm["buckets"]
            lines.append(
                f"| `{pname}` | **{pm['mean_mae_best']:.4f}** | {pm['exact_match_pct']:.1f}% | "
                f"{pm['le_1pt_pct']:.1f}% | {pm['gt_2pt_count']} | {_b(bk, 'low_0_2'):.3f} | "
                f"{_b(bk, 'mid_3_7'):.3f} | {_b(bk, 'mid_8_9'):.3f} | {_b(bk, 'high_10_14'):.3f} | {_b(bk, 'blowout_15p'):.3f} |"
            )

        imp = blk["improved_vs_base_lovo"]
        reg = blk["regressed_vs_base_lovo"]
        lines.extend(
            [
                "",
                f"### Improved vs Regressed ({lbl}, Nested LOVO)",
                f"- **Improved**: `{len(imp)}` | **Regressed**: `{len(reg)}` | LOVO folds: `{sorted(set(blk['lovo_12fold']['fold_picks'].values()))}` | LOFO folds: `{sorted(set(blk['lofo_4fold']['fold_picks'].values()))}`",
            ]
        )
        if imp or reg:
            lines.extend(
                [
                    "",
                    "| Direction | Match ID | Broadcast | GT | Base | **Wave 3b** | Err Base -> Wave 3b |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for c in imp[:25]:
                lines.append(
                    f"| IMPROVED | `{c['match_id']}` | `{c['hud_template']}` | {c['gt_pts']} | {c['old_pts']} | **{c['new_pts']}** | {c['err_old']:.1f} -> **{c['err_new']:.1f}** |"
                )
            for c in reg[:25]:
                lines.append(
                    f"| REGRESSED | `{c['match_id']}` | `{c['hud_template']}` | {c['gt_pts']} | {c['old_pts']} | {c['new_pts']} | {c['err_old']:.1f} -> {c['err_new']:.1f} |"
                )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3b Context-Aware Single-Event 8fps Adjudicator")
    parser.add_argument("--stage", choices=("all", "collect", "eval", "dry-run"), default="all")
    parser.add_argument("--max-budget-usd", type=float, default=7.50)
    parser.add_argument("--throttle-at-usd", type=float, default=6.50)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.max_budget_usd > 7.50 + 1e-9:
        raise ValueError(f"Budget cap ${args.max_budget_usd:.2f} exceeds hard $7.50 limit!")

    records = load_clean_v24_calibration_records(DEFAULT_DATASET)
    for r in records:
        assert_strict_cal_masked(r)
    logger.info("Loaded %d verified masked Cal v2.4 calibration matches (zero heldout).", len(records))

    ctx_v5 = _build_backbone_context(
        records,
        DEFAULT_V5_SHARDS,
        DEFAULT_FX_V5,
        DEFAULT_NEON_DIR,
        DEFAULT_D1_V1_DIR,
        DEFAULT_T3_ORIG_DIR,
        DEFAULT_CHUNKED_DIR,
        DEFAULT_HF5_DIR,
        DEFAULT_STATES,
    )
    v71_cached = _load_json_dir(DEFAULT_V71_DIR, "match_id")
    base_rows, base_evs = _build_v71_base_stack(records, ctx_v5, v71_cached)
    v7_oof = _load_oof_map(DEFAULT_V7_OOF)
    v8_oof = _load_oof_map(DEFAULT_V8_OOF)
    carbon_all = _load_json_dir(DEFAULT_T3_ORIG_DIR, "match_id")
    carbon_all.update(_load_json_dir(DEFAULT_T3_EXP_DIR, "match_id"))
    cvar2_all = _load_json_dir(DEFAULT_CHUNKED_DIR, "match_id")
    hf5_all = _load_json_dir(DEFAULT_HF5_DIR, "match_id")
    fmrz3_all = _load_json_dir(DEFAULT_FMRZ3_DIR, "match_id")
    dual_all = _load_json_dir(DEFAULT_DUAL_DIR, "match_id")
    zoom8_all = _load_json_dir(DEFAULT_ZOOM8_DIR, "match_id")
    wmrz2_all = _load_json_dir(DEFAULT_WMRZ2_DIR, "match_id")

    d1_v2_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in _load_json_dir(DEFAULT_D1_V2_DIR, "dispute_key").values():
        d1_v2_by_mid[str(d["match_id"])].append(d)
    d1_v1_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in _load_json_dir(DEFAULT_D1_V1_DIR, "dispute_key").values():
        d1_v1_by_mid[str(d["match_id"])].append(d)
    ref_ts = _load_ref_vis_series(DEFAULT_FX_V5)

    bundles, t2_pts_map, t2_evs_map = _build_bundles(
        records,
        ctx_v5,
        base_rows,
        base_evs,
        v7_oof,
        v8_oof,
        carbon_all,
        cvar2_all,
        hf5_all,
        v71_cached,
        fmrz3_all,
        dual_all,
        zoom8_all,
        wmrz2_all,
        d1_v2_by_mid,
        d1_v1_by_mid,
        ref_ts,
        use_lofo_cv=False,
    )

    ranked_cands = select_disputed_clusters_causal(bundles)
    kind_counts = Counter(c["dispute_kind"] for c in ranked_cands)
    logger.info(
        "Strictly causal Wave 3b ranked %d disputed clusters across %d matches: %s",
        len(ranked_cands),
        len({c["match_id"] for c in ranked_cands}),
        dict(kind_counts),
    )

    if args.stage == "dry-run":
        top150 = Counter(c["dispute_kind"] for c in ranked_cands[:150])
        logger.info("DRY-RUN Top 150 kinds: %s across %d matches", dict(top150), len({c["match_id"] for c in ranked_cands[:150]}))
        return

    if args.stage in ("all", "collect"):
        arb_by_key, snap = run_wave3b_batch(
            records,
            ctx_v5,
            ranked_cands,
            fx_dir=DEFAULT_FX_V5,
            cache_dir=ARBITER_CACHE,
            max_budget_usd=args.max_budget_usd,
            throttle_at_usd=args.throttle_at_usd,
            concurrency=args.concurrency,
            max_output_tokens=args.max_output_tokens,
            limit=args.limit,
        )
        logger.info("Wave 3b collection complete: %s", snap)
    else:
        arb_by_key = _load_json_dir(ARBITER_CACHE, "cluster_key")

    if args.stage in ("all", "eval"):
        report = run_wave3b_evaluation(
            records,
            ctx_v5,
            bundles,
            t2_pts_map,
            t2_evs_map,
            wmrz2_all,
            carbon_all,
            arb_by_key,
            ranked_cands,
        )
        for skey in ("m1_direct", "wave2a_track2", "m1_plus_wave2a"):
            blk = report["stacks"][skey]
            logger.info(
                "Wave 3b [%s]: base=%.4f -> LOVO=%.4f | LOFO=%.4f",
                skey,
                blk["baseline"]["mean_mae_best"],
                blk["lovo_12fold"]["mean_mae_best"],
                blk["lofo_4fold"]["mean_mae_best"],
            )


if __name__ == "__main__":
    main()
