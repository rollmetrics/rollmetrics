#!/usr/bin/env python3
"""Track 2: Targeted 8fps + Decision-1 V2 Dispute Resolution & Multi-Model Carbon Arbitration.

Standalone, zero-collision pipeline strictly on `Cal v2.4 (216)` inside `train_cal`:
- ZERO access to `Dec10_Data_Pin` `split == "heldout"` (103 matches across 6 locked streams).
- 100% masked video ONLY (`"masked" in uri and "raw.mp4" not in uri`), audio stripped (`-an`).
- Every temporary MP4 and uploaded Gemini File deleted in `finally:` blocks.
- Hard total USD budget cap: <= $9.50 (`pricing.py` table) across Stages 2a + 2b + 2c.
- Reuses all 44 existing `overnight_cv_neon_v24/cache/tier3_carbon/` matches at $0.00 cost.

Stages:
  2a: `gemini-decision-1` V2 Sharp IBJJF Visual Rubric on EVERY disputed event across all 216
      Cal v2.4 matches plus all low_0_2 / single-event guards (<= $0.20 cap).
  2b: Targeted 8fps Composite Referee-Zoom Event Verification (`gemini-4-neon`, resolution="medium",
      thinking_level="high", flex tier) on ONLY the 1 to 3 disputed 10s event clips per
      high-uncertainty match (<= $4.40 cap).
  2c: Expanded Tier-3 `gemini-4-carbon` second-opinion model family on remaining disputed matches
      not in existing tier3_carbon (<= $4.40 cap).
  eval: Strict Nested 12-Fold LOVO (`video_id`) and Strict 4-Fold LOFO (`hud_template`) evaluation
      reporting overall and per-bucket MAE (`low_0_2`, `mid_3_7`, `mid_8_9`, `high_10_14`,
      `blowout_15p`) plus Wave 2 per-match/per-event vote export.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (str(BACKEND_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rollmetrics.config import get_settings
from rollmetrics.evals.pricing import get_model_pricing
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import (
    estimate_gemini_cost_usd,
    extract_interaction_text,
    extract_interaction_usage,
)
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    BROADCAST_FAMILIES,
    CARBON_MODEL_ID,
    CARBON_TIER3_RESPONSE_SCHEMA,
    DECISION1_MODEL_ID,
    LOCKED_DEC10_HELDOUT_VIDEO_IDS,
    VALID_POINT_VALUES,
    BudgetExceededError,
    CVMatchEvidence,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _is_transient_error,
    _upload_wait_active,
    aggregate_metrics,
    apply_whole_match_ibjjf_state_constraints,
    assert_masked_calibration_record,
    assert_masked_uri,
    assert_not_dec10_heldout,
    build_tier3_carbon_forensic_prompt,
    cut_masked_dispute_clip_mp4,
    download_masked_gcs_video,
    estimate_decision1_cost_usd,
    format_mmss,
    load_clean_v24_calibration_records,
    load_fx2_referee_boxes,
    prepare_mode_b_video,
    render_composite_refzoom_reel_5fps,
    sanitize_carbon_events,
    sum_event_points,
)

from scripts.ab_test_gemini_prompts import build_decision1_dispute_questions_v2
from scripts.eval_v71_adaptive_var import (
    DEFAULT_CHUNKED_CACHE,
    DEFAULT_D1_CACHE,
    DEFAULT_DATASET,
    DEFAULT_FX2,
    DEFAULT_NEON_CACHE,
    DEFAULT_PRIOR_HF5_CACHE,
    DEFAULT_STATES,
    DEFAULT_T3_CACHE,
    DEFAULT_V5_SHARDS,
    DEFAULT_V7_SHARDS,
    DEFAULT_V71_CACHE,
    _bucket_metrics,
    _build_backbone_context,
    _count_big_misses,
    _evaluate_backbone_oof,
    _load_json_dir,
    _make_row,
)

logger = logging.getLogger(__name__)

OUT_ROOT = REPO_ROOT / "benchmarks/scoreboard_v2/overnight_sub030_goal"
CACHE_ROOT = OUT_ROOT / "cache"
D1_V2_CACHE = CACHE_ROOT / "d1_v2_disputes"
ZOOM8_CACHE = CACHE_ROOT / "zoom8_disputes"
CARBON_EXP_CACHE = CACHE_ROOT / "tier3_carbon_expanded"

ZOOM8_DISPUTE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "window_idx": {"type": "integer"},
                    "dispute_key": {"type": "string"},
                    "is_valid_new_score": {"type": "boolean"},
                    "points": {"type": "integer", "enum": [0, 2, 3, 4]},
                    "athlete": {"type": "string", "enum": ["A", "B", "none"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear", "none"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "penalty_points",
                            "advantage_0pt",
                            "reset_stop_0pt",
                            "resignal_duplicate_0pt",
                            "no_score_0pt",
                        ],
                    },
                    "timestamp_sec": {"type": "number"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "window_idx",
                    "dispute_key",
                    "is_valid_new_score",
                    "points",
                    "athlete",
                    "ref_arm",
                    "event_type",
                    "timestamp_sec",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "extra_combo_events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "window_idx": {"type": "integer"},
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "penalty_points",
                        ],
                    },
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "window_idx",
                    "timestamp_sec",
                    "athlete",
                    "ref_arm",
                    "points",
                    "event_type",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "audit_notes": {"type": "string"},
    },
    "required": ["verdicts", "extra_combo_events", "audit_notes"],
}


# ---------------------------------------------------------------------------
# Thread-Safe Pricing-Table Budget Guard with In-Flight Reservations
# ---------------------------------------------------------------------------


class ReservedPricingBudgetGuard:
    """Thread-safe pricing.py budget guard with in-flight reserve accounting."""

    def __init__(self, max_budget_usd: float, initial_spent_tbl: float = 0.0, initial_spent_cons: float = 0.0) -> None:
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        self.spent_pricing_table_usd = round(float(initial_spent_tbl), 6)
        self.spent_conservative_usd = round(float(initial_spent_cons), 6)
        self.in_flight_reserved_usd = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_thought_tokens = 0
        self.call_count = 0

    def reserve(self, amount_usd: float) -> float:
        amt = max(0.0, float(amount_usd))
        with self._lock:
            projected = self.spent_pricing_table_usd + self.in_flight_reserved_usd + amt
            if projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(
                    f"Pricing-table cap reached: spent=${self.spent_pricing_table_usd:.4f} "
                    f"+ in_flight=${self.in_flight_reserved_usd:.4f} + reserve=${amt:.4f} "
                    f"> cap=${self.max_budget_usd:.2f}"
                )
            self.in_flight_reserved_usd = round(self.in_flight_reserved_usd + amt, 6)
            return amt

    def release(self, reserved_usd: float) -> None:
        with self._lock:
            self.in_flight_reserved_usd = max(0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6))

    def record_decision1(self, input_tokens: int, reserved_usd: float = 0.0) -> float:
        cost = estimate_decision1_cost_usd(input_tokens)
        with self._lock:
            self.in_flight_reserved_usd = max(0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6))
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + cost, 6)
            self.spent_conservative_usd = round(self.spent_conservative_usd + cost, 6)
            self.total_input_tokens += max(0, int(input_tokens))
            self.call_count += 1
        return cost

    def record_model(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        service_tier: str = "standard",
        reserved_usd: float = 0.0,
    ) -> dict[str, float]:
        pr = get_model_pricing(model)
        tier_mult = 0.5 if service_tier.strip().lower() in ("flex", "deferred") else 1.0
        tbl_usd = round(
            tier_mult
            * (
                (max(0, int(input_tokens)) / 1_000_000.0) * pr.input_usd_per_1m_tokens
                + (max(0, int(output_tokens)) / 1_000_000.0) * pr.output_usd_per_1m_tokens
            ),
            6,
        )
        cons_usd = estimate_gemini_cost_usd(
            model, input_tokens, output_tokens, service_tier=service_tier
        )
        with self._lock:
            self.in_flight_reserved_usd = max(0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6))
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + tbl_usd, 6)
            self.spent_conservative_usd = round(self.spent_conservative_usd + cons_usd, 6)
            self.total_input_tokens += max(0, int(input_tokens))
            self.total_output_tokens += max(0, int(output_tokens))
            self.total_thought_tokens += max(0, int(thought_tokens))
            self.call_count += 1
        return {
            "pricing_table_cost_usd": tbl_usd,
            "estimated_cost_usd": cons_usd,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_pricing_table_usd": round(self.spent_pricing_table_usd, 6),
                "spent_conservative_usd": round(self.spent_conservative_usd, 6),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_thought_tokens": self.total_thought_tokens,
                "call_count": self.call_count,
            }


# ---------------------------------------------------------------------------
# Strict Zero-Heldout & Masked-Only Guards + Clients
# ---------------------------------------------------------------------------


def assert_strict_cal_masked(rec: dict[str, Any]) -> str:
    """Enforces zero Dec10 heldout access and 100% masked GCS video URI."""
    assert_not_dec10_heldout(rec)
    split = str(rec.get("split") or "").strip().lower()
    if split == "heldout":
        raise ValueError(f"Zero-heldout violation: split=='heldout' for {rec.get('match_id')}")
    mid = str(rec.get("match_id") or "")
    vid = str(rec.get("video_id") or "")
    if vid in LOCKED_DEC10_HELDOUT_VIDEO_IDS or any(h in mid for h in LOCKED_DEC10_HELDOUT_VIDEO_IDS):
        raise ValueError(f"Zero-heldout violation: locked video in {mid!r}")
    uri = assert_masked_calibration_record(rec)
    assert_masked_uri(uri)
    if "raw.mp4" in uri.lower() or "masked" not in uri.lower():
        raise ValueError(f"Masked-only violation: {uri!r}")
    return uri


def _make_v1beta_client() -> genai.Client:
    cfg = get_settings()
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in settings/environment.")
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def _make_interactions_client() -> genai.Client:
    cfg = get_settings()
    api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in settings/environment.")
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))


def _extract_cv_point_events(ev: CVMatchEvidence) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tr in ev.v4_transitions:
        pts = int(tr.get("pts", 0) or 0)
        if pts in VALID_POINT_VALUES:
            arm = str(tr.get("arm") or "right").lower()
            out.append(
                {
                    "timestamp_sec": round(float(tr.get("t_sec", 0.0) or 0.0), 1),
                    "athlete": "A" if arm == "right" else "B",
                    "ref_arm": arm,
                    "points": pts,
                    "confidence": float(tr.get("conf", tr.get("score", 0.7)) or 0.7),
                }
            )
    out.sort(key=lambda x: float(x["timestamp_sec"]))
    return out


# ---------------------------------------------------------------------------
# Stage 2a: Collect & Run Decision-1 V2 on ALL Disputed + Low-Guard Events
# ---------------------------------------------------------------------------


def collect_all_stage2a_disputes(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    *,
    match_window_sec: float = 8.0,
) -> list[dict[str, Any]]:
    """Collects every disputed event across v5/v7 vs Neon Mode B plus low_0_2 / single-event guards."""
    all_clips: list[dict[str, Any]] = []

    for r in records:
        uri = assert_strict_cal_masked(r)
        mid = str(r["match_id"])
        ev5 = ctx_v5["cv_by_id"][mid]
        ev7 = ctx_v7["cv_by_id"][mid]
        c5 = _extract_cv_point_events(ev5)
        c7 = _extract_cv_point_events(ev7)
        ne = ctx_v5["neon_san_by_id"][mid]

        v5_tot = ev5.cv_pts_a + ev5.cv_pts_b
        v7_tot = ev7.cv_pts_a + ev7.cv_pts_b
        na, nb = sum_event_points(ne)
        n_tot = na + nb
        max_tot = max(v5_tot, v7_tot, n_tot)
        low_guard_bout = max_tot <= 5 or len(ne) == 1 or len(c5) == 1 or len(c7) == 1

        raw_cands: list[dict[str, Any]] = []

        # 1. Neon events unmatched by v5/v7, value/arm disagree, or low-scoring guard bout
        for e in ne:
            ts = round(float(e["timestamp_sec"]), 1)
            ath = str(e["athlete"])
            arm = "right" if ath == "A" else "left"
            pts = int(e["points"])
            m5 = [c for c in c5 if c["athlete"] == ath and abs(c["timestamp_sec"] - ts) <= match_window_sec]
            m7 = [c for c in c7 if c["athlete"] == ath and abs(c["timestamp_sec"] - ts) <= match_window_sec]
            m5_pts = m5[0]["points"] if m5 else None
            m7_pts = m7[0]["points"] if m7 else None
            unmatched = (not m5) or (not m7)
            val_dis = (m5_pts is not None and m5_pts != pts) or (m7_pts is not None and m7_pts != pts)
            if unmatched or val_dis or low_guard_bout:
                if not m5 and not m7:
                    kind = "neon_only"
                elif val_dis:
                    kind = "val_disagree"
                elif unmatched:
                    kind = "partial_cv_miss"
                else:
                    kind = "low_guard_agreed"
                raw_cands.append(
                    {
                        "timestamp_sec": ts,
                        "athlete": ath,
                        "ref_arm": arm,
                        "proposed_points": pts,
                        "v5_points": m5_pts,
                        "v7_points": m7_pts,
                        "neon_points": pts,
                        "event_type": str(e.get("event_type") or ""),
                        "dispute_kind": kind,
                        "proposer": "neon",
                        "priority_rank": 0 if kind in ("neon_only", "val_disagree") else 1,
                    }
                )

        # 2. v5 / v7 events unmatched by Neon within 8.0s
        for tag, cevs in (("v5", c5), ("v7", c7)):
            for c in cevs:
                ts = round(float(c["timestamp_sec"]), 1)
                ath = str(c["athlete"])
                arm = str(c["ref_arm"])
                pts = int(c["points"])
                mn = [e for e in ne if str(e["athlete"]) == ath and abs(float(e["timestamp_sec"]) - ts) <= match_window_sec]
                if not mn:
                    other = c7 if tag == "v5" else c5
                    mo = [x for x in other if x["athlete"] == ath and abs(x["timestamp_sec"] - ts) <= match_window_sec]
                    v5_p = pts if tag == "v5" else (mo[0]["points"] if mo else None)
                    v7_p = pts if tag == "v7" else (mo[0]["points"] if mo else None)
                    kind = "cv_both_only" if mo else f"{tag}_only"
                    raw_cands.append(
                        {
                            "timestamp_sec": ts,
                            "athlete": ath,
                            "ref_arm": arm,
                            "proposed_points": pts,
                            "v5_points": v5_p,
                            "v7_points": v7_p,
                            "neon_points": None,
                            "event_type": "cv_ref_gesture",
                            "dispute_kind": kind,
                            "proposer": tag,
                            "priority_rank": 0 if kind == "cv_both_only" else 1,
                        }
                    )

        # Deduplicate per (match_id, athlete) within 3.5s, preferring richer dispute_kind
        raw_cands.sort(key=lambda x: (x["priority_rank"], float(x["timestamp_sec"])))
        dedup: list[dict[str, Any]] = []
        for cand in raw_cands:
            ts = float(cand["timestamp_sec"])
            ath = str(cand["athlete"])
            dup_match = None
            for existing in dedup:
                if existing["athlete"] == ath and abs(float(existing["timestamp_sec"]) - ts) <= 3.5:
                    dup_match = existing
                    break
            if dup_match is not None:
                if dup_match["v5_points"] is None and cand["v5_points"] is not None:
                    dup_match["v5_points"] = cand["v5_points"]
                if dup_match["v7_points"] is None and cand["v7_points"] is not None:
                    dup_match["v7_points"] = cand["v7_points"]
                if dup_match["neon_points"] is None and cand["neon_points"] is not None:
                    dup_match["neon_points"] = cand["neon_points"]
                continue
            dedup.append(cand)

        dedup.sort(key=lambda x: float(x["timestamp_sec"]))

        # Check prior same-athlete scoring event within 25s across union of Neon + CV events
        union_same = [
            (float(e["timestamp_sec"]), str(e["athlete"]), int(e["points"]), str(e.get("event_type") or ""))
            for e in ne
        ] + [
            (float(c["timestamp_sec"]), str(c["athlete"]), int(c["points"]), "cv_gesture")
            for c in c5
        ]
        for cand in dedup:
            ts = float(cand["timestamp_sec"])
            ath = str(cand["athlete"])
            priors = [
                (pts_t, pts_v, etype)
                for (pts_t, pts_a, pts_v, etype) in union_same
                if pts_a == ath and 2.5 < (ts - pts_t) <= 25.0
            ]
            has_prior = bool(priors)
            prior_desc = ""
            if priors:
                priors.sort()
                lt, lv, le = priors[-1]
                prior_desc = f"Prior same-athlete score +{lv} ({le}) at t={lt:.1f}s."
            dkey = f"{mid}__{ath}__{round(ts * 10):05d}__{cand['dispute_kind']}"
            all_clips.append(
                {
                    "dispute_key": dkey,
                    "match_id": mid,
                    "gcs_masked_uri": uri,
                    "duration_sec": float(ev5.duration_sec),
                    "timestamp_sec": ts,
                    "athlete": ath,
                    "ref_arm": str(cand["ref_arm"]),
                    "proposed_points": int(cand["proposed_points"]),
                    "v5_points": cand["v5_points"],
                    "v7_points": cand["v7_points"],
                    "neon_points": cand["neon_points"],
                    "event_type": str(cand["event_type"]),
                    "dispute_kind": str(cand["dispute_kind"]),
                    "has_prior_25s": has_prior,
                    "prior_desc": prior_desc,
                }
            )

    return all_clips


def _call_decision1_v2_clip(
    client: Any,
    clip_mp4_bytes: bytes,
    disp: dict[str, Any],
    *,
    t0: float,
    clip_dur: float,
    budget_guard: ReservedPricingBudgetGuard,
) -> dict[str, Any]:
    """Calls `gemini-decision-1` with V2 Sharp IBJJF Visual Rubric on one 8s masked clip."""
    res_amt = budget_guard.reserve(0.0015)
    recorded = False
    try:
        b64 = base64.b64encode(clip_mp4_bytes).decode("ascii")
        has_prior = bool(disp.get("has_prior_25s", False))
        questions = build_decision1_dispute_questions_v2(has_prior_25s=has_prior)
        arm = str(disp.get("ref_arm") or "right")
        ath = str(disp.get("athlete") or "A")
        prior_note = f" {disp['prior_desc']}" if disp.get("prior_desc") else ""
        context_text = (
            f"Masked IBJJF BJJ match clip ({t0:.1f}s to {t0 + clip_dur:.1f}s; scoreboard areas are masked black). "
            f"Target athlete: Athlete {ath} (scored by foreground referee's anatomical {arm.upper()} arm). "
            f"Candidate under review near t={float(disp['timestamp_sec']):.1f}s.{prior_note}\n"
        )

        t_start = time.perf_counter()
        res = None
        last_err = ""
        for attempt in range(3):
            try:
                res = client.decisions.create(
                    model=DECISION1_MODEL_ID,
                    input=[
                        {"type": "text", "text": context_text},
                        {"type": "video", "data": b64, "mime_type": "video/mp4"},
                    ],
                    questions=questions,
                )
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                low = last_err.lower()
                if "prohibited_content" in low or "input blocked" in low:
                    budget_guard.release(res_amt)
                    recorded = True
                    return {
                        **{k: disp[k] for k in ("dispute_key", "match_id", "dispute_kind", "timestamp_sec", "athlete", "ref_arm", "proposed_points", "v5_points", "v7_points", "neon_points", "has_prior_25s")},
                        "t0": t0,
                        "clip_dur": clip_dur,
                        "prompt_variant": "v2_sharp_ibjjf",
                        "blocked": True,
                        "error": last_err[:200],
                        "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                        "input_tokens": 0,
                        "cost_usd": 0.0,
                        "p_ref_confirms_points": 0.5,
                        "p_non_zero": 0.5,
                        "clip_points_choice": str(disp["proposed_points"]),
                        "clip_points_probs": {"0": 0.25, "2": 0.25, "3": 0.25, "4": 0.25},
                        "p_is_resignal_duplicate": 0.0,
                    }
                if attempt + 1 >= 3 or not _is_transient_error(exc):
                    raise
                time.sleep(1.0 * (attempt + 1))

        if res is None:
            raise RuntimeError(f"gemini-decision-1 V2 failed for {disp['dispute_key']}: {last_err}")

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        usage = getattr(res, "usage", None)
        in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
        cost_usd = budget_guard.record_decision1(in_tok, reserved_usd=res_amt)
        recorded = True

        ans = res.answers
        p_ref = float(ans["ref_confirms_points"].noul)
        cpc = ans["clip_points_choice"]
        probs = {str(k): round(float(v), 5) for k, v in dict(cpc.probabilities).items()}
        p0 = float(probs.get("0", 0.0))
        p_nz = round(max(0.0, min(1.0, 1.0 - p0)), 5)
        p_resig = float(ans["is_resignal_duplicate"].noul) if has_prior and "is_resignal_duplicate" in ans else 0.0

        return {
            **{k: disp[k] for k in ("dispute_key", "match_id", "dispute_kind", "timestamp_sec", "athlete", "ref_arm", "proposed_points", "v5_points", "v7_points", "neon_points", "has_prior_25s")},
            "t0": t0,
            "clip_dur": clip_dur,
            "prompt_variant": "v2_sharp_ibjjf",
            "blocked": False,
            "latency_ms": latency_ms,
            "input_tokens": in_tok,
            "cost_usd": cost_usd,
            "p_ref_confirms_points": round(p_ref, 5),
            "p_non_zero": p_nz,
            "clip_points_choice": str(cpc.choice),
            "clip_points_probs": probs,
            "p_is_resignal_duplicate": round(p_resig, 5),
        }
    finally:
        if not recorded:
            budget_guard.release(res_amt)


def run_stage_2a_decision1_v2(
    disputes: list[dict[str, Any]],
    *,
    cache_dir: Path = D1_V2_CACHE,
    max_budget_usd: float = 0.20,
    concurrency: int = 6,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Downloads each match once, slices all pending 8s masked clips, runs Decision-1 V2."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = _load_json_dir(cache_dir, "dispute_key")
    prior_spent = sum(float(d.get("cost_usd", 0.0)) for d in cached.values())
    guard = ReservedPricingBudgetGuard(
        max_budget_usd=max_budget_usd,
        initial_spent_tbl=prior_spent,
        initial_spent_cons=prior_spent,
    )
    guard.call_count = sum(1 for d in cached.values() if not d.get("blocked", False))

    by_match: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in disputes:
        if force_refresh or d["dispute_key"] not in cached:
            by_match[str(d["match_id"])].append(d)

    pending_clips = sum(len(v) for v in by_match.values())
    logger.info(
        "Stage 2a Decision-1 V2: %d cached, %d pending clips across %d matches | prior=$%.4f / cap=$%.2f",
        len(cached),
        pending_clips,
        len(by_match),
        prior_spent,
        max_budget_usd,
    )
    if pending_clips == 0:
        return cached, guard.snapshot()

    client = _make_v1beta_client()
    results = dict(cached)
    res_lock = threading.Lock()
    done_matches = 0
    total_matches = len(by_match)

    def _process_match(mid: str, m_disps: list[dict[str, Any]]) -> None:
        nonlocal done_matches
        uri = str(m_disps[0]["gcs_masked_uri"])
        assert_masked_uri(uri)
        with tempfile.TemporaryDirectory(prefix=f"rm_d1v2_{mid[:12]}_") as tmp_str:
            src_mp4 = Path(tmp_str) / "masked_src.mp4"
            try:
                download_masked_gcs_video(uri, src_mp4)
                for disp in m_disps:
                    clip_bytes, t0, clip_dur = cut_masked_dispute_clip_mp4(
                        src_mp4,
                        float(disp["timestamp_sec"]),
                        float(disp["duration_sec"]),
                        half_window_sec=4.0,
                        width=768,
                        fps=3,
                    )
                    verdict = _call_decision1_v2_clip(
                        client,
                        clip_bytes,
                        disp,
                        t0=t0,
                        clip_dur=clip_dur,
                        budget_guard=guard,
                    )
                    out_p = cache_dir / f"{disp['dispute_key']}.json"
                    _atomic_write_json(out_p, verdict)
                    with res_lock:
                        results[disp["dispute_key"]] = verdict
            finally:
                with contextlib.suppress(OSError):
                    src_mp4.unlink(missing_ok=True)
        with res_lock:
            done_matches += 1
            if done_matches % 20 == 0 or done_matches == total_matches:
                logger.info(
                    "[Stage 2a %d/%d matches] total_clips=%d spent=$%.4f/$%.2f",
                    done_matches,
                    total_matches,
                    len(results),
                    guard.spent_pricing_table_usd,
                    max_budget_usd,
                )

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = {pool.submit(_process_match, mid, m_disps): mid for mid, m_disps in sorted(by_match.items())}
        for fut in as_completed(futs):
            mid = futs[fut]
            try:
                fut.result()
            except BudgetExceededError as exc:
                logger.warning("Stage 2a budget cap hit at %s: %s", mid, exc)
                break
            except Exception:
                logger.exception("Stage 2a failed on match %s", mid)

    return results, guard.snapshot()


# ---------------------------------------------------------------------------
# Stage 2b: Targeted 8fps Composite Referee-Zoom Event Verification
# ---------------------------------------------------------------------------


def select_stage2b_zoom8_targets(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    all_disputes: list[dict[str, Any]],
    d1_v2_by_key: dict[str, dict[str, Any]],
    v71_cached: dict[str, dict[str, Any]],
    *,
    max_windows_per_match: int = 3,
) -> list[dict[str, Any]]:
    """Strictly causal selection & ranking of matches for targeted 1-3 clip 8fps dispute zoom."""
    disps_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in all_disputes:
        disps_by_mid[str(d["match_id"])].append(d)

    targets: list[dict[str, Any]] = []
    for r in records:
        mid = str(r["match_id"])
        m_disps = disps_by_mid.get(mid) or []
        if not m_disps:
            continue

        ev5 = ctx_v5["cv_by_id"][mid]
        ev7 = ctx_v7["cv_by_id"][mid]
        ne = ctx_v5["neon_san_by_id"][mid]
        na, nb = sum_event_points(ne)
        v5_tot = ev5.cv_pts_a + ev5.cv_pts_b
        v7_tot = ev7.cv_pts_a + ev7.cv_pts_b
        n_tot = na + nb
        max_tot = max(v5_tot, v7_tot, n_tot)

        diff_v5 = max(abs(v5_tot - n_tot), abs(ev5.cv_pts_a - na), abs(ev5.cv_pts_b - nb))
        diff_v7 = max(abs(v7_tot - n_tot), abs(ev7.cv_pts_a - na), abs(ev7.cv_pts_b - nb))
        max_diff = max(diff_v5, diff_v7)

        # Score each individual dispute clip causally (zero GT!)
        scored_clips: list[tuple[float, dict[str, Any]]] = []
        for d in m_disps:
            v = d1_v2_by_key.get(d["dispute_key"]) or {}
            p_nz = float(v.get("p_non_zero", 0.5))
            ambig = 0.25 < p_nz < 0.75
            kind = str(d["dispute_kind"])

            c_score = 0.0
            if kind in ("neon_only", "cv_both_only", "v5_only", "v7_only"):
                c_score += 3.0
            elif kind == "val_disagree":
                c_score += 2.6
            elif kind == "partial_cv_miss":
                c_score += 2.2
            elif kind == "low_guard_agreed":
                # Only escalate an agreed low-scoring clip if Decision-1 V2 suspects a reset FP!
                if p_nz < 0.55:
                    c_score += 2.8 + (0.55 - p_nz) * 3.0
                else:
                    continue

            if ambig:
                c_score += 2.5 - abs(p_nz - 0.50) * 2.0
            elif kind in ("neon_only", "cv_both_only", "v5_only", "v7_only") and max_diff >= 2:
                c_score += 1.5
            # Extra bump if D1 V2 strongly disagrees with Neon or CV on a low/mid bout
            if kind == "neon_only" and p_nz < 0.35:
                c_score += 1.0
            if kind in ("cv_both_only", "v5_only", "v7_only") and p_nz > 0.65:
                c_score += 1.2

            scored_clips.append((c_score, {**d, "d1_v2_p_non_zero": p_nz, "d1_v2_choice": v.get("clip_points_choice")}))

        if not scored_clips:
            continue

        scored_clips.sort(key=lambda x: (-x[0], float(x[1]["timestamp_sec"])))
        chosen_clips = [c for _, c in scored_clips[:max_windows_per_match]]
        chosen_clips.sort(key=lambda x: float(x["timestamp_sec"]))

        already_in_high_var = (
            mid in v71_cached
            or mid in ctx_v5["prior_hf5_by_id"]
            or mid in ctx_v5["chunked_by_id"]
        )
        has_ambig = any(0.25 < float(c["d1_v2_p_non_zero"]) < 0.75 for c in chosen_clips)
        is_low_mid = max_tot <= 10

        # Eligibility gate: must have real uncertainty or >= 2pt disagreement
        if not (has_ambig or max_diff >= 2 or any(c["dispute_kind"] == "low_guard_agreed" for c in chosen_clips)):
            continue

        # Match priority: heavily prioritize uncovered low/mid disputed bouts first!
        m_prio = 0.0
        if not already_in_high_var:
            m_prio += 10.0
        if is_low_mid:
            m_prio += 4.0
        m_prio += min(float(max_diff), 6.0) * 1.5
        if has_ambig:
            m_prio += 3.0
        m_prio += sum(s for s, _ in scored_clips[:max_windows_per_match]) * 0.4
        # Slight bonus for 1-2 clip matches (cheaper per error point fixed!)
        if len(chosen_clips) <= 2:
            m_prio += 0.8

        # Build 10s windows [ts - 5.0, ts + 5.0]
        dur = float(ev5.duration_sec)
        windows: list[dict[str, Any]] = []
        for c in chosen_clips:
            ts = float(c["timestamp_sec"])
            t0 = max(0.0, round(ts - 5.0, 2))
            t1 = min(dur, round(max(t0 + 4.0, ts + 5.0), 2))
            windows.append(
                {
                    "t0": t0,
                    "t1": t1,
                    "center_sec": ts,
                    "dispute_key": c["dispute_key"],
                    "dispute_kind": c["dispute_kind"],
                    "athlete": c["athlete"],
                    "ref_arm": c["ref_arm"],
                    "proposed_points": c["proposed_points"],
                    "v5_points": c["v5_points"],
                    "v7_points": c["v7_points"],
                    "neon_points": c["neon_points"],
                    "d1_v2_p_non_zero": c["d1_v2_p_non_zero"],
                    "d1_v2_choice": c["d1_v2_choice"],
                }
            )

        targets.append(
            {
                "match_id": mid,
                "priority": round(m_prio, 4),
                "already_in_high_var": already_in_high_var,
                "is_low_mid": is_low_mid,
                "max_diff": max_diff,
                "has_ambig": has_ambig,
                "windows": windows,
            }
        )

    targets.sort(key=lambda x: (-float(x["priority"]), x["match_id"]))
    return targets


def build_zoom8_dispute_prompt(
    cv_ev: CVMatchEvidence,
    windows: list[dict[str, Any]],
    window_reel_map: list[dict[str, Any]],
    identity_header: dict[str, str],
) -> str:
    """Focused 8fps composite referee-zoom prompt adjudicating ONLY 1 to 3 disputed 10s event clips."""
    a_attire = identity_header.get("athlete_a_attire") or "Athlete A (referee right arm / wristband side)"
    b_attire = identity_header.get("athlete_b_attire") or "Athlete B (referee left arm / bare wrist side)"
    wb_arm = identity_header.get("wristband_arm") or "right"

    w_lines: list[str] = []
    for wm, win in zip(window_reel_map, windows, strict=False):
        wi = int(wm["window_idx"])
        gt0, gt1 = float(wm["global_t0"]), float(wm["global_t1"])
        rt0, rt1 = float(wm["reel_t0"]), float(wm["reel_t1"])
        hyp_parts: list[str] = []
        if win.get("v5_points") is not None:
            hyp_parts.append(f"CV_v5=+{win['v5_points']}")
        else:
            hyp_parts.append("CV_v5=0")
        if win.get("v7_points") is not None:
            hyp_parts.append(f"CV_v7=+{win['v7_points']}")
        else:
            hyp_parts.append("CV_v7=0")
        if win.get("neon_points") is not None:
            hyp_parts.append(f"Neon=+{win['neon_points']}")
        else:
            hyp_parts.append("Neon=0")
        w_lines.append(
            f"  * Window W{wi} (dispute_key=`{win['dispute_key']}`): reel {rt0:4.1f}s-{rt1:4.1f}s -> "
            f"GLOBAL {gt0:5.1f}s-{gt1:5.1f}s ({format_mmss(gt0)}-{format_mmss(gt1)}) | "
            f"Candidate near t={float(win['center_sec']):.1f}s Ath {win['athlete']} (ref {win['ref_arm']} arm) | "
            f"Competing detectors: {', '.join(hyp_parts)}"
        )

    return (
        f"You are the Chief IBJJF Black-Belt Video Assistant Referee (VAR) conducting a targeted 8 fps "
        f"(125ms frame spacing) split-screen dispute audit of {len(windows)} disputed 10-second clips from "
        f"a masked {cv_ev.uniform} BJJ match (bout duration {cv_ev.duration_sec:.1f}s).\n\n"
        "SPLIT-SCREEN LAYOUT:\n"
        "- LEFT PANEL: Zoomed tracking view centered on the foreground center referee's upper body and hands.\n"
        "- RIGHT PANEL: Full masked mat showing both athletes' grappling positions and 3.0s stabilizations.\n"
        "- Top-left yellow overlay `W{k} t=XXX.Xs` shows the exact window index and GLOBAL match timestamp.\n\n"
        "LOCKED ATHLETE IDENTITY:\n"
        f"- Athlete A: {a_attire}\n"
        f"- Athlete B: {b_attire}\n"
        f"- Referee arm mapping: Athlete A = foreground referee's ANATOMICAL RIGHT ARM (wristband arm: {wb_arm}); "
        "Athlete B = foreground referee's ANATOMICAL LEFT ARM (bare wrist).\n\n"
        "ADJUDICATION PROTOCOL (ONE VERDICT PER WINDOW W0..Wk):\n"
        "1. Inspect the LEFT PANEL at 125ms resolution: does the foreground center referee raise ONE arm "
        "clearly ABOVE shoulder height holding 2, 3, or 4 distinct separated fingers steady?\n"
        "2. Cross-check the RIGHT PANEL: does the raised finger count match a real 3.0s stabilized IBJJF "
        "scoring transition (+2 takedown/sweep/knee_on_belly, +3 guard_pass, +4 mount/back_control) "
        "for the athlete matching that anatomical arm?\n"
        "3. REJECT (output `is_valid_new_score=false`, `points=0`) ALL non-scoring gestures:\n"
        "   - Horizontal side-arm open-palm/thumb advantage (`advantage_0pt`),\n"
        "   - Out-of-bounds center reset push, pointing at edge/gi, Parou stop, point-cancel wave, "
        "closed-fist penalty, winner hand-raise (`reset_stop_0pt`),\n"
        "   - Repeat reminder re-signal of an already-counted score (`resignal_duplicate_0pt`),\n"
        "   - Background-mat referee or scoreless grappling (`no_score_0pt`).\n"
        "4. ONLY if a genuinely separate second scoring transition AND distinct second overhead finger "
        "signal occurs inside the same 10s window (e.g. +3 guard_pass followed by +4 mount), report that "
        "second event in `extra_combo_events`; otherwise leave `extra_combo_events` empty.\n"
        "5. Do NOT blindly trust any detector hypothesis above; rely strictly on the 8fps video frames.\n\n"
        "DISPUTED WINDOWS TO ADJUDICATE:\n"
        + "\n".join(w_lines)
        + "\n\nReturn strict JSON matching the schema with EXACTLY one entry in `verdicts` per window "
        "(copying `window_idx` and `dispute_key` verbatim)."
    )


def run_single_match_zoom8_dispute(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    identity_header: dict[str, str],
    target_spec: dict[str, Any],
    *,
    fx_dir: Path,
    cache_dir: Path,
    client: Any,
    budget_guard: ReservedPricingBudgetGuard,
    model: str = "gemini-4-neon",
    fps: int = 8,
    media_resolution: str = "medium",
    thinking_level: str = "high",
    service_tier: str = "flex",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Renders 1-3 disputed 10s clips at 8fps composite referee-zoom and adjudicates via Neon."""
    safe_uri = assert_strict_cal_masked(record)
    mid = str(record["match_id"])
    cache_path = cache_dir / f"{mid}.json"
    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    windows = list(target_spec["windows"])
    est_reserve = 0.045 + 0.015 * len(windows)
    if service_tier.strip().lower() != "flex":
        est_reserve *= 1.8
    res_amt = budget_guard.reserve(est_reserve)
    recorded = False

    ref_tracks = load_fx2_referee_boxes(mid, fx_dir)
    t_match0 = time.perf_counter()

    try:
        with tempfile.TemporaryDirectory(prefix=f"rm_z8d_{mid[:12]}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            raw_dl = tmp_dir / "masked_src.mp4"
            reel_mp4 = tmp_dir / "dispute_8fps_noaudio.mp4"
            up_name = ""
            try:
                download_masked_gcs_video(safe_uri, raw_dl)
                reel_meta = render_composite_refzoom_reel_5fps(
                    raw_dl,
                    reel_mp4,
                    windows,
                    ref_tracks,
                    fps=fps,
                )
                with contextlib.suppress(OSError):
                    raw_dl.unlink(missing_ok=True)

                prompt = build_zoom8_dispute_prompt(
                    cv_ev,
                    windows,
                    reel_meta["window_reel_map"],
                    identity_header,
                )

                t_api0 = time.perf_counter()
                uploaded = _upload_wait_active(client, reel_mp4)
                up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
                up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

                req_tier = (service_tier or "flex").strip().lower()
                actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"
                video_input: dict[str, Any] = {
                    "type": "video",
                    "uri": up_uri,
                    "mime_type": "video/mp4",
                    "processing": {"fps": float(fps), "content_layers": ["frames"]},
                    "resolution": (media_resolution or "medium").strip().lower(),
                }
                kwargs: dict[str, Any] = {
                    "model": model,
                    "input": [video_input, {"type": "text", "text": prompt}],
                    "generation_config": {
                        "temperature": 0.1,
                        "thinking_level": (thinking_level or "high").strip().lower(),
                    },
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": ZOOM8_DISPUTE_RESPONSE_SCHEMA,
                    },
                    "background": True,
                }
                if actual_tier in ("flex", "priority"):
                    kwargs["service_tier"] = actual_tier

                def _submit_and_poll(call_kw: dict[str, Any], poll_s: float) -> Any:
                    inter = _call_with_retries(lambda: client.interactions.create(**call_kw))
                    st = str(_interaction_field(inter, "status") or "").strip().lower()
                    cur_id = str(_interaction_field(inter, "id") or "").strip()
                    dl = time.monotonic() + poll_s
                    while st and st != "completed" and cur_id:
                        if st in _TERMINAL_POLL_STATUSES:
                            raise RuntimeError(f"zoom8 interaction {cur_id} terminated status={st}")
                        if time.monotonic() >= dl:
                            raise TimeoutError(f"zoom8 interaction {cur_id} timed out")
                        time.sleep(2.5)
                        inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
                        st = str(_interaction_field(inter, "status") or "").strip().lower()
                    return inter

                try:
                    interaction = _submit_and_poll(kwargs, 240.0 if actual_tier == "flex" else 600.0)
                except Exception as exc:
                    if actual_tier == "flex":
                        logger.warning("zoom8 flex failed on %s (%s); retrying standard.", mid, exc)
                        std_kw = {k: v for k, v in kwargs.items() if k != "service_tier"}
                        actual_tier = "standard"
                        interaction = _submit_and_poll(std_kw, 600.0)
                    else:
                        raise

                api_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
                raw_text = extract_interaction_text(interaction)
                parsed = parse_json_lenient(raw_text)
                in_tok, out_tok, th_tok = extract_interaction_usage(interaction)
                costs = budget_guard.record_model(
                    model, in_tok, out_tok, th_tok, service_tier=actual_tier, reserved_usd=res_amt
                )
                recorded = True

                # Sanitize verdicts and map cleanly by dispute_key
                verdicts_raw = parsed.get("verdicts") if isinstance(parsed, dict) else []
                verdicts_by_key: dict[str, dict[str, Any]] = {}
                for wi, win in enumerate(windows):
                    dkey = str(win["dispute_key"])
                    matched_v = None
                    for vr in verdicts_raw or []:
                        if isinstance(vr, dict) and (
                            str(vr.get("dispute_key") or "") == dkey or int(vr.get("window_idx", -1)) == wi
                        ):
                            matched_v = vr
                            break
                    if matched_v is not None:
                        pts = int(matched_v.get("points", 0) or 0)
                        is_val = bool(matched_v.get("is_valid_new_score", False)) and pts in VALID_POINT_VALUES
                        if not is_val:
                            pts = 0
                        verdicts_by_key[dkey] = {
                            "window_idx": wi,
                            "dispute_key": dkey,
                            "is_valid_new_score": is_val,
                            "points": pts,
                            "athlete": str(matched_v.get("athlete") or win["athlete"]),
                            "ref_arm": str(matched_v.get("ref_arm") or win["ref_arm"]),
                            "event_type": str(matched_v.get("event_type") or ("no_score_0pt" if pts == 0 else "takedown")),
                            "timestamp_sec": round(float(matched_v.get("timestamp_sec") or win["center_sec"]), 1),
                            "confidence": round(float(matched_v.get("confidence") or 0.5), 4),
                            "evidence": str(matched_v.get("evidence") or "")[:300],
                        }

                extra_combos: list[dict[str, Any]] = []
                for ex in (parsed.get("extra_combo_events") or []) if isinstance(parsed, dict) else []:
                    if not isinstance(ex, dict):
                        continue
                    pts = int(ex.get("points", 0) or 0)
                    ath = str(ex.get("athlete") or "")
                    if pts in VALID_POINT_VALUES and ath in ("A", "B"):
                        extra_combos.append(
                            {
                                "window_idx": int(ex.get("window_idx", 0) or 0),
                                "timestamp_sec": round(float(ex.get("timestamp_sec") or 0.0), 1),
                                "athlete": ath,
                                "ref_arm": str(ex.get("ref_arm") or ("right" if ath == "A" else "left")),
                                "points": pts,
                                "event_type": str(ex.get("event_type") or "mount"),
                                "confidence": round(float(ex.get("confidence") or 0.7), 4),
                                "evidence": str(ex.get("evidence") or "")[:300],
                            }
                        )

                result = {
                    "match_id": mid,
                    "mode": "zoom8_dispute_events",
                    "gcs_masked_uri": safe_uri,
                    "model": model,
                    "fps": int(fps),
                    "media_resolution": media_resolution,
                    "thinking_level": thinking_level,
                    "service_tier": actual_tier,
                    "n_windows": len(windows),
                    "windows": windows,
                    "reel_meta": reel_meta,
                    "latency_ms": round((time.perf_counter() - t_match0) * 1000.0, 2),
                    "api_latency_ms": api_ms,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thought_tokens": th_tok,
                    "estimated_cost_usd": costs["estimated_cost_usd"],
                    "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
                    "raw_parsed": parsed,
                    "verdicts_by_key": verdicts_by_key,
                    "extra_combo_events": extra_combos,
                    "from_cache": False,
                }
                _atomic_write_json(cache_path, result)
                return result
            finally:
                if up_name:
                    with contextlib.suppress(Exception):
                        client.files.delete(name=up_name)
                for p in (raw_dl, reel_mp4):
                    with contextlib.suppress(OSError):
                        p.unlink(missing_ok=True)
    finally:
        if not recorded:
            budget_guard.release(res_amt)


def run_stage_2b_zoom8(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    targets: list[dict[str, Any]],
    *,
    fx_dir: Path = DEFAULT_FX2,
    cache_dir: Path = ZOOM8_CACHE,
    max_budget_usd: float = 4.40,
    concurrency: int = 4,
    service_tier: str = "flex",
    limit: int | None = None,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = _load_json_dir(cache_dir, "match_id")
    prior_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in existing.values())
    prior_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in existing.values())
    guard = ReservedPricingBudgetGuard(
        max_budget_usd=max_budget_usd,
        initial_spent_tbl=prior_tbl,
        initial_spent_cons=prior_cons,
    )
    guard.call_count = len(existing)

    rec_by_id = {str(r["match_id"]): r for r in records}
    selected = targets[:limit] if limit else targets
    pending = [t for t in selected if force_refresh or t["match_id"] not in existing]
    logger.info(
        "Stage 2b 8fps Dispute Zoom: %d cached, %d pending / %d targets | prior_tbl=$%.4f / cap=$%.2f",
        len(existing),
        len(pending),
        len(selected),
        prior_tbl,
        max_budget_usd,
    )
    if not pending:
        return existing, guard.snapshot()

    client = _make_interactions_client()
    results = dict(existing)

    def _worker(idx_t: tuple[int, dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
        idx, tspec = idx_t
        mid = str(tspec["match_id"])
        rec = rec_by_id[mid]
        try:
            res = run_single_match_zoom8_dispute(
                rec,
                ctx_v5["cv_by_id"][mid],
                ctx_v5["id_header_by_id"][mid],
                tspec,
                fx_dir=fx_dir,
                cache_dir=cache_dir,
                client=client,
                budget_guard=guard,
                service_tier=service_tier,
                force_refresh=force_refresh,
            )
            vsum = ", ".join(
                f"{v['athlete']}:+{v['points']}({v['event_type']})"
                for v in (res.get("verdicts_by_key") or {}).values()
            )
            logger.info(
                "[2b %d/%d %dw %s] %s [%s] in=%d out=%d th=%d tbl=$%.4f tot=$%.2f/$%.2f lat=%.1fs",
                idx + 1,
                len(pending),
                res.get("n_windows", 0),
                res.get("service_tier", service_tier),
                mid,
                vsum,
                res.get("input_tokens", 0),
                res.get("output_tokens", 0),
                res.get("thought_tokens", 0),
                res.get("pricing_table_cost_usd", 0.0),
                guard.spent_pricing_table_usd,
                max_budget_usd,
                float(res.get("latency_ms", 0.0)) / 1000.0,
            )
            return mid, res
        except BudgetExceededError as exc:
            logger.warning("Stage 2b budget cap reached before %s: %s", mid, exc)
            return mid, None
        except Exception:
            logger.exception("Stage 2b failed on %s", mid)
            return mid, None

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = [pool.submit(_worker, (i, t)) for i, t in enumerate(pending)]
        for fut in as_completed(futs):
            mid, res = fut.result()
            if res is not None:
                results[mid] = res

    return results, guard.snapshot()


# ---------------------------------------------------------------------------
# Stage 2c: Expanded Tier-3 gemini-4-carbon (Reusing Existing 44 Matches)
# ---------------------------------------------------------------------------


def select_stage2c_carbon_targets(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    existing_t3: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Strictly causal ranking of remaining disputed matches not in existing tier3_carbon (44)."""
    targets: list[dict[str, Any]] = []
    for r in records:
        mid = str(r["match_id"])
        if mid in existing_t3:
            continue
        ev5 = ctx_v5["cv_by_id"][mid]
        ev7 = ctx_v7["cv_by_id"][mid]
        ne = ctx_v5["neon_san_by_id"][mid]
        na, nb = sum_event_points(ne)
        n_tot = na + nb
        v5_a, v5_b = ev5.cv_pts_a, ev5.cv_pts_b
        v7_a, v7_b = ev7.cv_pts_a, ev7.cv_pts_b
        v5_tot, v7_tot = v5_a + v5_b, v7_a + v7_b

        diff_v5 = max(abs(v5_tot - n_tot), abs(v5_a - na), abs(v5_b - nb))
        diff_v7 = max(abs(v7_tot - n_tot), abs(v7_a - na), abs(v7_b - nb))
        diff_cv = max(abs(v5_tot - v7_tot), abs(v5_a - v7_a), abs(v5_b - v7_b))
        max_diff = max(diff_v5, diff_v7)

        cond_ge2 = max_diff >= 2
        cond_nz_dis = (n_tot > 0) and ((v7_a != na) or (v7_b != nb) or (v5_a != na) or (v5_b != nb))
        if not (cond_ge2 or cond_nz_dis):
            continue

        max_tot = max(v5_tot, v7_tot, n_tot)
        prio = max_diff * 2.5 + diff_cv * 0.8 + (2.0 if max_tot <= 9 else 1.2)
        if cond_ge2:
            prio += 3.0
        targets.append(
            {
                "match_id": mid,
                "priority": round(prio, 4),
                "max_diff": max_diff,
                "v5_pts": [v5_a, v5_b],
                "v7_pts": [v7_a, v7_b],
                "neon_pts": [na, nb],
            }
        )
    targets.sort(key=lambda x: (-float(x["priority"]), x["match_id"]))
    return targets


def run_single_match_carbon_expanded(
    record: dict[str, Any],
    cv_ev: CVMatchEvidence,
    neon_sanitized_events: list[dict[str, Any]],
    d1_verdicts: list[dict[str, Any]],
    *,
    cache_dir: Path,
    client: Any,
    budget_guard: ReservedPricingBudgetGuard,
    model: str = CARBON_MODEL_ID,
    thinking_level: str = "medium",
    service_tier: str = "flex",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Runs gemini-4-carbon with flex-to-standard fallback, masked-only check, and atomic cache."""
    safe_uri = assert_strict_cal_masked(record)
    mid = str(record["match_id"])
    cache_path = cache_dir / f"{mid}.json"
    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    est_reserve = 0.08 if service_tier.strip().lower() == "flex" else 0.14
    res_amt = budget_guard.reserve(est_reserve)
    recorded = False

    try:
        with tempfile.TemporaryDirectory(prefix=f"rm_t3exp_{mid[:12]}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            raw_dl = tmp_dir / "masked_src.mp4"
            upload_mp4 = tmp_dir / "upload_masked_noaudio.mp4"
            up_name = ""
            try:
                download_masked_gcs_video(safe_uri, raw_dl)
                prepare_mode_b_video(raw_dl, upload_mp4, max_mb=38.0, target_height=720, target_fps=15)
                with contextlib.suppress(OSError):
                    raw_dl.unlink(missing_ok=True)

                prompt = build_tier3_carbon_forensic_prompt(cv_ev, neon_sanitized_events, d1_verdicts)
                t0 = time.perf_counter()
                uploaded = _upload_wait_active(client, upload_mp4)
                up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
                up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

                gen_cfg: dict[str, Any] = {"temperature": 0.1}
                if thinking_level:
                    gen_cfg["thinking_level"] = thinking_level

                kwargs: dict[str, Any] = {
                    "model": model,
                    "input": [
                        {
                            "type": "video",
                            "uri": up_uri,
                            "mime_type": "video/mp4",
                            "processing": "agentic",
                        },
                        {"type": "text", "text": prompt},
                    ],
                    "generation_config": gen_cfg,
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": CARBON_TIER3_RESPONSE_SCHEMA,
                    },
                    "background": True,
                }
                req_tier = (service_tier or "flex").strip().lower()
                actual_tier = req_tier if req_tier in ("flex", "priority") else "standard"
                if actual_tier in ("flex", "priority"):
                    kwargs["service_tier"] = actual_tier

                def _submit_and_poll(call_kw: dict[str, Any], poll_s: float) -> Any:
                    inter = _call_with_retries(lambda: client.interactions.create(**call_kw))
                    st = str(_interaction_field(inter, "status") or "").strip().lower()
                    cur_id = str(_interaction_field(inter, "id") or "").strip()
                    dl = time.monotonic() + poll_s
                    while st and st != "completed" and cur_id:
                        if st in _TERMINAL_POLL_STATUSES:
                            raise RuntimeError(f"Carbon interaction {cur_id} terminated status={st}")
                        if time.monotonic() >= dl:
                            raise TimeoutError(f"Carbon interaction {cur_id} timed out")
                        time.sleep(3.5)
                        inter = _call_with_retries(lambda _id=cur_id: client.interactions.get(id=_id))
                        st = str(_interaction_field(inter, "status") or "").strip().lower()
                    return inter

                try:
                    interaction = _submit_and_poll(kwargs, 300.0 if actual_tier == "flex" else 900.0)
                except Exception as exc:
                    if actual_tier == "flex":
                        logger.warning("Carbon flex unavailable on %s (%s); falling back to standard.", mid, exc)
                        std_kw = {k: v for k, v in kwargs.items() if k != "service_tier"}
                        actual_tier = "standard"
                        interaction = _submit_and_poll(std_kw, 900.0)
                    else:
                        raise

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_text = extract_interaction_text(interaction)
                parsed = parse_json_lenient(raw_text)
                in_tok, out_tok, th_tok = extract_interaction_usage(interaction)
                costs = budget_guard.record_model(
                    model, in_tok, out_tok, th_tok, service_tier=actual_tier, reserved_usd=res_amt
                )
                recorded = True

                sanitized = sanitize_carbon_events(parsed, cv_ev.duration_sec)
                result = {
                    "match_id": mid,
                    "mode": "tier3_carbon_expanded",
                    "gcs_masked_uri": safe_uri,
                    "model": model,
                    "thinking_level": thinking_level,
                    "service_tier": actual_tier,
                    "latency_ms": latency_ms,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thought_tokens": th_tok,
                    "estimated_cost_usd": costs["estimated_cost_usd"],
                    "pricing_table_cost_usd": costs["pricing_table_cost_usd"],
                    "raw_parsed": parsed,
                    "sanitized_events": sanitized,
                    "from_cache": False,
                }
                _atomic_write_json(cache_path, result)
                return result
            finally:
                if up_name:
                    with contextlib.suppress(Exception):
                        client.files.delete(name=up_name)
                for p in (raw_dl, upload_mp4):
                    with contextlib.suppress(OSError):
                        p.unlink(missing_ok=True)
    finally:
        if not recorded:
            budget_guard.release(res_amt)


def run_stage_2c_carbon_expanded(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    targets: list[dict[str, Any]],
    d1_v2_by_key: dict[str, dict[str, Any]],
    *,
    cache_dir: Path = CARBON_EXP_CACHE,
    max_budget_usd: float = 4.40,
    concurrency: int = 4,
    thinking_level: str = "medium",
    service_tier: str = "flex",
    limit: int | None = None,
    force_refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = _load_json_dir(cache_dir, "match_id")
    prior_tbl = sum(float(d.get("pricing_table_cost_usd", 0.0)) for d in existing.values())
    prior_cons = sum(float(d.get("estimated_cost_usd", 0.0)) for d in existing.values())
    guard = ReservedPricingBudgetGuard(
        max_budget_usd=max_budget_usd,
        initial_spent_tbl=prior_tbl,
        initial_spent_cons=prior_cons,
    )
    guard.call_count = len(existing)

    rec_by_id = {str(r["match_id"]): r for r in records}
    d1_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in d1_v2_by_key.values():
        d1_by_mid[str(v["match_id"])].append(v)

    selected = targets[:limit] if limit else targets
    pending = [t for t in selected if force_refresh or t["match_id"] not in existing]
    logger.info(
        "Stage 2c Carbon Expanded: %d cached, %d pending / %d targets | prior_tbl=$%.4f / cap=$%.2f",
        len(existing),
        len(pending),
        len(selected),
        prior_tbl,
        max_budget_usd,
    )
    if not pending:
        return existing, guard.snapshot()

    client = _make_interactions_client()
    results = dict(existing)

    def _worker(idx_t: tuple[int, dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
        idx, tspec = idx_t
        mid = str(tspec["match_id"])
        rec = rec_by_id[mid]
        try:
            res = run_single_match_carbon_expanded(
                rec,
                ctx_v5["cv_by_id"][mid],
                ctx_v5["neon_san_by_id"][mid],
                d1_by_mid.get(mid) or [],
                cache_dir=cache_dir,
                client=client,
                budget_guard=guard,
                thinking_level=thinking_level,
                service_tier=service_tier,
                force_refresh=force_refresh,
            )
            ca, cb = sum_event_points(res.get("sanitized_events") or [])
            logger.info(
                "[2c %d/%d %s] %s v5=%s v7=%s neon=%s carbon=(%d,%d) in=%d out=%d th=%d tbl=$%.4f tot=$%.2f/$%.2f lat=%.1fs",
                idx + 1,
                len(pending),
                res.get("service_tier", service_tier),
                mid,
                tspec["v5_pts"],
                tspec["v7_pts"],
                tspec["neon_pts"],
                ca,
                cb,
                res.get("input_tokens", 0),
                res.get("output_tokens", 0),
                res.get("thought_tokens", 0),
                res.get("pricing_table_cost_usd", 0.0),
                guard.spent_pricing_table_usd,
                max_budget_usd,
                float(res.get("latency_ms", 0.0)) / 1000.0,
            )
            return mid, res
        except BudgetExceededError as exc:
            logger.warning("Stage 2c budget cap reached before %s: %s", mid, exc)
            return mid, None
        except Exception:
            logger.exception("Stage 2c failed on %s", mid)
            return mid, None

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
        futs = [pool.submit(_worker, (i, t)) for i, t in enumerate(pending)]
        for fut in as_completed(futs):
            mid, res = fut.result()
            if res is not None:
                results[mid] = res

    return results, guard.snapshot()


# ---------------------------------------------------------------------------
# Stage Eval: Multi-Voter Event Arbitration & Nested LOVO / LOFO Evaluation
# ---------------------------------------------------------------------------


def _match_event_near(
    events: list[dict[str, Any]],
    athlete: str,
    ts: float,
    window_sec: float = 8.0,
) -> dict[str, Any] | None:
    best = None
    best_dt = 1e9
    for e in events:
        if str(e.get("athlete") or "") != athlete:
            continue
        dt = abs(float(e.get("timestamp_sec", 0.0)) - ts)
        if dt <= window_sec and dt < best_dt:
            best_dt = dt
            best = e
    return best


def _resolve_match_arbitration_candidates(
    rec: dict[str, Any],
    ev_bk: CVMatchEvidence,
    ev_other: CVMatchEvidence,
    traj: Any,
    neon_san: list[dict[str, Any]],
    base_row: dict[str, Any],
    base_events: list[dict[str, Any]],
    carbon_all: dict[str, dict[str, Any]],
    d1_v2_match_list: list[dict[str, Any]],
    zoom8_doc: dict[str, Any] | None,
    v71_doc: dict[str, Any] | None,
    chunked_doc: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Computes candidate arbitration strategies for one match (strictly zero GT access)."""
    mid = str(rec["match_id"])
    dur = float(ev_bk.duration_sec)
    cv_bk_evs = _extract_cv_point_events(ev_bk)
    cv_ot_evs = _extract_cv_point_events(ev_other)
    cv_a, cv_b = ev_bk.cv_pts_a, ev_bk.cv_pts_b
    cv_tot = cv_a + cv_b
    na, nb = sum_event_points(neon_san)

    carbon_doc = carbon_all.get(mid)
    carbon_san = (
        sanitize_carbon_events(carbon_doc.get("raw_parsed") or {}, dur)
        if carbon_doc is not None
        else None
    )
    ca, cb = sum_event_points(carbon_san) if carbon_san is not None else (None, None)

    z8_verdicts = list((zoom8_doc.get("verdicts_by_key") or {}).values()) if zoom8_doc else []
    z8_extras = list(zoom8_doc.get("extra_combo_events") or []) if zoom8_doc else []

    def _d1_near(ath: str, ts: float) -> dict[str, Any] | None:
        best = None
        best_dt = 1e9
        for v in d1_v2_match_list:
            if str(v.get("athlete")) != ath:
                continue
            dt = abs(float(v.get("timestamp_sec", 0.0)) - ts)
            if dt <= 5.5 and dt < best_dt:
                best_dt = dt
                best = v
        return best

    def _z8_near(ath: str, ts: float) -> dict[str, Any] | None:
        best = None
        best_dt = 1e9
        for v in z8_verdicts:
            # Match by timestamp regardless of verdict athlete if verdict rejected (athlete=="none")
            v_ath = str(v.get("athlete") or "")
            if v_ath not in (ath, "none"):
                # Also match via dispute_key athlete prefix
                parts = str(v.get("dispute_key") or "").split("__")
                if len(parts) < 2 or parts[1] != ath:
                    continue
            dt = abs(float(v.get("timestamp_sec", 0.0)) - ts)
            if dt <= 6.5 and dt < best_dt:
                best_dt = dt
                best = v
        return best

    # Base starting points (already includes Tier 4/5 adaptive VAR when escalated!)
    base_pts = (int(base_row["pred_pts"][0]), int(base_row["pred_pts"][1]))
    base_cost_cons = float(base_row["estimated_cost_usd"])
    base_cost_tbl = float(base_row["pricing_table_cost_usd"])
    base_lat = float(base_row["latency_sec"])
    has_high_var = (v71_doc is not None) or (chunked_doc is not None)

    # Extra cost for newly invoked Track 2 modules
    d1_v2_cost = sum(float(v.get("cost_usd", 0.0)) for v in d1_v2_match_list)
    z8_cost_tbl = float(zoom8_doc.get("pricing_table_cost_usd", 0.0)) if zoom8_doc else 0.0
    z8_cost_cons = float(zoom8_doc.get("estimated_cost_usd", 0.0)) if zoom8_doc else 0.0
    c_cost_tbl = float(carbon_doc.get("pricing_table_cost_usd", 0.0)) if carbon_doc else 0.0
    c_cost_cons = float(carbon_doc.get("estimated_cost_usd", 0.0)) if carbon_doc else 0.0

    # Ensure starting events match base_row when not high-VAR; track exact base_events
    base_evs_clean = [dict(e) for e in base_events]
    b_a, b_b = sum_event_points(base_evs_clean)
    if (b_a, b_b) != base_pts and v71_doc is not None and v71_doc.get("sanitized_events"):
        # Re-align to base_pts if base_row came from adaptive v71 / highfps VAR
        v71_evs = list(v71_doc.get("sanitized_events") or [])
        if sum_event_points(v71_evs) == base_pts:
            base_evs_clean = [dict(e) for e in v71_evs]

    def _finalize_events(evs: list[dict[str, Any]]) -> tuple[int, int]:
        # Deduplicate same athlete within 4.0s keeping first/higher-priority event
        dedup: list[dict[str, Any]] = []
        for e in sorted(evs, key=lambda x: float(x["timestamp_sec"])):
            pts = int(e.get("points", 0) or 0)
            if pts not in VALID_POINT_VALUES:
                continue
            ath = str(e.get("athlete") or "")
            if ath not in ("A", "B"):
                continue
            ts = float(e["timestamp_sec"])
            if any(
                d["athlete"] == ath and abs(float(d["timestamp_sec"]) - ts) <= 4.0 and int(d["points"]) == pts
                for d in dedup
            ):
                continue
            dedup.append(dict(e))
        (pa, pb), _, _ = apply_whole_match_ibjjf_state_constraints(dedup, ev_bk, traj)
        return pa, pb

    def _row_for(pa: int, pb: int, add_tbl: float = 0.0, add_cons: float = 0.0) -> dict[str, Any]:
        return _make_row(
            rec,
            pa,
            pb,
            latency_sec=base_lat,
            cost_cons=base_cost_cons + add_cons,
            cost_tbl=base_cost_tbl + add_tbl,
        )

    cands: dict[str, dict[str, Any]] = {}
    cands["base_v71"] = base_row

    # ------------------------------------------------------------------
    # Strategy family 1: Calibrated Stage 2a D1 V2 (1 - p0) Additive Veto
    # ------------------------------------------------------------------
    for p_thr in (0.62, 0.66, 0.70):
        tag = f"stage2a_d1v2_add_{int(p_thr * 100)}"
        if has_high_var:
            cands[tag] = base_row
            continue
        kept_evs: list[dict[str, Any]] = []
        for e in base_evs_clean:
            ath = str(e["athlete"])
            ts = float(e["timestamp_sec"])
            in_cv_bk = _match_event_near(cv_bk_evs, ath, ts, window_sec=8.0) is not None
            dv = _d1_near(ath, ts)
            p_nz = float(dv.get("p_non_zero", 0.5)) if dv else 0.5
            if (not in_cv_bk) and cv_tot <= 6 and dv is not None and p_nz < p_thr:
                continue
            kept_evs.append(dict(e))
        pa, pb = _finalize_events(kept_evs)
        cands[tag] = _row_for(pa, pb, add_tbl=d1_v2_cost, add_cons=d1_v2_cost)

    # ------------------------------------------------------------------
    # Helper: Unified Additive Multi-Voter Arbitration (2a + 2b + 2c)
    # ------------------------------------------------------------------
    def _run_surgical_arbitration(
        *,
        use_d1v2_add_veto: bool = False,
        d1_veto_thr: float = 0.66,
        use_carbon_majority: bool = False,
        carbon_allow_neon_carbon_rescue: bool = True,
        carbon_neon_rescue_d1_min: float = 0.60,
        use_zoom8: bool = False,
        zoom8_veto_conf: float = 0.90,
        zoom8_rescue_conf: float = 0.92,
        zoom8_rescue_d1_min: float = 0.54,
        zoom8_allow_high_var_veto: bool = False,
    ) -> dict[str, Any]:
        # High-VAR bouts (v71/chunked): preserve adaptive high-FPS blowouts unless explicit high-conf zoom8 veto
        if has_high_var:
            if not (use_zoom8 and zoom8_allow_high_var_veto and zoom8_doc is not None):
                return base_row
            if sum_event_points(base_evs_clean) != base_pts:
                return base_row
            out_hv: list[dict[str, Any]] = []
            changed_hv = False
            for e in base_evs_clean:
                zv = _z8_near(str(e["athlete"]), float(e["timestamp_sec"]))
                if (
                    zv is not None
                    and (not zv["is_valid_new_score"] or int(zv["points"]) == 0)
                    and float(zv["confidence"]) >= max(0.93, zoom8_veto_conf)
                ):
                    changed_hv = True
                    continue
                out_hv.append(dict(e))
            if not changed_hv:
                return base_row
            pa, pb = _finalize_events(out_hv)
            return _row_for(pa, pb, add_tbl=z8_cost_tbl, add_cons=z8_cost_cons)

        evs = [dict(e) for e in base_evs_clean]

        # Step 1 (Stage 2a): Additive Decision-1 V2 (1 - p0) veto on uncorroborated Neon-only events
        if use_d1v2_add_veto:
            kept_d1: list[dict[str, Any]] = []
            for e in evs:
                ath = str(e["athlete"])
                ts = float(e["timestamp_sec"])
                in_cv_bk = _match_event_near(cv_bk_evs, ath, ts, window_sec=8.0) is not None
                dv = _d1_near(ath, ts)
                p_nz = float(dv.get("p_non_zero", 0.5)) if dv else 0.5
                zv = _z8_near(ath, ts)
                z8_strong_yes = (
                    use_zoom8
                    and zv is not None
                    and zv["is_valid_new_score"]
                    and int(zv["points"]) in VALID_POINT_VALUES
                    and float(zv["confidence"]) >= 0.94
                )
                if (not in_cv_bk) and cv_tot <= 6 and dv is not None and p_nz < d1_veto_thr and (not z8_strong_yes):
                    continue
                kept_d1.append(e)
            evs = kept_d1

        # Step 2 (Stage 2c): Expanded 93-match Carbon Multi-Model Majority Rules
        #   Rule C1: 3-way unanimous (CV_bk == Neon == Carbon != base) -> adopt Carbon unanimous events!
        #   Rule C2: Active Carbon + CV 2-of-3 majority against Neon (Carbon != Neon AND Carbon == CV_bk,
        #            and Carbon does not drop any high-confidence zoom8-confirmed event) -> adopt Carbon events!
        #   Rule C3: Active-bout Neon + Carbon 2-of-3 rescue (cv_tot >= 2 AND Neon == Carbon != base
        #            AND D1 V2 >= min AND not zoom8 vetoed)!
        if use_carbon_majority and carbon_san is not None and ca is not None and cb is not None:
            c_pts = (int(ca), int(cb))
            n_pts = (int(na), int(nb))
            cv_bk_pts = (int(cv_a), int(cv_b))

            any_z8_veto = any(
                (not zv["is_valid_new_score"] or int(zv["points"]) == 0) and float(zv["confidence"]) >= 0.90
                for zv in z8_verdicts
            )
            # Check whether replacing evs with carbon_san would drop a high-confidence zoom8-confirmed event
            carbon_drops_z8_confirm = any(
                zv["is_valid_new_score"]
                and int(zv["points"]) in VALID_POINT_VALUES
                and float(zv["confidence"]) >= 0.94
                and zv["athlete"] in ("A", "B")
                and _match_event_near(carbon_san, str(zv["athlete"]), float(zv["timestamp_sec"]), window_sec=7.5) is None
                for zv in z8_verdicts
            )
            if c_pts == n_pts == cv_bk_pts and c_pts != base_pts and (not any_z8_veto):
                # Rule C1: 3-way unanimous override of wrongly vetoed base
                evs = [dict(e) for e in carbon_san]
            elif (
                c_pts != n_pts
                and abs((c_pts[0] + c_pts[1]) - (n_pts[0] + n_pts[1])) >= 2
                and c_pts == cv_bk_pts
                and (not carbon_drops_z8_confirm)
            ):
                # Rule C2: Carbon actively rejected >= 2-pt Neon event AND matched CV backbone (2-of-3 majority!)
                evs = [dict(e) for e in carbon_san]
            elif (
                carbon_allow_neon_carbon_rescue
                and cv_tot >= 2
                and c_pts == n_pts
                and c_pts != base_pts
                and (c_pts[0] + c_pts[1]) > (base_pts[0] + base_pts[1])
                and (not any_z8_veto)
            ):
                # Rule C3: Rescue events/combos missing from base_pts where Neon + Carbon agree
                # and either D1 V2 strongly corroborates (>= min) OR 8fps Zoom confirms (>= 0.94, d1 >= 0.50).
                # Check if Carbon + Neon agree on a rapid combo collapsed by base_pts (same side within 4s)
                c_side_d1_min = min(
                    (float(v.get("p_non_zero", 0.5)) for v in d1_v2_match_list if v.get("dispute_kind") != "low_guard_agreed"),
                    default=0.70,
                )
                all_disputed_z8_confirm = bool(z8_verdicts) and all(
                    zv["is_valid_new_score"]
                    and int(zv["points"]) in VALID_POINT_VALUES
                    and float(zv["confidence"]) >= 0.94
                    for zv in z8_verdicts
                )
                if c_side_d1_min >= carbon_neon_rescue_d1_min or (all_disputed_z8_confirm and c_side_d1_min >= 0.50):
                    evs = [dict(e) for e in carbon_san]
                else:
                    for ce in carbon_san:
                        ath = str(ce["athlete"])
                        ts = float(ce["timestamp_sec"])
                        pts = int(ce["points"])
                        if pts not in VALID_POINT_VALUES or ath not in ("A", "B"):
                            continue
                        if _match_event_near(evs, ath, ts, window_sec=7.5) is not None:
                            continue
                        dv = _d1_near(ath, ts)
                        zv = _z8_near(ath, ts)
                        d1_p = float(dv.get("p_non_zero", 0.5)) if dv is not None else 0.5
                        z8_confirm = (
                            zv is not None
                            and zv["is_valid_new_score"]
                            and int(zv["points"]) in VALID_POINT_VALUES
                            and float(zv["confidence"]) >= 0.94
                        )
                        if d1_p >= carbon_neon_rescue_d1_min or (z8_confirm and d1_p >= 0.50):
                            evs.append(
                                {
                                    "timestamp_sec": ts,
                                    "athlete": ath,
                                    "ref_arm": str(ce.get("ref_arm") or ("right" if ath == "A" else "left")),
                                    "event_type": str(ce.get("event_type") or "takedown"),
                                    "points": pts,
                                    "referee_confirmed": True,
                                    "confidence": float(ce.get("confidence", 0.85)),
                                    "arb_source": "carbon_neon_d1_rescue",
                                }
                            )

        # Step 3 (Stage 2b): Targeted 8fps Dispute Zoom Surgical Veto + Corroborated High-Conf Rescue
        if use_zoom8 and zoom8_doc is not None:
            # B1. High-confidence 8fps veto
            kept_after_z8: list[dict[str, Any]] = []
            for e in evs:
                ath = str(e["athlete"])
                ts = float(e["timestamp_sec"])
                zv = _z8_near(ath, ts)
                if (
                    zv is not None
                    and (not zv["is_valid_new_score"] or int(zv["points"]) == 0)
                    and float(zv["confidence"]) >= zoom8_veto_conf
                ):
                    continue
                kept_after_z8.append(e)
            evs = kept_after_z8

            # B2. High-confidence 8fps rescue (strictly corroborated by CV_both OR Carbon+Neon+D1_v2!)
            for zv in z8_verdicts:
                if not zv["is_valid_new_score"] or int(zv["points"]) not in VALID_POINT_VALUES:
                    continue
                z_conf = float(zv["confidence"])
                if z_conf < zoom8_rescue_conf:
                    continue
                ath = str(zv["athlete"])
                if ath not in ("A", "B"):
                    continue
                ts = float(zv["timestamp_sec"])
                if _match_event_near(evs, ath, ts, window_sec=6.5) is not None:
                    continue

                in_v5 = _match_event_near(cv_bk_evs, ath, ts, window_sec=8.0) is not None
                in_v7 = _match_event_near(cv_ot_evs, ath, ts, window_sec=8.0) is not None
                in_c = carbon_san is not None and _match_event_near(carbon_san, ath, ts, window_sec=8.0) is not None
                in_n = _match_event_near(neon_san, ath, ts, window_sec=8.0) is not None
                dv = _d1_near(ath, ts)
                d1_p = float(dv.get("p_non_zero", 0.5)) if dv is not None else 0.5

                # Multi-voter corroboration:
                # (1) Both CV backbones detected it (missed by Neon; zoom8 breaks tie at >= zoom8_rescue_conf);
                # (2) Carbon + Neon detected it AND zoom8 is very high conf (>= 0.94) AND D1 V2 >= 0.55;
                # (3) Neon detected it AND zoom8 >= 0.94 AND strong D1 V2 (>= 0.70).
                corrob = (
                    (in_v5 and in_v7)
                    or (in_c and in_n and z_conf >= 0.94 and d1_p >= zoom8_rescue_d1_min)
                    or (in_n and z_conf >= 0.94 and d1_p >= 0.70)
                )
                if not corrob:
                    continue

                evs.append(
                    {
                        "timestamp_sec": ts,
                        "athlete": ath,
                        "ref_arm": str(zv.get("ref_arm") or ("right" if ath == "A" else "left")),
                        "event_type": str(zv.get("event_type") or "takedown"),
                        "points": int(zv["points"]),
                        "referee_confirmed": True,
                        "confidence": z_conf,
                        "arb_source": "zoom8_corroborated_rescue",
                    }
                )

        pa, pb = _finalize_events(evs)
        add_t = (d1_v2_cost if use_d1v2_add_veto else 0.0) + (z8_cost_tbl if use_zoom8 else 0.0) + (c_cost_tbl if use_carbon_majority else 0.0)
        add_c = (d1_v2_cost if use_d1v2_add_veto else 0.0) + (z8_cost_cons if use_zoom8 else 0.0) + (c_cost_cons if use_carbon_majority else 0.0)
        return _row_for(pa, pb, add_tbl=add_t, add_cons=add_c)

    # Single-stage clean ablations
    cands["stage2b_zoom8_veto_only"] = _run_surgical_arbitration(
        use_zoom8=True, zoom8_veto_conf=0.90, zoom8_rescue_conf=1.01
    )
    cands["stage2b_zoom8_corrob_92"] = _run_surgical_arbitration(
        use_zoom8=True, zoom8_veto_conf=0.90, zoom8_rescue_conf=0.92, zoom8_rescue_d1_min=0.55
    )
    cands["stage2c_carbon_2of3_only"] = _run_surgical_arbitration(
        use_carbon_majority=True, carbon_allow_neon_carbon_rescue=False
    )
    cands["stage2c_carbon_full_d1_60"] = _run_surgical_arbitration(
        use_carbon_majority=True, carbon_allow_neon_carbon_rescue=True, carbon_neon_rescue_d1_min=0.60
    )

    # Pairwise & Full 3-Stage Track 2 Multi-Voter Arbitration (2a + 2b + 2c!)
    cands["track2_2a_plus_2b_d1_66"] = _run_surgical_arbitration(
        use_d1v2_add_veto=True, d1_veto_thr=0.66,
        use_zoom8=True, zoom8_veto_conf=0.90, zoom8_rescue_conf=0.92, zoom8_rescue_d1_min=0.55,
    )
    cands["track2_2b_plus_2c_maj"] = _run_surgical_arbitration(
        use_carbon_majority=True, carbon_allow_neon_carbon_rescue=True, carbon_neon_rescue_d1_min=0.60,
        use_zoom8=True, zoom8_veto_conf=0.90, zoom8_rescue_conf=0.92, zoom8_rescue_d1_min=0.55,
    )
    cands["track2_full_2a2b2c_strict"] = _run_surgical_arbitration(
        use_d1v2_add_veto=True, d1_veto_thr=0.66,
        use_carbon_majority=True, carbon_allow_neon_carbon_rescue=False,
        use_zoom8=True, zoom8_veto_conf=0.90, zoom8_rescue_conf=0.92, zoom8_rescue_d1_min=0.55,
    )
    cands["track2_full_2a2b2c_d1_60"] = _run_surgical_arbitration(
        use_d1v2_add_veto=True, d1_veto_thr=0.66,
        use_carbon_majority=True, carbon_allow_neon_carbon_rescue=True, carbon_neon_rescue_d1_min=0.60,
        use_zoom8=True, zoom8_veto_conf=0.90, zoom8_rescue_conf=0.92, zoom8_rescue_d1_min=0.55,
    )
    cands["track2_full_2a2b2c_d1_66_hv"] = _run_surgical_arbitration(
        use_d1v2_add_veto=True, d1_veto_thr=0.66,
        use_carbon_majority=True, carbon_allow_neon_carbon_rescue=True, carbon_neon_rescue_d1_min=0.60,
        use_zoom8=True, zoom8_veto_conf=0.90, zoom8_rescue_conf=0.92, zoom8_rescue_d1_min=0.55,
        zoom8_allow_high_var_veto=True,
    )

    # Build unified event clusters for Wave 2 clean export
    raw_pool: list[tuple[float, str, str, int, float]] = []
    for e in cv_bk_evs:
        raw_pool.append((float(e["timestamp_sec"]), str(e["athlete"]), "cv_bk", int(e["points"]), float(e["confidence"])))
    for e in cv_ot_evs:
        raw_pool.append((float(e["timestamp_sec"]), str(e["athlete"]), "cv_ot", int(e["points"]), float(e["confidence"])))
    for e in neon_san:
        raw_pool.append((float(e["timestamp_sec"]), str(e["athlete"]), "neon", int(e["points"]), float(e.get("confidence", 0.8))))
    if carbon_san is not None:
        for e in carbon_san:
            raw_pool.append((float(e["timestamp_sec"]), str(e["athlete"]), "carbon", int(e["points"]), float(e.get("confidence", 0.8))))
    for zv in z8_verdicts:
        if zv["is_valid_new_score"] and int(zv["points"]) in VALID_POINT_VALUES and zv["athlete"] in ("A", "B"):
            raw_pool.append((float(zv["timestamp_sec"]), str(zv["athlete"]), "zoom8", int(zv["points"]), float(zv["confidence"])))
    for ex in z8_extras:
        raw_pool.append((float(ex["timestamp_sec"]), str(ex["athlete"]), "zoom8_combo", int(ex["points"]), float(ex["confidence"])))

    raw_pool.sort(key=lambda x: x[0])
    clusters: list[dict[str, Any]] = []
    for ts, ath, src, pts, conf in raw_pool:
        matched_cl = None
        best_dt = 1e9
        for cl in clusters:
            if cl["athlete"] != ath or src in cl["sources"]:
                continue
            dt = abs(float(cl["mean_ts"]) - ts)
            if dt <= 7.5 and dt < best_dt:
                best_dt = dt
                matched_cl = cl
        if matched_cl is None:
            clusters.append(
                {
                    "athlete": ath,
                    "timestamps": [ts],
                    "mean_ts": ts,
                    "sources": {src: {"points": pts, "confidence": conf, "ts": ts}},
                }
            )
        else:
            matched_cl["timestamps"].append(ts)
            matched_cl["mean_ts"] = round(sum(matched_cl["timestamps"]) / len(matched_cl["timestamps"]), 2)
            matched_cl["sources"][src] = {"points": pts, "confidence": conf, "ts": ts}

    for cl in clusters:
        ath = cl["athlete"]
        ts = float(cl["mean_ts"])
        dv = _d1_near(ath, ts)
        zv = _z8_near(ath, ts)
        cl["d1_v2_p_nz"] = float(dv["p_non_zero"]) if dv is not None else None
        cl["d1_v2_p_ref"] = float(dv["p_ref_confirms_points"]) if dv is not None else None
        cl["d1_v2_choice"] = str(dv["clip_points_choice"]) if dv is not None else None
        cl["d1_v2_p_resig"] = float(dv.get("p_is_resignal_duplicate", 0.0)) if dv is not None else 0.0
        cl["zoom8_verdict"] = zv
        cl["has_carbon_match"] = carbon_san is not None

    # Wave 2 clean export record for this match
    wave2_export = {
        "match_id": mid,
        "video_id": str(rec["video_id"]),
        "hud_template": str(rec["hud_template"]),
        "cv_bk_pts": [cv_a, cv_b],
        "cv_other_pts": [ev_other.cv_pts_a, ev_other.cv_pts_b],
        "neon_pts": [na, nb],
        "carbon_pts": [ca, cb] if ca is not None else None,
        "base_v71_pts": list(base_pts),
        "has_carbon": carbon_doc is not None,
        "carbon_source": (carbon_doc.get("mode") if carbon_doc else None),
        "has_zoom8": zoom8_doc is not None,
        "n_d1_v2_clips": len(d1_v2_match_list),
        "d1_v2_verdicts": [
            {
                "dispute_key": v["dispute_key"],
                "dispute_kind": v["dispute_kind"],
                "timestamp_sec": v["timestamp_sec"],
                "athlete": v["athlete"],
                "p_non_zero": v["p_non_zero"],
                "p_ref_confirms_points": v["p_ref_confirms_points"],
                "clip_points_choice": v["clip_points_choice"],
                "p_is_resignal_duplicate": v.get("p_is_resignal_duplicate", 0.0),
            }
            for v in d1_v2_match_list
        ],
        "zoom8_verdicts": z8_verdicts,
        "zoom8_extra_combos": z8_extras,
        "event_clusters": [
            {
                "athlete": cl["athlete"],
                "mean_ts": cl["mean_ts"],
                "sources": cl["sources"],
                "d1_v2_p_nz": cl["d1_v2_p_nz"],
                "d1_v2_choice": cl["d1_v2_choice"],
                "zoom8_verdict": cl["zoom8_verdict"],
                "has_carbon_match": cl["has_carbon_match"],
            }
            for cl in clusters
        ],
    }

    return cands, wave2_export


def evaluate_nested_oof_track2(
    records: list[dict[str, Any]],
    cand_rows_by_strategy: dict[str, dict[str, dict[str, Any]]],
    group_key: str,
) -> dict[str, Any]:
    """Strict Nested OOF evaluation selecting the winning arbitration strategy inside each training fold."""
    strategies = list(cand_rows_by_strategy.keys())
    groups = sorted({str(r[group_key]) for r in records})

    def _tie_rank(name: str) -> int:
        # Deterministic causal tie-breaker when training error is identical: prefer richer multi-voter consensus
        if name.startswith("track2_full_"):
            return 0
        if name.startswith("track2_"):
            return 1
        if name.startswith("stage2"):
            return 2
        return 3

    oof_rows: list[dict[str, Any]] = []
    fold_choices: dict[str, str] = {}
    for g in groups:
        tr_mids = [str(r["match_id"]) for r in records if str(r[group_key]) != g]
        te_mids = [str(r["match_id"]) for r in records if str(r[group_key]) == g]

        best_strat = min(
            strategies,
            key=lambda s: (round(sum(float(cand_rows_by_strategy[s][m]["err_best"]) for m in tr_mids), 6), _tie_rank(s), s),
        )
        fold_choices[g] = best_strat
        for m in te_mids:
            oof_rows.append(cand_rows_by_strategy[best_strat][m])

    agg = aggregate_metrics(oof_rows)
    buckets = _bucket_metrics(oof_rows)
    per_fam = {
        fam: aggregate_metrics([r for r in oof_rows if r["hud_template"] == fam])
        for fam in BROADCAST_FAMILIES
    }

    # Diagnostic per-strategy full-216 table
    per_strategy: dict[str, Any] = {}
    for s in strategies:
        rows_s = [cand_rows_by_strategy[s][str(r["match_id"])] for r in records]
        per_strategy[s] = {
            **aggregate_metrics(rows_s),
            "big_misses_gt2": _count_big_misses(rows_s),
            "buckets": _bucket_metrics(rows_s),
        }

    return {
        "group_key": group_key,
        "n_folds": len(groups),
        "fold_choices": fold_choices,
        "big_misses_gt2": _count_big_misses(oof_rows),
        **agg,
        "buckets": buckets,
        "per_broadcast": per_fam,
        "per_strategy_diagnostic": per_strategy,
        "oof_rows_by_id": {r["match_id"]: r for r in oof_rows},
    }


def render_track2_markdown(report: dict[str, Any]) -> str:
    """Renders crisp Track 2 markdown report with zero em-dashes or en-dashes."""
    sp = report["spend_summary"]
    lines: list[str] = [
        "# Track 2: Targeted 8fps + Decision-1 V2 Dispute Resolution & Multi-Model Carbon Arbitration",
        "",
        f"Generated UTC: `{report['generated_utc']}`",
        "",
        "## Execution Counts, Spend & Zero-Leakage Audit",
        f"- **Stage 2a (`d1_v2_disputes`)**: `{sp['stage_2a_clips']}` clips across `{sp['stage_2a_matches']}` matches | **${sp['stage_2a_usd_tbl']:.4f}** (`pricing.py`)",
        f"- **Stage 2b (`zoom8_disputes`)**: `{sp['stage_2b_matches']}` matches (`{sp['stage_2b_windows']}` targeted 10s 8fps clips) | **${sp['stage_2b_usd_tbl']:.4f}** (`pricing.py`)",
        f"- **Stage 2c (`tier3_carbon_expanded`)**: `{sp['stage_2c_new_matches']}` new matches + `{sp['stage_2c_reused_matches']}` reused (`{sp['stage_2c_total_matches']}` total Carbon matches) | **${sp['stage_2c_usd_tbl']:.4f}** (`pricing.py`)",
        f"- **Total Incremental Track 2 Spend (`pricing.py`)**: **${sp['total_usd_tbl']:.4f}** (cap `$9.50`) | Conservative: **${sp['total_usd_cons']:.4f}**",
        "- **Zero-leakage invariant**: Strictly `Cal v2.4 (216)` inside `train_cal`; zero `Dec10_Data_Pin` `heldout` access; 100% masked video (`-an`); all temp MP4s and Gemini Files deleted in `finally:`.",
        "",
        "## Head-to-Head Summary (Nested 12-Fold LOVO & Strict 4-Fold LOFO on Cal v2.4 216)",
        "",
        "| Backbone & System | Mean MAE | Exact-Side | Exact % | <=1 pt | <=2 pts | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _b(buckets: dict[str, Any], key: str) -> float:
        return float((buckets.get(key) or {}).get("mean_mae_best", 0.0))

    def _row_line(label: str, blk: dict[str, Any]) -> str:
        bk = blk["buckets"]
        return (
            f"| {label} | **{blk['mean_mae_best']:.4f}** | {blk['mean_mae_exact_side']:.4f} | "
            f"{blk['exact_match_pct']:.1f}% | {blk['le_1pt_pct']:.1f}% | {blk['le_2pt_pct']:.1f}% | "
            f"{blk['big_misses_gt2']} | **{_b(bk, 'low_0_2'):.3f}** | **{_b(bk, 'mid_3_7'):.3f}** | "
            f"**{_b(bk, 'mid_8_9'):.3f}** | {_b(bk, 'high_10_14'):.3f} | {_b(bk, 'blowout_15p'):.3f} |"
        )

    for bk_label, bk_key in (("v5 Backbone", "v5"), ("v7 Backbone", "v7")):
        b = report["backbones"][bk_key]
        lines.append(_row_line(f"{bk_label} | Baseline v7.1 (LOVO)", b["baseline_lovo"]))
        lines.append(_row_line(f"**{bk_label} | Track 2 Arbitration (Nested 12-Fold LOVO)**", b["track2_lovo"]))
        lines.append(_row_line(f"**{bk_label} | Track 2 Arbitration (Strict 4-Fold LOFO)**", b["track2_lofo"]))

    for bk_label, bk_key in (("v5 Backbone", "v5"), ("v7 Backbone", "v7")):
        b = report["backbones"][bk_key]
        lines.extend(
            [
                "",
                f"## {bk_label}: Per-Strategy Diagnostic Ablation (All 216 Cal v2.4 Matches)",
                "",
                "| Strategy | Mean MAE | Exact % | <=1 pt | >2 pt | `low_0_2` | `mid_3_7` | `mid_8_9` | `high_10_14` | `15+` |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for s_name, sm in b["track2_lovo"]["per_strategy_diagnostic"].items():
            bk = sm["buckets"]
            lines.append(
                f"| `{s_name}` | **{sm['mean_mae_best']:.4f}** | {sm['exact_match_pct']:.1f}% | "
                f"{sm['le_1pt_pct']:.1f}% | {sm['big_misses_gt2']} | {_b(bk, 'low_0_2'):.3f} | "
                f"{_b(bk, 'mid_3_7'):.3f} | {_b(bk, 'mid_8_9'):.3f} | {_b(bk, 'high_10_14'):.3f} | {_b(bk, 'blowout_15p'):.3f} |"
            )

        imp = b["improved_vs_baseline_lovo"]
        reg = b["regressed_vs_baseline_lovo"]
        lines.extend(
            [
                "",
                f"### {bk_label}: Improved vs Regressed (Nested LOVO vs Baseline v7.1)",
                f"- **Improved**: `{len(imp)}` | **Regressed**: `{len(reg)}` | Fold choices (LOVO): `{sorted(set(b['track2_lovo']['fold_choices'].values()))}` | Fold choices (LOFO): `{sorted(set(b['track2_lofo']['fold_choices'].values()))}`",
            ]
        )
        if imp or reg:
            lines.extend(
                [
                    "",
                    "| Direction | Match ID | Broadcast | GT | Base | **Track 2** | Err Base -> Track 2 |",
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


def _diff_rows_simple(
    records: list[dict[str, Any]],
    old_map: dict[str, dict[str, Any]],
    new_map: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    imp: list[dict[str, Any]] = []
    reg: list[dict[str, Any]] = []
    for r in records:
        mid = str(r["match_id"])
        o, n = old_map[mid], new_map[mid]
        eo, en = float(o["err_best"]), float(n["err_best"])
        entry = {
            "match_id": mid,
            "hud_template": str(r["hud_template"]),
            "gt_pts": list(o["gt_pts"]),
            "old_pts": list(o["pred_pts"]),
            "new_pts": list(n["pred_pts"]),
            "err_old": eo,
            "err_new": en,
            "delta": round(en - eo, 2),
        }
        if en < eo - 1e-9:
            imp.append(entry)
        elif en > eo + 1e-9:
            reg.append(entry)
    imp.sort(key=lambda x: (x["delta"], -x["err_old"]))
    reg.sort(key=lambda x: (-x["delta"], -x["err_new"]))
    return imp, reg


def run_evaluation(
    records: list[dict[str, Any]],
    ctx_v5: dict[str, Any],
    ctx_v7: dict[str, Any],
    all_disputes: list[dict[str, Any]],
    d1_v2_by_key: dict[str, dict[str, Any]],
    zoom8_by_id: dict[str, dict[str, Any]],
    existing_t3: dict[str, dict[str, Any]],
    carbon_exp_by_id: dict[str, dict[str, Any]],
    v71_cached: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Runs full Nested 12-Fold LOVO + Strict 4-Fold LOFO evaluation & exports Wave 2 votes."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    carbon_all = dict(existing_t3)
    carbon_all.update(carbon_exp_by_id)

    d1_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in d1_v2_by_key.values():
        d1_by_mid[str(v["match_id"])].append(v)

    # Spend summary
    s2a_usd = round(sum(float(v.get("cost_usd", 0.0)) for v in d1_v2_by_key.values()), 6)
    s2b_tbl = round(sum(float(v.get("pricing_table_cost_usd", 0.0)) for v in zoom8_by_id.values()), 6)
    s2b_cons = round(sum(float(v.get("estimated_cost_usd", 0.0)) for v in zoom8_by_id.values()), 6)
    s2c_tbl = round(sum(float(v.get("pricing_table_cost_usd", 0.0)) for v in carbon_exp_by_id.values()), 6)
    s2c_cons = round(sum(float(v.get("estimated_cost_usd", 0.0)) for v in carbon_exp_by_id.values()), 6)

    spend_summary = {
        "stage_2a_clips": len(d1_v2_by_key),
        "stage_2a_matches": len({str(v["match_id"]) for v in d1_v2_by_key.values()}),
        "stage_2a_usd_tbl": s2a_usd,
        "stage_2b_matches": len(zoom8_by_id),
        "stage_2b_windows": sum(int(v.get("n_windows", 0)) for v in zoom8_by_id.values()),
        "stage_2b_usd_tbl": s2b_tbl,
        "stage_2b_usd_cons": s2b_cons,
        "stage_2c_new_matches": len(carbon_exp_by_id),
        "stage_2c_reused_matches": len(existing_t3),
        "stage_2c_total_matches": len(carbon_all),
        "stage_2c_usd_tbl": s2c_tbl,
        "stage_2c_usd_cons": s2c_cons,
        "total_usd_tbl": round(s2a_usd + s2b_tbl + s2c_tbl, 6),
        "total_usd_cons": round(s2a_usd + s2b_cons + s2c_cons, 6),
    }

    backbones_out: dict[str, Any] = {}
    wave2_exports: dict[str, dict[str, Any]] = {}

    for bk_key, ctx_bk, ctx_ot in (("v5", ctx_v5, ctx_v7), ("v7", ctx_v7, ctx_v5)):
        base_lovo = _evaluate_backbone_oof(records, ctx_bk, v71_cached, "video_id", l1_gate_frac=1.0)
        base_rows_by_id = base_lovo["best_tier_rows_by_id"]

        # Reconstruct base events per match (for surgical zoom8 edits)
        cand_rows_by_strategy: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        w2_map: dict[str, Any] = {}

        for r in records:
            mid = str(r["match_id"])
            cands, w2 = _resolve_match_arbitration_candidates(
                r,
                ctx_bk["cv_by_id"][mid],
                ctx_ot["cv_by_id"][mid],
                ctx_bk["traj_by_id"][mid],
                ctx_bk["neon_san_by_id"][mid],
                base_rows_by_id[mid],
                ctx_bk["t4_events_by_id"][mid],
                carbon_all,
                d1_by_mid.get(mid) or [],
                zoom8_by_id.get(mid),
                v71_cached.get(mid),
                ctx_bk["chunked_by_id"].get(mid),
            )
            for s_name, row in cands.items():
                cand_rows_by_strategy[s_name][mid] = row
            w2_map[mid] = w2

        wave2_exports[bk_key] = w2_map

        t2_lovo = evaluate_nested_oof_track2(records, cand_rows_by_strategy, "video_id")
        t2_lofo = evaluate_nested_oof_track2(records, cand_rows_by_strategy, "hud_template")

        imp_lovo, reg_lovo = _diff_rows_simple(records, base_rows_by_id, t2_lovo["oof_rows_by_id"])

        base_agg = aggregate_metrics(list(base_rows_by_id.values()))
        base_summary = {
            **base_agg,
            "big_misses_gt2": _count_big_misses(list(base_rows_by_id.values())),
            "buckets": _bucket_metrics(list(base_rows_by_id.values())),
        }

        # Strip bulky oof_rows_by_id from top-level summary after storing compact pred map
        lovo_preds = {mid: list(row["pred_pts"]) for mid, row in t2_lovo["oof_rows_by_id"].items()}
        lofo_preds = {mid: list(row["pred_pts"]) for mid, row in t2_lofo["oof_rows_by_id"].items()}
        t2_lovo_clean = {k: v for k, v in t2_lovo.items() if k != "oof_rows_by_id"}
        t2_lofo_clean = {k: v for k, v in t2_lofo.items() if k != "oof_rows_by_id"}

        backbones_out[bk_key] = {
            "baseline_lovo": base_summary,
            "track2_lovo": t2_lovo_clean,
            "track2_lofo": t2_lofo_clean,
            "improved_vs_baseline_lovo": imp_lovo,
            "regressed_vs_baseline_lovo": reg_lovo,
            "oof_preds_lovo": lovo_preds,
            "oof_preds_lofo": lofo_preds,
        }

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset": str(DEFAULT_DATASET),
        "n_matches": len(records),
        "spend_summary": spend_summary,
        "backbones": backbones_out,
    }

    json_path = OUT_ROOT / "track2_dispute_arbitration_eval.json"
    md_path = OUT_ROOT / "track2_dispute_arbitration_eval.md"
    w2_path = OUT_ROOT / "track2_match_votes_for_wave2.json"

    _atomic_write_json(json_path, report)
    md_path.write_text(render_track2_markdown(report), encoding="utf-8")
    _atomic_write_json(w2_path, {"generated_utc": report["generated_utc"], "backbones": wave2_exports})
    logger.info("Saved Track 2 evaluation to %s and %s (Wave 2 votes: %s)", json_path, md_path, w2_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 Dispute Arbitration Runner (Cal v2.4 216)")
    parser.add_argument(
        "--stage",
        choices=("all", "2a", "2b", "2c", "eval", "dry-run"),
        default="all",
        help="Which stage(s) to run.",
    )
    parser.add_argument("--cap-2a", type=float, default=0.20)
    parser.add_argument("--cap-2b", type=float, default=4.40)
    parser.add_argument("--cap-2c", type=float, default=4.40)
    parser.add_argument("--concurrency-2a", type=int, default=6)
    parser.add_argument("--concurrency-2b", type=int, default=4)
    parser.add_argument("--concurrency-2c", type=int, default=4)
    parser.add_argument("--service-tier-2b", type=str, default="flex")
    parser.add_argument("--service-tier-2c", type=str, default="flex")
    parser.add_argument("--thinking-2c", type=str, default="medium")
    parser.add_argument("--limit-2b", type=int, default=None)
    parser.add_argument("--limit-2c", type=int, default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    # Hard check: combined caps <= $9.50
    if args.cap_2a + args.cap_2b + args.cap_2c > 9.50 + 1e-9:
        raise ValueError(
            f"Combined caps (${args.cap_2a + args.cap_2b + args.cap_2c:.2f}) exceed hard $9.50 limit!"
        )

    records = load_clean_v24_calibration_records(DEFAULT_DATASET)
    for r in records:
        assert_strict_cal_masked(r)
    logger.info("Loaded %d verified masked Cal v2.4 calibration matches (zero heldout).", len(records))

    ctx_v5 = _build_backbone_context(
        records,
        DEFAULT_V5_SHARDS,
        DEFAULT_FX2,
        DEFAULT_NEON_CACHE,
        DEFAULT_D1_CACHE,
        DEFAULT_T3_CACHE,
        DEFAULT_CHUNKED_CACHE,
        DEFAULT_PRIOR_HF5_CACHE,
        DEFAULT_STATES,
    )
    ctx_v7 = _build_backbone_context(
        records,
        DEFAULT_V7_SHARDS,
        DEFAULT_FX2,
        DEFAULT_NEON_CACHE,
        DEFAULT_D1_CACHE,
        DEFAULT_T3_CACHE,
        DEFAULT_CHUNKED_CACHE,
        DEFAULT_PRIOR_HF5_CACHE,
        DEFAULT_STATES,
    )
    existing_t3 = _load_json_dir(DEFAULT_T3_CACHE, "match_id")
    v71_cached = _load_json_dir(DEFAULT_V71_CACHE, "match_id")

    all_disputes = collect_all_stage2a_disputes(records, ctx_v5, ctx_v7)
    carbon_targets = select_stage2c_carbon_targets(records, ctx_v5, ctx_v7, existing_t3)

    if args.stage == "dry-run":
        d1_v2 = _load_json_dir(D1_V2_CACHE, "dispute_key")
        z8_targets = select_stage2b_zoom8_targets(records, ctx_v5, ctx_v7, all_disputes, d1_v2, v71_cached)
        logger.info(
            "DRY-RUN: 2a_clips=%d (matches=%d), 2b_targets=%d (windows=%d), 2c_targets=%d (existing_t3=%d)",
            len(all_disputes),
            len({d["match_id"] for d in all_disputes}),
            len(z8_targets),
            sum(len(t["windows"]) for t in z8_targets),
            len(carbon_targets),
            len(existing_t3),
        )
        return

    if args.stage in ("all", "2a"):
        d1_v2_by_key, snap_2a = run_stage_2a_decision1_v2(
            all_disputes,
            cache_dir=D1_V2_CACHE,
            max_budget_usd=args.cap_2a,
            concurrency=args.concurrency_2a,
            force_refresh=args.force_refresh,
        )
        logger.info("Stage 2a complete: %s", snap_2a)
    else:
        d1_v2_by_key = _load_json_dir(D1_V2_CACHE, "dispute_key")

    z8_targets = select_stage2b_zoom8_targets(records, ctx_v5, ctx_v7, all_disputes, d1_v2_by_key, v71_cached)
    logger.info(
        "Stage 2b selected %d matches (%d targeted 10s 8fps clips, %d uncovered by Tier-4/5).",
        len(z8_targets),
        sum(len(t["windows"]) for t in z8_targets),
        sum(1 for t in z8_targets if not t["already_in_high_var"]),
    )

    if args.stage in ("all", "2b"):
        zoom8_by_id, snap_2b = run_stage_2b_zoom8(
            records,
            ctx_v5,
            z8_targets,
            fx_dir=DEFAULT_FX2,
            cache_dir=ZOOM8_CACHE,
            max_budget_usd=args.cap_2b,
            concurrency=args.concurrency_2b,
            service_tier=args.service_tier_2b,
            limit=args.limit_2b,
            force_refresh=args.force_refresh,
        )
        logger.info("Stage 2b complete: %s", snap_2b)
    else:
        zoom8_by_id = _load_json_dir(ZOOM8_CACHE, "match_id")

    if args.stage in ("all", "2c"):
        carbon_exp_by_id, snap_2c = run_stage_2c_carbon_expanded(
            records,
            ctx_v5,
            carbon_targets,
            d1_v2_by_key,
            cache_dir=CARBON_EXP_CACHE,
            max_budget_usd=args.cap_2c,
            concurrency=args.concurrency_2c,
            thinking_level=args.thinking_2c,
            service_tier=args.service_tier_2c,
            limit=args.limit_2c,
            force_refresh=args.force_refresh,
        )
        logger.info("Stage 2c complete: %s", snap_2c)
    else:
        carbon_exp_by_id = _load_json_dir(CARBON_EXP_CACHE, "match_id")

    if args.stage in ("all", "eval"):
        report = run_evaluation(
            records,
            ctx_v5,
            ctx_v7,
            all_disputes,
            d1_v2_by_key,
            zoom8_by_id,
            existing_t3,
            carbon_exp_by_id,
            v71_cached,
        )
        sp = report["spend_summary"]
        logger.info(
            "DONE! Total Track 2 spend: $%.4f (pricing.py) | v5 LOVO %.4f -> %.4f | v5 LOFO %.4f",
            sp["total_usd_tbl"],
            report["backbones"]["v5"]["baseline_lovo"]["mean_mae_best"],
            report["backbones"]["v5"]["track2_lovo"]["mean_mae_best"],
            report["backbones"]["v5"]["track2_lofo"]["mean_mae_best"],
        )


if __name__ == "__main__":
    main()
