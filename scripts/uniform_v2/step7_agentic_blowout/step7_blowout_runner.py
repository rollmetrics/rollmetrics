#!/usr/bin/env python3
"""Step 7 (Uniform-v2 Cycle u7): Uncapped 8 fps Micro-VAR vs Native Agentic Video on High-Scoring Matches.

Runs strictly inside data/runtime/score_cycles/uniform_v2/step7_agentic_blowout/.

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams,
     Dev-Val-87 = 11 unseen streams, Heldout-103 = 103 matches LOCKED).
     Asserts 0 Heldout-103 and 0 quarantined match access everywhere.
  2. Zero Dev-Val-87 peeking: never logs, prints, or saves per-match IDs,
     predictions, errors, or frames for Dev-Val-87 during smoke or batch runs.
  3. 100% masked GCS MP4s only ("masked" in uri and "raw.mp4" not in uri),
     audio stripped (-an), and all local temp MP4s + uploaded Gemini Files
     deleted inside finally: blocks.
  4. Hard cumulative budget cap <= $18.50 USD tracked across every Gemini API
     call (including smoke tests and failed retries) in spend_ledger.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
CACHE_DIR = STEP7_DIR / "cache"
SMOKE_CACHE_DIR = STEP7_DIR / "smoke_cache"
SPEND_LEDGER_JSON = STEP7_DIR / "spend_ledger.json"
SMOKE_COMPARISON_JSON = STEP7_DIR / "smoke_comparison.json"

for _p in (REPO_ROOT / "backend", REPO_ROOT / "scripts", UNIFORM_DIR, STEP3_DIR, STEP4_DIR, STEP6_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import err_best
from eval_step3_combined import load_episode_signals, load_zoom_v3_docs
from eval_step6_v4_vlm import predict_step6_policy
from rollmetrics.config import get_settings
from rollmetrics.providers.base import parse_json_lenient
from rollmetrics.providers.gemini_cloud import extract_interaction_text
from rollmetrics.video.cv_neon_hybrid import (
    _TERMINAL_POLL_STATUSES,
    VALID_POINT_VALUES,
    BudgetExceededError,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    download_masked_gcs_video,
    format_mmss,
    sum_event_points,
)
from step3_adaptive_zoom_v3 import (
    NeonServiceTierTracker,
    _enforce_ibjjf_no_one,
    assert_masked_allowed_record,
    detect_athlete_scramble_burst_times,
    load_strict_split_manifest,
)
from step4_micro_var import (
    MICRO_VAR_RESPONSE_SCHEMA,
    _zoom_point_events,
    build_micro_var_prompt,
    load_hero_t5_map,
    normalize_micro_var_events,
    select_micro_var_targets,
)
from step6_micro_var_v4 import (
    GcsTokenCache,
    extract_fx4_hand_student_v4_bursts,
    load_fx4_bout_bundle,
    load_step4_docs,
    load_v4_predictions,
    render_v4_micro_var_reel,
    select_step6_v4_targets,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("step7_blowout")

HARD_MAX_BUDGET_USD = 18.50
SMOKE_MAX_BUDGET_USD = 1.80
_RENDER_SEM = threading.Semaphore(4)
_DOWNLOAD_SEM = threading.Semaphore(3)
_LEDGER_LOCK = threading.Lock()

# Conservative pricing table (USD per 1M input / output+thought tokens)
STEP7_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-4-neon": (1.50, 10.00),
    "gemini-4-argon": (4.00, 20.00),
    "gemini-4-hydrogen": (0.25, 1.50),
    "gemini-decision-2": (0.10, 0.00),
}

SMOKE_TRAIN322_MATCH_IDS: tuple[str, ...] = (
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",
    "trn_smoothcomp_sauev_6v2DdMcGJ-E_16114",
    "trn_smoothcomp_sauev_QoB30yjb1tk_14771",
    "fac_ibjjf_hud__M8m2YiHlGw_00524",
    "fac_ibjjf_hud_1TXZKaNWtHE_04450",
)

ARGON_SMOKE_MATCH_IDS: tuple[str, ...] = (
    "trn_smoothcomp_sauev_6v2DdMcGJ-E_16114",
    "fac_ibjjf_hud_1TXZKaNWtHE_06454",
)

AGENTIC_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "athlete_a_desc": {"type": "string"},
        "athlete_b_desc": {"type": "string"},
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp_sec": {"type": "number"},
                    "athlete": {"type": "string", "enum": ["A", "B"]},
                    "wristband_hand": {
                        "type": "string",
                        "enum": ["armband", "no_armband", "unclear"],
                    },
                    "ref_arm": {"type": "string", "enum": ["right", "left", "unclear"]},
                    "event_type": {
                        "type": "string",
                        "enum": [
                            "takedown",
                            "sweep",
                            "knee_on_belly",
                            "guard_pass",
                            "mount",
                            "back_control",
                            "back_mount",
                        ],
                    },
                    "points": {"type": "integer", "enum": [2, 3, 4]},
                    "fingers_seen": {"type": "string"},
                    "referee_confirmed": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "timestamp_sec",
                    "athlete",
                    "wristband_hand",
                    "ref_arm",
                    "event_type",
                    "points",
                    "fingers_seen",
                    "referee_confirmed",
                    "confidence",
                    "evidence",
                ],
            },
        },
        "points_a": {"type": "integer"},
        "points_b": {"type": "integer"},
        "audit_notes": {"type": "string"},
    },
    "required": [
        "athlete_a_desc",
        "athlete_b_desc",
        "events",
        "points_a",
        "points_b",
        "audit_notes",
    ],
}


# ---------------------------------------------------------------------------
# Pricing, Usage Extraction, and Thread-Safe UnifiedCycleBudgetGuard
# ---------------------------------------------------------------------------


def get_step7_rates(model: str) -> tuple[float, float]:
    m = (model or "").strip().lower()
    if m in STEP7_PRICING_USD_PER_1M:
        return STEP7_PRICING_USD_PER_1M[m]
    if "argon" in m:
        return (4.00, 20.00)
    if "neon" in m or "carbon" in m:
        return (1.50, 10.00)
    if "decision-2" in m:
        return (0.10, 0.00)
    return (0.25, 1.50)


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return dict(usage)
    if hasattr(usage, "model_dump"):
        with contextlib.suppress(Exception):
            return dict(usage.model_dump(mode="json", exclude_none=True))
    out: dict[str, Any] = {}
    for k in (
        "initial_input_tokens",
        "total_input_tokens",
        "total_tool_use_tokens",
        "total_output_tokens",
        "total_thought_tokens",
        "total_cached_tokens",
        "total_tokens",
    ):
        v = getattr(usage, k, None)
        if v is not None:
            out[k] = int(v) if isinstance(v, (int, float)) else v
    return out


def extract_detailed_usage(interaction: Any) -> dict[str, Any]:
    """Extracts exact usage fields and conservative billable token counts."""
    usage = (
        interaction.get("usage")
        if isinstance(interaction, dict)
        else getattr(interaction, "usage", None)
    )
    raw_dict = _usage_to_dict(usage)

    def _gi(*keys: str) -> int:
        for k in keys:
            v = raw_dict.get(k)
            if isinstance(v, (int, float)) and int(v) > 0:
                return int(v)
        return 0

    in_tok = _gi("total_input_tokens", "input_tokens", "prompt_token_count")
    tool_tok = _gi("total_tool_use_tokens", "tool_use_tokens")
    out_tok = _gi("total_output_tokens", "output_tokens", "candidates_token_count")
    thought_tok = _gi("total_thought_tokens", "thought_tokens")
    cached_tok = _gi("total_cached_tokens", "cached_tokens")
    total_tok = _gi("total_tokens")

    # Conservative billing per Step 7 invariant:
    # billable_input = total_input_tokens + total_tool_use_tokens
    # billable_output = total_output_tokens + total_thought_tokens
    billable_in = in_tok + tool_tok
    billable_out = out_tok + thought_tok
    return {
        "raw_usage": raw_dict,
        "total_input_tokens": in_tok,
        "total_tool_use_tokens": tool_tok,
        "total_output_tokens": out_tok,
        "total_thought_tokens": thought_tok,
        "total_cached_tokens": cached_tok,
        "total_tokens": total_tok,
        "billable_input_tokens": billable_in,
        "billable_output_tokens": billable_out,
    }


def extract_agentic_steps_summary(interaction: Any) -> dict[str, Any]:
    """Inspects interaction.steps to verify server-side agentic video navigation."""
    steps = (
        interaction.get("steps")
        if isinstance(interaction, dict)
        else getattr(interaction, "steps", None)
    )
    if not steps:
        return {
            "n_steps": 0,
            "step_type_counts": {},
            "n_processing_calls": 0,
            "n_processing_results": 0,
            "used_agentic_processing": False,
        }
    counts: Counter[str] = Counter()
    for s in steps:
        st = (
            str(s.get("type") or "unknown")
            if isinstance(s, dict)
            else str(getattr(s, "type", "unknown"))
        )
        counts[st] += 1
    n_calls = int(counts.get("processing_call", 0))
    n_res = int(counts.get("processing_result", 0))
    return {
        "n_steps": len(steps),
        "step_type_counts": dict(counts),
        "n_processing_calls": n_calls,
        "n_processing_results": n_res,
        "used_agentic_processing": (n_calls > 0 or n_res > 0),
    }


def load_spend_ledger() -> dict[str, Any]:
    if not SPEND_LEDGER_JSON.is_file():
        return {"total_pricing_table_usd": 0.0, "total_calls": 0, "by_tag": {}, "calls": []}
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(SPEND_LEDGER_JSON.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {"total_pricing_table_usd": 0.0, "total_calls": 0, "by_tag": {}, "calls": []}


def sum_step7_spend_usd() -> tuple[float, int, dict[str, float]]:
    led = load_spend_ledger()
    calls = list(led.get("calls") or [])
    tot = round(sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6)
    by_tag: dict[str, float] = {}
    for c in calls:
        tg = str(c.get("tag") or "other")
        by_tag[tg] = round(by_tag.get(tg, 0.0) + float(c.get("pricing_table_cost_usd", 0.0) or 0.0), 6)
    return tot, len(calls), by_tag


class UnifiedCycleBudgetGuard:
    """Thread-safe budget guard enforcing <= $18.50 USD cumulative Step 7 API spend."""

    def __init__(self, max_budget_usd: float) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard invariant ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        init_usd, init_calls, _ = sum_step7_spend_usd()
        self.spent_pricing_table_usd = init_usd
        self.in_flight_reserved_usd = 0.0
        self.call_count = init_calls

    def reserve(self, amount_usd: float) -> float:
        amt = max(0.0, float(amount_usd))
        with self._lock:
            projected = self.spent_pricing_table_usd + self.in_flight_reserved_usd + amt
            if projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(
                    f"Step 7 budget cap reached: spent=${self.spent_pricing_table_usd:.4f} "
                    f"+ in_flight=${self.in_flight_reserved_usd:.4f} + reserve=${amt:.4f} "
                    f"> cap=${self.max_budget_usd:.2f}"
                )
            self.in_flight_reserved_usd = round(self.in_flight_reserved_usd + amt, 6)
            return amt

    def release(self, reserved_usd: float) -> None:
        with self._lock:
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )

    def record_call(
        self,
        *,
        model: str,
        usage_info: dict[str, Any],
        service_tier: str,
        tag: str,
        split_v2: str,
        reserved_usd: float = 0.0,
        status: str = "completed",
    ) -> float:
        in_rate, out_rate = get_step7_rates(model)
        tier_mult = 0.5 if service_tier.strip().lower() in ("flex", "deferred") else 1.0
        b_in = int(usage_info.get("billable_input_tokens", 0) or 0)
        b_out = int(usage_info.get("billable_output_tokens", 0) or 0)
        cost_usd = round(
            tier_mult * ((b_in / 1_000_000.0) * in_rate + (b_out / 1_000_000.0) * out_rate),
            6,
        )
        with self._lock:
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + cost_usd, 6)
            self.call_count += 1

        # Persist atomically (NEVER write Dev-Val match IDs into ledger!)
        entry = {
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tag": tag,
            "split_v2": split_v2,
            "model": model,
            "service_tier": service_tier,
            "status": status,
            "billable_input_tokens": b_in,
            "billable_output_tokens": b_out,
            "total_input_tokens": int(usage_info.get("total_input_tokens", 0) or 0),
            "total_tool_use_tokens": int(usage_info.get("total_tool_use_tokens", 0) or 0),
            "total_output_tokens": int(usage_info.get("total_output_tokens", 0) or 0),
            "total_thought_tokens": int(usage_info.get("total_thought_tokens", 0) or 0),
            "pricing_table_cost_usd": cost_usd,
        }
        with _LEDGER_LOCK:
            STEP7_DIR.mkdir(parents=True, exist_ok=True)
            led = load_spend_ledger()
            calls = list(led.get("calls") or [])
            calls.append(entry)
            tot = round(sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6)
            by_tag: dict[str, float] = {}
            for c in calls:
                tg = str(c.get("tag") or "other")
                by_tag[tg] = round(
                    by_tag.get(tg, 0.0) + float(c.get("pricing_table_cost_usd", 0.0) or 0.0), 6
                )
            _atomic_write_json(
                SPEND_LEDGER_JSON,
                {
                    "total_pricing_table_usd": tot,
                    "total_calls": len(calls),
                    "by_tag": by_tag,
                    "calls": calls,
                },
            )
        return cost_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_pricing_table_usd": round(self.spent_pricing_table_usd, 6),
                "in_flight_reserved_usd": round(self.in_flight_reserved_usd, 6),
                "remaining_usd": round(
                    self.max_budget_usd - self.spent_pricing_table_usd - self.in_flight_reserved_usd,
                    6,
                ),
                "call_count": self.call_count,
            }


# ---------------------------------------------------------------------------
# Data Loaders & Causal Zero-GT Trigger Selector
# ---------------------------------------------------------------------------


def load_step6_docs(allowed_ids: set[str], heldout_ids: set[str]) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    s6_cache = STEP6_DIR / "cache"
    if not s6_cache.is_dir():
        return docs
    for fp in sorted(s6_cache.glob("*.json")):
        if fp.name.startswith("_"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            assert mid not in heldout_ids, f"HELDOUT-103 LEAKAGE BLOCKED: {mid}"
            if mid not in allowed_ids:
                continue
            if d.get("points_a") is None or d.get("points_b") is None:
                continue
            docs[mid] = d
    return docs


def load_decision2_docs(allowed_ids: set[str], heldout_ids: set[str]) -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    d2_cache = STEP6B_DIR / "cache_409"
    if not d2_cache.is_dir():
        return docs
    for fp in sorted(d2_cache.glob("*.json")):
        if fp.name.startswith("_"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            assert mid not in heldout_ids, f"HELDOUT-103 LEAKAGE BLOCKED: {mid}"
            if mid not in allowed_ids:
                continue
            docs[mid] = d
    return docs


def is_prev_var_truncated(
    s6_doc: dict[str, Any] | None,
    s4_doc: dict[str, Any] | None,
) -> bool:
    for doc in (s6_doc, s4_doc):
        if doc is None:
            continue
        vm = doc.get("video_meta") or {}
        sec = float(vm.get("active_footage_sec", 0.0) or 0.0)
        nc = int(vm.get("n_clips", 0) or len(doc.get("clips") or []))
        if sec >= 30.0 or nc >= 6:
            return True
    return False


def select_step7_targets(
    train_ids: list[str],
    dev_ids: list[str],
    zoom_docs: dict[str, dict[str, Any]],
    hero_map: dict[str, tuple[int, int]],
    v4_preds: dict[str, dict[str, Any]],
    s4_docs: dict[str, dict[str, Any]],
    s6_docs: dict[str, dict[str, Any]],
    *,
    trigger_mode: str = "broad",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Deterministic zero-GT causal high-scoring & truncated-VAR trigger (identical both splits)."""
    targets: dict[str, dict[str, Any]] = {}
    counts: dict[str, dict[str, int]] = {}
    for split_name, mids in (("train_322", train_ids), ("dev_val_87", dev_ids)):
        n_trig = n_trunc = n_no_var = 0
        for mid in mids:
            h_tot = int(hero_map[mid][0]) + int(hero_map[mid][1])
            z_tot = int(zoom_docs[mid]["points_a"]) + int(zoom_docs[mid]["points_b"])
            v_tot = int(v4_preds[mid]["pred_pts"][0]) + int(v4_preds[mid]["pred_pts"][1])
            max_tot = max(h_tot, z_tot, v_tot)
            trunc = is_prev_var_truncated(s6_docs.get(mid), s4_docs.get(mid))
            no_prev_var = (mid not in s6_docs) and (mid not in s4_docs)

            if trigger_mode == "broad":
                hit = (max_tot >= 6) or trunc
            elif trigger_mode == "medium":
                hit = (max_tot >= 8) or trunc
            elif trigger_mode == "tight":
                hit = (max_tot >= 10) or trunc or (max_tot >= 8 and no_prev_var)
            else:
                raise ValueError(f"Unknown trigger_mode: {trigger_mode}")

            if hit:
                n_trig += 1
                if trunc:
                    n_trunc += 1
                if no_prev_var:
                    n_no_var += 1
                targets[mid] = {
                    "match_id": mid,
                    "split_v2": split_name,
                    "trigger_mode": trigger_mode,
                    "max_tot": max_tot,
                    "prev_var_trunc": trunc,
                    "no_prev_var": no_prev_var,
                }
        counts[split_name] = {
            "n_split": len(mids),
            "triggered_total": n_trig,
            "prev_var_trunc": n_trunc,
            "no_prev_var": n_no_var,
        }
    summary = {
        "trigger_mode": trigger_mode,
        "train_322": counts["train_322"],
        "dev_val_87": counts["dev_val_87"],
        "combined_triggered_total": len(targets),
    }
    return targets, summary


# ---------------------------------------------------------------------------
# Unified Blind Candidate Windows (Arm A) & Neutral Timestamp Hints (Arm B)
# ---------------------------------------------------------------------------


def build_step7_uncapped_windows(
    zoom_doc: dict[str, Any],
    v4_doc: dict[str, Any],
    d2_doc: dict[str, Any] | None,
    bundle: dict[str, Any],
    *,
    v4_conf_thr: float = 0.35,
    fx4_p_thr: float = 0.35,
    d2_p_thr: float = 0.30,
    max_uncovered_alarms: int = 14,
    max_total_sec: float = 96.0,
    max_clip_sec: float = 10.0,
    merge_gap_sec: float = 1.5,
) -> list[dict[str, Any]]:
    """Uncapped blind candidate pool combining Zoom v3 + Fast-CV v4 + Decision 2 + fx4 bursts."""
    dur = max(4.0, float(bundle["duration_sec"]))
    z_evs = _zoom_point_events(zoom_doc)
    z_times = [float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0) for e in z_evs]

    raw_wins: list[dict[str, Any]] = []

    # 1. ALL Zoom v3 point event windows [t - 2.0s, t + 3.2s] (neutral AUDIT_WINDOW)
    for e in z_evs:
        t_ev = float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0)
        w0 = max(0.0, t_ev - 2.0)
        w1 = min(dur, t_ev + 3.2)
        if w1 - w0 < 1.0:
            w1 = min(dur, w0 + 2.0)
        raw_wins.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "anchor_t": round(t_ev, 2),
                "priority": 3.0,
                "kind": "ZOOM_EVENT",
                "tag": "AUDIT_WINDOW",
            }
        )

    alarm_cands: list[tuple[float, float, float, float, str]] = []

    # 2. Fast-CV v4 decoded events (conf >= 0.35)
    for ev in v4_doc.get("events") or []:
        conf = float(ev.get("confidence", 0.0) or 0.0)
        ts = float(ev.get("t_sec", -999.0) or -999.0)
        if conf < v4_conf_thr or ts < 0.0:
            continue
        well_covered = any(
            (float(w["w0"]) + 0.5 <= ts <= float(w["w1"]) - 1.0) for w in raw_wins
        )
        if well_covered:
            continue
        w0 = max(0.0, ts - 2.0)
        w1 = min(dur, ts + 3.0)
        if any(abs(ts - zt) <= 5.0 for zt in z_times):
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
                    "anchor_t": round(ts, 2),
                    "priority": 2.95,
                    "kind": "ZOOM_EVENT",
                    "tag": "AUDIT_WINDOW",
                }
            )
            continue
        alarm_cands.append((conf + 0.20, w0, w1, ts, "v4_event"))

    # 3. Gemini Decision 2 calibrated scoring episodes (is_points_noul >= 0.30 or sum(p_pts) >= 0.30)
    for ep in (d2_doc or {}).get("episodes") or []:
        p_noul = float(ep.get("is_points_noul", 0.0) or 0.0)
        cprobs = ep.get("class_probs") or {}
        p_cls = sum(float(cprobs.get(k, 0.0) or 0.0) for k in ("points_2", "points_3", "points_4"))
        p_best = max(p_noul, p_cls)
        if p_best < d2_p_thr:
            continue
        t_aw = float(ep.get("t_award", -999.0) or -999.0)
        t0_e = float(ep.get("t0", t_aw) or t_aw)
        t1_e = float(ep.get("t1", t_aw) or t_aw)
        if t_aw < 0.0:
            continue
        w0 = max(0.0, min(t0_e, t_aw) - 1.8)
        w1 = min(dur, max(t1_e, t_aw) + 2.8)
        if w1 - w0 > 6.0:
            w0 = max(0.0, t_aw - 2.5)
            w1 = min(dur, w0 + 6.0)
        if any(abs(t_aw - zt) <= 5.0 for zt in z_times):
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
                    "anchor_t": round(t_aw, 2),
                    "priority": 2.92,
                    "kind": "ZOOM_EVENT",
                    "tag": "AUDIT_WINDOW",
                }
            )
            continue
        alarm_cands.append((p_best + 0.25, w0, w1, t_aw, "decision2"))

    # 4. fx4 Hand Student v4 bursts (p >= 0.35)
    fx4_bursts = extract_fx4_hand_student_v4_bursts(bundle, p_thr=fx4_p_thr)
    for b in fx4_bursts:
        tp = float(b["t_peak"])
        if any(abs(tp - zt) <= 5.0 for zt in z_times):
            continue
        w0 = max(0.0, float(b["t0"]) - 1.5)
        w1 = min(dur, float(b["t1"]) + 2.4)
        if w1 - w0 > 6.0:
            w0 = max(0.0, tp - 2.5)
            w1 = min(dur, w0 + 6.0)
        alarm_cands.append((float(b["p_pts"]), w0, w1, tp, "fx4_burst"))

    alarm_cands.sort(key=lambda x: (-x[0], x[3]))
    added_alarm_ts: list[float] = []
    for rank_sc, w0, w1, anchor_t, src_kind in alarm_cands:
        if len(added_alarm_ts) >= max_uncovered_alarms:
            break
        if any(abs(anchor_t - prev_t) <= 4.0 for prev_t in added_alarm_ts):
            continue
        raw_wins.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "anchor_t": round(anchor_t, 2),
                "priority": 1.8 + min(1.15, rank_sc),
                "kind": "LOCAL_ALARM",
                "tag": "LOCAL_ALARM",
                "alarm_src": src_kind,
            }
        )
        added_alarm_ts.append(anchor_t)

    # Safe fallbacks if empty
    if not raw_wins:
        for b in extract_fx4_hand_student_v4_bursts(bundle, p_thr=0.20)[:6]:
            tp = float(b["t_peak"])
            w0 = max(0.0, float(b["t0"]) - 1.5)
            w1 = min(dur, float(b["t1"]) + 2.4)
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
                    "anchor_t": round(tp, 2),
                    "priority": 0.6 + float(b["p_pts"]),
                    "kind": "LOCAL_ALARM",
                    "tag": "LOCAL_ALARM",
                }
            )
    if not raw_wins:
        for ts_sc, _ in detect_athlete_scramble_burst_times(bundle["fx"], 0.0, dur, max_spikes=5):
            raw_wins.append(
                {
                    "w0": round(max(0.0, ts_sc - 0.5), 2),
                    "w1": round(min(dur, ts_sc + 5.0), 2),
                    "anchor_t": round(ts_sc, 2),
                    "priority": 0.4,
                    "kind": "LOCAL_ALARM",
                    "tag": "LOCAL_ALARM",
                }
            )
    if not raw_wins:
        mid_t = 0.5 * dur
        raw_wins.append(
            {
                "w0": round(max(0.0, mid_t - 4.0), 2),
                "w1": round(min(dur, mid_t + 4.0), 2),
                "anchor_t": round(mid_t, 2),
                "priority": 0.3,
                "kind": "LOCAL_ALARM",
                "tag": "LOCAL_ALARM",
            }
        )

    ranked = sorted(raw_wins, key=lambda w: (-float(w["priority"]), float(w["w0"])))
    kept: list[dict[str, Any]] = []
    acc_sec = 0.0
    for w in ranked:
        d_s = max(0.0, float(w["w1"]) - float(w["w0"]))
        if acc_sec + d_s > max_total_sec and kept:
            continue
        kept.append(w)
        acc_sec += d_s

    kept.sort(key=lambda w: (float(w["w0"]), -float(w["priority"])))

    merged: list[dict[str, Any]] = []
    for w in kept:
        w0, w1 = float(w["w0"]), float(w["w1"])
        if w1 - w0 > max_clip_sec:
            at = float(w["anchor_t"])
            w0 = max(0.0, at - 0.45 * max_clip_sec)
            w1 = min(dur, w0 + max_clip_sec)
        if merged:
            prev = merged[-1]
            cand_end = max(float(prev["w1"]), w1)
            if (
                w0 <= float(prev["w1"]) + merge_gap_sec
                and (cand_end - float(prev["w0"])) <= max_clip_sec
            ):
                prev["w1"] = round(cand_end, 2)
                prev["priority"] = max(float(prev["priority"]), float(w["priority"]))
                prev["kinds"].add(str(w["kind"]))
                continue
            if w0 < float(prev["w1"]):
                w0 = round(float(prev["w1"]), 2)
                if w1 - w0 < 1.0:
                    w1 = round(min(dur, w0 + 2.0), 2)
        merged.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "priority": float(w["priority"]),
                "kinds": {str(w["kind"])},
            }
        )

    clips: list[dict[str, Any]] = []
    tot = 0.0
    for c in merged:
        d_s = float(c["w1"]) - float(c["w0"])
        if tot + d_s > max_total_sec + 0.25 and clips:
            rem = max_total_sec - tot
            if rem < 2.0:
                continue
            c["w1"] = round(float(c["w0"]) + rem, 2)
            d_s = float(c["w1"]) - float(c["w0"])
        tot += d_s
        banner_tag = "AUDIT_WINDOW" if "ZOOM_EVENT" in c["kinds"] else "LOCAL_ALARM"
        clips.append(
            {
                "clip_id": len(clips) + 1,
                "w0": float(c["w0"]),
                "w1": float(c["w1"]),
                "duration_sec": round(d_s, 2),
                "tag": banner_tag,
                "has_zoom_event": "ZOOM_EVENT" in c["kinds"],
                "has_local_alarm": "LOCAL_ALARM" in c["kinds"],
            }
        )
    return clips


def build_neutral_timestamp_hints(clips: list[dict[str, Any]]) -> list[str]:
    """Builds neutral blind timestamp hints (ZERO point guesses or labels)."""
    hints: list[str] = []
    for c in clips:
        w0, w1 = float(c["w0"]), float(c["w1"])
        hints.append(f"{format_mmss(w0)} to {format_mmss(w1)} (t={w0:.0f}s to {w1:.0f}s)")
    return hints


def build_arm_a_prompt(
    bundle: dict[str, Any],
    zoom_doc: dict[str, Any],
    clips: list[dict[str, Any]],
) -> str:
    base = build_micro_var_prompt(bundle, zoom_doc, clips)
    extra = (
        "\nIMPORTANT COMPLETENESS CHECK:\n"
        "- Active matches can contain 6 to 12+ genuine scoring sequences across the reel. "
        "Audit EVERY clip from CLIP #1 through the final clip with equal rigor, and emit EVERY "
        "confirmed +2/+3/+4 scoring gesture without truncating or stopping early.\n"
    )
    return base + extra


def build_agentic_full_match_prompt(
    bundle: dict[str, Any],
    neutral_hints: list[str],
) -> str:
    dur = float(bundle["duration_sec"])
    hint_block = (
        "\n".join(f"  - {h}" for h in neutral_hints)
        if neutral_hints
        else "  - None pre-flagged; scan the full timeline from 00:00 to the end."
    )
    return (
        f"You are an INDEPENDENT Chief IBJJF Black-Belt Referee Adjudicator auditing ONE complete, "
        f"unbroken masked {bundle['uniform']} BJJ match video (total duration {format_mmss(dur)} / {dur:.1f}s).\n\n"
        "FULL-MATCH AGENTIC SCAN INSTRUCTIONS:\n"
        "1. SCAN THE ENTIRE MATCH FROM 00:00 TO THE FINAL SECOND:\n"
        "   - Do NOT rely only on the neutral candidate intervals listed below! High-scoring matches "
        "frequently include additional referee point signals outside pre-flagged intervals (including "
        "rapid back-to-back scoring chains, far-corner referee signals, backlit hands, or low chest-height "
        "referee raises).\n"
        "   - Actively navigate the full video timeline and zoom/inspect at high frame rate whenever "
        "you see the center referee raise an arm OR whenever one athlete achieves a clear takedown, sweep, "
        "guard pass, knee on belly, mount, or back control.\n"
        "2. NEUTRAL CANDIDATE ACTIVITY INTERVALS (BLIND HINTS ONLY; MANY MAY BE 0-PT ADVANTAGES OR RESETS, "
        "AND REAL SCORES ALSO OCCUR OUTSIDE THESE INTERVALS):\n"
        f"{hint_block}\n\n"
        "STRICT IBJJF SCORING CRITERIA:\n"
        "1. ADVANTAGE (0 POINTS -> DO NOT INCLUDE IN `events`):\n"
        "   - Referee extends arm horizontally/sideways OR diagonally (~45 degrees) with a FLAT OPEN PALM "
        "(fingers pressed together, no folded fingers, no V-gaps), OR the grappling position never stabilized "
        "for 3.0s (near pass, near sweep, submission attempt).\n"
        "2. CONFIRMED POINTS (+2, +3, +4 -> INCLUDE EVERY VALID EVENT IN `events`):\n"
        "   - Center foreground referee raises an arm vertically with CLEARLY SEPARATED FINGERS and remaining "
        "fingers folded:\n"
        "     * +2 (2 separated fingers, V-sign): takedown, sweep, knee_on_belly.\n"
        "     * +3 (3 separated fingers): guard_pass (full pass past legs to side control or north-south).\n"
        "     * +4 (4 separated fingers, thumb tucked): mount, back_control (both hooks/body triangle), back_mount.\n"
        "   - Off-screen exception: ONLY if the center referee is completely off-camera/occluded during an "
        "unmistakable 3.0s stabilized IBJJF scoring transition, emit it with `referee_confirmed=false`. "
        "If the center referee IS visible and gives a flat-palm advantage, closed fist, or no signal, do NOT award points.\n"
        "3. REJECT NON-SCORING SIGNALS:\n"
        "   - Penalties (closed fist, pointing down/at athlete, stalling warning), 'Combate'/'Parou' resets, "
        "post-match winner hand raise, or ANY adjacent background-mat referee.\n"
        "4. BACK-TO-BACK CHAINS & DEDUPLICATION:\n"
        "   - Count EVERY distinct scoring event in rapid chains (for example +2 takedown/sweep -> +3 guard pass "
        "-> +4 mount/back control within seconds, or repeated guard pass -> mount -> escape -> pass chains).\n"
        "   - Do NOT double-count a referee briefly holding or re-signaling the exact same single scoring action "
        "within 6 seconds without a new positional transition.\n"
        "5. CONSISTENT ATHLETE IDENTITY:\n"
        "   - Athlete A = center referee's WRISTBAND hand (`armband`, anatomical RIGHT arm).\n"
        "   - Athlete B = center referee's BARE wrist (`no_armband`, anatomical LEFT arm).\n"
        "   - Describe both athletes' gi/rashguard/shorts in `athlete_a_desc` and `athlete_b_desc` and keep "
        "Athlete A and Athlete B 100% consistent from 00:00 to the end of the match.\n\n"
        "Return strict JSON matching the schema with chronological `events`, `points_a`, `points_b`, and `audit_notes`."
    )


def normalize_agentic_events(
    raw_parsed: dict[str, Any],
    duration_sec: float,
    *,
    dedup_window_sec: float = 2.5,
) -> list[dict[str, Any]]:
    raw_evs = raw_parsed.get("events") if isinstance(raw_parsed, dict) else []
    out: list[dict[str, Any]] = []
    for raw in raw_evs or []:
        if not isinstance(raw, dict):
            continue
        pts = int(raw.get("points", 0) or 0)
        if pts not in VALID_POINT_VALUES:
            continue
        ath = str(raw.get("athlete") or "").strip().upper()
        wb = str(raw.get("wristband_hand") or "unclear").strip().lower()
        if ath not in ("A", "B"):
            if wb == "armband":
                ath = "A"
            elif wb == "no_armband":
                ath = "B"
            else:
                continue
        ts = float(raw.get("timestamp_sec", 0.0) or 0.0)
        ts = round(max(0.0, min(duration_sec + 2.0, ts)), 2)
        out.append(
            {
                "timestamp_sec": ts,
                "athlete": ath,
                "wristband_hand": wb,
                "ref_arm": str(raw.get("ref_arm") or ("right" if ath == "A" else "left")).lower(),
                "event_type": str(raw.get("event_type") or "sweep").lower(),
                "points": pts,
                "fingers_seen": str(raw.get("fingers_seen") or "")[:60],
                "referee_confirmed": bool(raw.get("referee_confirmed", True)),
                "confidence": round(float(np.clip(float(raw.get("confidence", 0.85)), 0.0, 1.0)), 3),
                "evidence": str(raw.get("evidence") or "")[:240],
            }
        )
    out.sort(key=lambda e: (float(e["timestamp_sec"]), -int(e["points"])))
    deduped: list[dict[str, Any]] = []
    for ev in out:
        dup = False
        for prev in reversed(deduped):
            if abs(float(ev["timestamp_sec"]) - float(prev["timestamp_sec"])) > dedup_window_sec:
                break
            if prev["athlete"] == ev["athlete"] and int(prev["points"]) == int(ev["points"]):
                if float(ev["confidence"]) > float(prev["confidence"]):
                    prev.update(ev)
                dup = True
                break
        if not dup:
            deduped.append(ev)
    return deduped


# ---------------------------------------------------------------------------
# Gemini Interactions API Invokers (Static 8 fps Reel & Agentic Full Video)
# ---------------------------------------------------------------------------


def _poll_interaction(
    raw_client: Any,
    inter_obj: Any,
    *,
    tier_try: str,
    model: str,
    tag: str,
    split_v2: str,
    guard: UnifiedCycleBudgetGuard,
    timeout_sec: float = 420.0,
) -> Any:
    st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
    cid = str(_interaction_field(inter_obj, "id") or "").strip()
    dl_cur = time.monotonic() + float(timeout_sec)
    poll_dt = 5.0 if tier_try == "flex" else 3.0
    while st_cur and st_cur != "completed" and cid:
        if st_cur in _TERMINAL_POLL_STATUSES or st_cur == "incomplete":
            u_fail = extract_detailed_usage(inter_obj)
            if u_fail["billable_input_tokens"] > 0 or u_fail["billable_output_tokens"] > 0:
                guard.record_call(
                    model=model,
                    usage_info=u_fail,
                    service_tier=tier_try,
                    tag=f"{tag}_failed_{st_cur}",
                    split_v2=split_v2,
                    reserved_usd=0.0,
                    status=st_cur,
                )
            err_info = _interaction_field(inter_obj, "error")
            raise RuntimeError(f"step7 interaction {cid} status={st_cur} err={err_info}")
        if time.monotonic() >= dl_cur:
            with contextlib.suppress(Exception):
                raw_client.interactions.cancel(id=cid)
            raise TimeoutError(f"step7 interaction {cid} ({tier_try}) timed out after {timeout_sec:.0f}s")
        time.sleep(poll_dt)
        inter_obj = _call_with_retries(lambda _id=cid: raw_client.interactions.get(id=_id))
        st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
    return inter_obj


def invoke_step7_interaction(
    raw_client: Any,
    *,
    video_input: dict[str, Any],
    prompt: str,
    schema: dict[str, Any],
    guard: UnifiedCycleBudgetGuard,
    model: str,
    thinking_level: str,
    tag: str,
    split_v2: str,
    neon_tier: NeonServiceTierTracker | None = None,
    force_standard_tier: bool = False,
    reserved_usd: float = 0.0,
) -> dict[str, Any]:
    """Invokes Gemini Interactions API (static or agentic) with exact usage & step logging."""
    base_kwargs: dict[str, Any] = {
        "model": model,
        "input": [video_input, {"type": "text", "text": prompt}],
        "generation_config": {
            "temperature": 0.1,
            "thinking_level": thinking_level,
            "max_output_tokens": 16384,
        },
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema,
        },
        "background": True,
    }

    if force_standard_tier or neon_tier is None or model != "gemini-4-neon":
        tiers_plan: tuple[str, ...] = ("standard",)
    else:
        cur_t = neon_tier.current_tier()
        tiers_plan = ("flex", "standard") if cur_t == "flex" else ("standard",)

    inter = None
    actual_tier = "standard"
    used_schema = True
    t_api0 = time.perf_counter()
    last_exc: Exception | None = None

    for tier_try in tiers_plan:
        call_kw = dict(base_kwargs)
        if tier_try == "flex":
            call_kw["service_tier"] = "flex"
        try:
            try:
                inter_obj = _call_with_retries(
                    lambda _kw=call_kw: raw_client.interactions.create(**_kw)
                )
            except Exception as exc_create:
                msg_c = str(exc_create).lower()
                # If agentic processing rejects response_format schema with 400, retry without schema
                if (
                    video_input.get("processing") == "agentic"
                    and ("400" in msg_c or "invalid" in msg_c or "response_format" in msg_c or "schema" in msg_c)
                    and "response_format" in call_kw
                ):
                    logger.warning(
                        "Agentic create rejected response_format (%s); retrying without response_format.",
                        str(exc_create)[:160],
                    )
                    call_kw2 = {k: v for k, v in call_kw.items() if k != "response_format"}
                    used_schema = False
                    inter_obj = _call_with_retries(
                        lambda _kw=call_kw2: raw_client.interactions.create(**_kw)
                    )
                else:
                    raise
            inter = _poll_interaction(
                raw_client,
                inter_obj,
                tier_try=tier_try,
                model=model,
                tag=tag,
                split_v2=split_v2,
                guard=guard,
                timeout_sec=360.0 if tier_try == "flex" else 480.0,
            )
            actual_tier = tier_try
            if tier_try == "flex" and neon_tier is not None:
                neon_tier.report_flex_success()
            break
        except Exception as exc:
            last_exc = exc
            if tier_try == "flex" and neon_tier is not None:
                msg_l = str(exc).lower()
                hard_err = (
                    ("503" in msg_l)
                    or ("unavailable" in msg_l)
                    or ("exhausted" in msg_l)
                    or ("400" in msg_l)
                )
                neon_tier.report_flex_failure(f"step7: {type(exc).__name__}", hard_error=hard_err)
                continue
            raise

    if inter is None:
        assert last_exc is not None
        raise last_exc

    api_lat_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
    raw_text = extract_interaction_text(inter)
    parsed = parse_json_lenient(raw_text)
    usage_info = extract_detailed_usage(inter)
    steps_info = extract_agentic_steps_summary(inter)
    cost_usd = guard.record_call(
        model=model,
        usage_info=usage_info,
        service_tier=actual_tier,
        tag=tag,
        split_v2=split_v2,
        reserved_usd=reserved_usd,
        status="completed",
    )
    return {
        "model": model,
        "thinking_level": thinking_level,
        "service_tier": actual_tier,
        "used_response_schema": used_schema,
        "api_latency_ms": api_lat_ms,
        "usage": usage_info,
        "steps_summary": steps_info,
        "pricing_table_cost_usd": cost_usd,
        "parsed": parsed,
        "raw_text_len": len(raw_text),
    }


# ---------------------------------------------------------------------------
# Per-Match Arm Runners (Arm A: Uncapped 8 fps VAR | Arm B: Agentic Full Match)
# ---------------------------------------------------------------------------


def run_arm_uncapped_var(
    rec: dict[str, Any],
    zoom_doc: dict[str, Any],
    v4_doc: dict[str, Any],
    d2_doc: dict[str, Any] | None,
    split_ctx: dict[str, Any],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker | None,
    guard: UnifiedCycleBudgetGuard,
    *,
    cache_path: Path,
    model: str = "gemini-4-neon",
    resolution: str = "high",
    thinking_level: str = "low",
    max_total_sec: float = 96.0,
    max_uncovered_alarms: int = 14,
    tag: str = "arm_a_uncapped_var",
    force_standard_tier: bool = False,
) -> dict[str, Any]:
    mid = str(rec["match_id"])
    safe_uri = assert_masked_allowed_record(
        rec, split_ctx["allowed_ids"], split_ctx["heldout_ids"], split_ctx["quarantined_ids"]
    )
    split_v2 = "train_322" if mid in split_ctx["train_set"] else "dev_val_87"

    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    bundle = load_fx4_bout_bundle(mid, rec)
    clips = build_step7_uncapped_windows(
        zoom_doc,
        v4_doc,
        d2_doc,
        bundle,
        max_total_sec=max_total_sec,
        max_uncovered_alarms=max_uncovered_alarms,
    )

    in_rate, out_rate = get_step7_rates(model)
    est_frames = round(sum(float(c["duration_sec"]) for c in clips) * 8.0) + max(0, len(clips) - 1) * 2
    est_in = est_frames * (285.0 if resolution == "high" else 90.0) + 3000.0
    reserve_usd = max(0.08, (est_in / 1e6) * in_rate + (4500.0 / 1e6) * out_rate)
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_s7a_{mid[:12]}_") as td:
        tmp_dir = Path(td)
        reel_path = tmp_dir / "uncapped_var_8fps.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                vmeta = render_v4_micro_var_reel(
                    safe_uri,
                    reel_path,
                    tmp_dir,
                    bundle,
                    clips,
                    token_cache,
                    decode_fps=8,
                    container_fps=4,
                    divider_frames=2,
                )

            t_up0 = time.perf_counter()
            uploaded = _upload_wait_active(raw_client, reel_path)
            upload_sec = time.perf_counter() - t_up0
            up_name = (
                uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            )
            up_uri = (
                uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")
            )

            prompt = build_arm_a_prompt(bundle, zoom_doc, clips)
            video_input = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": 4.0, "content_layers": ["frames"]},
                "resolution": resolution,
            }
            call_out = invoke_step7_interaction(
                raw_client,
                video_input=video_input,
                prompt=prompt,
                schema=MICRO_VAR_RESPONSE_SCHEMA,
                guard=guard,
                model=model,
                thinking_level=thinking_level,
                tag=tag,
                split_v2=split_v2,
                neon_tier=neon_tier,
                force_standard_tier=force_standard_tier,
                reserved_usd=res_amt,
            )
            released = True

            parsed = call_out["parsed"]
            events = normalize_micro_var_events(
                parsed, float(bundle["duration_sec"]), clips, dedup_window_sec=2.5
            )
            pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))
            result = {
                "match_id": mid,
                "split_v2": split_v2,
                "arm": "uncapped_var_8fps",
                "tag": tag,
                "gcs_masked_uri": safe_uri,
                "model": model,
                "resolution": resolution,
                "thinking_level": thinking_level,
                "service_tier": call_out["service_tier"],
                "clips": clips,
                "video_meta": vmeta,
                "upload_sec": round(upload_sec, 3),
                "api_latency_ms": call_out["api_latency_ms"],
                "latency_ms": round((time.perf_counter() - t_m0) * 1000.0, 2),
                "usage": call_out["usage"],
                "steps_summary": call_out["steps_summary"],
                "pricing_table_cost_usd": call_out["pricing_table_cost_usd"],
                "points_a": int(pa),
                "points_b": int(pb),
                "events": events,
                "clip_verdicts": parsed.get("clip_verdicts") if isinstance(parsed, dict) else [],
                "raw_parsed": parsed,
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            with contextlib.suppress(OSError):
                reel_path.unlink(missing_ok=True)


def run_arm_agentic_full(
    rec: dict[str, Any],
    zoom_doc: dict[str, Any],
    v4_doc: dict[str, Any],
    d2_doc: dict[str, Any] | None,
    split_ctx: dict[str, Any],
    raw_client: Any,
    neon_tier: NeonServiceTierTracker | None,
    guard: UnifiedCycleBudgetGuard,
    *,
    cache_path: Path,
    model: str = "gemini-4-neon",
    thinking_level: str = "low",
    tag: str = "arm_b_agentic_full",
    force_standard_tier: bool = False,
) -> dict[str, Any]:
    mid = str(rec["match_id"])
    safe_uri = assert_masked_allowed_record(
        rec, split_ctx["allowed_ids"], split_ctx["heldout_ids"], split_ctx["quarantined_ids"]
    )
    split_v2 = "train_322" if mid in split_ctx["train_set"] else "dev_val_87"

    if cache_path.is_file():
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    bundle = load_fx4_bout_bundle(mid, rec)
    clips = build_step7_uncapped_windows(
        zoom_doc, v4_doc, d2_doc, bundle, max_total_sec=96.0, max_uncovered_alarms=14
    )
    neutral_hints = build_neutral_timestamp_hints(clips)

    in_rate, out_rate = get_step7_rates(model)
    dur_s = max(30.0, float(bundle["duration_sec"]))
    # Conservative initial reserve for agentic video navigation
    est_in = min(140_000.0, dur_s * 300.0 + 15_000.0)
    reserve_usd = max(0.10, (est_in / 1e6) * in_rate + (5000.0 / 1e6) * out_rate)
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_s7b_{mid[:12]}_") as td:
        tmp_dir = Path(td)
        raw_dl = tmp_dir / "masked_src.mp4"
        noaudio_mp4 = tmp_dir / "masked_noaudio.mp4"
        up_name = ""
        try:
            t_dl0 = time.perf_counter()
            with _DOWNLOAD_SEM:
                download_masked_gcs_video(safe_uri, raw_dl)
                # Strip audio (-an) cleanly with zero quality loss
                ff = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(raw_dl),
                        "-c:v",
                        "copy",
                        "-an",
                        "-movflags",
                        "+faststart",
                        str(noaudio_mp4),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                with contextlib.suppress(OSError):
                    raw_dl.unlink(missing_ok=True)
                if ff.returncode != 0 or not noaudio_mp4.is_file():
                    raise RuntimeError(f"ffmpeg -an strip failed: {ff.stderr.strip()[:200]}")
            dl_strip_sec = time.perf_counter() - t_dl0
            vid_bytes = int(noaudio_mp4.stat().st_size)

            t_up0 = time.perf_counter()
            uploaded = _upload_wait_active(raw_client, noaudio_mp4, timeout_sec=240.0)
            upload_sec = time.perf_counter() - t_up0
            up_name = (
                uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            )
            up_uri = (
                uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")
            )

            prompt = build_agentic_full_match_prompt(bundle, neutral_hints)
            video_input = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": "agentic",
            }
            call_out = invoke_step7_interaction(
                raw_client,
                video_input=video_input,
                prompt=prompt,
                schema=AGENTIC_RESPONSE_SCHEMA,
                guard=guard,
                model=model,
                thinking_level=thinking_level,
                tag=tag,
                split_v2=split_v2,
                neon_tier=neon_tier,
                force_standard_tier=force_standard_tier,
                reserved_usd=res_amt,
            )
            released = True

            parsed = call_out["parsed"]
            events = normalize_agentic_events(
                parsed, float(bundle["duration_sec"]), dedup_window_sec=2.5
            )
            pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))
            result = {
                "match_id": mid,
                "split_v2": split_v2,
                "arm": "agentic_full_video",
                "tag": tag,
                "gcs_masked_uri": safe_uri,
                "model": model,
                "thinking_level": thinking_level,
                "service_tier": call_out["service_tier"],
                "used_response_schema": call_out["used_response_schema"],
                "neutral_hints": neutral_hints,
                "video_meta": {
                    "duration_sec": round(float(bundle["duration_sec"]), 2),
                    "video_bytes_noaudio": vid_bytes,
                    "dl_strip_sec": round(dl_strip_sec, 3),
                },
                "upload_sec": round(upload_sec, 3),
                "api_latency_ms": call_out["api_latency_ms"],
                "latency_ms": round((time.perf_counter() - t_m0) * 1000.0, 2),
                "usage": call_out["usage"],
                "steps_summary": call_out["steps_summary"],
                "pricing_table_cost_usd": call_out["pricing_table_cost_usd"],
                "points_a": int(pa),
                "points_b": int(pb),
                "events": events,
                "raw_parsed": parsed,
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            with contextlib.suppress(OSError):
                raw_dl.unlink(missing_ok=True)
                noaudio_mp4.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Phase 1: Controlled 5-Match Train-322 Smoke Test (<= $1.80 Cap)
# ---------------------------------------------------------------------------


def run_smoke_comparison(
    split_ctx: dict[str, Any],
    zoom_docs: dict[str, dict[str, Any]],
    hero_map: dict[str, tuple[int, int]],
    v4_preds: dict[str, dict[str, Any]],
    s4_docs: dict[str, dict[str, Any]],
    s4_targets: dict[str, dict[str, Any]],
    s6_docs: dict[str, dict[str, Any]],
    s6_targets: dict[str, dict[str, Any]],
    d2_docs: dict[str, dict[str, Any]],
    raw_client: Any,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
    *,
    thinking_level: str = "low",
    argon_mode: str = "auto",
) -> dict[str, Any]:
    train_set: set[str] = split_ctx["train_set"]
    gold: dict[str, dict[str, Any]] = split_ctx["gold_by_id"]

    for mid in SMOKE_TRAIN322_MATCH_IDS:
        assert mid in train_set, f"NO-PEEKING GUARD: non-Train smoke match blocked: {mid}"

    arm_a_res: dict[str, dict[str, Any]] = {}
    arm_b_res: dict[str, dict[str, Any]] = {}
    arm_c_res: dict[str, dict[str, Any]] = {}

    # 1. Run Arm A (Uncapped 8 fps Micro-VAR) and Arm B (Agentic Full Video) on all 5 Train-322 matches
    for mid in SMOKE_TRAIN322_MATCH_IDS:
        logger.info("[smoke] Running Arm A (uncapped_var_8fps) on %s ...", mid)
        arm_a_res[mid] = run_arm_uncapped_var(
            gold[mid],
            zoom_docs[mid],
            v4_preds[mid],
            d2_docs.get(mid),
            split_ctx,
            raw_client,
            token_cache,
            neon_tier,
            guard,
            cache_path=SMOKE_CACHE_DIR / f"arm_a_{mid}.json",
            model="gemini-4-neon",
            resolution="high",
            thinking_level=thinking_level,
            max_total_sec=96.0,
            max_uncovered_alarms=14,
            tag="smoke_arm_a_uncapped_var",
        )
        logger.info(
            "[smoke] Arm A %s -> (%d,%d) clips=%d sec=%.1f api=%.1fs $%.4f (tot=$%.4f)",
            mid,
            arm_a_res[mid]["points_a"],
            arm_a_res[mid]["points_b"],
            int(arm_a_res[mid]["video_meta"]["n_clips"]),
            float(arm_a_res[mid]["video_meta"]["active_footage_sec"]),
            float(arm_a_res[mid]["api_latency_ms"]) / 1000.0,
            float(arm_a_res[mid]["pricing_table_cost_usd"]),
            guard.spent_pricing_table_usd,
        )

        logger.info("[smoke] Running Arm B (agentic_full_neon) on %s ...", mid)
        arm_b_res[mid] = run_arm_agentic_full(
            gold[mid],
            zoom_docs[mid],
            v4_preds[mid],
            d2_docs.get(mid),
            split_ctx,
            raw_client,
            neon_tier,
            guard,
            cache_path=SMOKE_CACHE_DIR / f"arm_b_{mid}.json",
            model="gemini-4-neon",
            thinking_level=thinking_level,
            tag="smoke_arm_b_agentic_full",
        )
        ub = arm_b_res[mid]["usage"]
        sb = arm_b_res[mid]["steps_summary"]
        logger.info(
            "[smoke] Arm B %s -> (%d,%d) agentic=%s calls=%d in=%d tool=%d out=%d th=%d api=%.1fs $%.4f (tot=$%.4f)",
            mid,
            arm_b_res[mid]["points_a"],
            arm_b_res[mid]["points_b"],
            sb.get("used_agentic_processing"),
            int(sb.get("n_processing_calls", 0)),
            int(ub.get("total_input_tokens", 0)),
            int(ub.get("total_tool_use_tokens", 0)),
            int(ub.get("total_output_tokens", 0)),
            int(ub.get("total_thought_tokens", 0)),
            float(arm_b_res[mid]["api_latency_ms"]) / 1000.0,
            float(arm_b_res[mid]["pricing_table_cost_usd"]),
            guard.spent_pricing_table_usd,
        )

    # Compare Arm A vs Arm B on the 5 Train-322 smoke matches to pick modality for Arm C (Argon probe)
    err_a_mean = float(
        np.mean(
            [
                err_best(
                    arm_a_res[m]["points_a"],
                    arm_a_res[m]["points_b"],
                    int(gold[m]["final_points_a"]),
                    int(gold[m]["final_points_b"]),
                )
                for m in SMOKE_TRAIN322_MATCH_IDS
            ]
        )
    )
    err_b_mean = float(
        np.mean(
            [
                err_best(
                    arm_b_res[m]["points_a"],
                    arm_b_res[m]["points_b"],
                    int(gold[m]["final_points_a"]),
                    int(gold[m]["final_points_b"]),
                )
                for m in SMOKE_TRAIN322_MATCH_IDS
            ]
        )
    )
    if argon_mode == "auto":
        chosen_argon_mode = "agentic" if err_b_mean <= err_a_mean else "uncapped_var"
    else:
        chosen_argon_mode = argon_mode
    logger.info(
        "[smoke] Arm A MAE=%.3f vs Arm B MAE=%.3f -> probing Arm C (gemini-4-argon) with mode=%s",
        err_a_mean,
        err_b_mean,
        chosen_argon_mode,
    )

    for mid in ARGON_SMOKE_MATCH_IDS:
        try:
            if chosen_argon_mode == "agentic":
                arm_c_res[mid] = run_arm_agentic_full(
                    gold[mid],
                    zoom_docs[mid],
                    v4_preds[mid],
                    d2_docs.get(mid),
                    split_ctx,
                    raw_client,
                    None,
                    guard,
                    cache_path=SMOKE_CACHE_DIR / f"arm_c_{chosen_argon_mode}_{mid}.json",
                    model="gemini-4-argon",
                    thinking_level=thinking_level,
                    tag="smoke_arm_c_argon",
                    force_standard_tier=True,
                )
            else:
                arm_c_res[mid] = run_arm_uncapped_var(
                    gold[mid],
                    zoom_docs[mid],
                    v4_preds[mid],
                    d2_docs.get(mid),
                    split_ctx,
                    raw_client,
                    token_cache,
                    None,
                    guard,
                    cache_path=SMOKE_CACHE_DIR / f"arm_c_{chosen_argon_mode}_{mid}.json",
                    model="gemini-4-argon",
                    resolution="high",
                    thinking_level=thinking_level,
                    max_total_sec=96.0,
                    max_uncovered_alarms=14,
                    tag="smoke_arm_c_argon",
                    force_standard_tier=True,
                )
            logger.info(
                "[smoke] Arm C (argon/%s) %s -> (%d,%d) api=%.1fs $%.4f (tot=$%.4f)",
                chosen_argon_mode,
                mid,
                arm_c_res[mid]["points_a"],
                arm_c_res[mid]["points_b"],
                float(arm_c_res[mid]["api_latency_ms"]) / 1000.0,
                float(arm_c_res[mid]["pricing_table_cost_usd"]),
                guard.spent_pricing_table_usd,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[smoke] Arm C argon failed on %s: %s", mid, exc)
            arm_c_res[mid] = {"error": str(exc)}

    rows: list[dict[str, Any]] = []
    for mid in SMOKE_TRAIN322_MATCH_IDS:
        g = gold[mid]
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        zp = (int(zoom_docs[mid]["points_a"]), int(zoom_docs[mid]["points_b"]))
        hp = hero_map[mid]
        vp = (int(v4_preds[mid]["pred_pts"][0]), int(v4_preds[mid]["pred_pts"][1]))
        p6 = predict_step6_policy(
            "4witness_consensus",
            zp,
            hp,
            vp,
            s4_docs.get(mid),
            s4_targets.get(mid),
            s6_docs.get(mid),
            s6_targets.get(mid),
        )
        e6 = err_best(p6[0], p6[1], ga, gb)
        da = arm_a_res[mid]
        db = arm_b_res[mid]
        ea = err_best(da["points_a"], da["points_b"], ga, gb)
        eb = err_best(db["points_a"], db["points_b"], ga, gb)

        dc = arm_c_res.get(mid)
        c_summary = None
        if dc and "points_a" in dc:
            ec = err_best(dc["points_a"], dc["points_b"], ga, gb)
            c_summary = {
                "mode": chosen_argon_mode,
                "pred_pts": [int(dc["points_a"]), int(dc["points_b"])],
                "err_best": ec,
                "api_sec": round(float(dc["api_latency_ms"]) / 1000.0, 2),
                "cost_usd": float(dc["pricing_table_cost_usd"]),
                "usage": dc["usage"],
                "steps_summary": dc["steps_summary"],
            }
        elif dc:
            c_summary = dc

        rows.append(
            {
                "match_id": mid,
                "duration_sec": float(g.get("duration_sec") or 0.0),
                "gt_pts": [ga, gb],
                "step6a_4w_pred": [int(p6[0]), int(p6[1])],
                "step6a_4w_err": e6,
                "arm_a_uncapped_var": {
                    "pred_pts": [int(da["points_a"]), int(da["points_b"])],
                    "err_best": ea,
                    "n_clips": int(da["video_meta"]["n_clips"]),
                    "active_sec": float(da["video_meta"]["active_footage_sec"]),
                    "api_sec": round(float(da["api_latency_ms"]) / 1000.0, 2),
                    "wall_sec": round(float(da["latency_ms"]) / 1000.0, 2),
                    "service_tier": da["service_tier"],
                    "cost_usd": float(da["pricing_table_cost_usd"]),
                    "usage": da["usage"],
                },
                "arm_b_agentic_full": {
                    "pred_pts": [int(db["points_a"]), int(db["points_b"])],
                    "err_best": eb,
                    "api_sec": round(float(db["api_latency_ms"]) / 1000.0, 2),
                    "wall_sec": round(float(db["latency_ms"]) / 1000.0, 2),
                    "service_tier": db["service_tier"],
                    "cost_usd": float(db["pricing_table_cost_usd"]),
                    "usage": db["usage"],
                    "steps_summary": db["steps_summary"],
                },
                "arm_c_argon_probe": c_summary,
            }
        )

    tot_usd, tot_calls, by_tag = sum_step7_spend_usd()
    summary = {
        "version": "step7_train322_5match_smoke_comparison",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {"train_322_only": True, "zero_dev_val_or_heldout": True, "masked_only": True},
        "argon_probe_mode": chosen_argon_mode,
        "aggregate_5match": {
            "step6a_4w_mean_err": round(float(np.mean([r["step6a_4w_err"] for r in rows])), 4),
            "arm_a_mean_err": round(float(np.mean([r["arm_a_uncapped_var"]["err_best"] for r in rows])), 4),
            "arm_a_mean_cost_usd": round(float(np.mean([r["arm_a_uncapped_var"]["cost_usd"] for r in rows])), 5),
            "arm_a_mean_api_sec": round(float(np.mean([r["arm_a_uncapped_var"]["api_sec"] for r in rows])), 2),
            "arm_b_mean_err": round(float(np.mean([r["arm_b_agentic_full"]["err_best"] for r in rows])), 4),
            "arm_b_mean_cost_usd": round(float(np.mean([r["arm_b_agentic_full"]["cost_usd"] for r in rows])), 5),
            "arm_b_mean_api_sec": round(float(np.mean([r["arm_b_agentic_full"]["api_sec"] for r in rows])), 2),
            "arm_b_agentic_verified_count": sum(
                1 for r in rows if r["arm_b_agentic_full"]["steps_summary"].get("used_agentic_processing")
            ),
        },
        "spend_ledger_summary": {
            "total_pricing_table_usd": tot_usd,
            "total_calls": tot_calls,
            "by_tag": by_tag,
        },
        "per_match_train322_only": rows,
    }
    _atomic_write_json(SMOKE_COMPARISON_JSON, summary)
    return summary


# ---------------------------------------------------------------------------
# Phase 2: Uniform Batch Runner (Strict Split-Blind Logging, <= $18.50 Cap)
# ---------------------------------------------------------------------------


def run_batch(
    *,
    arm: str,
    trigger_mode: str,
    model: str,
    thinking_level: str,
    workers: int,
    max_budget_usd: float,
    split_ctx: dict[str, Any],
    zoom_docs: dict[str, dict[str, Any]],
    hero_map: dict[str, tuple[int, int]],
    v4_preds: dict[str, dict[str, Any]],
    s4_docs: dict[str, dict[str, Any]],
    s6_docs: dict[str, dict[str, Any]],
    d2_docs: dict[str, dict[str, Any]],
    api_key: str,
    token_cache: GcsTokenCache,
    neon_tier: NeonServiceTierTracker,
    guard: UnifiedCycleBudgetGuard,
) -> dict[str, Any]:
    train_ids: list[str] = split_ctx["train_ids"]
    dev_ids: list[str] = split_ctx["dev_ids"]
    gold: dict[str, dict[str, Any]] = split_ctx["gold_by_id"]

    targets, trig_summary = select_step7_targets(
        train_ids, dev_ids, zoom_docs, hero_map, v4_preds, s4_docs, s6_docs, trigger_mode=trigger_mode
    )

    # Reuse identical Train-322 smoke caches into CACHE_DIR if matching arm/model so we never pay twice
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    smoke_prefix = "arm_a_" if arm == "uncapped_var_8fps" else "arm_b_"
    if model == "gemini-4-neon":
        for mid in SMOKE_TRAIN322_MATCH_IDS:
            if mid in targets and not (CACHE_DIR / f"{mid}.json").is_file():
                sp = SMOKE_CACHE_DIR / f"{smoke_prefix}{mid}.json"
                if sp.is_file():
                    shutil.copy2(sp, CACHE_DIR / f"{mid}.json")

    # Deterministic causal ordering: prioritize truncated/high-scoring targets across both splits
    ordered_mids = sorted(
        targets.keys(),
        key=lambda m: (
            0 if targets[m]["prev_var_trunc"] else 1,
            -int(targets[m]["max_tot"]),
            0 if targets[m]["split_v2"] == "dev_val_87" else 1,
            m,
        ),
    )
    todo_mids = [m for m in ordered_mids if not (CACHE_DIR / f"{m}.json").is_file()]
    logger.info(
        "[step7 batch] arm=%s model=%s trigger=%s total_targets=%d cached=%d todo=%d spend=$%.4f cap=$%.2f",
        arm,
        model,
        trigger_mode,
        len(ordered_mids),
        len(ordered_mids) - len(todo_mids),
        len(todo_mids),
        guard.spent_pricing_table_usd,
        max_budget_usd,
    )
    if not todo_mids:
        logger.info("[step7 batch] All %d target matches already cached.", len(ordered_mids))
        return {"trigger_summary": trig_summary, "stats": {"already_cached": len(ordered_mids)}}

    stop_ev = threading.Event()
    serial_lock = threading.Lock()
    log_lock = threading.Lock()
    tls = threading.local()
    stats: Counter[str] = Counter()

    def _thread_client() -> Any:
        c = getattr(tls, "client", None)
        if c is None:
            c = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
            tls.client = c
        return c

    def _worker(mid: str) -> None:
        if stop_ev.is_set():
            with log_lock:
                stats["skipped_budget"] += 1
            return
        rem = guard.max_budget_usd - guard.spent_pricing_table_usd
        ctx_mgr = serial_lock if rem <= 1.00 else contextlib.nullcontext()
        with ctx_mgr:
            if stop_ev.is_set():
                with log_lock:
                    stats["skipped_budget"] += 1
                return
            try:
                cpath = CACHE_DIR / f"{mid}.json"
                if arm == "uncapped_var_8fps":
                    res = run_arm_uncapped_var(
                        gold[mid],
                        zoom_docs[mid],
                        v4_preds[mid],
                        d2_docs.get(mid),
                        split_ctx,
                        _thread_client(),
                        token_cache,
                        neon_tier,
                        guard,
                        cache_path=cpath,
                        model=model,
                        resolution="high",
                        thinking_level=thinking_level,
                        max_total_sec=96.0,
                        max_uncovered_alarms=14,
                        tag="batch_uncapped_var_8fps",
                    )
                elif arm == "agentic_full_video":
                    res = run_arm_agentic_full(
                        gold[mid],
                        zoom_docs[mid],
                        v4_preds[mid],
                        d2_docs.get(mid),
                        split_ctx,
                        _thread_client(),
                        neon_tier,
                        guard,
                        cache_path=cpath,
                        model=model,
                        thinking_level=thinking_level,
                        tag="batch_agentic_full_video",
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                with log_lock:
                    stats["completed"] += 1
                    stats[f"tier_{res.get('service_tier', 'unknown')}"] += 1
                    if res.get("steps_summary", {}).get("used_agentic_processing"):
                        stats["agentic_verified"] += 1
                    # STRICT SPLIT-BLIND PROGRESS LOG (NEVER print match IDs or errors!)
                    if stats["completed"] % 5 == 0 or stats["completed"] == len(todo_mids):
                        logger.info(
                            "[step7 progress] done=%d/%d failed=%d tier=%s api=%.1fs cost=$%.4f cum_spend=$%.4f/$%.2f",
                            stats["completed"],
                            len(todo_mids),
                            stats["failed"],
                            res.get("service_tier"),
                            float(res.get("api_latency_ms", 0.0)) / 1000.0,
                            float(res.get("pricing_table_cost_usd", 0.0)),
                            guard.spent_pricing_table_usd,
                            guard.max_budget_usd,
                        )
            except BudgetExceededError as exc:
                with log_lock:
                    stats["skipped_budget"] += 1
                logger.info("[step7 progress] budget cap reached: %s", exc)
                stop_ev.set()
            except Exception as exc:  # noqa: BLE001
                with log_lock:
                    stats["failed"] += 1
                logger.warning(
                    "[step7 progress] one item failed (%s: %s)", type(exc).__name__, str(exc)[:140]
                )

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = [pool.submit(_worker, m) for m in todo_mids]
        for fut in as_completed(futs):
            fut.result()

    tot_usd, tot_calls, by_tag = sum_step7_spend_usd()
    logger.info(
        "[step7 batch finished] stats=%s | cum_spend=$%.4f calls=%d by_tag=%s",
        dict(stats),
        tot_usd,
        tot_calls,
        by_tag,
    )
    return {
        "trigger_summary": trig_summary,
        "stats": dict(stats),
        "spend_ledger_summary": {"total_pricing_table_usd": tot_usd, "total_calls": tot_calls, "by_tag": by_tag},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 7: Uncapped 8 fps Micro-VAR vs Native Agentic Video.")
    ap.add_argument("--smoke", action="store_true", help="Run 5-match Train-322 smoke comparison (<= $1.80 cap).")
    ap.add_argument("--run-batch", action="store_true", help="Scale winning arm uniformly across triggered targets.")
    ap.add_argument(
        "--arm",
        choices=("uncapped_var_8fps", "agentic_full_video"),
        default="agentic_full_video",
    )
    ap.add_argument("--trigger", choices=("broad", "medium", "tight"), default="medium")
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--thinking-level", choices=("low", "medium"), default="low")
    ap.add_argument("--argon-mode", choices=("auto", "agentic", "uncapped_var"), default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-budget-usd", type=float, default=18.40)
    args = ap.parse_args()

    if args.max_budget_usd > HARD_MAX_BUDGET_USD + 1e-9:
        raise ValueError(f"Hard invariant: budget cap must never exceed ${HARD_MAX_BUDGET_USD:.2f}")

    split_ctx = load_strict_split_manifest()
    train_ids: list[str] = split_ctx["train_ids"]
    dev_ids: list[str] = split_ctx["dev_ids"]
    heldout_ids: set[str] = split_ctx["heldout_ids"]
    allowed_ids: set[str] = split_ctx["allowed_ids"]

    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(heldout_ids) == 103
    assert not ((set(train_ids) | set(dev_ids)) & heldout_ids)

    hero_map = load_hero_t5_map()
    zoom_docs = load_zoom_v3_docs(train_ids, dev_ids)
    eps_by_mid = load_episode_signals(train_ids, dev_ids)
    s4_targets, _ = select_micro_var_targets(train_ids, dev_ids, zoom_docs, hero_map, eps_by_mid)
    s4_docs = load_step4_docs(allowed_ids, heldout_ids)
    v4_preds = load_v4_predictions(train_ids, dev_ids, heldout_ids)
    s6_targets, _ = select_step6_v4_targets(
        train_ids, dev_ids, zoom_docs, hero_map, s4_docs, s4_targets, v4_preds, max_combined=145
    )
    s6_docs = load_step6_docs(allowed_ids, heldout_ids)
    d2_docs = load_decision2_docs(allowed_ids, heldout_ids)

    settings = get_settings()
    api_key = (settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")

    cap = min(SMOKE_MAX_BUDGET_USD, float(args.max_budget_usd)) if args.smoke else float(args.max_budget_usd)
    guard = UnifiedCycleBudgetGuard(max_budget_usd=cap)
    raw_client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
    token_cache = GcsTokenCache()
    neon_tier = NeonServiceTierTracker(raw_client, initial_tier="flex", probe_interval_sec=240.0)

    if args.smoke:
        summary = run_smoke_comparison(
            split_ctx,
            zoom_docs,
            hero_map,
            v4_preds,
            s4_docs,
            s4_targets,
            s6_docs,
            s6_targets,
            d2_docs,
            raw_client,
            token_cache,
            neon_tier,
            guard,
            thinking_level=args.thinking_level,
            argon_mode=args.argon_mode,
        )
        print(json.dumps(summary["aggregate_5match"], indent=2))
        return 0

    if args.run_batch:
        out = run_batch(
            arm=args.arm,
            trigger_mode=args.trigger,
            model=args.model,
            thinking_level=args.thinking_level,
            workers=args.workers,
            max_budget_usd=cap,
            split_ctx=split_ctx,
            zoom_docs=zoom_docs,
            hero_map=hero_map,
            v4_preds=v4_preds,
            s4_docs=s4_docs,
            s6_docs=s6_docs,
            d2_docs=d2_docs,
            api_key=api_key,
            token_cache=token_cache,
            neon_tier=neon_tier,
            guard=guard,
        )
        print(json.dumps(out, indent=2))
        return 0

    for mode in ("broad", "medium", "tight"):
        _, s = select_step7_targets(
            train_ids, dev_ids, zoom_docs, hero_map, v4_preds, s4_docs, s6_docs, trigger_mode=mode
        )
        print(json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
