#!/usr/bin/env python3
"""Step 4: Uniform 8 fps High-Res Micro-VAR Verifier & 3-Witness Adjudicator.

Runs strictly inside data/runtime/score_cycles/uniform_v2/step4_micro_var/.

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 across 39 streams,
     Dev-Val-87 across 11 unseen streams, Heldout-103 LOCKED). Asserts 0 Heldout-103
     and 0 quarantined match access.
  2. Zero Dev-Val-87 peeking: never prints per-match predictions, ground truth, errors,
     or smoke frames for any Dev-Val-87 match. Smoke checks run strictly on Train-322.
  3. 100% masked GCS MP4s only ("masked" in uri and "raw.mp4" not in uri), audio stripped
     (-an), and all temporary MP4s and uploaded Gemini Files deleted inside finally blocks.
  4. Hard budget cap <= $16.00 USD total Gemini API spend via Step4BudgetGuard.
  5. 100% uniform production-parity signals only (Adaptive Zoom v3, Hero T5, Hand Student v3,
     and strict OOF / cold 3-fold Qwen2.5-VL-3B-LoRA).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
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

import cv2
import numpy as np
from google import genai
from google.genai import types

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
CACHE_DIR = STEP4_DIR / "cache"
SMOKE_DIR = STEP4_DIR / "smoke_frames"
EXTRA_SPEND_JSON = CACHE_DIR / "_extra_spend_ledger.json"

COMPLETE_410_READOUT = (
    REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_traincal410_complete/complete_410_readout.json"
)

for _p in (REPO_ROOT / "backend", REPO_ROOT / "scripts", UNIFORM_DIR, STEP3_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import err_best
from build_v8_15fps_cache import build_source_npz_index
from eval_step3_combined import _l1_pair_dist, load_episode_signals, load_zoom_v3_docs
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
    VALID_POINT_VALUES,
    BudgetExceededError,
    _atomic_write_json,
    _call_with_retries,
    _interaction_field,
    _upload_wait_active,
    compute_smooth_referee_crop_box,
    download_masked_gcs_video,
    format_mmss,
    sum_event_points,
)
from step3_adaptive_zoom_v3 import (
    NeonServiceTierTracker,
    _enforce_ibjjf_no_one,
    _fallback_upright_det_crop,
    apply_selective_glare_recovery,
    assert_masked_allowed_record,
    compute_fg_p85_ref_h,
    detect_athlete_scramble_burst_times,
    load_strict_split_manifest,
    load_v3_bout_bundle,
    precompute_smooth_fg_pair_track,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logger = logging.getLogger("step4_micro_var")

HARD_MAX_BUDGET_USD = 16.00
_RENDER_SEM = threading.Semaphore(4)
_EXTRA_SPEND_LOCK = threading.Lock()

MICRO_VAR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "athlete_a_desc": {"type": "string"},
        "athlete_b_desc": {"type": "string"},
        "clip_verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "integer"},
                    "verdict": {
                        "type": "string",
                        "enum": [
                            "confirmed_points",
                            "rejected_advantage",
                            "rejected_penalty_or_reset",
                            "rejected_neighbor_or_non_signal",
                            "rejected_duplicate_resignal",
                            "no_signal",
                        ],
                    },
                    "fingers_seen": {"type": "string"},
                    "wristband_hand": {
                        "type": "string",
                        "enum": ["armband", "no_armband", "unclear", "none"],
                    },
                    "brief_note": {"type": "string"},
                },
                "required": [
                    "clip_id",
                    "verdict",
                    "fingers_seen",
                    "wristband_hand",
                    "brief_note",
                ],
            },
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "integer"},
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
                    "is_duplicate_of_prior_clip": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "clip_id",
                    "timestamp_sec",
                    "athlete",
                    "wristband_hand",
                    "ref_arm",
                    "event_type",
                    "points",
                    "fingers_seen",
                    "referee_confirmed",
                    "is_duplicate_of_prior_clip",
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
        "clip_verdicts",
        "events",
        "points_a",
        "points_b",
        "audit_notes",
    ],
}


# ---------------------------------------------------------------------------
# Step 4 Budget Guard & Spend Ledger (Hard Cap <= $16.00)
# ---------------------------------------------------------------------------


def _append_step4_extra_spend(tbl_usd: float, cons_usd: float) -> None:
    with _EXTRA_SPEND_LOCK:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cur = {"tbl_usd": 0.0, "cons_usd": 0.0, "calls": 0}
        if EXTRA_SPEND_JSON.is_file():
            with contextlib.suppress(OSError, ValueError):
                cur.update(json.loads(EXTRA_SPEND_JSON.read_text(encoding="utf-8")))
        cur["tbl_usd"] = round(float(cur["tbl_usd"]) + float(tbl_usd), 6)
        cur["cons_usd"] = round(float(cur["cons_usd"]) + float(cons_usd), 6)
        cur["calls"] = int(cur["calls"]) + 1
        _atomic_write_json(EXTRA_SPEND_JSON, cur)


def sum_step4_spend_usd() -> tuple[float, float, int]:
    """Computes exact cumulative pricing_table and conservative USD spent inside step4_micro_var."""
    tbl = 0.0
    cons = 0.0
    calls = 0
    if EXTRA_SPEND_JSON.is_file():
        with contextlib.suppress(OSError, ValueError, TypeError):
            led = json.loads(EXTRA_SPEND_JSON.read_text(encoding="utf-8"))
            tbl += float(led.get("tbl_usd", 0.0) or 0.0)
            cons += float(led.get("cons_usd", 0.0) or 0.0)
            calls += int(led.get("calls", 0) or 0)
    if CACHE_DIR.is_dir():
        for p in sorted(CACHE_DIR.glob("*.json")):
            if p.name.startswith("_"):
                continue
            with contextlib.suppress(OSError, ValueError, TypeError):
                d = json.loads(p.read_text(encoding="utf-8"))
                pt = float(d.get("pricing_table_cost_usd", 0.0) or 0.0)
                ec = float(d.get("estimated_cost_usd", pt) or 0.0)
                if pt > 0.0 or ec > 0.0:
                    tbl += pt
                    cons += ec
                    calls += 1
    return round(tbl, 6), round(cons, 6), calls


class Step4BudgetGuard:
    """Thread-safe pricing-table budget guard strictly enforcing <= $16.00 USD cap."""

    def __init__(
        self,
        max_budget_usd: float,
        initial_spent_tbl: float = 0.0,
        initial_spent_cons: float = 0.0,
        initial_calls: int = 0,
    ) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard invariant ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        self.spent_pricing_table_usd = round(float(initial_spent_tbl), 6)
        self.spent_conservative_usd = round(float(initial_spent_cons), 6)
        self.in_flight_reserved_usd = 0.0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_thought_tokens = 0
        self.call_count = int(initial_calls)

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
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )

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
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )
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

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
        service_tier: str = "standard",
    ) -> dict[str, float]:
        costs = self.record_model(
            model,
            input_tokens,
            output_tokens,
            thought_tokens,
            service_tier=service_tier,
            reserved_usd=0.0,
        )
        _append_step4_extra_spend(costs["pricing_table_cost_usd"], costs["estimated_cost_usd"])
        return costs

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_pricing_table_usd": round(self.spent_pricing_table_usd, 6),
                "spent_conservative_usd": round(self.spent_conservative_usd, 6),
                "in_flight_reserved_usd": round(self.in_flight_reserved_usd, 6),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_thought_tokens": self.total_thought_tokens,
                "call_count": self.call_count,
            }


# ---------------------------------------------------------------------------
# 1. Uniform Causal Trigger Selector (Zero GT Used)
# ---------------------------------------------------------------------------


def load_hero_t5_map() -> dict[str, tuple[int, int]]:
    comp = json.loads(COMPLETE_410_READOUT.read_text(encoding="utf-8"))
    return {
        str(r["match_id"]): (int(r["pred_pts"][0]), int(r["pred_pts"][1]))
        for r in comp["v7_hybrid_tier5_dual_var"]["per_match"]
    }


def _zoom_point_events(doc: dict[str, Any]) -> list[dict[str, Any]]:
    evs = [e for e in (doc.get("events") or []) if int(e.get("points", 0) or 0) > 0]
    evs.sort(key=lambda e: float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0))
    return evs


def select_micro_var_targets(
    train_ids: list[str],
    dev_ids: list[str],
    zoom_docs: dict[str, dict[str, Any]],
    hero_map: dict[str, tuple[int, int]],
    eps_by_mid: dict[str, list[dict[str, Any]]],
    *,
    th_b: float = 0.65,
    th_c: float = 0.25,
    gap_sec: float = 6.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Selects Step 4 Micro-VAR targets using 3 strictly uniform, zero-GT causal triggers."""
    targets: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}

    for split_name, mids in (("train_322", train_ids), ("dev_val_87", dev_ids)):
        c_a = c_b = c_c = c_any = 0
        only_a = only_b = only_c = 0
        for mid in mids:
            doc = zoom_docs[mid]
            za, zb = int(doc["points_a"]), int(doc["points_b"])
            ha, hb = hero_map[mid]
            eps = eps_by_mid.get(mid, [])
            evs = _zoom_point_events(doc)
            ev_times = [
                float(e.get("timestamp_sec", e.get("t_sec", -999.0)) or -999.0) for e in evs
            ]

            # Trigger A: 2-model disagreement between Adaptive Zoom v3 and Hero T5
            trig_a = _l1_pair_dist(za, zb, ha, hb) > 0.0

            # Trigger B: Dual local alarm missed raise (Hand Student v3 & Qwen2.5-VL-3B-LoRA)
            trig_b_eps = [
                ep
                for ep in eps
                if float(ep["s3_p_pts"]) >= th_b
                and float(ep["vlm_p_pts"]) >= th_b
                and not any(abs(float(ep["t_mid"]) - et) <= gap_sec for et in ev_times)
            ]
            trig_b = len(trig_b_eps) > 0

            # Trigger C: Zero-support suspicious overcount on a Zoom v3 point event
            trig_c_times: list[float] = []
            for et in ev_times:
                near = [ep for ep in eps if abs(float(ep["t_mid"]) - et) <= gap_sec]
                max_sup = (
                    max(max(float(ep["s3_p_pts"]), float(ep["vlm_p_pts"])) for ep in near)
                    if near
                    else 0.0
                )
                if max_sup < th_c:
                    trig_c_times.append(round(et, 2))
            trig_c = len(trig_c_times) > 0

            if trig_a:
                c_a += 1
            if trig_b:
                c_b += 1
            if trig_c:
                c_c += 1
            if trig_a or trig_b or trig_c:
                c_any += 1
                if trig_a and (not trig_b) and (not trig_c):
                    only_a += 1
                if trig_b and (not trig_a) and (not trig_c):
                    only_b += 1
                if trig_c and (not trig_a) and (not trig_b):
                    only_c += 1
                flags = []
                if trig_a:
                    flags.append("A_disagree")
                if trig_b:
                    flags.append("B_local_alarm")
                if trig_c:
                    flags.append("C_zero_support")
                targets[mid] = {
                    "match_id": mid,
                    "split_v2": split_name,
                    "trig_a": trig_a,
                    "trig_b": trig_b,
                    "trig_c": trig_c,
                    "trigger_flags": flags,
                    "n_trig_b_eps": len(trig_b_eps),
                    "n_trig_c_events": len(trig_c_times),
                    "trig_c_times": trig_c_times,
                    "hero_higher_total": (ha + hb) > (za + zb),
                    "hero_nonzero": (ha + hb) > 0,
                }
        summary[split_name] = {
            "n_split": len(mids),
            "triggered_total": c_any,
            "trig_a": c_a,
            "trig_b": c_b,
            "trig_c": c_c,
            "only_a": only_a,
            "only_b": only_b,
            "only_c": only_c,
        }
    summary["combined_triggered_total"] = (
        summary["train_322"]["triggered_total"] + summary["dev_val_87"]["triggered_total"]
    )
    summary["thresholds"] = {"th_b": th_b, "th_c": th_c, "gap_sec": gap_sec}
    return targets, summary


# ---------------------------------------------------------------------------
# 2. Evidence Window Builder & 8 fps High-Res Composite Reel Renderer
# ---------------------------------------------------------------------------


def build_evidence_windows(
    doc: dict[str, Any],
    eps: list[dict[str, Any]],
    trig_info: dict[str, Any],
    duration_sec: float,
    fx: dict[str, np.ndarray] | None = None,
    *,
    max_total_sec: float = 42.0,
    max_clip_sec: float = 9.0,
    merge_gap_sec: float = 1.2,
) -> list[dict[str, Any]]:
    """Builds chronological, capped <=42.0s evidence windows strictly from causal uniform signals."""
    dur = max(4.0, float(duration_sec))
    evs = _zoom_point_events(doc)
    ev_times = [float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0) for e in evs]

    raw_wins: list[dict[str, Any]] = []

    # 1. Every Adaptive Zoom v3 point event (points > 0): [t_ev - 2.0s, t_ev + 3.2s]
    # If a very high-scoring match has >8 events, tighten padding slightly so every event fits <= 42s.
    pad_pre = 2.0 if len(evs) <= 7 else 1.4
    pad_post = 3.2 if len(evs) <= 7 else 2.2
    for e in evs:
        t_ev = float(e.get("timestamp_sec", e.get("t_sec", 0.0)) or 0.0)
        w0 = max(0.0, t_ev - pad_pre)
        w1 = min(dur, t_ev + pad_post)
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

    # 2. Uncovered candidate bursts (gap > 5.0s from any Zoom event) where joint >= 0.48 or s3 >= 0.65
    uncov_alarms: list[tuple[float, dict[str, Any]]] = []
    for ep in eps:
        tm = float(ep["t_mid"])
        if any(abs(tm - et) <= 5.0 for et in ev_times):
            continue
        joint = 0.5 * (float(ep["s3_p_pts"]) + float(ep["vlm_p_pts"]))
        if joint >= 0.48 or float(ep["s3_p_pts"]) >= 0.65:
            uncov_alarms.append((joint, ep))
    uncov_alarms.sort(key=lambda x: (-x[0], float(x[1]["t_mid"])))

    added_alarm_tms: list[float] = []
    for joint, ep in uncov_alarms:
        if len(added_alarm_tms) >= 4:
            break
        tm = float(ep["t_mid"])
        if any(abs(tm - prev_tm) <= 4.0 for prev_tm in added_alarm_tms):
            continue
        w0 = max(0.0, float(ep["t0"]) - 1.5)
        w1 = min(dur, float(ep["t1"]) + 2.2)
        if w1 - w0 > 5.5:
            w0 = max(0.0, tm - 2.5)
            w1 = min(dur, w0 + 5.5)
        raw_wins.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "anchor_t": round(tm, 2),
                "priority": 2.0 + joint,
                "kind": "LOCAL_ALARM",
                "tag": "LOCAL_ALARM",
            }
        )
        added_alarm_tms.append(tm)

    # 3. Trigger A extra candidate coverage when Zoom found <2 clips or Hero > Zoom total
    #    (strictly causal; never discloses Hero score to prompt)
    need_extra = bool(trig_info.get("trig_a")) and (
        (len(raw_wins) < 2 and bool(trig_info.get("hero_nonzero")))
        or bool(trig_info.get("hero_higher_total"))
    )
    if need_extra:
        extra_cands: list[tuple[float, dict[str, Any]]] = []
        for ep in eps:
            tm = float(ep["t_mid"])
            if any(w["w0"] - 2.0 <= tm <= w["w1"] + 2.0 for w in raw_wins):
                continue
            joint = 0.5 * (float(ep["s3_p_pts"]) + float(ep["vlm_p_pts"]))
            if joint >= 0.25:
                extra_cands.append((joint, ep))
        extra_cands.sort(key=lambda x: (-x[0], float(x[1]["t_mid"])))
        added_extra_tms: list[float] = []
        for joint, ep in extra_cands:
            if len(added_extra_tms) >= 4:
                break
            tm = float(ep["t_mid"])
            if any(abs(tm - prev_tm) <= 4.0 for prev_tm in added_extra_tms):
                continue
            w0 = max(0.0, float(ep["t0"]) - 1.5)
            w1 = min(dur, float(ep["t1"]) + 2.2)
            if w1 - w0 > 5.5:
                w0 = max(0.0, tm - 2.5)
                w1 = min(dur, w0 + 5.5)
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
                    "anchor_t": round(tm, 2),
                    "priority": 1.0 + joint,
                    "kind": "LOCAL_ALARM",
                    "tag": "LOCAL_ALARM",
                }
            )
            added_extra_tms.append(tm)

    # 4. Safe fallback if a match had 0 Zoom events and 0 eps >= 0.25
    if not raw_wins and eps:
        top_eps = sorted(
            eps,
            key=lambda e: -(0.5 * (float(e["s3_p_pts"]) + float(e["vlm_p_pts"]))),
        )[:4]
        for ep in top_eps:
            tm = float(ep["t_mid"])
            w0 = max(0.0, float(ep["t0"]) - 1.5)
            w1 = min(dur, float(ep["t1"]) + 2.2)
            if w1 - w0 > 5.5:
                w0 = max(0.0, tm - 2.5)
                w1 = min(dur, w0 + 5.5)
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
                    "anchor_t": round(tm, 2),
                    "priority": 0.5,
                    "kind": "LOCAL_ALARM",
                    "tag": "LOCAL_ALARM",
                }
            )
    if not raw_wins and fx is not None:
        scrambles = detect_athlete_scramble_burst_times(fx, 0.0, dur, max_spikes=4)
        for ts_sc, _pr in scrambles:
            w0 = max(0.0, ts_sc - 0.5)
            w1 = min(dur, ts_sc + 5.0)
            raw_wins.append(
                {
                    "w0": round(w0, 2),
                    "w1": round(w1, 2),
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

    # Enforce <= max_total_sec by descending priority first, then merge chronologically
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
            if w0 <= float(prev["w1"]) + merge_gap_sec and (cand_end - float(prev["w0"])) <= max_clip_sec:
                prev["w1"] = round(cand_end, 2)
                prev["priority"] = max(float(prev["priority"]), float(w["priority"]))
                prev["tags"].append(str(w["tag"]))
                prev["kinds"].add(str(w["kind"]))
                continue
            # If overlapping but merging would exceed max_clip_sec, trim start cleanly so zero overlap
            if w0 < float(prev["w1"]):
                w0 = round(float(prev["w1"]), 2)
                if w1 - w0 < 1.0:
                    w1 = round(min(dur, w0 + 2.0), 2)
        merged.append(
            {
                "w0": round(w0, 2),
                "w1": round(w1, 2),
                "priority": float(w["priority"]),
                "tags": [str(w["tag"])],
                "kinds": {str(w["kind"])},
            }
        )

    # Final hard clamp on total active footage <= max_total_sec
    clips: list[dict[str, Any]] = []
    tot = 0.0
    for idx, c in enumerate(merged, start=1):
        d_s = float(c["w1"]) - float(c["w0"])
        if tot + d_s > max_total_sec + 0.25 and clips:
            rem = max_total_sec - tot
            if rem < 2.0:
                continue
            c["w1"] = round(float(c["w0"]) + rem, 2)
            d_s = float(c["w1"]) - float(c["w0"])
        tot += d_s
        # Build neutral, zero-anchoring banner tag (never leak prior point guesses into pixels)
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


def compute_micro_var_crop_target(
    fw: int,
    fh: int,
    fx: dict[str, np.ndarray] | None,
    j: int,
    fg_p85_ath_h: float,
    fg_p85_ref_h: float,
    sm_pair_cx: np.ndarray | None,
    sm_pair_y1: np.ndarray | None,
) -> tuple[tuple[float, float, float] | None, str]:
    """Tighter upper-body/hand cropper reusing exact v12a hijack-purge + v17a far-corner proximity rescue."""
    if fx is None or j < 0 or j >= len(fx["t"]):
        return None, "none"

    pair_cx: float | None = None
    if sm_pair_cx is not None and j < len(sm_pair_cx) and np.isfinite(sm_pair_cx[j]):
        pair_cx = float(sm_pair_cx[j])

    fg_ay1_list: list[float] = []
    valid_acx: list[float] = []
    valid_acy: list[float] = []
    valid_ay1: list[float] = []
    valid_ay2: list[float] = []
    if "ath_box" in fx and len(fx["ath_box"]) > j:
        for bi in (0, 1):
            b = fx["ath_box"][j, bi]
            if len(b) >= 4 and np.all(np.isfinite(b[:4])):
                ax1, ay1, ax2, ay2 = [float(v) for v in b[:4]]
                aw, ah = ax2 - ax1, ay2 - ay1
                acx = 0.5 * (ax1 + ax2)
                acy = 0.5 * (ay1 + ay2)
                is_margin = (
                    (acx < 0.14 * fw or acx > 0.86 * fw)
                    and (ah / max(1.0, aw) >= 1.65)
                    and (ay2 < 0.78 * fh)
                )
                if aw > 18.0 and ah > 18.0 and (not is_margin) and ay2 >= 0.38 * fh:
                    valid_acx.append(acx)
                    valid_acy.append(acy)
                    valid_ay1.append(ay1)
                    valid_ay2.append(ay2)
                    if ay2 >= 0.70 * fh:
                        fg_ay1_list.append(ay1)
    if sm_pair_y1 is not None and j < len(sm_pair_y1) and np.isfinite(sm_pair_y1[j]):
        fg_ay1_list.append(float(sm_pair_y1[j]))

    rb_all = fx.get("ref_box")
    rb_valid: tuple[float, float, float, float] | None = None
    mode_tag = "ref_box"
    if rb_all is not None and len(rb_all) > j:
        cand = rb_all[j]
        if len(cand) >= 4 and np.all(np.isfinite(cand[:4])):
            x1, y1, x2, y2 = [float(v) for v in cand[:4]]
            bw, bh = x2 - x1, y2 - y1
            rcx = 0.5 * (x1 + x2)
            is_near_ath = False
            is_detached = False
            if valid_acx:
                ax_m = float(np.mean(valid_acx))
                ay_m = float(np.mean(valid_acy))
                ay2_m = float(np.max(valid_ay2))
                d_h = math.hypot(rcx - ax_m, y2 - ay_m) / max(1.0, bh)
                yd_h = abs(ay2_m - y2) / max(1.0, bh)
                dx_fw = abs(rcx - ax_m) / float(fw)
                if d_h <= 1.80 and yd_h <= 0.85:
                    is_near_ath = True
                if dx_fw >= 0.24 and d_h >= 2.25:
                    is_detached = True

            raw_tiny = (fg_p85_ath_h >= 155.0) and (bh < 0.52 * fg_p85_ath_h) and (y2 < 0.48 * fh)
            raw_sm_bg = (fg_p85_ref_h >= 0.30 * fh) and (bh < 0.68 * fg_p85_ref_h) and (y2 < 0.74 * fh)
            is_tiny = raw_tiny and (not is_near_ath)
            is_sm_bg = raw_sm_bg and (not is_near_ath)
            is_beh = bool(fg_ay1_list) and (y2 < min(fg_ay1_list) - 0.05 * fh) and (not is_near_ath)
            is_full_fg = (
                (fg_p85_ref_h >= 0.26 * fh and bh >= 0.76 * fg_p85_ref_h and y2 >= 0.66 * fh)
                or ((0.28 * fw <= rcx <= 0.72 * fw) and (y2 >= 0.66 * fh) and (bh >= 0.36 * fh))
            ) and (not is_beh) and (not is_sm_bg)
            is_adj = (
                (not is_full_fg)
                and (not is_near_ath)
                and (
                    is_detached
                    or (
                        pair_cx is not None
                        and abs(rcx - pair_cx) > 0.28 * fw
                        and ((not valid_acx) or min(abs(rcx - ax) for ax in valid_acx) > 0.26 * fw)
                    )
                )
            )
            if bw > 14.0 and bh > 14.0 and (not is_tiny) and (not is_sm_bg) and (not is_beh) and (not is_adj):
                rb_valid = (x1, y1, x2, y2)
                if is_near_ath and (raw_tiny or raw_sm_bg):
                    mode_tag = "far_corner_fg_ref"

    if rb_valid is not None:
        x1, y1, x2, y2 = rb_valid
        bw, bh = x2 - x1, y2 - y1
        cx = 0.5 * (x1 + x2)
        if mode_tag == "far_corner_fg_ref" and valid_acx:
            cx = 0.65 * cx + 0.35 * float(np.mean(valid_acx))
        # Tighter upper-body & raised-hand framing so fingers fill more pixels in 512x512 panel
        top_target = max(0.0, y1 - 0.40 * bh)
        sz = max(bh * 1.45, bw * 2.20, fh * 0.38)
        sz = min(sz, float(min(fw, fh)) * 0.84)
        cy = top_target + 0.5 * sz
        return (cx, cy, sz), mode_tag

    if valid_acx:
        ax_c = float(np.mean(valid_acx))
        ay1_min = float(np.min(valid_ay1))
        ay2_max = float(np.max(valid_ay2))
        loc_h = max(ay2_max - ay1_min, 0.16 * fh)
        sz = min(max(loc_h * 2.25, fh * 0.42), float(min(fw, fh)) * 0.84)
        top_target = max(0.0, ay1_min - 0.48 * sz)
        return (ax_c, top_target + 0.5 * sz, sz), "ath_2p5x_fallback"

    if pair_cx is not None:
        py1_est = min(fg_ay1_list) if fg_ay1_list else (0.46 * fh)
        sz = min(max(fh * 0.56, fg_p85_ath_h * 2.15), float(min(fw, fh)) * 0.84)
        top_target = max(0.0, py1_est - 0.42 * sz)
        return (pair_cx, top_target + 0.5 * sz, sz), "ath_2p5x_fallback"

    return _fallback_upright_det_crop(fw, fh, fx, j)


def _make_divider_frame(
    out_w: int,
    out_h: int,
    clip_id: int,
    w0: float,
    w1: float,
    tag: str,
) -> np.ndarray:
    slate = np.full((out_h, out_w, 3), (20, 16, 14), dtype=np.uint8)
    # Subtle horizontal accent bars
    cv2.rectangle(slate, (60, out_h // 2 - 74), (out_w - 60, out_h // 2 - 70), (0, 215, 255), -1)
    cv2.rectangle(slate, (60, out_h // 2 + 66), (out_w - 60, out_h // 2 + 70), (0, 215, 255), -1)

    line1 = f"NEXT CLIP #{clip_id}: t={w0:.1f}s - {w1:.1f}s ({tag})"
    line2 = f"GLOBAL CLOCK {format_mmss(w0)} to {format_mmss(w1)} | 8fps 0.5x SLOW-MOTION MICRO-VAR"
    (tw1, _th1), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 3)
    (tw2, _th2), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    x1 = max(40, (out_w - tw1) // 2)
    x2 = max(40, (out_w - tw2) // 2)
    cv2.putText(
        slate,
        line1,
        (x1, out_h // 2 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (0, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        slate,
        line2,
        (x2, out_h // 2 + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (220, 232, 245),
        2,
        cv2.LINE_AA,
    )
    return slate


def render_micro_var_reel(
    src_mp4: Path,
    dest_mp4: Path,
    bundle: dict[str, Any],
    clips: list[dict[str, Any]],
    *,
    decode_fps: int = 8,
    container_fps: int = 4,
    left_size: int = 512,
    right_width: int = 768,
    divider_frames: int = 2,
    smoke_save_dir: Path | None = None,
    smoke_prefix: str = "",
) -> dict[str, Any]:
    """Renders ONE chronological 1280x512 8fps (0.5x container_fps=4) composite evidence reel (-an)."""
    out_w = int(left_size) + int(right_width)
    out_h = int(left_size)
    fx = bundle["fx"]
    fx_t = fx["t"].astype(np.float64) if (fx is not None and "t" in fx) else None
    fg_p85_ath_h = float(bundle["fg_p85_ath_h"])

    # Probe frame dimensions once from src_mp4
    cap_probe = cv2.VideoCapture(str(src_mp4))
    fw = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_probe.release()
    if fw <= 0 or fh <= 0:
        fw, fh = int(bundle["fw"]), int(bundle["fh"])

    fg_p85_ref_h = compute_fg_p85_ref_h(fx, fh)
    sm_pair_cx, sm_pair_y1 = precompute_smooth_fg_pair_track(fw, fh, fx)

    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            str(int(container_fps)),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-maxrate",
            "950k",
            "-bufsize",
            "1900k",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None

    written = 0
    n_divider_frames = 0
    n_refbox = 0
    n_far_fg = 0
    n_fallback = 0
    n_glare = 0
    glare_sum = 0.0
    saved_divider = False
    saved_glare = False
    saved_clip_samples = 0

    try:
        for ci, clip in enumerate(clips):
            cid = int(clip["clip_id"])
            w0 = float(clip["w0"])
            w1 = float(clip["w1"])
            tag = str(clip["tag"])
            clip_dur = max(0.5, w1 - w0)

            # Insert 2 dark slate divider frames between separate clips
            if ci > 0 and divider_frames > 0:
                div_img = _make_divider_frame(out_w, out_h, cid, w0, w1, tag)
                for _ in range(divider_frames):
                    proc.stdin.write(div_img.tobytes())
                    written += 1
                    n_divider_frames += 1
                if smoke_save_dir is not None and not saved_divider:
                    smoke_save_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(smoke_save_dir / f"{smoke_prefix}_divider_clip{cid}.jpg"), div_img)
                    saved_divider = True

            # Frame-accurate fast seek + 8fps decode strictly for this clip window (-an)
            tmp_clip = dest_mp4.parent / f"_clip_{cid}_8fps.mp4"
            seek_pre = max(0.0, w0 - 2.0)
            seek_fine = max(0.0, w0 - seek_pre)
            try:
                ff_cmd = [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{seek_pre:.3f}",
                    "-i",
                    str(src_mp4),
                    "-ss",
                    f"{seek_fine:.3f}",
                    "-t",
                    f"{clip_dur:.3f}",
                    "-an",
                    "-vf",
                    f"fps={int(decode_fps)}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "16",
                    str(tmp_clip),
                ]
                res = subprocess.run(ff_cmd, check=False, capture_output=True, text=True)
                if res.returncode != 0 or not tmp_clip.is_file():
                    raise RuntimeError(
                        f"ffmpeg 8fps clip {cid} decode failed: {res.stderr.strip()[:250]}"
                    )

                cap = cv2.VideoCapture(str(tmp_clip))
                ema_state: tuple[float, float, float] | None = None
                last_mode = "ref_box"
                f_idx = 0
                mid_f_idx = max(4, round(0.5 * clip_dur * float(decode_fps)))
                try:
                    while True:
                        ok, frm = cap.read()
                        if not ok:
                            break
                        cur_t = w0 + (f_idx / float(decode_fps))
                        tgt_box: tuple[float, float, float] | None = None
                        if fx_t is not None and len(fx_t) > 0:
                            j = int(np.argmin(np.abs(fx_t - cur_t)))
                            if abs(float(fx_t[j]) - cur_t) <= 1.0:
                                tgt_box, last_mode = compute_micro_var_crop_target(
                                    fw,
                                    fh,
                                    fx,
                                    j,
                                    fg_p85_ath_h,
                                    fg_p85_ref_h,
                                    sm_pair_cx,
                                    sm_pair_y1,
                                )
                        if tgt_box is not None:
                            tcx, tcy, tsz = tgt_box
                            if ema_state is None:
                                ema_state = (tcx, tcy, tsz)
                            else:
                                alpha = (
                                    0.32
                                    if last_mode in ("ref_box", "far_corner_fg_ref")
                                    else 0.26
                                )
                                ema_state = (
                                    alpha * tcx + (1.0 - alpha) * ema_state[0],
                                    alpha * tcy + (1.0 - alpha) * ema_state[1],
                                    alpha * tsz + (1.0 - alpha) * ema_state[2],
                                )
                        elif ema_state is None:
                            ema_state = (fw * 0.5, fh * 0.40, min(fw, fh) * 0.58)

                        (x0, y0, x1, y1), ema_state = compute_smooth_referee_crop_box(
                            fw, fh, None, ema_state, alpha=0.0
                        )
                        if last_mode == "ath_2p5x_fallback":
                            n_fallback += 1
                            mode_short = "PAIR+REF ZOOM"
                        elif last_mode == "far_corner_fg_ref":
                            n_far_fg += 1
                            mode_short = "FAR-CORNER ZOOM"
                        else:
                            n_refbox += 1
                            mode_short = "HAND/TORSO ZOOM"

                        crop = frm[y0:y1, x0:x1]
                        left_raw = cv2.resize(crop, (left_size, out_h), interpolation=cv2.INTER_CUBIC)
                        left, g_strength = apply_selective_glare_recovery(left_raw)
                        if g_strength > 0.0:
                            n_glare += 1
                            glare_sum += g_strength

                        right = cv2.resize(frm, (right_width, out_h), interpolation=cv2.INTER_AREA)
                        comp = np.hstack([left, right])

                        # High-contrast bottom banners (never clipping overhead fingers)
                        cv2.rectangle(comp, (0, out_h - 32), (out_w - 1, out_h - 1), (12, 16, 22), -1)
                        cv2.line(comp, (left_size, 0), (left_size, out_h - 1), (45, 55, 70), 2)
                        cv2.putText(
                            comp,
                            f"8fps 0.5x | {mode_short}",
                            (10, out_h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (140, 240, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        banner_r = f"CLIP #{cid} | t={cur_t:.2f}s | {tag}"
                        cv2.putText(
                            comp,
                            banner_r,
                            (left_size + 12, out_h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        proc.stdin.write(comp.tobytes())
                        written += 1

                        if smoke_save_dir is not None:
                            if saved_clip_samples < 2 and f_idx == mid_f_idx:
                                smoke_save_dir.mkdir(parents=True, exist_ok=True)
                                cv2.imwrite(
                                    str(smoke_save_dir / f"{smoke_prefix}_clip{cid}_frame.jpg"),
                                    comp,
                                )
                                saved_clip_samples += 1
                            if (not saved_glare) and g_strength >= 0.18 and f_idx >= 6:
                                smoke_save_dir.mkdir(parents=True, exist_ok=True)
                                cmp_img = np.hstack([left_raw, left])
                                cv2.putText(
                                    cmp_img,
                                    f"RAW t={cur_t:.2f}s",
                                    (12, 28),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7,
                                    (0, 255, 255),
                                    2,
                                )
                                cv2.putText(
                                    cmp_img,
                                    f"GLARE-RECOVERED (s={g_strength:.2f})",
                                    (left_size + 12, 28),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7,
                                    (0, 255, 128),
                                    2,
                                )
                                cv2.imwrite(
                                    str(smoke_save_dir / f"{smoke_prefix}_glare_cmp.jpg"),
                                    cmp_img,
                                )
                                saved_glare = True
                        f_idx += 1
                finally:
                    cap.release()
            finally:
                with contextlib.suppress(OSError):
                    tmp_clip.unlink(missing_ok=True)
    finally:
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg micro-VAR reel encode failed (rc={rc})")

    active_frames = written - n_divider_frames
    return {
        "decode_fps": int(decode_fps),
        "container_fps": int(container_fps),
        "width": out_w,
        "height": out_h,
        "n_clips": len(clips),
        "active_footage_sec": round(sum(float(c["duration_sec"]) for c in clips), 2),
        "n_frames": written,
        "n_active_frames": active_frames,
        "n_divider_frames": n_divider_frames,
        "n_refbox_frames": n_refbox,
        "n_far_corner_fg_frames": n_far_fg,
        "n_fallback_frames": n_fallback,
        "fallback_frame_pct": round(100.0 * n_fallback / max(1, active_frames), 1),
        "n_glare_recovered_frames": n_glare,
        "mean_glare_strength": round(glare_sum / max(1, n_glare), 3) if n_glare else 0.0,
        "container_duration_sec": round(written / float(container_fps), 2),
        "video_bytes": int(dest_mp4.stat().st_size) if dest_mp4.is_file() else 0,
    }


# ---------------------------------------------------------------------------
# 3. High-Res Gemini 4 Neon Micro-VAR Prompt & Event Normalization
# ---------------------------------------------------------------------------


def build_micro_var_prompt(
    bundle: dict[str, Any],
    zoom_doc: dict[str, Any],
    clips: list[dict[str, Any]],
) -> str:
    """Builds 100% causal, zero-GT, zero-anchoring blind Micro-VAR adjudication prompt."""
    _ = zoom_doc  # Intentionally unused: zero anchoring to first-pass point guesses
    clip_lines = []
    for c in clips:
        clip_lines.append(
            f"  - CLIP #{c['clip_id']}: t={c['w0']:.1f}s to {c['w1']:.1f}s "
            f"({format_mmss(c['w0'])} - {format_mmss(c['w1'])}, {c['duration_sec']:.1f}s)"
        )

    return (
        f"You are an INDEPENDENT Chief IBJJF Black-Belt Micro-VAR Adjudicator inspecting ONE "
        f"high-resolution 8 fps (0.5x slow-motion) split-screen evidence reel for a masked "
        f"{bundle['uniform']} match (full match duration {bundle['duration_sec']:.1f}s).\n\n"
        "REEL STRUCTURE & SLOW-MOTION PLAYBACK:\n"
        "- The video contains chronological candidate evidence clips separated by dark slate divider "
        "frames (`NEXT CLIP #N`). Every clip plays at crisp 8 fps real-time in 0.5x slow motion so "
        "you can inspect the referee's exact hand shape, separated finger count, and wristband.\n"
        "- LEFT PANEL (512x512): Tight glare-recovered zoom on the center referee's upper body, "
        "wristband, and raised hand (falling back to athlete-pair + surrounding mat when referee is wide/dark-polo).\n"
        "- RIGHT PANEL (768x512): Full masked mat context with bottom yellow banner "
        "`CLIP #N | t=XXX.XXs | TAG`. ALWAYS read `timestamp_sec` directly from this yellow banner!\n\n"
        "CANDIDATE CLIPS TO AUDIT INDEPENDENTLY (MANY CLIPS ARE ADVANTAGES, RESETS, OR ZERO-POINT NOISE):\n"
        + "\n".join(clip_lines)
        + "\n\n"
        "STRICT IBJJF MICRO-VAR ADJUDICATION RULES:\n"
        "1. INSPECT EVERY CLIP FROM SCRATCH: Emit one concise entry in `clip_verdicts` for EVERY "
        f"clip (CLIP #1 through CLIP #{len(clips)}) in order. Treat every clip skeptically: a match "
        "often ends 0-0 or has only 1 real scoring event among 5 candidate clips!\n"
        "2. CRITICAL DISTINCTION: IBJJF ADVANTAGE (0 PTS) vs IBJJF POINTS (+2/+3/+4):\n"
        "   - ADVANTAGE (0 POINTS -> MUST REJECT with `verdict='rejected_advantage'`!): The referee "
        "extends their arm sideways/horizontally OR raises their arm diagonally (~45-60 degrees) with "
        "a FLAT OPEN PALM / ALL FINGERS HELD TOGETHER (like a salute, flat hand, or cupped palm with "
        "no folded fingers and no distinct V-gaps between separated digits). Also reject whenever the "
        "athletes' grappling position did NOT complete a legal 3.0s scoring transition (e.g. near guard "
        "pass still stuck in half/closed guard, near sweep, or submission attempt -> ADVANTAGE = 0 pts!).\n"
        "   - POINTS (+2, +3, +4 -> CONFIRM ONLY WHEN CLEARLY VERIFIED): The center foreground referee "
        "raises an arm high vertically with CLEARLY SEPARATED FINGERS and remaining fingers folded:\n"
        "     * +2 (2 separated fingers, peace-sign V; other fingers folded): takedown, sweep, knee_on_belly.\n"
        "     * +3 (3 separated fingers; other fingers folded): guard_pass (full pass past legs to side/north-south).\n"
        "     * +4 (4 separated fingers, thumb tucked across palm): mount, back_control (both hooks/body triangle), back_mount.\n"
        "   - Off-screen exception: ONLY if the center referee is completely off-screen/occluded during "
        "an unmistakable 3.0s stabilized IBJJF scoring transition on the right panel, confirm with "
        "`referee_confirmed=false`. If the center referee IS visible and holds a flat open palm, closed "
        "fist, or never signals 2/3/4 separated fingers, DO NOT award points!\n"
        "3. REJECT ALL OTHER ZERO-POINT GESTURES (DO NOT EMIT IN `events`):\n"
        "   - Penalties: closed fist, pointing down/at athlete, waving finger, stalling warnings.\n"
        "   - Match controls & noise: 'Combate'/'Parou' resets, calling athletes onto mat, sweeping "
        "hair/sweat, pulling shirt, pointing out of bounds, post-match winner hand raise, or ANY "
        "adjacent neighbor-mat referee!\n"
        "4. BACK-TO-BACK SCORING CHAINS INSIDE THE SAME CLIP:\n"
        "   - Watch every clip all the way through its final frame! Athletes often chain +2 sweep -> +3 "
        "guard pass, or +3 guard pass -> +4 mount/back control within 2-6 seconds inside ONE clip. "
        "Whenever the referee signals two distinct scoring positions (lowering/re-raising or changing "
        "finger count e.g. 2->3, 2->4, 3->4), emit BOTH distinct events!\n"
        "5. CROSS-CLIP DEDUPLICATION:\n"
        "   - If a clip merely shows a delayed hold or re-signal of the EXACT SAME scoring action already "
        "counted within 6.0s in the immediately preceding clip (same athlete, same finger count, no new "
        "positional transition), set `verdict='rejected_duplicate_resignal'` and do NOT double-count it "
        "(or set `is_duplicate_of_prior_clip=true`).\n"
        "6. CONSISTENT SIDE ATTRIBUTION VIA WRISTBAND HAND:\n"
        "   - Athlete A = center referee's WRISTBAND hand (`armband`, green/yellow wristband on anatomical RIGHT arm).\n"
        "   - Athlete B = center referee's BARE wrist (`no_armband`, anatomical LEFT arm).\n"
        "   - Remember camera perspective: when the referee faces the camera, their anatomical RIGHT arm "
        "(armband) is on the viewer's LEFT; when their back faces the camera, their anatomical RIGHT arm "
        "(armband) is on the viewer's RIGHT. Cross-check which athlete actually achieved the top/back scoring "
        "position so Athlete A and Athlete B remain 100% consistent across all clips!\n\n"
        "Return strict JSON matching the schema with chronological confirmed `events` (excluding duplicates) "
        "and exact summed totals `points_a` and `points_b`."
    )


def normalize_micro_var_events(
    raw_parsed: dict[str, Any],
    duration_sec: float,
    clips: list[dict[str, Any]],
    *,
    dedup_window_sec: float = 2.5,
) -> list[dict[str, Any]]:
    """Normalizes Micro-VAR events with IBJJF legality and 2.5s same-side/same-value deduplication."""
    clip_by_id = {int(c["clip_id"]): c for c in clips}
    raw_evs = raw_parsed.get("events") if isinstance(raw_parsed, dict) else []
    out: list[dict[str, Any]] = []
    for raw in raw_evs or []:
        if not isinstance(raw, dict):
            continue
        if bool(raw.get("is_duplicate_of_prior_clip", False)):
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
        cid = int(raw.get("clip_id", 0) or 0)
        ts = float(raw.get("timestamp_sec", -1.0) or -1.0)
        if cid in clip_by_id:
            c = clip_by_id[cid]
            # Clamp slightly out-of-window timestamp only if model reported relative clip offset
            if ts < 0.0 or (ts <= float(c["duration_sec"]) + 1.0 and float(c["w0"]) > float(c["duration_sec"]) + 3.0):
                ts = float(c["w0"]) + max(0.0, ts)
        ts = round(max(0.0, min(duration_sec + 2.0, ts)), 2)
        out.append(
            {
                "clip_id": cid,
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
# Single-Match Runner
# ---------------------------------------------------------------------------


def run_one_micro_var_match(
    rec: dict[str, Any],
    src_npz_path: Path,
    zoom_doc: dict[str, Any],
    eps: list[dict[str, Any]],
    trig_info: dict[str, Any],
    split_ctx: dict[str, Any],
    raw_client: Any,
    neon_tier: NeonServiceTierTracker,
    guard: Step4BudgetGuard,
    *,
    model: str = "gemini-4-neon",
    resolution: str = "high",
    max_total_sec: float = 42.0,
    smoke_save_dir: Path | None = None,
) -> dict[str, Any]:
    mid = str(rec["match_id"])
    safe_uri = assert_masked_allowed_record(
        rec, split_ctx["allowed_ids"], split_ctx["heldout_ids"], split_ctx["quarantined_ids"]
    )
    is_train = mid in split_ctx["train_set"]
    if smoke_save_dir is not None:
        assert is_train, f"NO-PEEKING GUARD: refusing to save smoke frames for non-Train match {mid}"

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{mid}.json"
    if cache_path.is_file() and smoke_save_dir is None:
        d = json.loads(cache_path.read_text(encoding="utf-8"))
        d["from_cache"] = True
        return d

    bundle = load_v3_bout_bundle(mid, rec, src_npz_path)
    clips = build_evidence_windows(
        zoom_doc,
        eps,
        trig_info,
        float(bundle["duration_sec"]),
        fx=bundle["fx"],
        max_total_sec=max_total_sec,
    )

    pr = get_model_pricing(model)
    est_frames = round(sum(float(c["duration_sec"]) for c in clips) * 8.0) + max(0, len(clips) - 1) * 2
    tok_per_fr = 285.0 if resolution == "high" else 90.0
    est_in_tok = int(est_frames * tok_per_fr + 2500)
    reserve_usd = max(0.06, (est_in_tok / 1_000_000.0) * pr.input_usd_per_1m_tokens + 0.045)
    res_amt = guard.reserve(reserve_usd)
    released = False
    t_m0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"rm_step4_{mid[:12]}_") as td:
        tmp_dir = Path(td)
        raw_dl_path = tmp_dir / "masked_src.mp4"
        reel_path = tmp_dir / "micro_var_8fps_reel.mp4"
        up_name = ""
        try:
            with _RENDER_SEM:
                download_masked_gcs_video(safe_uri, raw_dl_path)
                vmeta = render_micro_var_reel(
                    raw_dl_path,
                    reel_path,
                    bundle,
                    clips,
                    decode_fps=8,
                    container_fps=4,
                    divider_frames=2,
                    smoke_save_dir=smoke_save_dir,
                    smoke_prefix=mid if is_train else "",
                )
                with contextlib.suppress(OSError):
                    raw_dl_path.unlink(missing_ok=True)

            if cache_path.is_file() and smoke_save_dir is None:
                guard.release(res_amt)
                released = True
                d = json.loads(cache_path.read_text(encoding="utf-8"))
                d["from_cache"] = True
                return d

            uploaded = _upload_wait_active(raw_client, reel_path)
            up_name = uploaded.get("name") if isinstance(uploaded, dict) else getattr(uploaded, "name", "")
            up_uri = uploaded.get("uri") if isinstance(uploaded, dict) else getattr(uploaded, "uri", "")

            prompt = build_micro_var_prompt(bundle, zoom_doc, clips)
            video_input: dict[str, Any] = {
                "type": "video",
                "uri": up_uri,
                "mime_type": "video/mp4",
                "processing": {"fps": 4.0, "content_layers": ["frames"]},
                "resolution": resolution,
            }
            base_kwargs: dict[str, Any] = {
                "model": model,
                "input": [video_input, {"type": "text", "text": prompt}],
                "generation_config": {
                    "temperature": 0.1,
                    "thinking_level": "medium",
                    "max_output_tokens": 16384,
                },
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": MICRO_VAR_RESPONSE_SCHEMA,
                },
                "background": True,
            }

            cur_t = neon_tier.current_tier()
            tiers_plan = ("flex", "standard") if cur_t == "flex" else ("standard",)
            inter = None
            actual_tier = "standard"
            t_api0 = time.perf_counter()
            last_exc: Exception | None = None

            for tier_try in tiers_plan:
                call_kw = dict(base_kwargs)
                if tier_try == "flex":
                    call_kw["service_tier"] = "flex"
                try:
                    inter_obj = _call_with_retries(
                        lambda _kw=call_kw: raw_client.interactions.create(**_kw)
                    )
                    st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
                    cid = str(_interaction_field(inter_obj, "id") or "").strip()
                    dl_cur = time.monotonic() + (300.0 if tier_try == "flex" else 420.0)
                    poll_dt = 5.0 if tier_try == "flex" else 3.0
                    while st_cur and st_cur != "completed" and cid:
                        if st_cur in _TERMINAL_POLL_STATUSES or st_cur == "incomplete":
                            in_f, out_f, th_f = extract_interaction_usage(inter_obj)
                            if in_f > 0 or out_f > 0:
                                guard.record_usage(model, in_f, out_f, th_f, service_tier=tier_try)
                            err_info = _interaction_field(inter_obj, "error")
                            raise RuntimeError(f"step4 interaction {cid} status={st_cur} err={err_info}")
                        if time.monotonic() >= dl_cur:
                            with contextlib.suppress(Exception):
                                raw_client.interactions.cancel(id=cid)
                            raise TimeoutError(f"step4 interaction {cid} ({tier_try}) timed out")
                        time.sleep(poll_dt)
                        inter_obj = _call_with_retries(
                            lambda _id=cid: raw_client.interactions.get(id=_id)
                        )
                        st_cur = str(_interaction_field(inter_obj, "status") or "").strip().lower()
                    inter = inter_obj
                    actual_tier = tier_try
                    if tier_try == "flex":
                        neon_tier.report_flex_success()
                    break
                except Exception as exc:
                    last_exc = exc
                    if tier_try == "flex":
                        msg_l = str(exc).lower()
                        hard_err = (
                            ("503" in msg_l)
                            or ("unavailable" in msg_l)
                            or ("exhausted" in msg_l)
                        )
                        neon_tier.report_flex_failure(
                            f"step4: {type(exc).__name__}", hard_error=hard_err
                        )
                        continue
                    raise

            if inter is None:
                assert last_exc is not None
                raise last_exc

            api_lat_ms = round((time.perf_counter() - t_api0) * 1000.0, 2)
            raw_text = extract_interaction_text(inter)
            parsed = parse_json_lenient(raw_text)
            in_tok, out_tok, th_tok = extract_interaction_usage(inter)

            costs = guard.record_model(
                model, in_tok, out_tok, th_tok, service_tier=actual_tier, reserved_usd=res_amt
            )
            released = True

            events = normalize_micro_var_events(
                parsed,
                float(bundle["duration_sec"]),
                clips,
                dedup_window_sec=2.5,
            )
            pa, pb = _enforce_ibjjf_no_one(*sum_event_points(events))

            result = {
                "match_id": mid,
                "split_v2": "train_322" if is_train else "dev_val_87",
                "wave": "step4_micro_var_8fps",
                "mode": f"uniform_step4_8fps_{resolution}_micro_var",
                "gcs_masked_uri": safe_uri,
                "model": model,
                "resolution": resolution,
                "trigger_info": {
                    "trig_a": bool(trig_info["trig_a"]),
                    "trig_b": bool(trig_info["trig_b"]),
                    "trig_c": bool(trig_info["trig_c"]),
                    "trigger_flags": list(trig_info["trigger_flags"]),
                    "n_trig_b_eps": int(trig_info["n_trig_b_eps"]),
                    "n_trig_c_events": int(trig_info["n_trig_c_events"]),
                },
                "clips": clips,
                "video_meta": vmeta,
                "service_tier": actual_tier,
                "thinking_level": "medium",
                "max_output_tokens": 16384,
                "latency_ms": round((time.perf_counter() - t_m0) * 1000.0, 2),
                "api_latency_ms": api_lat_ms,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "thought_tokens": int(th_tok),
                "pricing_table_cost_usd": float(costs["pricing_table_cost_usd"]),
                "estimated_cost_usd": float(costs["estimated_cost_usd"]),
                "points_a": int(pa),
                "points_b": int(pb),
                "events": events,
                "clip_verdicts": parsed.get("clip_verdicts") if isinstance(parsed, dict) else [],
                "raw_parsed": parsed,
                "from_cache": False,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            _atomic_write_json(cache_path, result)
            return result
        finally:
            if not released:
                guard.release(res_amt)
            if up_name:
                with contextlib.suppress(Exception):
                    raw_client.files.delete(name=up_name)
            for p in (raw_dl_path, reel_path):
                with contextlib.suppress(OSError):
                    p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Step 4: Uniform 8fps High-Res Micro-VAR Verifier.")
    ap.add_argument("--dry-plan", action="store_true", help="Print aggregate trigger counts and USD estimate ($0).")
    ap.add_argument("--smoke-only", action="store_true", help="Run 2-match Train-322 visual + API smoke test.")
    ap.add_argument("--run-all", action="store_true", help="Run all triggered Train-322 and Dev-Val-87 matches.")
    ap.add_argument("--th-b", type=float, default=0.65, help="Trigger B dual local alarm threshold.")
    ap.add_argument("--th-c", type=float, default=0.25, help="Trigger C zero-support threshold.")
    ap.add_argument("--resolution", choices=("high", "medium"), default="high")
    ap.add_argument("--max-total-sec", type=float, default=36.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-budget-usd", type=float, default=15.80)
    args = ap.parse_args()

    if args.max_budget_usd > HARD_MAX_BUDGET_USD + 1e-9:
        raise ValueError(f"Hard invariant: budget cap must never exceed ${HARD_MAX_BUDGET_USD:.2f}")

    split_ctx = load_strict_split_manifest()
    train_ids: list[str] = split_ctx["train_ids"]
    dev_ids: list[str] = split_ctx["dev_ids"]
    gold = split_ctx["gold_by_id"]

    src_idx = build_source_npz_index(list(gold.values()))
    assert len(src_idx) == 409, f"Expected 409 local source npz files, found {len(src_idx)}"

    hero_map = load_hero_t5_map()
    zoom_docs = load_zoom_v3_docs(train_ids, dev_ids)
    eps_by_mid = load_episode_signals(train_ids, dev_ids)

    targets, trig_summary = select_micro_var_targets(
        train_ids,
        dev_ids,
        zoom_docs,
        hero_map,
        eps_by_mid,
        th_b=float(args.th_b),
        th_c=float(args.th_c),
    )

    # Tighten Trigger B automatically if total exceeds 175 matches
    if trig_summary["combined_triggered_total"] > 175 and float(args.th_b) < 0.72:
        logger.info(
            "Triggered count %d > 175; tightening Trigger B to 0.72 uniformly across both splits.",
            trig_summary["combined_triggered_total"],
        )
        targets, trig_summary = select_micro_var_targets(
            train_ids,
            dev_ids,
            zoom_docs,
            hero_map,
            eps_by_mid,
            th_b=0.72,
            th_c=float(args.th_c),
        )

    # Compute window length stats strictly on Train-322 (zero Dev-Val peeking)
    tr_clip_counts: list[int] = []
    tr_active_secs: list[float] = []
    for mid in train_ids:
        if mid not in targets:
            continue
        dur = float(gold[mid].get("duration_sec") or 300.0)
        clips = build_evidence_windows(
            zoom_docs[mid],
            eps_by_mid.get(mid, []),
            targets[mid],
            dur,
            max_total_sec=float(args.max_total_sec),
        )
        tr_clip_counts.append(len(clips))
        tr_active_secs.append(sum(float(c["duration_sec"]) for c in clips))

    mean_sec = float(np.mean(tr_active_secs)) if tr_active_secs else 20.0
    est_frames = mean_sec * 8.0 + float(np.mean(tr_clip_counts) - 1.0) * 2.0
    tok_per_fr = 285.0 if args.resolution == "high" else 90.0
    pr = get_model_pricing("gemini-4-neon")
    est_in_tok = est_frames * tok_per_fr + 2500.0
    est_out_tok = 3800.0
    est_std_per_match = (est_in_tok / 1e6) * pr.input_usd_per_1m_tokens + (
        est_out_tok / 1e6
    ) * pr.output_usd_per_1m_tokens
    est_flex_per_match = 0.5 * est_std_per_match
    est_blend_per_match = 0.75 * est_flex_per_match + 0.25 * est_std_per_match
    n_tot = int(trig_summary["combined_triggered_total"])

    plan_doc = {
        "trigger_summary": trig_summary,
        "train322_window_stats": {
            "n_triggered": len(tr_active_secs),
            "mean_clips": round(float(np.mean(tr_clip_counts)), 2) if tr_clip_counts else 0.0,
            "mean_active_sec": round(mean_sec, 2),
            "p90_active_sec": round(float(np.percentile(tr_active_secs, 90)), 2) if tr_active_secs else 0.0,
            "max_active_sec": round(float(np.max(tr_active_secs)), 2) if tr_active_secs else 0.0,
        },
        "cost_estimate_usd": {
            "resolution": args.resolution,
            "est_frames_per_match": round(est_frames, 1),
            "est_flex_per_match": round(est_flex_per_match, 4),
            "est_std_per_match": round(est_std_per_match, 4),
            "est_75flex_25std_total": round(n_tot * est_blend_per_match, 2),
            "est_100std_worst_case_total": round(n_tot * est_std_per_match, 2),
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
        },
    }

    if args.dry_plan:
        print(json.dumps(plan_doc, indent=2))
        return 0

    settings = get_settings()
    api_key = (settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    model = settings.adjudicator_model or "gemini-4-neon"

    init_tbl, init_cons, init_calls = sum_step4_spend_usd()
    guard = Step4BudgetGuard(
        max_budget_usd=float(args.max_budget_usd),
        initial_spent_tbl=init_tbl,
        initial_spent_cons=init_cons,
        initial_calls=init_calls,
    )
    raw_client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
    neon_tier = NeonServiceTierTracker(raw_client, initial_tier="flex", probe_interval_sec=240.0)
    logger.info(
        "Initialized Step 4 BudgetGuard: prior=$%.4f / cap=$%.2f (calls=%d, model=%s, res=%s)",
        init_tbl,
        args.max_budget_usd,
        init_calls,
        model,
        args.resolution,
    )

    if args.smoke_only:
        # Select 2 triggered Train-322 matches strictly (zero Dev-Val):
        # 1) Undercount / disagreement match (Trigger A + B, with >= 2 clips)
        # 2) Overcount / glare match (Trigger C with high glare or >= 2 clips)
        smoke_m1: str | None = None
        smoke_m2: str | None = None
        for mid in train_ids:
            if mid not in targets:
                continue
            ti = targets[mid]
            if smoke_m1 is None and ti["trig_a"] and ti["trig_b"] and ti["hero_higher_total"]:
                smoke_m1 = mid
                break
        if smoke_m1 is None:
            smoke_m1 = next(m for m in train_ids if m in targets and targets[m]["trig_a"])

        best_gl = -1.0
        for mid in train_ids:
            if mid not in targets or mid == smoke_m1:
                continue
            ti = targets[mid]
            if ti["trig_c"]:
                b = load_v3_bout_bundle(mid, gold[mid], src_idx[mid])
                gl = float(b["p85_glare"])
                if gl > best_gl:
                    best_gl = gl
                    smoke_m2 = mid
        if smoke_m2 is None:
            smoke_m2 = next(m for m in train_ids if m in targets and m != smoke_m1)

        SMOKE_DIR.mkdir(parents=True, exist_ok=True)
        smoke_out = []
        for mid in (smoke_m1, smoke_m2):
            assert mid in split_ctx["train_set"], f"Smoke test MUST be Train-322 only: {mid}"
            res = run_one_micro_var_match(
                gold[mid],
                src_idx[mid],
                zoom_docs[mid],
                eps_by_mid.get(mid, []),
                targets[mid],
                split_ctx,
                raw_client,
                neon_tier,
                guard,
                model=model,
                resolution=str(args.resolution),
                max_total_sec=float(args.max_total_sec),
                smoke_save_dir=SMOKE_DIR,
            )
            g = gold[mid]
            ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
            za, zb = int(zoom_docs[mid]["points_a"]), int(zoom_docs[mid]["points_b"])
            ha, hb = hero_map[mid]
            pa, pb = int(res["points_a"]), int(res["points_b"])
            smoke_out.append(
                {
                    "match_id": mid,
                    "trigger_flags": targets[mid]["trigger_flags"],
                    "train322_gt": [ga, gb],
                    "zoom_v3_pred": [za, zb],
                    "hero_t5_pred": [ha, hb],
                    "micro_var_pred": [pa, pb],
                    "err_zoom": err_best(za, zb, ga, gb),
                    "err_hero": err_best(ha, hb, ga, gb),
                    "err_micro_var": err_best(pa, pb, ga, gb),
                    "n_clips": len(res["clips"]),
                    "video_meta": res["video_meta"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "thought_tokens": res["thought_tokens"],
                    "service_tier": res["service_tier"],
                    "pricing_table_cost_usd": res["pricing_table_cost_usd"],
                    "tok_per_frame": round(
                        res["input_tokens"] / max(1, int(res["video_meta"]["n_frames"])), 1
                    ),
                    "n_events": len(res["events"]),
                    "clip_verdicts": res["clip_verdicts"],
                }
            )
        saved_jpgs = sorted(str(p) for p in SMOKE_DIR.glob("*.jpg"))
        print(
            json.dumps(
                {
                    "smoke_train322_only": smoke_out,
                    "saved_smoke_jpgs": saved_jpgs,
                    "budget": guard.snapshot(),
                },
                indent=2,
            )
        )
        return 0

    if not args.run_all:
        print(json.dumps(plan_doc, indent=2))
        return 0

    # Ordered deterministic execution list (100% causal, zero GT):
    # Prioritize Trigger A (2-model disagreements) across both splits first, then Trigger B/C.
    dev_a = [m for m in dev_ids if m in targets and targets[m]["trig_a"]]
    tr_a = [m for m in train_ids if m in targets and targets[m]["trig_a"]]
    dev_bc = [m for m in dev_ids if m in targets and not targets[m]["trig_a"]]
    tr_bc = [m for m in train_ids if m in targets and not targets[m]["trig_a"]]
    ordered_mids = dev_a + tr_a + dev_bc + tr_bc
    todo_mids = [m for m in ordered_mids if not (CACHE_DIR / f"{m}.json").is_file()]
    logger.info(
        "Step 4 batch: triggered=%d already_cached=%d todo=%d res=%s cap=$%.2f spent=$%.4f",
        len(ordered_mids),
        len(ordered_mids) - len(todo_mids),
        len(todo_mids),
        args.resolution,
        args.max_budget_usd,
        guard.spent_pricing_table_usd,
    )
    if not todo_mids:
        logger.info("All %d triggered matches already cached.", len(ordered_mids))
        return 0

    stop_ev = threading.Event()
    serial_lock = threading.Lock()
    log_lock = threading.Lock()
    tls = threading.local()
    stats = Counter()

    def _thread_client() -> Any:
        c = getattr(tls, "client", None)
        if c is None:
            c = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=600000))
            tls.client = c
        return c

    def _worker(idx_in_todo: int, mid: str) -> None:
        is_train = mid in split_ctx["train_set"]
        split_tag = "train_322" if is_train else "dev_val_87"
        # Anonymize Dev-Val identifier in progress logs to enforce strict zero-peeking
        log_id = mid if is_train else f"dev_val_item_{idx_in_todo:03d}"
        if stop_ev.is_set():
            with log_lock:
                stats["skipped_budget"] += 1
            return
        rem = guard.max_budget_usd - guard.spent_pricing_table_usd
        ctx_mgr = serial_lock if rem <= 0.70 else contextlib.nullcontext()
        with ctx_mgr:
            if stop_ev.is_set():
                with log_lock:
                    stats["skipped_budget"] += 1
                return
            try:
                res = run_one_micro_var_match(
                    gold[mid],
                    src_idx[mid],
                    zoom_docs[mid],
                    eps_by_mid.get(mid, []),
                    targets[mid],
                    split_ctx,
                    _thread_client(),
                    neon_tier,
                    guard,
                    model=model,
                    resolution=str(args.resolution),
                    max_total_sec=float(args.max_total_sec),
                )
                vm = res.get("video_meta") or {}
                with log_lock:
                    stats["completed"] += 1
                    stats[f"tier_{res.get('service_tier', 'unknown')}"] += 1
                    logger.info(
                        "[step4 %d/%d %s %s] %s clips=%d sec=%.1f fr=%d gl=%d in=%d out=%d $%.4f tot=$%.4f",
                        stats["completed"],
                        len(todo_mids),
                        split_tag,
                        res.get("service_tier"),
                        log_id,
                        int(vm.get("n_clips", 0)),
                        float(vm.get("active_footage_sec", 0.0)),
                        int(vm.get("n_frames", 0)),
                        int(vm.get("n_glare_recovered_frames", 0)),
                        int(res.get("input_tokens", 0)),
                        int(res.get("output_tokens", 0)),
                        float(res.get("pricing_table_cost_usd", 0.0)),
                        guard.spent_pricing_table_usd,
                    )
            except BudgetExceededError as exc:
                with log_lock:
                    stats["skipped_budget"] += 1
                logger.info("[step4] budget cap reached before %s: %s", log_id, exc)
                stop_ev.set()
            except Exception as exc:  # noqa: BLE001
                with log_lock:
                    stats["failed"] += 1
                logger.warning("[step4] failed on %s: %s", log_id, exc)

    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futs = [pool.submit(_worker, i, m) for i, m in enumerate(todo_mids, start=1)]
        for fut in as_completed(futs):
            fut.result()

    tot_tbl, tot_cons, tot_calls = sum_step4_spend_usd()
    logger.info(
        "Step 4 batch finished: stats=%s | ledger_tbl=$%.4f ledger_cons=$%.4f calls=%d",
        dict(stats),
        tot_tbl,
        tot_cons,
        tot_calls,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
