#!/usr/bin/env python3
"""Shared frozen Heldout-103 Step 7 context, masked-video guards, and <= $18.50 budget guard.

Strict Vault Integrity & Safety Invariants:
  1. Loads strictly split_manifest_v2.json["heldout_locked_match_ids"] (103 matches, 6 unseen streams).
  2. Verifies 0 train/dev overlap, 0 quarantined IDs, and 100% masked GCS URIs ("masked" in uri and "raw.mp4" not in uri).
  3. Tracks EVERY Gemini API call across Decision 2, Step 6A, Step 7, and failed retries in
     heldout103_step7_oneshot/spend_ledger.json using exact pricing table rates:
       - gemini-decision-2: $0.10 / $0.00 per 1M tokens
       - gemini-4-neon: $1.50 / $10.00 per 1M tokens (0.5x multiplier on flex tier)
     Hard-stops strictly before $18.50 USD cumulative spend.
  4. NEVER prints, logs, or saves per-match Heldout-103 match IDs, predictions, or errors in stdout or ledger.
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
HO4_DIR = UNIFORM_DIR / "heldout103_oneshot"
HO7_DIR = UNIFORM_DIR / "heldout103_step7_oneshot"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"

FX4_HELDOUT_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_heldout103"
FX2_HELDOUT_LOCAL_DIR = (
    REPO_ROOT / "data/runtime/feature_cache/fx2-heldout-a518b42-scaleaug-6fps/hudmask_v2"
)

CACHE_ZOOM_V3_DIR = HO4_DIR / "cache_zoom_v3"
CACHE_STEP4_MICRO_VAR_DIR = HO4_DIR / "cache_micro_var"

CACHE_DECISION2_DIR = HO7_DIR / "cache_decision2"
CACHE_STEP6A_DIR = HO7_DIR / "cache_step6a"
CACHE_STEP7_DIR = HO7_DIR / "cache_step7"
SPEND_LEDGER_JSON = HO7_DIR / "spend_ledger.json"

GCS_FX4_RAW_HELDOUT = "gs://rollmetrics-model-vault/models/fast_cv_v4_train322/fx4_raw_heldout103"
GCS_FX4_RESCORED_HELDOUT = (
    "gs://rollmetrics-model-vault/models/fast_cv_v4_train322/fx4_fast_cv_heldout103"
)

HARD_MAX_BUDGET_USD = 18.50

PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-decision-2": (0.10, 0.00),
    "gemini-4-neon": (1.50, 10.00),
    "gemini-4-hydrogen": (0.25, 1.50),
    "gemini-4-argon": (4.00, 20.00),
}

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    HO4_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP5_DIR,
    STEP6_DIR,
    STEP6B_DIR,
    STEP7_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from heldout_common import assert_masked_heldout_record, load_heldout103_context
from rollmetrics.video.cv_neon_hybrid import BudgetExceededError, _atomic_write_json
from rollmetrics.video.feature_cache import BoutFeatures
from step3_adaptive_zoom_v3 import (
    compute_fg_p85_ath_h,
    compute_fg_p85_ref_h,
    compute_perspective_aware_hijack_arrays,
    precompute_smooth_fg_pair_track,
)

_LEDGER_LOCK = threading.Lock()


def get_model_rates(model: str) -> tuple[float, float]:
    m = (model or "").strip().lower()
    if m in PRICING_USD_PER_1M:
        return PRICING_USD_PER_1M[m]
    if "decision-2" in m:
        return (0.10, 0.00)
    if "neon" in m or "carbon" in m:
        return (1.50, 10.00)
    if "argon" in m:
        return (4.00, 20.00)
    return (0.25, 1.50)


def load_spend_ledger() -> dict[str, Any]:
    if not SPEND_LEDGER_JSON.is_file():
        return {"total_pricing_table_usd": 0.0, "total_calls": 0, "by_stage": {}, "calls": []}
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(SPEND_LEDGER_JSON.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {"total_pricing_table_usd": 0.0, "total_calls": 0, "by_stage": {}, "calls": []}


def sum_heldout_step7_spend_usd() -> tuple[float, int, dict[str, float]]:
    led = load_spend_ledger()
    calls = list(led.get("calls") or [])
    tot = round(sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6)
    by_stage: dict[str, float] = {}
    for c in calls:
        st = str(c.get("stage") or "other")
        by_stage[st] = round(
            by_stage.get(st, 0.0) + float(c.get("pricing_table_cost_usd", 0.0) or 0.0), 6
        )
    return tot, len(calls), by_stage


class UnifiedCycleBudgetGuard:
    """Thread-safe budget guard strictly enforcing <= $18.50 USD cumulative Heldout-103 spend."""

    def __init__(self, max_budget_usd: float = HARD_MAX_BUDGET_USD) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard cap ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        init_usd, init_calls, _ = sum_heldout_step7_spend_usd()
        self.spent_pricing_table_usd = init_usd
        self.in_flight_reserved_usd = 0.0
        self.call_count = init_calls

    def reserve(self, amount_usd: float) -> float:
        amt = max(0.0, float(amount_usd))
        with self._lock:
            projected = self.spent_pricing_table_usd + self.in_flight_reserved_usd + amt
            if projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(
                    f"Heldout-103 Step 7 budget cap reached: "
                    f"spent=${self.spent_pricing_table_usd:.4f} + "
                    f"in_flight=${self.in_flight_reserved_usd:.4f} + "
                    f"reserve=${amt:.4f} > cap=${self.max_budget_usd:.2f}"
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
        stage: str,
        tag: str,
        reserved_usd: float = 0.0,
        status: str = "completed",
    ) -> float:
        in_rate, out_rate = get_model_rates(model)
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

        # Strictly split-blind entry (ZERO match IDs written to spend ledger!)
        entry = {
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stage": stage,
            "tag": tag,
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
            HO7_DIR.mkdir(parents=True, exist_ok=True)
            led = load_spend_ledger()
            calls = list(led.get("calls") or [])
            calls.append(entry)
            tot = round(sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6)
            by_stage: dict[str, float] = {}
            for c in calls:
                st = str(c.get("stage") or "other")
                by_stage[st] = round(
                    by_stage.get(st, 0.0) + float(c.get("pricing_table_cost_usd", 0.0) or 0.0), 6
                )
            _atomic_write_json(
                SPEND_LEDGER_JSON,
                {
                    "total_pricing_table_usd": tot,
                    "total_calls": len(calls),
                    "by_stage": by_stage,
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


def load_fx4_heldout_bundle(mid: str, rec: dict[str, Any]) -> dict[str, Any]:
    """Loads Fast-CV v4 2-class YOLO11s-pose + Hand Student v4 bundle strictly from Heldout-103 fx4 cache."""
    npz_path = FX4_HELDOUT_LOCAL_DIR / mid / "features.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing Heldout-103 fx4 features cache: {npz_path}")
    bf = BoutFeatures.load(npz_path)
    fx = bf.arrays
    fh, fw = int(bf.frame_hw[0]), int(bf.frame_hw[1])
    t_arr = fx["t"].astype(np.float64) if "t" in fx else np.zeros(0, dtype=np.float64)
    dur = float(t_arr[-1]) if len(t_arr) > 0 else float(rec.get("duration_sec") or 300.0)
    fg_p85_ath_h = compute_fg_p85_ath_h(fx)
    fg_p85_ref_h = compute_fg_p85_ref_h(fx, fh)
    sm_pair_cx, sm_pair_y1 = precompute_smooth_fg_pair_track(fw, fh, fx)
    h_info = compute_perspective_aware_hijack_arrays(
        fx, fw, fh, fg_p85_ath_h, fg_p85_ref_h, sm_pair_cx, sm_pair_y1
    )
    return {
        "match_id": mid,
        "uniform": str(rec.get("uniform") or "gi"),
        "duration_sec": dur,
        "fw": fw,
        "fh": fh,
        "fx": fx,
        "fg_p85_ath_h": fg_p85_ath_h,
        "fg_p85_ref_h": fg_p85_ref_h,
        "sm_pair_cx": sm_pair_cx,
        "sm_pair_y1": sm_pair_y1,
        "hijack": h_info["hijack"],
    }


def load_cached_json_map(
    cache_dir: Path,
    heldout_set: set[str],
    *,
    require_points: bool = True,
) -> dict[str, dict[str, Any]]:
    """Loads cached JSON payloads strictly for Heldout-103 without printing match IDs."""
    out: dict[str, dict[str, Any]] = {}
    if not cache_dir.is_dir():
        return out
    for fp in sorted(cache_dir.glob("*.json")):
        if fp.name.startswith("_"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            assert mid in heldout_set, "Non-heldout file detected in heldout cache directory"
            if require_points and (d.get("points_a") is None or d.get("points_b") is None):
                continue
            out[mid] = d
    return out


__all__ = [
    "CACHE_DECISION2_DIR",
    "CACHE_STEP4_MICRO_VAR_DIR",
    "CACHE_STEP6A_DIR",
    "CACHE_STEP7_DIR",
    "CACHE_ZOOM_V3_DIR",
    "FX2_HELDOUT_LOCAL_DIR",
    "FX4_HELDOUT_LOCAL_DIR",
    "GCS_FX4_RAW_HELDOUT",
    "GCS_FX4_RESCORED_HELDOUT",
    "HARD_MAX_BUDGET_USD",
    "HO4_DIR",
    "HO7_DIR",
    "REPO_ROOT",
    "SPEND_LEDGER_JSON",
    "STEP3_DIR",
    "STEP4_DIR",
    "STEP5_DIR",
    "STEP6B_DIR",
    "STEP6_DIR",
    "STEP7_DIR",
    "UNIFORM_DIR",
    "UnifiedCycleBudgetGuard",
    "assert_masked_heldout_record",
    "get_model_rates",
    "load_cached_json_map",
    "load_fx4_heldout_bundle",
    "load_heldout103_context",
    "load_spend_ledger",
    "sum_heldout_step7_spend_usd",
]
