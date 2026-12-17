#!/usr/bin/env python3
"""Thread-safe Gemini API budget guard for Phase 2 Sprint 1 (hard cap <= $10.00 USD).

Tracks every Gemini API call (gemini-decision-2 and gemini-4-neon) atomically in
`phase2_sprint1_full_signals/spend_ledger.json`. NEVER writes Dev-Val-87 match IDs
into the ledger.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"
SPEND_LEDGER_JSON = SPRINT1_DIR / "spend_ledger.json"

if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from rollmetrics.video.cv_neon_hybrid import BudgetExceededError, _atomic_write_json

HARD_MAX_BUDGET_USD = 10.00
_LEDGER_LOCK = threading.Lock()

# Pricing table: (input USD / 1M tokens, output+thinking USD / 1M tokens)
SPRINT1_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-decision-2": (0.10, 0.00),
    "gemini-4-neon": (1.50, 10.00),
}


def get_model_rates(model: str) -> tuple[float, float]:
    m = (model or "").strip().lower()
    if m in SPRINT1_PRICING_USD_PER_1M:
        return SPRINT1_PRICING_USD_PER_1M[m]
    if "decision-2" in m:
        return (0.10, 0.00)
    if "neon" in m:
        return (1.50, 10.00)
    raise ValueError(f"Unsupported model for Sprint 1 pricing table: {model}")


def load_spend_ledger() -> dict[str, Any]:
    if not SPEND_LEDGER_JSON.is_file():
        return {
            "total_pricing_table_usd": 0.0,
            "total_standard_equiv_usd": 0.0,
            "total_calls": 0,
            "by_tag": {},
            "by_model": {},
            "calls": [],
        }
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(SPEND_LEDGER_JSON.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {
        "total_pricing_table_usd": 0.0,
        "total_standard_equiv_usd": 0.0,
        "total_calls": 0,
        "by_tag": {},
        "by_model": {},
        "calls": [],
    }


def sum_sprint1_spend_usd() -> tuple[float, float, int, dict[str, float]]:
    led = load_spend_ledger()
    calls = list(led.get("calls") or [])
    tot_tbl = round(sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6)
    tot_std = round(sum(float(c.get("standard_equiv_cost_usd", 0.0) or 0.0) for c in calls), 6)
    by_tag: dict[str, float] = {}
    for c in calls:
        tg = str(c.get("tag") or "other")
        by_tag[tg] = round(by_tag.get(tg, 0.0) + float(c.get("pricing_table_cost_usd", 0.0) or 0.0), 6)
    return tot_tbl, tot_std, len(calls), by_tag


class UnifiedCycleBudgetGuard:
    """Thread-safe budget guard strictly enforcing <= $10.00 USD cumulative Sprint 1 spend."""

    def __init__(self, max_budget_usd: float = HARD_MAX_BUDGET_USD) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard invariant ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        init_tbl, init_std, init_calls, _ = sum_sprint1_spend_usd()
        self.spent_pricing_table_usd = init_tbl
        self.spent_standard_equiv_usd = init_std
        self.in_flight_reserved_usd = 0.0
        self.call_count = init_calls

    def reserve(self, amount_usd: float) -> float:
        amt = max(0.0, float(amount_usd))
        with self._lock:
            projected = self.spent_pricing_table_usd + self.in_flight_reserved_usd + amt
            if projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(
                    f"Sprint 1 budget cap reached: spent=${self.spent_pricing_table_usd:.4f} "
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
        input_tokens: int,
        output_tokens: int = 0,
        thought_tokens: int = 0,
        service_tier: str = "standard",
        tag: str,
        split_v2: str,
        reserved_usd: float = 0.0,
        status: str = "completed",
    ) -> float:
        in_rate, out_rate = get_model_rates(model)
        tier_mult = 0.5 if service_tier.strip().lower() in ("flex", "deferred") else 1.0
        b_in = max(0, int(input_tokens))
        b_out = max(0, int(output_tokens)) + max(0, int(thought_tokens))
        std_cost = round((b_in / 1_000_000.0) * in_rate + (b_out / 1_000_000.0) * out_rate, 6)
        tbl_cost = round(tier_mult * std_cost, 6)

        with self._lock:
            self.in_flight_reserved_usd = max(
                0.0, round(self.in_flight_reserved_usd - float(reserved_usd), 6)
            )
            self.spent_pricing_table_usd = round(self.spent_pricing_table_usd + tbl_cost, 6)
            self.spent_standard_equiv_usd = round(self.spent_standard_equiv_usd + std_cost, 6)
            self.call_count += 1

        entry = {
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tag": tag,
            "split_v2": split_v2,
            "model": model,
            "service_tier": service_tier,
            "status": status,
            "billable_input_tokens": b_in,
            "billable_output_tokens": b_out,
            "output_tokens": max(0, int(output_tokens)),
            "thought_tokens": max(0, int(thought_tokens)),
            "pricing_table_cost_usd": tbl_cost,
            "standard_equiv_cost_usd": std_cost,
        }
        with _LEDGER_LOCK:
            SPRINT1_DIR.mkdir(parents=True, exist_ok=True)
            lock_path = SPRINT1_DIR / ".spend_ledger.lock"
            with lock_path.open("a+", encoding="utf-8") as lfh:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    led = load_spend_ledger()
                    calls = list(led.get("calls") or [])
                    calls.append(entry)
                    tot_tbl = round(
                        sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6
                    )
                    tot_std = round(
                        sum(float(c.get("standard_equiv_cost_usd", 0.0) or 0.0) for c in calls), 6
                    )
                    by_tag: dict[str, float] = {}
                    by_model: dict[str, float] = {}
                    for c in calls:
                        tg = str(c.get("tag") or "other")
                        md = str(c.get("model") or "unknown")
                        cost_i = float(c.get("pricing_table_cost_usd", 0.0) or 0.0)
                        by_tag[tg] = round(by_tag.get(tg, 0.0) + cost_i, 6)
                        by_model[md] = round(by_model.get(md, 0.0) + cost_i, 6)
                    _atomic_write_json(
                        SPEND_LEDGER_JSON,
                        {
                            "total_pricing_table_usd": tot_tbl,
                            "total_standard_equiv_usd": tot_std,
                            "total_calls": len(calls),
                            "by_tag": by_tag,
                            "by_model": by_model,
                            "calls": calls,
                        },
                    )
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        return tbl_cost

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_budget_usd": self.max_budget_usd,
                "spent_pricing_table_usd": round(self.spent_pricing_table_usd, 6),
                "spent_standard_equiv_usd": round(self.spent_standard_equiv_usd, 6),
                "in_flight_reserved_usd": round(self.in_flight_reserved_usd, 6),
                "remaining_usd": round(
                    self.max_budget_usd - self.spent_pricing_table_usd - self.in_flight_reserved_usd,
                    6,
                ),
                "call_count": self.call_count,
            }
