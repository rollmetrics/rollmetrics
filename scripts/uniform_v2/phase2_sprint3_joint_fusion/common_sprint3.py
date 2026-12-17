#!/usr/bin/env python3
"""Shared split guards, budget guard, and cached-data loaders for Phase 2 Sprint 3.

Hard Invariants:
  - Strict 3-way split from split_manifest_v2.json:
      Train-322 (322 matches, 39 streams)
      Dev-Val-87 (87 matches, 11 unseen streams)
      Heldout-103 (103 matches, 6 streams) LOCKED AND BLOCKED
  - Masked GCS MP4s only ("masked" in uri and "raw.mp4" not in uri).
  - Thread-safe UnifiedCycleBudgetGuard enforcing <= $10.00 USD hard cumulative Sprint 3 cap.
  - Zero Dev-Val-87 per-match inspection or logging.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"
SPRINT2_DIR = UNIFORM_DIR / "phase2_sprint2_position_map"
SPRINT3_DIR = UNIFORM_DIR / "phase2_sprint3_joint_fusion"
FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"
ARTIFACT_DIR = Path(
    "artifacts_dir"
)

SPEND_LEDGER_JSON = SPRINT3_DIR / "spend_ledger.json"
HARD_MAX_BUDGET_USD = 10.00
_LEDGER_LOCK = threading.Lock()

SPRINT3_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-decision-2": (0.10, 0.00),
    "gemini-4-neon": (1.50, 10.00),
}

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP5_DIR,
    STEP6_DIR,
    STEP6B_DIR,
    STEP7_DIR,
    SPRINT1_DIR,
    SPRINT2_DIR,
    SPRINT3_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import assert_masked_uri, load_sprint1_split
from eval_step3_combined import load_zoom_v3_docs
from rollmetrics.video.cv_neon_hybrid import BudgetExceededError, _atomic_write_json
from step4_micro_var import load_hero_t5_map
from step6_micro_var_v4 import load_step4_docs
from step7_blowout_runner import load_decision2_docs, load_step6_docs


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_sprint3_split() -> dict[str, Any]:
    """Loads split_manifest_v2.json with strict 3-way split and masked URI assertions."""
    sp = load_sprint1_split()
    train_ids: list[str] = sp["train_ids"]
    dev_ids: list[str] = sp["dev_ids"]
    heldout_ids: set[str] = sp["heldout_ids"]
    quarantined_ids: set[str] = sp["quarantined_ids"]
    gold: dict[str, dict[str, Any]] = sp["gold_by_id"]

    assert len(train_ids) == 322
    assert len(dev_ids) == 87
    assert len(heldout_ids) == 103
    assert not ((set(train_ids) | set(dev_ids)) & heldout_ids)
    assert not ((set(train_ids) | set(dev_ids)) & quarantined_ids)

    train_streams = {str(gold[m]["video_id"]) for m in train_ids}
    dev_streams = {str(gold[m]["video_id"]) for m in dev_ids}
    assert len(train_streams) == 39, len(train_streams)
    assert len(dev_streams) == 11, len(dev_streams)
    assert not (train_streams & dev_streams), "Stream overlap between Train-322 and Dev-Val-87"

    for mid in train_ids + dev_ids:
        assert_masked_uri(str(gold[mid].get("gcs_masked_uri") or ""), mid, heldout_ids, quarantined_ids)

    sp["train_streams"] = sorted(train_streams)
    sp["dev_streams"] = sorted(dev_streams)
    sp["allowed_ids"] = train_ids + dev_ids
    sp["allowed_set"] = set(train_ids) | set(dev_ids)
    return sp


def get_model_rates(model: str) -> tuple[float, float]:
    m = (model or "").strip().lower()
    if m in SPRINT3_PRICING_USD_PER_1M:
        return SPRINT3_PRICING_USD_PER_1M[m]
    if "decision-2" in m:
        return (0.10, 0.00)
    if "neon" in m:
        return (1.50, 10.00)
    raise ValueError(f"Unsupported model for Sprint 3 pricing table: {model}")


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


def sum_sprint3_spend_usd() -> tuple[float, float, int, dict[str, float]]:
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
    """Thread-safe budget guard strictly enforcing <= $10.00 USD cumulative Sprint 3 spend."""

    def __init__(self, max_budget_usd: float = HARD_MAX_BUDGET_USD) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard invariant ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        init_tbl, init_std, init_calls, _ = sum_sprint3_spend_usd()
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
                    f"Sprint 3 budget cap reached: spent=${self.spent_pricing_table_usd:.4f} "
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

        # Never record Dev-Val-87 match IDs in the ledger (only aggregate split_v2 label).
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
            SPRINT3_DIR.mkdir(parents=True, exist_ok=True)
            lock_path = SPRINT3_DIR / ".spend_ledger.lock"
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


def _load_json_dir(dir_path: Path, allowed_set: set[str], heldout_set: set[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not dir_path.is_dir():
        return out
    for fp in sorted(dir_path.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        mid = str(d.get("match_id") or fp.stem)
        assert mid not in heldout_set, f"HELDOUT-103 BLOCKED in {dir_path}: {mid}"
        if mid in allowed_set:
            out[mid] = d
    return out


def load_all_cached_409(sp: dict[str, Any]) -> dict[str, Any]:
    """Loads all Sprint 1, Sprint 2, and Step 3/4/6/6B/7 caches for the 409 active matches ($0)."""
    allowed = sp["allowed_set"]
    heldout = sp["heldout_ids"]

    signals = json.loads((SPRINT1_DIR / "stage1_zero_dollar_signals.json").read_text(encoding="utf-8"))
    assert not (set(signals.keys()) & heldout), "Heldout leak in stage1 signals"
    signals = {k: v for k, v in signals.items() if k in allowed}

    endings = _load_json_dir(SPRINT1_DIR / "cache_endings", allowed, heldout)
    adv_pen = _load_json_dir(SPRINT1_DIR / "cache_adv_pen_d2", allowed, heldout)
    stage3_neon = _load_json_dir(SPRINT1_DIR / "cache_stage3_neon", allowed, heldout)

    s2_cache = _load_json_dir(SPRINT2_DIR / "cache_409", allowed, heldout)
    s2_timelines = _load_json_dir(SPRINT2_DIR / "timelines_409", allowed, heldout)

    zoom_docs = load_zoom_v3_docs(sp["train_ids"], sp["dev_ids"])
    step4_docs = load_step4_docs(allowed, heldout)
    step6_docs = load_step6_docs(allowed, heldout)
    d2_step6b_docs = load_decision2_docs(allowed, heldout)
    step7_docs = _load_json_dir(STEP7_DIR / "cache", allowed, heldout)
    hero_t5 = {k: v for k, v in load_hero_t5_map().items() if k in allowed}

    assert len(signals) == 409, len(signals)
    assert len(endings) == 409, len(endings)
    assert len(adv_pen) == 409, len(adv_pen)
    assert len(s2_cache) == 409, len(s2_cache)
    assert len(s2_timelines) == 409, len(s2_timelines)

    return {
        "signals": signals,
        "endings": endings,
        "adv_pen": adv_pen,
        "stage3_neon": stage3_neon,
        "s2_cache": s2_cache,
        "s2_timelines": s2_timelines,
        "zoom_docs": zoom_docs,
        "step4_docs": step4_docs,
        "step6_docs": step6_docs,
        "d2_step6b_docs": d2_step6b_docs,
        "step7_docs": step7_docs,
        "hero_t5": hero_t5,
    }
