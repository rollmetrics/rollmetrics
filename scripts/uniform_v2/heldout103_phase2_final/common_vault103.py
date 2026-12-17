#!/usr/bin/env python3
"""Shared frozen Heldout-103 Phase 2 Vault harness, budget guard, and $0 signal harvester.

Strict Non-Negotiable Vault Integrity & Safety Invariants:
  1. 100% FROZEN, ZERO TUNING, ZERO RETRAINING, ZERO PER-MATCH INSPECTION ON Heldout-103.
  2. Asserts 103 matches across 6 unseen streams, 0 train/dev/quarantine overlap, and
     100% masked GCS URIs ("masked" in uri and "raw.mp4" not in uri).
  3. Thread-safe, flock-protected UnifiedCycleBudgetGuard enforcing <= $12.00 USD hard
     cumulative Gemini API spend across ALL stages using exact pricing table rates:
       - gemini-decision-2: $0.10 / $0.00 per 1M tokens
       - gemini-4-neon: $1.50 / $10.00 per 1M tokens (0.5x multiplier on flex tier)
  4. NEVER prints, logs, or saves per-match Heldout-103 match IDs, predictions, or errors
     in stdout, spend_ledger.json, or aggregate outputs.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
VAULT_DIR = UNIFORM_DIR / "heldout103_phase2_final"
HO4_DIR = UNIFORM_DIR / "heldout103_oneshot"
HO7_DIR = UNIFORM_DIR / "heldout103_step7_oneshot"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP6B_DIR = UNIFORM_DIR / "step6b_decision2"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
SPRINT1_DIR = UNIFORM_DIR / "phase2_sprint1_full_signals"
SPRINT2_DIR = UNIFORM_DIR / "phase2_sprint2_position_map"
SPRINT3_DIR = UNIFORM_DIR / "phase2_sprint3_joint_fusion"
ARTIFACT_DIR = Path(
    "artifacts_dir"
)

FX4_HELDOUT_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_heldout103"
GCS_FX4_RAW_HELDOUT = "gs://rollmetrics-model-vault/models/fast_cv_v4_train322/fx4_raw_heldout103"

CACHE_S1_ENDINGS_DIR = VAULT_DIR / "cache_s1_endings"
CACHE_S1_ADV_PEN_DIR = VAULT_DIR / "cache_s1_adv_pen_d2"
CACHE_S1_NEON_FULL_DIR = VAULT_DIR / "cache_s1_neon_full"
CACHE_S2_POSITIONS_DIR = VAULT_DIR / "cache_s2_positions"
TIMELINES_S2_HO_DIR = VAULT_DIR / "timelines_s2_heldout103"
CACHE_S3_BLIND_REF_DIR = VAULT_DIR / "cache_s3_blind_ref"
CACHE_S3_ACTIVE_END_DIR = VAULT_DIR / "cache_s3_active_end"

SPEND_LEDGER_JSON = VAULT_DIR / "spend_ledger.json"
HARD_MAX_BUDGET_USD = 12.00

# Exact frozen causal trigger constants verified on Train-322 + Dev-Val-87 (zero Heldout tuning)
FROZEN_S1_STAGE3_URG_THR = 3.8801  # Exact rank-80 batch threshold from Sprint 1 Stage 3
FROZEN_S3_AE_SUB_HALF_WIDTH = 0.14  # Exact 135/135 match to Sprint 3 Stage 2 active-ending band

PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-decision-2": (0.10, 0.00),
    "gemini-4-neon": (1.50, 10.00),
}

_LEDGER_LOCK = threading.Lock()

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    HO4_DIR,
    HO7_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP5_DIR,
    STEP6_DIR,
    STEP6B_DIR,
    STEP7_DIR,
    SPRINT1_DIR,
    SPRINT2_DIR,
    SPRINT3_DIR,
    VAULT_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import (
    FX4_IDX_ADVANTAGE,
    FX4_IDX_PENALTY,
    nominal_regulation_sec,
)
from common_heldout_step7 import (
    CACHE_DECISION2_DIR,
    CACHE_STEP4_MICRO_VAR_DIR,
    CACHE_STEP6A_DIR,
    CACHE_STEP7_DIR,
    load_cached_json_map,
    load_fx4_heldout_bundle,
    load_heldout103_context,
)
from eval_step7 import predict_step7_policy
from rollmetrics.video.cv_neon_hybrid import BudgetExceededError, _atomic_write_json
from run_stage3b_micro_var_heldout103 import (
    load_heldout_episode_signals,
    load_heldout_zoom_v3_docs,
    select_heldout_micro_var_targets,
)
from stage1_harvest import (
    extract_fx4_nonpoint_clusters,
    extract_side_arm_geometry_clusters,
    infer_match_armband_polarity,
    predict_vlm_only_3witness_uncapped_step7,
)
from step6_micro_var_v4 import select_step6_v4_targets
from step7_blowout_runner import select_step7_targets


def call_with_rate_limit_backoff(fn: Any, *, label: str = "gemini", max_retries: int = 6) -> Any:
    """Retries transient 429/RESOURCE_EXHAUSTED/503 API errors with calm backoff (zero match IDs)."""
    delays = (20.0, 40.0, 60.0, 90.0, 120.0, 150.0)
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "has exceeded its monthly spending cap" in msg:
                raise
            is_retryable = any(
                k in msg
                for k in (
                    "429",
                    "resource_exhausted",
                    "too_many_requests",
                    "rate-limited",
                    "503",
                    "unavailable",
                    "deadline",
                    "timeout",
                )
            )
            if (not is_retryable) or attempt >= max_retries:
                raise
            wait_s = delays[min(attempt, len(delays) - 1)]
            print(
                f"  [{label}] transient rate-limit ({type(exc).__name__}); backing off {wait_s:.0f}s "
                f"(attempt {attempt + 1}/{max_retries})",
                flush=True,
            )
            time.sleep(wait_s)
    assert last_exc is not None
    raise last_exc


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def assert_masked_vault_uri(
    uri: str,
    mid: str,
    heldout_set: set[str],
    non_heldout_set: set[str],
    quarantined_set: set[str],
) -> str:
    """Strictly enforces Heldout-103 membership and 100% masked GCS URI (zero match ID in error)."""
    if mid not in heldout_set or mid in non_heldout_set or mid in quarantined_set:
        raise AssertionError("Split integrity violation: match outside Heldout-103")
    s = str(uri or "").strip()
    if not s.startswith("gs://") or ("masked" not in s) or ("raw.mp4" in s):
        raise AssertionError("Non-masked GCS URI blocked on Heldout-103")
    return s


def get_model_rates(model: str) -> tuple[float, float]:
    m = (model or "").strip().lower()
    if m in PRICING_USD_PER_1M:
        return PRICING_USD_PER_1M[m]
    if "decision-2" in m:
        return (0.10, 0.00)
    if "neon" in m:
        return (1.50, 10.00)
    raise ValueError(f"Unsupported model for Vault pricing table: {model}")


def load_spend_ledger() -> dict[str, Any]:
    if not SPEND_LEDGER_JSON.is_file():
        return {
            "total_pricing_table_usd": 0.0,
            "total_standard_equiv_usd": 0.0,
            "total_calls": 0,
            "by_stage": {},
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
        "by_stage": {},
        "by_tag": {},
        "by_model": {},
        "calls": [],
    }


def sum_vault_spend_usd() -> tuple[float, float, int, dict[str, float]]:
    led = load_spend_ledger()
    calls = list(led.get("calls") or [])
    tot_tbl = round(sum(float(c.get("pricing_table_cost_usd", 0.0) or 0.0) for c in calls), 6)
    tot_std = round(sum(float(c.get("standard_equiv_cost_usd", 0.0) or 0.0) for c in calls), 6)
    by_stage: dict[str, float] = {}
    for c in calls:
        st = str(c.get("stage") or "other")
        by_stage[st] = round(
            by_stage.get(st, 0.0) + float(c.get("pricing_table_cost_usd", 0.0) or 0.0), 6
        )
    return tot_tbl, tot_std, len(calls), by_stage


class UnifiedCycleBudgetGuard:
    """Thread-safe, flock-protected budget guard strictly enforcing <= $12.00 USD Vault spend."""

    def __init__(self, max_budget_usd: float = HARD_MAX_BUDGET_USD) -> None:
        if float(max_budget_usd) > HARD_MAX_BUDGET_USD + 1e-9:
            raise ValueError(
                f"Budget cap ${max_budget_usd:.2f} exceeds hard invariant ${HARD_MAX_BUDGET_USD:.2f}"
            )
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self._lock = threading.Lock()
        init_tbl, init_std, init_calls, _ = sum_vault_spend_usd()
        self.spent_pricing_table_usd = init_tbl
        self.spent_standard_equiv_usd = init_std
        self.in_flight_reserved_usd = 0.0
        self.call_count = init_calls

    @property
    def spent_usd(self) -> float:
        return self.spent_pricing_table_usd

    def reserve(self, amount_usd: float) -> float:
        amt = max(0.0, float(amount_usd))
        with self._lock:
            projected = self.spent_pricing_table_usd + self.in_flight_reserved_usd + amt
            if projected > self.max_budget_usd + 1e-9:
                raise BudgetExceededError(
                    f"Vault budget cap reached: spent=${self.spent_pricing_table_usd:.4f} "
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
        stage: str = "vault",
        tag: str = "vault",
        split_v2: str = "heldout_103",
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

        # Strictly split-blind entry (ZERO Heldout-103 match IDs ever stored!)
        entry = {
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stage": stage,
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
            VAULT_DIR.mkdir(parents=True, exist_ok=True)
            lock_path = VAULT_DIR / ".spend_ledger.lock"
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
                    by_stage: dict[str, float] = {}
                    by_tag: dict[str, float] = {}
                    by_model: dict[str, float] = {}
                    for c in calls:
                        st = str(c.get("stage") or "other")
                        tg = str(c.get("tag") or "other")
                        md = str(c.get("model") or "unknown")
                        cost_i = float(c.get("pricing_table_cost_usd", 0.0) or 0.0)
                        by_stage[st] = round(by_stage.get(st, 0.0) + cost_i, 6)
                        by_tag[tg] = round(by_tag.get(tg, 0.0) + cost_i, 6)
                        by_model[md] = round(by_model.get(md, 0.0) + cost_i, 6)
                    _atomic_write_json(
                        SPEND_LEDGER_JSON,
                        {
                            "total_pricing_table_usd": tot_tbl,
                            "total_standard_equiv_usd": tot_std,
                            "total_calls": len(calls),
                            "by_stage": by_stage,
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
                    self.max_budget_usd
                    - self.spent_pricing_table_usd
                    - self.in_flight_reserved_usd,
                    6,
                ),
                "call_count": self.call_count,
            }


def harvest_heldout103_base_caches(ho_ctx: dict[str, Any]) -> dict[str, Any]:
    """Harvests $0 Stage 1 signals + existing cached Hero/Zoom/S4/V4/D2/S6/S7 bundles in memory.

    Strictly causal, zero-GT, and byte-for-byte identical to Sprint 1 `stage1_harvest.py`.
    NEVER prints or saves any Heldout-103 match IDs or errors.
    """
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ctx["heldout_set"])
    non_ho_set: set[str] = set(ho_ctx["non_heldout_set"])
    quarantined_set: set[str] = set(ho_ctx["quarantined_set"])
    gold: dict[str, dict[str, Any]] = ho_ctx["gold_by_id"]

    hero_map: dict[str, tuple[int, int]] = ho_ctx["hero_map"]
    zoom_docs = load_heldout_zoom_v3_docs(ho_ids)
    eps_ho, _ = load_heldout_episode_signals(ho_ids, allow_s3_fallback=False)
    s4_targets, _ = select_heldout_micro_var_targets(
        ho_ids, zoom_docs, hero_map, eps_ho, th_b=0.65, th_c=0.25, gap_sec=6.0
    )
    s4_docs = load_cached_json_map(CACHE_STEP4_MICRO_VAR_DIR, ho_set, require_points=True)

    v4_raw = json.loads((HO7_DIR / "heldout_103_cold_predictions_v4.json").read_text(encoding="utf-8"))
    v4_preds: dict[str, dict[str, Any]] = v4_raw["fast_cv_v4_pure_cv"]
    d2_stand_raw = json.loads(
        (HO7_DIR / "heldout_103_decision2_standalone_predictions.json").read_text(encoding="utf-8")
    )
    d2_stand_preds: dict[str, dict[str, Any]] = d2_stand_raw["fast_cv_v4_plus_decision2_standalone"]
    d2_docs = load_cached_json_map(CACHE_DECISION2_DIR, ho_set, require_points=False)

    s6_targets, _ = select_step6_v4_targets(
        ho_ids, [], zoom_docs, hero_map, s4_docs, s4_targets, v4_preds, max_combined=103
    )
    s6_docs = load_cached_json_map(CACHE_STEP6A_DIR, ho_set, require_points=True)

    s7_targets, _ = select_step7_targets(
        ho_ids, [], zoom_docs, hero_map, v4_preds, s4_docs, s6_docs, trigger_mode="broad"
    )
    s7_docs = load_cached_json_map(CACHE_STEP7_DIR, ho_set, require_points=True)

    assert len(zoom_docs) == 103
    assert len(v4_preds) == 103
    assert len(d2_stand_preds) == 103
    assert len(d2_docs) == 103
    assert all(m in s6_docs for m in s6_targets), "Missing Step 6A cache on Heldout-103"
    assert all(m in s7_docs for m in s7_targets), "Missing Step 7 cache on Heldout-103"

    signals: dict[str, dict[str, Any]] = {}
    for mid in ho_ids:
        rec = gold[mid]
        assert_masked_vault_uri(
            str(rec.get("gcs_masked_uri") or ""), mid, ho_set, non_ho_set, quarantined_set
        )
        z_pair = (int(zoom_docs[mid]["points_a"]), int(zoom_docs[mid]["points_b"]))
        h_pair = hero_map[mid]
        v4_pair = (int(v4_preds[mid]["pred_pts"][0]), int(v4_preds[mid]["pred_pts"][1]))
        d2_st_pair = (
            int(d2_stand_preds[mid]["pred_pts"][0]),
            int(d2_stand_preds[mid]["pred_pts"][1]),
        )

        p_s7_champ = predict_step7_policy(
            "s7_upper_median_high_tempo",
            z_pair,
            h_pair,
            v4_pair,
            s4_docs.get(mid),
            s4_targets.get(mid),
            s6_docs.get(mid),
            s6_targets.get(mid),
            s7_docs.get(mid),
            s7_targets.get(mid),
        )
        p_vlm_3w = predict_vlm_only_3witness_uncapped_step7(
            z_pair,
            h_pair,
            s4_docs.get(mid),
            s4_targets.get(mid),
            s6_docs.get(mid),
            s6_targets.get(mid),
            s7_docs.get(mid),
            s7_targets.get(mid),
        )

        bundle = load_fx4_heldout_bundle(mid, rec)
        d2_doc = d2_docs.get(mid)
        polarity = infer_match_armband_polarity(bundle["fx"], d2_doc)
        fx4_adv = extract_fx4_nonpoint_clusters(bundle, class_idx=FX4_IDX_ADVANTAGE, p_thr=0.25)
        fx4_pen = extract_fx4_nonpoint_clusters(bundle, class_idx=FX4_IDX_PENALTY, p_thr=0.25)
        kp_side = extract_side_arm_geometry_clusters(bundle)

        d2_adv_eps: list[dict[str, Any]] = []
        d2_pen_eps: list[dict[str, Any]] = []
        d2_covered_windows: list[list[float]] = []
        for ep in (d2_doc or {}).get("episodes") or []:
            t0_e = float(ep.get("t0", 0.0) or 0.0)
            t1_e = float(ep.get("t1", 0.0) or 0.0)
            d2_covered_windows.append([round(t0_e, 2), round(t1_e, 2)])
            cp = ep.get("class_probs") or {}
            hp = ep.get("hand_probs") or {}
            p_adv = float(cp.get("advantage_flat_palm", 0.0) or 0.0)
            p_pen = float(cp.get("penalty", 0.0) or 0.0)
            item = {
                "t0": round(t0_e, 2),
                "t1": round(t1_e, 2),
                "t_award": round(float(ep.get("t_award", t0_e) or t0_e), 2),
                "arm": str(ep.get("arm") or "unknown"),
                "p_adv": round(p_adv, 5),
                "p_pen": round(p_pen, 5),
                "p_pts": round(
                    sum(float(cp.get(k, 0.0) or 0.0) for k in ("points_2", "points_3", "points_4")),
                    5,
                ),
                "dup_noul": round(float(ep.get("dup_of_prev_noul", 0.0) or 0.0), 5),
                "hand_choice": str(ep.get("hand_choice") or "unclear"),
                "p_armband": round(float(hp.get("armband", 0.0) or 0.0), 5),
                "p_no_armband": round(float(hp.get("no_armband", 0.0) or 0.0), 5),
            }
            if p_adv >= 0.15:
                d2_adv_eps.append(item)
            if p_pen >= 0.15:
                d2_pen_eps.append(item)

        dur_sec = float(bundle["duration_sec"])
        nom_reg_sec = nominal_regulation_sec(rec)
        signals[mid] = {
            "split_v2": "heldout_103",
            "duration_sec": round(dur_sec, 2),
            "nominal_reg_sec": round(nom_reg_sec, 1),
            "dur_over_nominal": round(dur_sec / max(60.0, nom_reg_sec), 4),
            "pts_s7_champ": [int(p_s7_champ[0]), int(p_s7_champ[1])],
            "pts_vlm_3w": [int(p_vlm_3w[0]), int(p_vlm_3w[1])],
            "pts_zoom": [int(z_pair[0]), int(z_pair[1])],
            "pts_hero": [int(h_pair[0]), int(h_pair[1])],
            "pts_v4": [int(v4_pair[0]), int(v4_pair[1])],
            "pts_d2_stand": [int(d2_st_pair[0]), int(d2_st_pair[1])],
            "has_s7": mid in s7_docs,
            "polarity": polarity,
            "fx4_adv_clusters": fx4_adv,
            "fx4_pen_clusters": fx4_pen,
            "kp_side_arm_clusters": kp_side,
            "d2_adv_eps": d2_adv_eps,
            "d2_pen_eps": d2_pen_eps,
            "d2_covered_windows": d2_covered_windows,
        }

    return {
        "signals": signals,
        "hero_t5": hero_map,
        "zoom_docs": zoom_docs,
        "step4_docs": s4_docs,
        "step4_targets": s4_targets,
        "step6_docs": s6_docs,
        "step6_targets": s6_targets,
        "step7_docs": s7_docs,
        "step7_targets": s7_targets,
        "d2_step6b_docs": d2_docs,
        "v4_preds": v4_preds,
        "d2_stand_preds": d2_stand_preds,
    }


def load_vault_stage_caches(ho_set: set[str]) -> dict[str, Any]:
    """Loads cached Vault Stage 1/2/3 artifacts strictly for Heldout-103 (zero match ID logging)."""
    endings = load_cached_json_map(CACHE_S1_ENDINGS_DIR, ho_set, require_points=False)
    adv_pen = load_cached_json_map(CACHE_S1_ADV_PEN_DIR, ho_set, require_points=False)
    stage3_neon = load_cached_json_map(CACHE_S1_NEON_FULL_DIR, ho_set, require_points=False)
    s2_cache = load_cached_json_map(CACHE_S2_POSITIONS_DIR, ho_set, require_points=False)
    s2_timelines = load_cached_json_map(TIMELINES_S2_HO_DIR, ho_set, require_points=False)

    br_by_mid: dict[str, list[dict[str, Any]]] = {}
    if CACHE_S3_BLIND_REF_DIR.is_dir():
        for fp in sorted(CACHE_S3_BLIND_REF_DIR.glob("*.json")):
            if fp.name.startswith("_"):
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or "")
            assert mid in ho_set, "Non-heldout file detected in cache_s3_blind_ref"
            cand = d.get("candidate") or {}
            bf = float(cand.get("blind_frac", 0.0) or 0.0)
            run_s = float(cand.get("max_blind_run_sec", 0.0) or 0.0)
            if bf >= 0.45 and run_s >= 4.0:
                br_by_mid.setdefault(mid, []).append(d)

    ae_by_mid = load_cached_json_map(CACHE_S3_ACTIVE_END_DIR, ho_set, require_points=False)
    return {
        "endings": endings,
        "adv_pen": adv_pen,
        "stage3_neon": stage3_neon,
        "s2_cache": s2_cache,
        "s2_timelines": s2_timelines,
        "br_by_mid": br_by_mid,
        "ae_by_mid": ae_by_mid,
    }


__all__ = [
    "ARTIFACT_DIR",
    "CACHE_S1_ADV_PEN_DIR",
    "CACHE_S1_ENDINGS_DIR",
    "CACHE_S1_NEON_FULL_DIR",
    "CACHE_S2_POSITIONS_DIR",
    "CACHE_S3_ACTIVE_END_DIR",
    "CACHE_S3_BLIND_REF_DIR",
    "FROZEN_S1_STAGE3_URG_THR",
    "FROZEN_S3_AE_SUB_HALF_WIDTH",
    "FX4_HELDOUT_LOCAL_DIR",
    "GCS_FX4_RAW_HELDOUT",
    "HARD_MAX_BUDGET_USD",
    "HO4_DIR",
    "HO7_DIR",
    "REPO_ROOT",
    "SPEND_LEDGER_JSON",
    "SPRINT1_DIR",
    "SPRINT2_DIR",
    "SPRINT3_DIR",
    "TIMELINES_S2_HO_DIR",
    "UNIFORM_DIR",
    "VAULT_DIR",
    "UnifiedCycleBudgetGuard",
    "assert_masked_vault_uri",
    "atomic_write_json",
    "call_with_rate_limit_backoff",
    "get_model_rates",
    "harvest_heldout103_base_caches",
    "load_heldout103_context",
    "load_spend_ledger",
    "load_vault_stage_caches",
    "sum_vault_spend_usd",
]
