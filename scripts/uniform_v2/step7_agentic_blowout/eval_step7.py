#!/usr/bin/env python3
"""Step 7 Evaluation: Strict Train-322 39-Fold LOVO -> Single Cold Dev-Val-87 Readout.

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams,
     Dev-Val-87 = 11 unseen streams, Heldout-103 = 103 matches LOCKED).
     Asserts 0 Heldout-103 and 0 quarantined match access.
  2. ZERO Dev-Val-87 per-match inspection: never prints, logs, or writes
     per-match IDs, predictions, or errors for any Dev-Val-87 match.
  3. Evaluates <= 6 structural reconciliation policies strictly inside Train-322
     39-fold stream-disjoint LOVO, freezes ONE winning policy BEFORE touching
     Dev-Val-87, and computes ONE cold aggregate 20,000-draw paired bootstrap
     readout on Dev-Val-87.
"""

from __future__ import annotations

import contextlib
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP3_DIR = UNIFORM_DIR / "step3_adaptive_zoom_v3"
STEP4_DIR = UNIFORM_DIR / "step4_micro_var"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"
STEP7_DIR = UNIFORM_DIR / "step7_agentic_blowout"
CACHE_DIR = STEP7_DIR / "cache"
RESULTS_JSON = STEP7_DIR / "step7_results.json"
TRAIN322_DIAG_JSON = STEP7_DIR / "train322_per_match_diagnostics.json"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    STEP3_DIR,
    STEP4_DIR,
    STEP6_DIR,
    STEP7_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import bootstrap_summary, err_best, paired_bootstrap_delta
from eval_step3_combined import _align_pair, _l1_pair_dist, load_episode_signals, load_zoom_v3_docs
from eval_step4_micro_var import CANDIDATE_POLICIES as STEP4_CANDIDATE_POLICIES
from eval_step4_micro_var import _pair_eq
from eval_step4_micro_var import predict_policy as predict_step4_policy
from eval_step6_v4_vlm import (
    _4witness_dispute_vote,
    _median_4_aligned,
    _micro_var_v4_confirmed_new_raise,
    predict_step6_policy,
)
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from step3_adaptive_zoom_v3 import _enforce_ibjjf_no_one, load_strict_split_manifest
from step4_micro_var import load_hero_t5_map, select_micro_var_targets
from step6_micro_var_v4 import (
    STEP4_FROZEN_CHAMPION_POLICY,
    load_step4_docs,
    load_v4_predictions,
    select_step6_v4_targets,
)
from step7_blowout_runner import (
    HARD_MAX_BUDGET_USD,
    load_step6_docs,
    select_step7_targets,
    sum_step7_spend_usd,
)

STEP7_CANDIDATE_POLICIES: tuple[str, ...] = (
    "s7_replace_in_4witness",
    "s7_direct_on_targets",
    "s7_recall_guard_consensus",
    "s7_upper_median_high_tempo",
    "s7_direct_all_upgraded",
    "s7_5witness_vote",
)


def _aligned_median_list(
    anchor: tuple[int, int],
    witnesses: list[tuple[int, int]],
) -> tuple[int, int]:
    """Order-aligned IBJJF-legal median across an arbitrary witness pool anchored on Step 7."""
    a_vals = [anchor[0]]
    b_vals = [anchor[1]]
    for w in witnesses:
        wa, wb = _align_pair(anchor[0], anchor[1], w[0], w[1])
        a_vals.append(wa)
        b_vals.append(wb)
    pa = round(float(np.median(a_vals)))
    pb = round(float(np.median(b_vals)))
    return _enforce_ibjjf_no_one(max(0, pa), max(0, pb))


def _majority_vote_pairs(witnesses: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Returns strict plurality/majority pair (>= 2 votes), breaking ties by witness priority order."""
    # Canonicalize unordered score bags for counting while preserving priority witness orientation
    buckets: list[tuple[tuple[int, int], int]] = []
    for w in witnesses:
        found = False
        for i, (rep, cnt) in enumerate(buckets):
            if _pair_eq(rep, w):
                buckets[i] = (rep, cnt + 1)
                found = True
                break
        if not found:
            buckets.append((w, 1))
    best_rep, best_cnt = max(buckets, key=lambda x: x[1])
    if best_cnt >= 2:
        return best_rep
    return None


def predict_step7_policy(
    policy: str,
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    v4_pair: tuple[int, int],
    m4_doc: dict[str, Any] | None,
    t4_info: dict[str, Any] | None,
    m6_doc: dict[str, Any] | None,
    t6_info: dict[str, Any] | None,
    s7_doc: dict[str, Any] | None,
    t7_info: dict[str, Any] | None,
) -> tuple[int, int]:
    """Applies a 100% uniform, zero-GT Step 7 reconciliation policy to one match."""
    p6_4w = predict_step6_policy(
        "4witness_consensus", z_pair, h_pair, v4_pair, m4_doc, t4_info, m6_doc, t6_info
    )
    p6_dir = predict_step6_policy(
        "direct_AB", z_pair, h_pair, v4_pair, m4_doc, t4_info, m6_doc, t6_info
    )
    if s7_doc is None or t7_info is None:
        return p6_dir if policy == "s7_direct_all_upgraded" else p6_4w

    s7_pair = (int(s7_doc["points_a"]), int(s7_doc["points_b"]))
    trig_a = _l1_pair_dist(h_pair[0], h_pair[1], z_pair[0], z_pair[1]) > 0.0
    prev_var_trunc = bool(t7_info.get("prev_var_trunc"))
    no_prev_var = bool(t7_info.get("no_prev_var"))
    m6_pair = (int(m6_doc["points_a"]), int(m6_doc["points_b"])) if m6_doc is not None else None
    m4_pair = (int(m4_doc["points_a"]), int(m4_doc["points_b"])) if m4_doc is not None else None
    best_prev_var = m6_pair if m6_pair is not None else m4_pair

    def _replace_4w() -> tuple[int, int]:
        if trig_a:
            return _4witness_dispute_vote(z_pair, h_pair, s7_pair, v4_pair)
        # Hero == Zoom (either V4-A or previously unchecked high-scoring agreement)
        if _pair_eq(s7_pair, z_pair):
            return z_pair
        if _pair_eq(s7_pair, v4_pair) or _micro_var_v4_confirmed_new_raise(s7_doc):
            return s7_pair
        return z_pair

    if policy == "s7_replace_in_4witness":
        return _replace_4w()

    if policy == "s7_direct_on_targets":
        return s7_pair

    if policy == "s7_recall_guard_consensus":
        if (
            _pair_eq(s7_pair, h_pair)
            or _pair_eq(s7_pair, z_pair)
            or _pair_eq(s7_pair, v4_pair)
            or ((prev_var_trunc or no_prev_var) and (sum(s7_pair) >= sum(p6_4w)))
        ):
            return s7_pair
        if trig_a:
            return _4witness_dispute_vote(z_pair, h_pair, s7_pair, v4_pair)
        return _median_4_aligned(s7_pair, h_pair, z_pair, v4_pair)

    if policy == "s7_upper_median_high_tempo":
        if sum(s7_pair) > sum(p6_4w):
            # Weight uncapped high-res Step 7 twice so truncated/low-fps witnesses cannot drag down a blowout
            return _aligned_median_list(s7_pair, [s7_pair, h_pair, z_pair, v4_pair])
        return _replace_4w()

    if policy == "s7_direct_all_upgraded":
        return s7_pair

    if policy == "s7_5witness_vote":
        pool: list[tuple[int, int]] = [s7_pair, h_pair, z_pair, v4_pair]
        if best_prev_var is not None:
            pool.append(best_prev_var)
        maj = _majority_vote_pairs(pool)
        if maj is not None:
            return maj
        return _aligned_median_list(s7_pair, pool[1:])

    raise ValueError(f"Unknown Step 7 policy: {policy}")


def main() -> int:
    split_ctx = load_strict_split_manifest()
    train_ids: list[str] = split_ctx["train_ids"]
    dev_ids: list[str] = split_ctx["dev_ids"]
    heldout_ids: set[str] = split_ctx["heldout_ids"]
    allowed_ids: set[str] = split_ctx["allowed_ids"]
    gold: dict[str, dict[str, Any]] = split_ctx["gold_by_id"]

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

    # Determine trigger mode from cached Step 7 docs or default to "broad"
    trigger_mode = "broad"
    targets7, trig7_summary = select_step7_targets(
        train_ids, dev_ids, zoom_docs, hero_map, v4_preds, s4_docs, s6_docs, trigger_mode=trigger_mode
    )

    zoom_preds = {
        m: (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]))
        for m in train_ids + dev_ids
    }
    v4_pairs = {
        m: (int(v4_preds[m]["pred_pts"][0]), int(v4_preds[m]["pred_pts"][1]))
        for m in train_ids + dev_ids
    }

    # Load Step 7 caches (assert 0 Heldout-103 access!)
    s7_docs: dict[str, dict[str, Any]] = {}
    tier_counts: Counter[str] = Counter()
    io_counts: Counter[str] = Counter()
    clips_list: list[int] = []
    sec_list: list[float] = []
    api_secs: list[float] = []
    wall_secs: list[float] = []
    n_gt38 = 0

    if CACHE_DIR.is_dir():
        for fp in sorted(CACHE_DIR.glob("*.json")):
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
                s7_docs[mid] = d
                tier_counts[str(d.get("service_tier") or "unknown")] += 1
                vm = d.get("video_meta") or {}
                io_counts[str(vm.get("io_mode") or "unknown")] += 1
                if vm.get("n_clips"):
                    clips_list.append(int(vm["n_clips"]))
                if vm.get("active_footage_sec"):
                    af = float(vm["active_footage_sec"])
                    sec_list.append(af)
                    if af > 38.0:
                        n_gt38 += 1
                if d.get("api_latency_ms") is not None:
                    api_secs.append(float(d["api_latency_ms"]) / 1000.0)
                if d.get("latency_ms") is not None:
                    wall_secs.append(float(d["latency_ms"]) / 1000.0)

    tr_trig_ids = [m for m in train_ids if m in targets7]
    dv_trig_ids = [m for m in dev_ids if m in targets7]
    tr_cov = sum(1 for m in tr_trig_ids if m in s7_docs)
    dv_cov = sum(1 for m in dv_trig_ids if m in s7_docs)

    def _err(mid: str, pair: tuple[int, int]) -> float:
        g = gold[mid]
        return err_best(pair[0], pair[1], int(g["final_points_a"]), int(g["final_points_b"]))

    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    assert len(streams) == 39

    # 1. Exact reproduction of all 5 reference baselines
    tr_hero = [_err(m, hero_map[m]) for m in train_ids]
    dv_hero = [_err(m, hero_map[m]) for m in dev_ids]
    tr_zoom = [_err(m, zoom_preds[m]) for m in train_ids]
    dv_zoom = [_err(m, zoom_preds[m]) for m in dev_ids]

    s4_pol_preds_tr = {
        pol: {
            m: predict_step4_policy(pol, zoom_preds[m], hero_map[m], s4_docs.get(m), s4_targets.get(m))
            for m in train_ids
        }
        for pol in STEP4_CANDIDATE_POLICIES
    }
    s4_pol_errs_tr = {
        pol: {m: _err(m, s4_pol_preds_tr[pol][m]) for m in train_ids}
        for pol in STEP4_CANDIDATE_POLICIES
    }
    s4_lovo_tr: dict[str, tuple[int, int]] = {}
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_s4 = min(
            STEP4_CANDIDATE_POLICIES,
            key=lambda p: float(np.mean([s4_pol_errs_tr[p][m] for m in in_mids])),
        )
        for m in by_stream[st]:
            s4_lovo_tr[m] = s4_pol_preds_tr[best_s4][m]

    tr_s4 = [_err(m, s4_lovo_tr[m]) for m in train_ids]
    dv_s4 = [
        _err(
            m,
            predict_step4_policy(
                STEP4_FROZEN_CHAMPION_POLICY,
                zoom_preds[m],
                hero_map[m],
                s4_docs.get(m),
                s4_targets.get(m),
            ),
        )
        for m in dev_ids
    ]

    p6_4w_tr_map = {
        m: predict_step6_policy(
            "4witness_consensus",
            zoom_preds[m],
            hero_map[m],
            v4_pairs[m],
            s4_docs.get(m),
            s4_targets.get(m),
            s6_docs.get(m),
            s6_targets.get(m),
        )
        for m in train_ids
    }
    tr_s6_4w = [_err(m, p6_4w_tr_map[m]) for m in train_ids]
    dv_s6_4w = [
        _err(
            m,
            predict_step6_policy(
                "4witness_consensus",
                zoom_preds[m],
                hero_map[m],
                v4_pairs[m],
                s4_docs.get(m),
                s4_targets.get(m),
                s6_docs.get(m),
                s6_targets.get(m),
            ),
        )
        for m in dev_ids
    ]

    tr_s6_dir = [
        _err(
            m,
            predict_step6_policy(
                "direct_AB",
                zoom_preds[m],
                hero_map[m],
                v4_pairs[m],
                s4_docs.get(m),
                s4_targets.get(m),
                s6_docs.get(m),
                s6_targets.get(m),
            ),
        )
        for m in train_ids
    ]
    dv_s6_dir = [
        _err(
            m,
            predict_step6_policy(
                "direct_AB",
                zoom_preds[m],
                hero_map[m],
                v4_pairs[m],
                s4_docs.get(m),
                s4_targets.get(m),
                s6_docs.get(m),
                s6_targets.get(m),
            ),
        )
        for m in dev_ids
    ]

    # Assert exact reproduction of published baselines
    assert abs(float(np.mean(tr_s4)) - 0.5062) < 0.001, np.mean(tr_s4)
    assert abs(float(np.mean(dv_s4)) - 0.4540) < 0.001, np.mean(dv_s4)
    assert abs(float(np.mean(tr_s6_4w)) - 0.4876) < 0.001, np.mean(tr_s6_4w)
    assert abs(float(np.mean(dv_s6_4w)) - 0.4310) < 0.001, np.mean(dv_s6_4w)
    assert abs(float(np.mean(tr_s6_dir)) - 0.5295) < 0.001, np.mean(tr_s6_dir)
    assert abs(float(np.mean(dv_s6_dir)) - 0.4023) < 0.001, np.mean(dv_s6_dir)

    # 2. Evaluate all 6 Step 7 structural policies strictly inside Train-322 39-fold LOVO
    tr_pol_preds: dict[str, dict[str, tuple[int, int]]] = {}
    tr_pol_errs: dict[str, dict[str, float]] = {}
    for pol in STEP7_CANDIDATE_POLICIES:
        tr_pol_preds[pol] = {
            m: predict_step7_policy(
                pol,
                zoom_preds[m],
                hero_map[m],
                v4_pairs[m],
                s4_docs.get(m),
                s4_targets.get(m),
                s6_docs.get(m),
                s6_targets.get(m),
                s7_docs.get(m),
                targets7.get(m),
            )
            for m in train_ids
        }
        tr_pol_errs[pol] = {m: _err(m, tr_pol_preds[pol][m]) for m in train_ids}

    tr_lovo_preds: dict[str, tuple[int, int]] = {}
    tr_lovo_errs: dict[str, float] = {}
    fold_wins: Counter[str] = Counter()
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_pol = min(
            STEP7_CANDIDATE_POLICIES,
            key=lambda p: float(np.mean([tr_pol_errs[p][m] for m in in_mids])),
        )
        fold_wins[best_pol] += 1
        for m in by_stream[st]:
            tr_lovo_preds[m] = tr_pol_preds[best_pol][m]
            tr_lovo_errs[m] = tr_pol_errs[best_pol][m]

    # Freeze SINGLE winning policy strictly on Train-322 BEFORE touching Dev-Val-87!
    frozen_policy = min(
        STEP7_CANDIDATE_POLICIES,
        key=lambda p: float(np.mean([tr_pol_errs[p][m] for m in train_ids])),
    )
    tr_lovo_list = [tr_lovo_errs[m] for m in train_ids]
    tr_frozen_list = [tr_pol_errs[frozen_policy][m] for m in train_ids]

    # 3. SINGLE COLD AGGREGATE EVALUATION ON UNTOUCHED DEV-VAL-87 (ONLY frozen_policy!)
    dv_frozen_list = [
        _err(
            m,
            predict_step7_policy(
                frozen_policy,
                zoom_preds[m],
                hero_map[m],
                v4_pairs[m],
                s4_docs.get(m),
                s4_targets.get(m),
                s6_docs.get(m),
                s6_targets.get(m),
                s7_docs.get(m),
                targets7.get(m),
            ),
        )
        for m in dev_ids
    ]

    def _bs(errs: list[float]) -> dict[str, Any]:
        return bootstrap_summary(errs, n_draws=20000, seed=42)

    def _pbd(cand: list[float], base: list[float]) -> dict[str, Any]:
        return paired_bootstrap_delta(cand, base, n_draws=20000, seed=42)

    def _pack(tr_e: list[float], dv_e: list[float], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        comb_e = list(tr_e) + list(dv_e)
        comb_hero = tr_hero + dv_hero
        comb_zoom = tr_zoom + dv_zoom
        comb_s4 = tr_s4 + dv_s4
        comb_s6_4w = tr_s6_4w + dv_s6_4w
        comb_s6_dir = tr_s6_dir + dv_s6_dir
        out: dict[str, Any] = {
            "train_322": _bs(tr_e),
            "dev_val_87": _bs(dv_e),
            "combined_409": _bs(comb_e),
            "generalization_gap": round(float(np.mean(dv_e) - np.mean(tr_e)), 4),
            "train_vs_hero_t5": _pbd(tr_e, tr_hero),
            "dev_vs_hero_t5": _pbd(dv_e, dv_hero),
            "comb409_vs_hero_t5": _pbd(comb_e, comb_hero),
            "train_vs_zoom_v3": _pbd(tr_e, tr_zoom),
            "dev_vs_zoom_v3": _pbd(dv_e, dv_zoom),
            "comb409_vs_zoom_v3": _pbd(comb_e, comb_zoom),
            "train_vs_step4_champion": _pbd(tr_e, tr_s4),
            "dev_vs_step4_champion": _pbd(dv_e, dv_s4),
            "comb409_vs_step4_champion": _pbd(comb_e, comb_s4),
            "train_vs_step6_4witness": _pbd(tr_e, tr_s6_4w),
            "dev_vs_step6_4witness": _pbd(dv_e, dv_s6_4w),
            "comb409_vs_step6_4witness": _pbd(comb_e, comb_s6_4w),
            "train_vs_step6_direct": _pbd(tr_e, tr_s6_dir),
            "dev_vs_step6_direct": _pbd(dv_e, dv_s6_dir),
            "comb409_vs_step6_direct": _pbd(comb_e, comb_s6_dir),
        }
        if extra:
            out.update(extra)
        return out

    s7_lovo_packed = _pack(
        tr_lovo_list,
        dv_frozen_list,
        {
            "fitted_params": 1,
            "frozen_policy": frozen_policy,
            "lovo_39fold_selection_counts": dict(fold_wins),
        },
    )
    s7_frozen_packed = _pack(
        tr_frozen_list,
        dv_frozen_list,
        {"fitted_params": 0, "policy": frozen_policy},
    )

    # Dual-Split Ship Gate Evaluation (strict two-sided paired bootstrap p < 0.05)
    tr_vs_s6a = s7_lovo_packed["train_vs_step6_4witness"]
    dv_vs_hero = s7_lovo_packed["dev_vs_hero_t5"]
    comb_s6a_mae = float(np.mean(tr_s6_4w + dv_s6_4w))
    comb_s7_mae = float(np.mean(tr_lovo_list + dv_frozen_list))
    train_gate_pass = (float(np.mean(tr_lovo_list)) < float(np.mean(tr_s6_4w))) and (
        float(tr_vs_s6a["p_two_sided"]) < 0.05
    )
    dev_gate_pass = (
        float(np.mean(dv_frozen_list)) <= float(np.mean(dv_s6_4w)) + 1e-9
        and float(dv_vs_hero["p_two_sided"]) < 0.05
        and comb_s7_mae < comb_s6a_mae
    )
    ship_gate_verdict = "PROMOTED" if (train_gate_pass and dev_gate_pass) else "HELD"

    # Train-322-ONLY candidate policy table & slice breakdown (ZERO Dev-Val per-match info!)
    tr_policy_table: dict[str, Any] = {}
    for pol in STEP7_CANDIDATE_POLICIES:
        ep = [tr_pol_errs[pol][m] for m in train_ids]
        tr_policy_table[pol] = {
            "train_322": _bs(ep),
            "train_vs_step6_4witness": _pbd(ep, tr_s6_4w),
            "train_vs_hero_t5": _pbd(ep, tr_hero),
            "train_vs_step4_champion": _pbd(ep, tr_s4),
        }

    # Train-322-ONLY slice ablation (Truncated VAR vs Unchecked High-Scoring vs All Targets vs Non-Targets)
    slice_errs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i, m in enumerate(train_ids):
        ti = targets7.get(m)
        buckets = []
        if ti is None:
            buckets.append("non_target_low_scoring")
        else:
            buckets.append("all_step7_targets")
            if ti["prev_var_trunc"]:
                buckets.append("prev_var_truncated")
            if ti["no_prev_var"]:
                buckets.append("unchecked_agreement_high_scoring")
            if int(ti["max_tot"]) >= 10:
                buckets.append("blowout_max_tot_ge_10")
        for bk in buckets:
            slice_errs[bk]["step7_lovo"].append(tr_lovo_list[i])
            slice_errs[bk]["step7_frozen"].append(tr_frozen_list[i])
            slice_errs[bk]["step6_4w"].append(tr_s6_4w[i])
            slice_errs[bk]["hero_t5"].append(tr_hero[i])

    train_slice_ablation = {
        bk: {
            "n": len(d["step7_lovo"]),
            "step7_lovo": _bs(d["step7_lovo"]),
            "step6_4w": _bs(d["step6_4w"]),
            "hero_t5": _bs(d["hero_t5"]),
            "step7_vs_step6_4w": _pbd(d["step7_lovo"], d["step6_4w"]),
        }
        for bk, d in sorted(slice_errs.items())
    }

    # Train-322-ONLY Oracle-vs-Perception diagnostic + per-match error table (ZERO Dev-Val matches!)
    tr_diag_rows: list[dict[str, Any]] = []
    oracle_errs_tr: list[float] = []
    for m in train_ids:
        g = gold[m]
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        cands = {
            "hero_t5": hero_map[m],
            "zoom_v3": zoom_preds[m],
            "fast_cv_v4": v4_pairs[m],
            "step6_4w": p6_4w_tr_map[m],
            "step7_lovo": tr_lovo_preds[m],
        }
        if m in s4_docs:
            cands["step4_var"] = (int(s4_docs[m]["points_a"]), int(s4_docs[m]["points_b"]))
        if m in s6_docs:
            cands["step6_var"] = (int(s6_docs[m]["points_a"]), int(s6_docs[m]["points_b"]))
        if m in s7_docs:
            cands["step7_var"] = (int(s7_docs[m]["points_a"]), int(s7_docs[m]["points_b"]))
        best_cand_name, best_cand_pair = min(cands.items(), key=lambda kv: _err(m, kv[1]))
        o_err = _err(m, best_cand_pair)
        oracle_errs_tr.append(o_err)
        tr_diag_rows.append(
            {
                "match_id": m,
                "video_id": str(g["video_id"]),
                "hud_template": str(g.get("hud_template") or ""),
                "uniform": str(g.get("uniform") or ""),
                "duration_sec": float(g.get("duration_sec") or 0.0),
                "gt_pts": [ga, gb],
                "step6_4w_pts": list(p6_4w_tr_map[m]),
                "step6_4w_err": _err(m, p6_4w_tr_map[m]),
                "step7_lovo_pts": list(tr_lovo_preds[m]),
                "step7_lovo_err": tr_lovo_errs[m],
                "step7_raw_pts": list(cands["step7_var"]) if "step7_var" in cands else None,
                "hero_pts": list(hero_map[m]),
                "zoom_pts": list(zoom_preds[m]),
                "v4_pts": list(v4_pairs[m]),
                "oracle_err": o_err,
                "oracle_best_voter": best_cand_name,
                "triggered_step7": m in targets7,
                "prev_var_trunc": bool(targets7.get(m, {}).get("prev_var_trunc", False)),
            }
        )
    tr_diag_rows.sort(key=lambda r: (-float(r["step7_lovo_err"]), r["match_id"]))
    _atomic_write_json(
        TRAIN322_DIAG_JSON,
        {
            "split_invariant": "TRAIN_322_ONLY_ZERO_DEV_VAL_OR_HELDOUT",
            "n_train": len(tr_diag_rows),
            "oracle_train322": _bs(oracle_errs_tr),
            "top_20_errors": tr_diag_rows[:20],
            "all_train322": tr_diag_rows,
        },
    )

    tot_usd, tot_calls, by_tag = sum_step7_spend_usd()
    results: dict[str, Any] = {
        "version": "uniform_v2_step7_uncapped_var_8fps",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {
            "strict_3way_split_verified": True,
            "heldout_103_touched": 0,
            "zero_dev_val_per_match_inspection": True,
            "strict_39fold_lovo_train322_only": True,
            "masked_video_only_audio_stripped": True,
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
            "budget_within_cap": tot_usd <= HARD_MAX_BUDGET_USD,
        },
        "trigger_summary": trig7_summary,
        "spend_and_coverage": {
            "train_322_triggered_cached": f"{tr_cov}/{len(tr_trig_ids)}",
            "dev_val_87_triggered_cached": f"{dv_cov}/{len(dv_trig_ids)}",
            "total_cached_matches": len(s7_docs),
            "total_pricing_table_usd": tot_usd,
            "total_api_calls": tot_calls,
            "spend_by_tag": by_tag,
            "service_tier_counts": dict(tier_counts),
            "io_mode_counts": dict(io_counts),
            "mean_clips": round(float(np.mean(clips_list)), 2) if clips_list else 0.0,
            "mean_active_sec": round(float(np.mean(sec_list)), 2) if sec_list else 0.0,
            "max_active_sec": round(float(np.max(sec_list)), 2) if sec_list else 0.0,
            "matches_exceeding_38s": n_gt38,
            "mean_api_sec": round(float(np.mean(api_secs)), 2) if api_secs else 0.0,
            "mean_wall_sec": round(float(np.mean(wall_secs)), 2) if wall_secs else 0.0,
        },
        "ship_gate": {
            "verdict": ship_gate_verdict,
            "frozen_policy": frozen_policy,
            "lovo_39fold_selection_counts": dict(fold_wins),
            "train_gate_pass": train_gate_pass,
            "dev_gate_pass": dev_gate_pass,
            "train_delta_vs_step6_4w": tr_vs_s6a,
            "dev_delta_vs_step6_4w": s7_lovo_packed["dev_vs_step6_4witness"],
            "dev_delta_vs_hero_t5": dv_vs_hero,
            "comb409_delta_vs_step6_4w": s7_lovo_packed["comb409_vs_step6_4witness"],
        },
        "models": {
            "uniform_baseline_v7_hero_t5": _pack(tr_hero, dv_hero),
            "uniform_adaptive_zoom_v3": _pack(tr_zoom, dv_zoom),
            "step4_lovo_champion": _pack(tr_s4, dv_s4),
            "step6_4witness_consensus": _pack(tr_s6_4w, dv_s6_4w),
            "step6_v4_micro_var_direct": _pack(tr_s6_dir, dv_s6_dir),
            "step7_lovo_frozen_champion": s7_lovo_packed,
            "step7_frozen_policy_zero_param": s7_frozen_packed,
        },
        "train322_only_diagnostics": {
            "candidate_policies_train322": tr_policy_table,
            "slice_ablation_train322": train_slice_ablation,
            "multi_voter_oracle_train322": _bs(oracle_errs_tr),
        },
    }
    _atomic_write_json(RESULTS_JSON, results)

    print(f"Wrote {RESULTS_JSON}")
    print(f"Coverage: Train-322 {tr_cov}/{len(tr_trig_ids)} | Dev-Val-87 {dv_cov}/{len(dv_trig_ids)} | Total Spend: ${tot_usd:.4f}")
    print(f"Frozen Policy (Train-322 LOVO): {frozen_policy} | Fold wins: {dict(fold_wins)}")
    print(f"Ship Gate Verdict: {ship_gate_verdict} (train_pass={train_gate_pass}, dev_pass={dev_gate_pass})")
    for name in (
        "uniform_baseline_v7_hero_t5",
        "uniform_adaptive_zoom_v3",
        "step4_lovo_champion",
        "step6_4witness_consensus",
        "step6_v4_micro_var_direct",
        "step7_lovo_frozen_champion",
    ):
        d = results["models"][name]
        tr, dv, c4 = d["train_322"], d["dev_val_87"], d["combined_409"]
        print(
            f"  {name:30s} | Tr={tr['mean_mae']:.4f}+/-{tr['se']:.4f} ({tr['exact_pct']:.1f}% ex) "
            f"| Dv={dv['mean_mae']:.4f}+/-{dv['se']:.4f} ({dv['exact_pct']:.1f}% ex) "
            f"| 409={c4['mean_mae']:.4f}+/-{c4['se']:.4f}"
        )
    s7m = results["models"]["step7_lovo_frozen_champion"]
    print(
        f"  Paired p (2-sided) vs Step 6A 4W: Train={s7m['train_vs_step6_4witness']['p_two_sided']:.4f} "
        f"(d={s7m['train_vs_step6_4witness']['delta_mae']:+.4f}, "
        f"{s7m['train_vs_step6_4witness']['wins']}W/{s7m['train_vs_step6_4witness']['ties']}T/{s7m['train_vs_step6_4witness']['losses']}L), "
        f"Dev={s7m['dev_vs_step6_4witness']['p_two_sided']:.4f} "
        f"(d={s7m['dev_vs_step6_4witness']['delta_mae']:+.4f}, "
        f"{s7m['dev_vs_step6_4witness']['wins']}W/{s7m['dev_vs_step6_4witness']['ties']}T/{s7m['dev_vs_step6_4witness']['losses']}L), "
        f"409={s7m['comb409_vs_step6_4witness']['p_two_sided']:.4f} "
        f"(d={s7m['comb409_vs_step6_4witness']['delta_mae']:+.4f})"
    )
    print(
        f"  Paired p (2-sided) vs Hero T5:    Train={s7m['train_vs_hero_t5']['p_two_sided']:.4f}, "
        f"Dev={s7m['dev_vs_hero_t5']['p_two_sided']:.4f}, "
        f"409={s7m['comb409_vs_hero_t5']['p_two_sided']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
