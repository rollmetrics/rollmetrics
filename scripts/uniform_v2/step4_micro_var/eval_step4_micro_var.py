#!/usr/bin/env python3
"""Step 4 Evaluation: Strict Train-322 39-Fold LOVO -> Cold Dev-Val-87 Readout.

Evaluates Step 4 Uniform 8 fps High-Res Micro-VAR & 3-Witness Adjudicator using
20,000-draw bootstrap and paired bootstrap against BOTH:
  - Uniform Baseline v7 (Hero T5)
  - Uniform Adaptive Zoom v3

Hard Invariants:
  1. Strict 3-way split from split_manifest_v2.json (Train-322 = 39 streams,
     Dev-Val-87 = 11 unseen streams, Heldout-103 LOCKED). Asserts 0 Heldout-103 access.
  2. ZERO Dev-Val-87 per-match inspection: never prints or writes per-match predictions,
     IDs, errors, or breakdowns for Dev-Val-87. Reports aggregate bootstrap metrics ONLY.
  3. Fits any selector choice strictly inside Train-322 39-fold stream-disjoint LOVO,
     freezes BEFORE touching Dev-Val-87, and evaluates COLD once on Dev-Val-87.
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
CACHE_DIR = STEP4_DIR / "cache"

for _p in (REPO_ROOT / "backend", REPO_ROOT / "scripts", UNIFORM_DIR, STEP3_DIR, STEP4_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import bootstrap_summary, err_best, paired_bootstrap_delta
from eval_step3_combined import _align_pair, _l1_pair_dist, load_episode_signals, load_zoom_v3_docs
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from step3_adaptive_zoom_v3 import _enforce_ibjjf_no_one, load_strict_split_manifest
from step4_micro_var import (
    HARD_MAX_BUDGET_USD,
    load_hero_t5_map,
    select_micro_var_targets,
    sum_step4_spend_usd,
)

CANDIDATE_POLICIES: tuple[str, ...] = (
    "direct_ABC",
    "direct_A_only",
    "3witness_majority_ABC",
    "3witness_majority_A_only",
    "3witness_median_ABC",
    "3witness_median_A_only",
)


def _pair_eq(p: tuple[int, int], q: tuple[int, int]) -> bool:
    return _l1_pair_dist(p[0], p[1], q[0], q[1]) == 0.0


def _median_3(
    z: tuple[int, int],
    h: tuple[int, int],
    m: tuple[int, int],
) -> tuple[int, int]:
    """Order-aligned IBJJF-legal 3-witness median across (Zoom v3, Hero T5, Micro-VAR)."""
    ha, hb = _align_pair(z[0], z[1], h[0], h[1])
    ma, mb = _align_pair(z[0], z[1], m[0], m[1])
    pa = round(float(np.median([z[0], ha, ma])))
    pb = round(float(np.median([z[1], hb, mb])))
    return _enforce_ibjjf_no_one(max(0, pa), max(0, pb))


def _micro_var_explicit_bc_signal(
    m_doc: dict[str, Any],
    trig_info: dict[str, Any],
) -> bool:
    """Checks if Micro-VAR explicitly confirmed a missed raise (B) or rejected a zero-support overcount (C)."""
    clips = m_doc.get("clips") or []
    clip_by_id = {int(c["clip_id"]): c for c in clips if "clip_id" in c}
    verdicts = m_doc.get("clip_verdicts") or []
    events = m_doc.get("events") or []

    # Trigger B confirmation: Micro-VAR explicitly confirmed points on a LOCAL_ALARM-only clip
    if bool(trig_info.get("trig_b")):
        alarm_only_cids = {
            int(c["clip_id"])
            for c in clips
            if bool(c.get("has_local_alarm")) and (not bool(c.get("has_zoom_event")))
        }
        for ev in events:
            if int(ev.get("clip_id", 0) or 0) in alarm_only_cids and int(ev.get("points", 0) or 0) > 0:
                return True
        for vd in verdicts:
            if (
                int(vd.get("clip_id", 0) or 0) in alarm_only_cids
                and str(vd.get("verdict") or "") == "confirmed_points"
            ):
                return True

    # Trigger C rejection: Micro-VAR explicitly rejected a clip covering a zero-support Zoom event time
    if bool(trig_info.get("trig_c")):
        trig_c_times = [float(t) for t in (trig_info.get("trig_c_times") or [])]
        rej_verdicts = {
            "rejected_advantage",
            "rejected_penalty_or_reset",
            "rejected_neighbor_or_non_signal",
            "rejected_duplicate_resignal",
            "no_signal",
        }
        for vd in verdicts:
            cid = int(vd.get("clip_id", 0) or 0)
            c = clip_by_id.get(cid)
            if c is None or (not bool(c.get("has_zoom_event"))):
                continue
            if str(vd.get("verdict") or "") not in rej_verdicts:
                continue
            w0, w1 = float(c["w0"]), float(c["w1"])
            if not trig_c_times or any((w0 - 1.5) <= t <= (w1 + 1.5) for t in trig_c_times):
                return True

    return False


def predict_policy(
    policy: str,
    z_pair: tuple[int, int],
    h_pair: tuple[int, int],
    m_doc: dict[str, Any] | None,
    trig_info: dict[str, Any] | None,
) -> tuple[int, int]:
    """Applies a 100% uniform, zero-GT Step 4 adjudication policy to one match."""
    if m_doc is None or trig_info is None:
        return z_pair

    m_pair = (int(m_doc["points_a"]), int(m_doc["points_b"]))
    trig_a = bool(trig_info.get("trig_a"))

    if policy == "direct_ABC":
        return m_pair

    if policy == "direct_A_only":
        return m_pair if trig_a else z_pair

    if policy == "3witness_majority_ABC":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            return m_pair
        return m_pair if _micro_var_explicit_bc_signal(m_doc, trig_info) else z_pair

    if policy == "3witness_majority_A_only":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            return m_pair
        return z_pair

    if policy == "3witness_median_ABC":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            return _median_3(z_pair, h_pair, m_pair)
        return m_pair if _micro_var_explicit_bc_signal(m_doc, trig_info) else z_pair

    if policy == "3witness_median_A_only":
        if trig_a:
            if _pair_eq(m_pair, h_pair):
                return h_pair
            if _pair_eq(m_pair, z_pair):
                return z_pair
            return _median_3(z_pair, h_pair, m_pair)
        return z_pair

    raise ValueError(f"Unknown policy: {policy}")


def _train322_error_breakdown(
    train_ids: list[str],
    gold: dict[str, dict[str, Any]],
    preds: dict[str, tuple[int, int]],
    zoom_preds: dict[str, tuple[int, int]],
    hero_map: dict[str, tuple[int, int]],
    targets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Strict Train-322-ONLY error breakdown (NEVER touches Dev-Val-87)."""
    l1_buckets = Counter()
    err_buckets = Counter()
    mechanisms = Counter()
    by_slice: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for mid in train_ids:
        g = gold[mid]
        ga, gb = int(g["final_points_a"]), int(g["final_points_b"])
        pa, pb = preds[mid]
        za, zb = zoom_preds[mid]
        ha, hb = hero_map[mid]

        d_same = abs(pa - ga) + abs(pb - gb)
        d_swap = abs(pa - gb) + abs(pb - ga)
        l1_best = min(d_same, d_swap)
        eb = 0.5 * float(l1_best)
        ez = err_best(za, zb, ga, gb)
        eh = err_best(ha, hb, ga, gb)

        pa_al, pb_al = (pa, pb) if d_same <= d_swap else (pb, pa)
        swapped = d_swap < d_same

        if l1_best == 0:
            l1_buckets["exact_0"] += 1
        elif l1_best == 1:
            l1_buckets["off_by_1"] += 1
        elif l1_best == 2:
            l1_buckets["off_by_2"] += 1
        elif l1_best == 3:
            l1_buckets["off_by_3"] += 1
        else:
            l1_buckets["off_by_4_plus"] += 1

        if eb == 0.0:
            err_buckets["exact_0.0"] += 1
        elif eb <= 1.0:
            err_buckets["err_0.5_to_1.0"] += 1
        elif eb <= 1.5:
            err_buckets["err_1.5"] += 1
        elif eb <= 2.0:
            err_buckets["err_2.0"] += 1
        else:
            err_buckets["err_gt_2.0"] += 1

        if l1_best == 0:
            mechanisms["exact_polarity_swap_only" if swapped else "exact_aligned"] += 1
        else:
            if swapped:
                mechanisms["nonexact_with_polarity_swap"] += 1
            if pa_al <= ga and pb_al <= gb and (pa_al + pb_al) < (ga + gb):
                mechanisms["missed_raise_undercount"] += 1
            elif pa_al >= ga and pb_al >= gb and (pa_al + pb_al) > (ga + gb):
                mechanisms["false_positive_overcount"] += 1
            elif (pa_al + pb_al) == (ga + gb):
                mechanisms["side_attribution_or_value_shift_same_total"] += 1
            else:
                mechanisms["mixed_value_or_both_directions"] += 1

        ti = targets.get(mid)
        if ti is None:
            sl = "non_triggered"
        elif ti["trig_a"]:
            sl = "trigger_A_disagree"
        elif ti["trig_b"] and ti["trig_c"]:
            sl = "trigger_BC_both"
        elif ti["trig_b"]:
            sl = "trigger_B_only"
        else:
            sl = "trigger_C_only"

        by_slice[sl]["step4"].append(eb)
        by_slice[sl]["zoom_v3"].append(ez)
        by_slice[sl]["hero_t5"].append(eh)
        if ti is not None:
            by_slice["all_triggered"]["step4"].append(eb)
            by_slice["all_triggered"]["zoom_v3"].append(ez)
            by_slice["all_triggered"]["hero_t5"].append(eh)

    slice_summary = {}
    for sl, d in sorted(by_slice.items()):
        slice_summary[sl] = {
            "n": len(d["step4"]),
            "step4": bootstrap_summary(d["step4"]),
            "zoom_v3": bootstrap_summary(d["zoom_v3"]),
            "hero_t5": bootstrap_summary(d["hero_t5"]),
            "step4_vs_zoom_v3": paired_bootstrap_delta(d["step4"], d["zoom_v3"]),
            "step4_vs_hero_t5": paired_bootstrap_delta(d["step4"], d["hero_t5"]),
        }

    return {
        "n_train": len(train_ids),
        "l1_total_point_error_counts": dict(l1_buckets),
        "err_best_half_l1_counts": dict(err_buckets),
        "mechanism_counts": dict(mechanisms),
        "by_trigger_slice_train322": slice_summary,
    }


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
    targets, trig_summary = select_micro_var_targets(
        train_ids, dev_ids, zoom_docs, hero_map, eps_by_mid
    )

    zoom_preds = {
        m: (int(zoom_docs[m]["points_a"]), int(zoom_docs[m]["points_b"]))
        for m in train_ids + dev_ids
    }

    # Load Step 4 Micro-VAR caches (strictly asserting zero Heldout-103 access)
    m_docs: dict[str, dict[str, Any]] = {}
    tier_counts = Counter()
    clips_list: list[int] = []
    frames_list: list[int] = []
    sec_list: list[float] = []
    glare_matches = 0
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
                m_docs[mid] = d
                tier_counts[str(d.get("service_tier") or "unknown")] += 1
                vm = d.get("video_meta") or {}
                if vm.get("n_clips"):
                    clips_list.append(int(vm["n_clips"]))
                if vm.get("n_frames"):
                    frames_list.append(int(vm["n_frames"]))
                if vm.get("active_footage_sec"):
                    sec_list.append(float(vm["active_footage_sec"]))
                if int(vm.get("n_glare_recovered_frames", 0)) > 0:
                    glare_matches += 1

    tr_trig_ids = [m for m in train_ids if m in targets]
    dv_trig_ids = [m for m in dev_ids if m in targets]
    tr_cov = sum(1 for m in tr_trig_ids if m in m_docs)
    dv_cov = sum(1 for m in dv_trig_ids if m in m_docs)

    def _err(mid: str, pair: tuple[int, int]) -> float:
        g = gold[mid]
        return err_best(pair[0], pair[1], int(g["final_points_a"]), int(g["final_points_b"]))

    # Baselines
    tr_hero = [_err(m, hero_map[m]) for m in train_ids]
    dv_hero = [_err(m, hero_map[m]) for m in dev_ids]
    tr_zoom = [_err(m, zoom_preds[m]) for m in train_ids]
    dv_zoom = [_err(m, zoom_preds[m]) for m in dev_ids]

    # Precompute Train-322 predictions & errors for every candidate policy
    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    assert len(streams) == 39

    tr_pol_preds: dict[str, dict[str, tuple[int, int]]] = {}
    tr_pol_errs: dict[str, dict[str, float]] = {}
    for pol in CANDIDATE_POLICIES:
        tr_pol_preds[pol] = {
            m: predict_policy(pol, zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m))
            for m in train_ids
        }
        tr_pol_errs[pol] = {m: _err(m, tr_pol_preds[pol][m]) for m in train_ids}

    # Strict 39-fold stream-disjoint LOVO selector on Train-322 ONLY
    tr_lovo_oof_preds: dict[str, tuple[int, int]] = {}
    tr_lovo_oof_errs: dict[str, float] = {}
    fold_wins = Counter()
    for st in streams:
        in_mids = [m for m in train_ids if str(gold[m]["video_id"]) != st]
        best_pol = min(
            CANDIDATE_POLICIES,
            key=lambda p: float(np.mean([tr_pol_errs[p][m] for m in in_mids])),
        )
        fold_wins[best_pol] += 1
        for m in by_stream[st]:
            tr_lovo_oof_preds[m] = tr_pol_preds[best_pol][m]
            tr_lovo_oof_errs[m] = tr_pol_errs[best_pol][m]

    # Freeze winning policy strictly on Train-322 BEFORE touching Cold Dev-Val-87
    frozen_policy = min(
        CANDIDATE_POLICIES,
        key=lambda p: float(np.mean([tr_pol_errs[p][m] for m in train_ids])),
    )

    # Evaluate primary Step 4 models on Train-322 and Cold Dev-Val-87
    tr_direct = [tr_pol_errs["direct_ABC"][m] for m in train_ids]
    dv_direct = [
        _err(m, predict_policy("direct_ABC", zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m)))
        for m in dev_ids
    ]

    tr_maj = [tr_pol_errs["3witness_majority_ABC"][m] for m in train_ids]
    dv_maj = [
        _err(
            m,
            predict_policy("3witness_majority_ABC", zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m)),
        )
        for m in dev_ids
    ]

    tr_lovo = [tr_lovo_oof_errs[m] for m in train_ids]
    dv_lovo = [
        _err(m, predict_policy(frozen_policy, zoom_preds[m], hero_map[m], m_docs.get(m), targets.get(m)))
        for m in dev_ids
    ]

    def _pack(tr_e: list[float], dv_e: list[float], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "train_322": bootstrap_summary(tr_e),
            "dev_val_87": bootstrap_summary(dv_e),
            "generalization_gap": round(float(np.mean(dv_e) - np.mean(tr_e)), 4),
            "train_vs_hero_t5": paired_bootstrap_delta(tr_e, tr_hero),
            "dev_vs_hero_t5": paired_bootstrap_delta(dv_e, dv_hero),
            "train_vs_zoom_v3": paired_bootstrap_delta(tr_e, tr_zoom),
            "dev_vs_zoom_v3": paired_bootstrap_delta(dv_e, dv_zoom),
        }
        if extra:
            out.update(extra)
        return out

    tot_tbl, tot_cons, tot_calls = sum_step4_spend_usd()

    # Train-322-ONLY candidate policy table (never inspect unchosen policies on Dev-Val-87!)
    tr_policy_table = {}
    for pol in CANDIDATE_POLICIES:
        errs_p = [tr_pol_errs[pol][m] for m in train_ids]
        tr_policy_table[pol] = {
            "train_322": bootstrap_summary(errs_p),
            "train_vs_hero_t5": paired_bootstrap_delta(errs_p, tr_hero),
            "train_vs_zoom_v3": paired_bootstrap_delta(errs_p, tr_zoom),
        }

    # Aggregate 3-witness agreement diagnostics (counts only, zero Dev-Val per-match inspection)
    def _trig_a_witness_stats(mids: list[str]) -> dict[str, int]:
        n_ta = n_m_eq_z = n_m_eq_h = n_all_diff = 0
        for m in mids:
            ti = targets.get(m)
            if ti is None or (not ti["trig_a"]) or m not in m_docs:
                continue
            n_ta += 1
            mp = (int(m_docs[m]["points_a"]), int(m_docs[m]["points_b"]))
            if _pair_eq(mp, zoom_preds[m]):
                n_m_eq_z += 1
            elif _pair_eq(mp, hero_map[m]):
                n_m_eq_h += 1
            else:
                n_all_diff += 1
        return {
            "n_trig_a_cached": n_ta,
            "micro_var_agrees_zoom": n_m_eq_z,
            "micro_var_agrees_hero": n_m_eq_h,
            "all_three_differ": n_all_diff,
        }

    results: dict[str, Any] = {
        "version": "uniform_v2_step4_micro_var_8fps",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "invariants": {
            "strict_3way_split_verified": True,
            "heldout_103_touched": 0,
            "zero_dev_val_per_match_inspection": True,
            "strict_39fold_lovo_train322_only": True,
            "masked_video_only_audio_stripped": True,
            "zero_anchoring_blind_prompt": True,
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
            "budget_within_cap": tot_tbl <= HARD_MAX_BUDGET_USD,
        },
        "trigger_summary": trig_summary,
        "spend_and_coverage": {
            "train_322_triggered_cached": f"{tr_cov}/{len(tr_trig_ids)}",
            "dev_val_87_triggered_cached": f"{dv_cov}/{len(dv_trig_ids)}",
            "total_cached_matches": len(m_docs),
            "pricing_table_cost_usd": tot_tbl,
            "conservative_cost_usd": tot_cons,
            "api_calls": tot_calls,
            "mean_cost_per_call_usd": round(tot_tbl / max(1, tot_calls), 5),
            "service_tier_counts": dict(tier_counts),
            "mean_clips_per_match": round(float(np.mean(clips_list)), 2) if clips_list else 0.0,
            "mean_active_sec_per_match": round(float(np.mean(sec_list)), 2) if sec_list else 0.0,
            "mean_frames_per_match": round(float(np.mean(frames_list)), 1) if frames_list else 0.0,
            "matches_with_glare_recovery": glare_matches,
        },
        "trigger_a_3witness_vote_counts": {
            "train_322": _trig_a_witness_stats(train_ids),
            "dev_val_87": _trig_a_witness_stats(dev_ids),
        },
        "models": {
            "uniform_baseline_v7_hero_t5": _pack(tr_hero, dv_hero),
            "uniform_adaptive_zoom_v3": _pack(tr_zoom, dv_zoom),
            "step4_micro_var_direct": _pack(
                tr_direct,
                dv_direct,
                {"fitted_params": 0, "policy": "direct_ABC"},
            ),
            "step4_3witness_majority": _pack(
                tr_maj,
                dv_maj,
                {"fitted_params": 0, "policy": "3witness_majority_ABC"},
            ),
            "step4_lovo_frozen_selector": _pack(
                tr_lovo,
                dv_lovo,
                {
                    "fitted_params": 1,
                    "frozen_policy": frozen_policy,
                    "lovo_39fold_selection_counts": dict(fold_wins),
                },
            ),
        },
        "train322_only_diagnostics": {
            "candidate_policies_train322": tr_policy_table,
            "error_breakdown_lovo_oof": _train322_error_breakdown(
                train_ids, gold, tr_lovo_oof_preds, zoom_preds, hero_map, targets
            ),
            "error_breakdown_3witness_majority": _train322_error_breakdown(
                train_ids,
                gold,
                tr_pol_preds["3witness_majority_ABC"],
                zoom_preds,
                hero_map,
                targets,
            ),
            "error_breakdown_micro_var_direct": _train322_error_breakdown(
                train_ids,
                gold,
                tr_pol_preds["direct_ABC"],
                zoom_preds,
                hero_map,
                targets,
            ),
        },
    }

    out_path = STEP4_DIR / "step4_results.json"
    _atomic_write_json(out_path, results)

    print(f"Wrote {out_path}")
    print(
        f"Coverage: Train-322 {tr_cov}/{len(tr_trig_ids)} | Dev-Val-87 {dv_cov}/{len(dv_trig_ids)} | "
        f"Spend: ${tot_tbl:.4f} pricing_table (${tot_cons:.4f} conservative, {tot_calls} calls, tiers={dict(tier_counts)})"
    )
    print(f"3-Witness Trigger A votes: {results['trigger_a_3witness_vote_counts']}")
    for k, v in results["models"].items():
        tr = v["train_322"]
        dv = v["dev_val_87"]
        p_tr_h = v["train_vs_hero_t5"]["p_one_sided_improve"]
        p_dv_h = v["dev_vs_hero_t5"]["p_one_sided_improve"]
        p_tr_z = v["train_vs_zoom_v3"]["p_one_sided_improve"]
        p_dv_z = v["dev_vs_zoom_v3"]["p_one_sided_improve"]
        print(
            f"  {k:32s} | Tr322: {tr['mean_mae']:.4f}+/-{tr['se']:.4f} (ex {tr['exact_pct']:.1f}%, <=2 {tr['le2_pct']:.1f}%) "
            f"| Dev87: {dv['mean_mae']:.4f}+/-{dv['se']:.4f} (ex {dv['exact_pct']:.1f}%, <=2 {dv['le2_pct']:.1f}%) "
            f"| gap={v['generalization_gap']:+.4f} | p_vs_H(Tr/Dv)={p_tr_h:.4f}/{p_dv_h:.4f} | p_vs_Z(Tr/Dv)={p_tr_z:.4f}/{p_dv_z:.4f}"
        )
        if "frozen_policy" in v:
            print(
                f"    frozen_policy={v['frozen_policy']} | lovo_39fold_counts={v['lovo_39fold_selection_counts']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
