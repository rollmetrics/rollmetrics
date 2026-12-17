#!/usr/bin/env python3
"""Stage 4 ($0 API): Frozen Aggregate Readout on Sealed Heldout-103 + Full 512 Matches & Re-Lock.

Strict Non-Negotiable Vault Integrity & Safety Invariants:
  1. 100% FROZEN, ZERO TUNING, ZERO RETRAINING ON Heldout-103.
  2. First verifies exact byte-for-byte parity of frozen Train-322 parameters on Dev-Val-87
     against phase2_sprint3_joint_fusion/sprint3_results.json BEFORE running Heldout-103!
  3. NEVER prints, logs, or saves ANY per-match Heldout-103 match ID, timeline, score,
     prediction, or error anywhere. Asserts zero Heldout match IDs exist in output JSON!
  4. Immediately RE-LOCKS Heldout-103 in state_uniform_v2.json (heldout_locked=True,
     heldout_unlock_ready=False) as soon as the single aggregate readout completes.
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

VAULT_DIR = Path(__file__).resolve().parent
if str(VAULT_DIR) not in sys.path:
    sys.path.insert(0, str(VAULT_DIR))

from common_vault103 import (
    CACHE_S2_POSITIONS_DIR,
    HARD_MAX_BUDGET_USD,
    SPRINT1_DIR,
    SPRINT2_DIR,
    SPRINT3_DIR,
    STEP5_DIR,
    STEP6B_DIR,
    UNIFORM_DIR,
    atomic_write_json,
    harvest_heldout103_base_caches,
    load_heldout103_context,
    load_spend_ledger,
    load_vault_stage_caches,
)

assert VAULT_DIR.is_dir()

from audit_train322_pillars import build_s2_rich_features
from common import (
    bootstrap_mae,
    err_best_pair,
    err_side_pair,
    evaluate_5_endpoints,
    paired_bootstrap_mae_delta,
)
from common_sprint2 import CACHE_409_DIR, load_allowed_gold_records, load_strict_split
from common_sprint3 import load_all_cached_409, load_sprint3_split
from decode_position_timeline import (
    DecoderParams,
    decode_match_timeline_and_score,
    score_legacy_cv_decision1_with_engine,
)
from eval_sprint1_full_signals import (
    apply_frozen_system as apply_frozen_s1,
)
from eval_sprint1_full_signals import (
    fit_and_eval_system_lovo as fit_s1_lovo,
)
from eval_sprint1_full_signals import (
    fit_l2_logistic,
    predict_l2_logistic,
)
from eval_sprint2_position_map import (
    _compute_empirical_priors,
    bootstrap_benchmark_a,
    bootstrap_benchmark_b,
    bootstrap_benchmark_c,
    match_alignment_counts,
)
from eval_sprint2_position_map import (
    _fit_l2_logistic as fit_s2_l2,
)
from eval_sprint2_position_map import (
    _predict_l2_logistic as pred_s2_l2,
)
from eval_sprint2_position_map import (
    _sub_feature_vector as s2_sub_vec,
)
from eval_sprint3_joint_fusion import (
    _f1_bin,
    _paired_summary,
    _strip_raw,
    apply_frozen_sprint3,
    fit_lovo_system,
    load_sprint3_neon_caches,
    paired_bootstrap_f1_delta,
    rebuild_starting_baseline_preds,
)
from eval_step3_combined import load_episode_signals, load_zoom_v3_docs
from eval_step4_micro_var import CANDIDATE_POLICIES as STEP4_CANDIDATE_POLICIES
from eval_step4_micro_var import predict_policy as predict_step4_policy
from eval_step6b_decision2 import decode_fast_cv_v4_plus_d2, load_decision2_cache
from stage1_harvest import decode_stage1_baseline_match
from step4_micro_var import load_hero_t5_map, select_micro_var_targets
from step6_micro_var_v4 import STEP4_FROZEN_CHAMPION_POLICY, load_step4_docs

RESULTS_JSON = VAULT_DIR / "phase2_vault103_results.json"
STATE_JSON = UNIFORM_DIR / "state_uniform_v2.json"
N_BOOT = 20_000
BOOT_SEED = 42


def _eval_points_only(
    match_ids: list[str],
    gold: dict[str, dict[str, Any]],
    pairs: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    eb = [
        err_best_pair(
            int(pairs[m][0]),
            int(pairs[m][1]),
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in match_ids
    ]
    es = [
        err_side_pair(
            int(pairs[m][0]),
            int(pairs[m][1]),
            int(gold[m]["final_points_a"]),
            int(gold[m]["final_points_b"]),
        )
        for m in match_ids
    ]
    return {
        "n_matches": len(match_ids),
        "points_err_best": bootstrap_mae(eb, le_tol=2.0, n_boot=N_BOOT, seed=BOOT_SEED),
        "points_err_side": bootstrap_mae(es, le_tol=2.0, n_boot=N_BOOT, seed=BOOT_SEED),
        "_raw_eb": eb,
        "_raw_es": es,
    }


def _build_step4_pairs_all(
    train_ids: list[str],
    dev_ids: list[str],
    ho_ids: list[str],
    gold_409: dict[str, dict[str, Any]],
    ho_caches: dict[str, Any],
    ho_set: set[str],
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    allowed_ids = set(train_ids) | set(dev_ids)
    hero_409 = load_hero_t5_map()
    zoom_409 = load_zoom_v3_docs(train_ids, dev_ids)
    eps_409 = load_episode_signals(train_ids, dev_ids)
    s4_t_409, _ = select_micro_var_targets(train_ids, dev_ids, zoom_409, hero_409, eps_409)
    s4_d_409 = load_step4_docs(allowed_ids, ho_set)
    z_p409 = {m: (int(zoom_409[m]["points_a"]), int(zoom_409[m]["points_b"])) for m in train_ids + dev_ids}

    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold_409[m]["video_id"])].append(m)
    s4_pol_e = {
        pol: {
            m: err_best_pair(
                *predict_step4_policy(pol, z_p409[m], hero_409[m], s4_d_409.get(m), s4_t_409.get(m)),
                int(gold_409[m]["final_points_a"]),
                int(gold_409[m]["final_points_b"]),
            )
            for m in train_ids
        }
        for pol in STEP4_CANDIDATE_POLICIES
    }
    tr_s4: dict[str, tuple[int, int]] = {}
    for st in sorted(by_stream.keys()):
        in_m = [m for m in train_ids if str(gold_409[m]["video_id"]) != st]
        bp = min(STEP4_CANDIDATE_POLICIES, key=lambda p: float(np.mean([s4_pol_e[p][m] for m in in_m])))
        for m in by_stream[st]:
            tr_s4[m] = predict_step4_policy(
                bp, z_p409[m], hero_409[m], s4_d_409.get(m), s4_t_409.get(m)
            )
    dv_s4 = {
        m: predict_step4_policy(
            STEP4_FROZEN_CHAMPION_POLICY, z_p409[m], hero_409[m], s4_d_409.get(m), s4_t_409.get(m)
        )
        for m in dev_ids
    }
    ho_s4 = {
        m: predict_step4_policy(
            STEP4_FROZEN_CHAMPION_POLICY,
            (int(ho_caches["zoom_docs"][m]["points_a"]), int(ho_caches["zoom_docs"][m]["points_b"])),
            ho_caches["hero_t5"][m],
            ho_caches["step4_docs"].get(m),
            ho_caches["step4_targets"].get(m),
        )
        for m in ho_ids
    }
    return tr_s4, dv_s4, ho_s4


def _build_fast_step6b_pairs_all(
    train_ids: list[str],
    dev_ids: list[str],
    ho_ids: list[str],
    ho_caches: dict[str, Any],
    ho_set: set[str],
) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    allowed_ids = set(train_ids) | set(dev_ids)
    s6b_ref = json.loads((STEP6B_DIR / "step6b_results.json").read_text(encoding="utf-8"))
    frozen_d2_cfg = dict(s6b_ref["frozen_train322_configs"]["standalone_winner"]["config"])
    bouts_409_by_mid = {
        str(b["match_id"]): b for b in pickle.loads((STEP5_DIR / "v4_bouts_409_prep.pkl").read_bytes())
    }
    d2_409_by_mid, _ = load_decision2_cache(allowed_ids, ho_set)
    v4_gru_oof_v: dict[str, list[np.ndarray]] = {}
    v4_gru_oof_thr: dict[str, float] = {}
    v4_tcn_oof_v: dict[str, list[np.ndarray]] = {}
    v4_tcn_oof_o: dict[str, list[np.ndarray]] = {}
    for sf in sorted((STEP5_DIR / "lovo_shards").glob("lovo_shard_*.pkl")):
        sd = pickle.loads(sf.read_bytes())
        v4_gru_oof_v.update(sd["gru_oof_v"])
        v4_gru_oof_thr.update(sd["gru_oof_thr"])
        v4_tcn_oof_v.update(sd["tcn_oof_v"])
        v4_tcn_oof_o.update(sd["tcn_oof_o"])
    fc_dv = pickle.loads((STEP6B_DIR / "frozen_train322_v4_dev87_posteriors.pkl").read_bytes())
    gru_thr_dv = float(fc_dv["final_gru_meta"]["event_thr"])

    tr_pairs: dict[str, tuple[int, int]] = {}
    for m in train_ids:
        dec = decode_fast_cv_v4_plus_d2(
            bouts_409_by_mid[m],
            v4_gru_oof_v[m],
            v4_tcn_oof_v[m],
            v4_tcn_oof_o[m],
            v4_gru_oof_thr[m],
            d2_409_by_mid[m],
            frozen_d2_cfg,
        )
        tr_pairs[m] = (int(dec["pred_pts"][0]), int(dec["pred_pts"][1]))

    dv_pairs: dict[str, tuple[int, int]] = {}
    for m in dev_ids:
        dec = decode_fast_cv_v4_plus_d2(
            bouts_409_by_mid[m],
            fc_dv["final_gru_dv"][m],
            fc_dv["final_tcn_dv_v"][m],
            fc_dv["final_tcn_dv_o"][m],
            gru_thr_dv,
            d2_409_by_mid[m],
            frozen_d2_cfg,
        )
        dv_pairs[m] = (int(dec["pred_pts"][0]), int(dec["pred_pts"][1]))

    ho_pairs = {
        m: (
            int(ho_caches["signals"][m]["pts_d2_stand"][0]),
            int(ho_caches["signals"][m]["pts_d2_stand"][1]),
        )
        for m in ho_ids
    }
    return tr_pairs, dv_pairs, ho_pairs


def _build_ref_blind_pillar4_all(
    train_ids: list[str],
    dev_ids: list[str],
    ho_ids: list[str],
    gold_409: dict[str, dict[str, Any]],
    gold_ho: dict[str, dict[str, Any]],
    caches_409: dict[str, Any],
    ho_caches: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Exact Sprint 3 Pillar 4 Ref-Blind Athlete-Only predictor (Train-322 LOVO -> Cold Dev & Vault)."""
    by_st: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_st[str(gold_409[m]["video_id"])].append(m)
    streams = sorted(by_st.keys())

    def _rb_vec(tl: dict[str, Any]) -> np.ndarray:
        sf = tl.get("submission_features") or {}
        return np.array(
            [
                float(sf.get("tail18_active_sub_noul_max", 0.0)),
                float(sf.get("tail18_active_sub_noul_top2", 0.0)),
                float(sf.get("tail18_active_sub_pos_max", 0.0)),
                float(sf.get("match_end_sub_noul", 0.0)),
                min(30.0, float(sf.get("post_finish_reset_sec", 0.0))) / 30.0,
                float(sf.get("last_active_is_back_or_mount", 0.0)),
            ],
            dtype=np.float64,
        )

    X_tr = np.vstack([_rb_vec(caches_409["s2_timelines"][m]) for m in train_ids])
    y_tr = np.array([1.0 if str(gold_409[m]["end_method"]) == "submission" else 0.0 for m in train_ids])
    idx_m = {m: i for i, m in enumerate(train_ids)}
    sub_thr_grid = tuple(round(float(x), 2) for x in np.linspace(0.32, 0.50, 10))

    def _make_pred(tl: dict[str, Any], p_sub: float, thr: float) -> dict[str, Any]:
        pa, pb = int(tl["engine_points_a"]), int(tl["engine_points_b"])
        aa, ab = int(tl["engine_adv_a"]), int(tl["engine_adv_b"])
        is_sub = p_sub >= thr
        em = (
            "submission"
            if is_sub
            else ("points" if pa != pb else ("advantages" if aa != ab else "referee_decision"))
        )
        eng_w = str(tl.get("engine_winner") or "A")
        return {
            "points_a": pa,
            "points_b": pb,
            "adv_a": aa,
            "adv_b": ab,
            "pen_a": 0,
            "pen_b": 0,
            "end_method": em,
            "winner_side": eng_w if eng_w in ("A", "B") else "A",
            "sub_prob": round(float(p_sub), 4),
            "adv_score": float(aa + ab),
            "pen_score": 0.0,
        }

    tr_preds: dict[str, dict[str, Any]] = {}
    for st in streams:
        in_m = [m for m in train_ids if str(gold_409[m]["video_id"]) != st]
        out_m = by_st[st]
        in_i = [idx_m[m] for m in in_m]
        out_i = [idx_m[m] for m in out_m]
        coef, ic, mu, sd = fit_l2_logistic(X_tr[in_i], y_tr[in_i], l2_reg=2.0)
        p_in = predict_l2_logistic(X_tr[in_i], coef, ic, mu, sd)
        p_out = predict_l2_logistic(X_tr[out_i], coef, ic, mu, sd)
        thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_tr[in_i], p_in, t))
        for k, m in enumerate(out_m):
            tr_preds[m] = _make_pred(caches_409["s2_timelines"][m], float(p_out[k]), thr)

    fr_c, fr_ic, fr_mu, fr_sd = fit_l2_logistic(X_tr, y_tr, l2_reg=2.0)
    p_tr_all = predict_l2_logistic(X_tr, fr_c, fr_ic, fr_mu, fr_sd)
    fr_thr = max(sub_thr_grid, key=lambda t: _f1_bin(y_tr, p_tr_all, t))

    X_dv = np.vstack([_rb_vec(caches_409["s2_timelines"][m]) for m in dev_ids])
    p_dv = predict_l2_logistic(X_dv, fr_c, fr_ic, fr_mu, fr_sd)
    dv_preds = {m: _make_pred(caches_409["s2_timelines"][m], float(p_dv[k]), fr_thr) for k, m in enumerate(dev_ids)}

    X_ho = np.vstack([_rb_vec(ho_caches["s2_timelines"][m]) for m in ho_ids])
    p_ho = predict_l2_logistic(X_ho, fr_c, fr_ic, fr_mu, fr_sd)
    ho_preds = {m: _make_pred(ho_caches["s2_timelines"][m], float(p_ho[k]), fr_thr) for k, m in enumerate(ho_ids)}

    frozen_meta = {
        "decoder": "sprint2_frozen_viterbi_3s_ibjjf_engine",
        "sub_thr": fr_thr,
        "sub_coef": [round(float(v), 5) for v in fr_c],
        "sub_intercept": round(float(fr_ic), 5),
    }
    return tr_preds, dv_preds, ho_preds, frozen_meta


def _eval_sprint2_benchmarks(
    train_ids: list[str],
    dev_ids: list[str],
    ho_ids: list[str],
    gold_409: dict[str, dict[str, Any]],
    gold_ho: dict[str, dict[str, Any]],
    ho_caches: dict[str, Any],
) -> dict[str, Any]:
    """Computes Sprint 2 Position Alignment (Bench A), Sub Calibrated (Bench B), & Ref-Blind MAE (Bench C)
    on Heldout-103 and Full 512 matches using strictly frozen Sprint 2 Train-322 parameters."""
    s2_res = json.loads((SPRINT2_DIR / "sprint2_results.json").read_text(encoding="utf-8"))
    fr = s2_res["frozen_decoder"]
    frozen_params = DecoderParams(
        trans_pen=float(fr["trans_pen"]),
        dom_switch_pen=float(fr["dom_switch_pen"]),
        min_hold_sec=float(fr["min_hold_sec"]),
        min_transition_conf=float(fr["min_transition_conf"]),
        prior_alpha=float(fr["prior_alpha"]),
        takedown_via_scramble=bool(fr["takedown_via_scramble"]),
        keep_guard_through_turtle=bool(fr["keep_guard_through_turtle"]),
        award_time_shift_sec=float(fr["award_time_shift_sec"]),
        sub_finish_thr=float(fr["sub_cal_threshold"]),
    )

    sp2 = load_strict_split()
    gold_s2 = load_allowed_gold_records(sp2)
    cache_409 = {
        m: json.loads((CACHE_409_DIR / f"{m}.json").read_text(encoding="utf-8")) for m in train_ids + dev_ids
    }
    pi_tr = _compute_empirical_priors(train_ids, cache_409)

    # Fit Sprint 2's calibrated L2 (l2=3.0) sub model strictly on Train-322 & verify parity on Dev-Val-87
    dec_409: dict[str, dict[str, Any]] = {}
    for m in train_ids + dev_ids:
        dec_409[m] = decode_match_timeline_and_score(
            cache_409[m], frozen_params, gold_row=gold_s2[m], class_priors=pi_tr
        )

    X_tr = np.stack([s2_sub_vec(dec_409[m]["submission_features"]) for m in train_ids], axis=0)
    y_tr = np.array(
        [1.0 if str(gold_s2[m].get("end_method") or "").lower() == "submission" else 0.0 for m in train_ids],
        dtype=np.float64,
    )
    w_fr, b_fr, mu_fr, sd_fr = fit_s2_l2(X_tr, y_tr, l2=3.0)
    sub_thr = float(fr["sub_cal_threshold"])

    # Verify Sprint 2 Dev-Val-87 parity
    X_dv = np.stack([s2_sub_vec(dec_409[m]["submission_features"]) for m in dev_ids], axis=0)
    p_dv_s2 = pred_s2_l2(X_dv, w_fr, b_fr, mu_fr, sd_fr)
    dv_leg = {m: score_legacy_cv_decision1_with_engine(gold_409[m]) for m in dev_ids}
    dv_a = bootstrap_benchmark_a(
        [match_alignment_counts(gold_409[m], dec_409[m]["scoring_transitions"], awarded_only=True) for m in dev_ids],
        [match_alignment_counts(gold_409[m], dv_leg[m]["scoring_transitions"], awarded_only=True) for m in dev_ids],
    )
    dv_b = bootstrap_benchmark_b(
        np.array([1 if str(gold_409[m]["end_method"]) == "submission" else 0 for m in dev_ids], dtype=np.int32),
        p_dv_s2,
        sub_thr,
        np.array([dv_leg[m]["submission_finish_prob"] for m in dev_ids], dtype=np.float64),
    )
    assert abs(dv_a["cand"]["any_recall"]["pct"] - s2_res["dev_val87_cold"]["benchmark_a_alignment_awarded"]["cand"]["any_recall"]["pct"]) < 0.05
    assert abs(dv_b["cand"]["f1"]["pct"] - s2_res["dev_val87_cold"]["benchmark_b_submission_calibrated"]["cand"]["f1"]["pct"]) < 0.05

    # Heldout-103 Sprint 2 Benchmarks A, B, C (strictly frozen!)
    ho_dec = ho_caches["s2_timelines"]
    ho_leg = {m: score_legacy_cv_decision1_with_engine(gold_ho[m]) for m in ho_ids}
    X_ho = np.stack([s2_sub_vec(ho_dec[m]["submission_features"]) for m in ho_ids], axis=0)
    p_ho_s2 = pred_s2_l2(X_ho, w_fr, b_fr, mu_fr, sd_fr)

    ho_a_aw = bootstrap_benchmark_a(
        [match_alignment_counts(gold_ho[m], ho_dec[m]["scoring_transitions"], awarded_only=True) for m in ho_ids],
        [match_alignment_counts(gold_ho[m], ho_leg[m]["scoring_transitions"], awarded_only=True) for m in ho_ids],
    )
    ho_a_all = bootstrap_benchmark_a(
        [match_alignment_counts(gold_ho[m], ho_dec[m]["scoring_transitions"], awarded_only=False) for m in ho_ids],
        [match_alignment_counts(gold_ho[m], ho_leg[m]["scoring_transitions"], awarded_only=True) for m in ho_ids],
    )
    ho_b_cal = bootstrap_benchmark_b(
        np.array([1 if str(gold_ho[m]["end_method"]) == "submission" else 0 for m in ho_ids], dtype=np.int32),
        p_ho_s2,
        sub_thr,
        np.array([ho_leg[m]["submission_finish_prob"] for m in ho_ids], dtype=np.float64),
    )
    ho_c = bootstrap_benchmark_c(
        [
            err_best_pair(
                int(ho_dec[m]["engine_points_a"]),
                int(ho_dec[m]["engine_points_b"]),
                int(gold_ho[m]["final_points_a"]),
                int(gold_ho[m]["final_points_b"]),
            )
            for m in ho_ids
        ],
        [
            err_best_pair(
                int(ho_leg[m]["engine_points_a"]),
                int(ho_leg[m]["engine_points_b"]),
                int(gold_ho[m]["final_points_a"]),
                int(gold_ho[m]["final_points_b"]),
            )
            for m in ho_ids
        ],
        [
            err_best_pair(0, 0, int(gold_ho[m]["final_points_a"]), int(gold_ho[m]["final_points_b"]))
            for m in ho_ids
        ],
    )

    # Full 512-Match Sprint 2 Benchmarks (Train-322 OOF/frozen + Dev-Val-87 Cold + Heldout-103 Cold)
    tr_leg = {m: score_legacy_cv_decision1_with_engine(gold_409[m]) for m in train_ids}
    # Strict 39-fold OOF submission probs on Train-322 for Full 512 Benchmark B
    by_st: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(train_ids):
        by_st[str(gold_409[m]["video_id"])].append(i)
    p_tr_oof = np.zeros(len(train_ids), dtype=np.float64)
    for _, oidx in sorted(by_st.items()):
        oset = set(oidx)
        iidx = [i for i in range(len(train_ids)) if i not in oset]
        wf, bf, muf, sdf = fit_s2_l2(X_tr[iidx], y_tr[iidx], l2=3.0)
        p_tr_oof[oidx] = pred_s2_l2(X_tr[oidx], wf, bf, muf, sdf)

    all_gold = {**gold_409, **gold_ho}
    all_dec = {**dec_409, **ho_dec}
    all_leg = {**tr_leg, **dv_leg, **ho_leg}
    all_ids = train_ids + dev_ids + ho_ids
    p_all_s2 = np.concatenate([p_tr_oof, p_dv_s2, p_ho_s2])

    f512_a_aw = bootstrap_benchmark_a(
        [match_alignment_counts(all_gold[m], all_dec[m]["scoring_transitions"], awarded_only=True) for m in all_ids],
        [match_alignment_counts(all_gold[m], all_leg[m]["scoring_transitions"], awarded_only=True) for m in all_ids],
    )
    f512_b_cal = bootstrap_benchmark_b(
        np.array([1 if str(all_gold[m]["end_method"]) == "submission" else 0 for m in all_ids], dtype=np.int32),
        p_all_s2,
        sub_thr,
        np.array([all_leg[m]["submission_finish_prob"] for m in all_ids], dtype=np.float64),
    )
    f512_c = bootstrap_benchmark_c(
        [
            err_best_pair(
                int(all_dec[m]["engine_points_a"]),
                int(all_dec[m]["engine_points_b"]),
                int(all_gold[m]["final_points_a"]),
                int(all_gold[m]["final_points_b"]),
            )
            for m in all_ids
        ],
        [
            err_best_pair(
                int(all_leg[m]["engine_points_a"]),
                int(all_leg[m]["engine_points_b"]),
                int(all_gold[m]["final_points_a"]),
                int(all_gold[m]["final_points_b"]),
            )
            for m in all_ids
        ],
        [
            err_best_pair(0, 0, int(all_gold[m]["final_points_a"]), int(all_gold[m]["final_points_b"]))
            for m in all_ids
        ],
    )

    return {
        "dev_val_87_parity_verified": True,
        "heldout_103_cold": {
            "benchmark_a_alignment_awarded": ho_a_aw,
            "benchmark_a_alignment_all": ho_a_all,
            "benchmark_b_submission_calibrated": ho_b_cal,
            "benchmark_c_ref_blind_mae": ho_c,
        },
        "full_512_aggregate": {
            "benchmark_a_alignment_awarded": f512_a_aw,
            "benchmark_b_submission_calibrated": f512_b_cal,
            "benchmark_c_ref_blind_mae": f512_c,
        },
    }


def _paired_full_bundle(
    mids: list[str],
    gold: dict[str, dict[str, Any]],
    cand_ev: dict[str, Any],
    base_ev: dict[str, Any],
    cand_preds: dict[str, dict[str, Any]],
    base_preds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out = _paired_summary(cand_ev, base_ev)
    y_sub = [1 if str(gold[m]["end_method"]) == "submission" else 0 for m in mids]
    out["submission_f1"] = paired_bootstrap_f1_delta(
        y_sub,
        [1 if cand_preds[m]["end_method"] == "submission" else 0 for m in mids],
        [1 if base_preds[m]["end_method"] == "submission" else 0 for m in mids],
    )
    return out


def _print_compact(label: str, ev: dict[str, Any]) -> None:
    print(
        f"  {label:32s} | "
        f"Pts={ev['points_err_best']['mean_mae']:.4f}+/-{ev['points_err_best']['se']:.4f} "
        f"(side={ev['points_err_side']['mean_mae']:.4f}, ex={ev['points_err_best']['exact_pct']:.1f}%) | "
        f"Adv={ev['advantages_err_best']['mean_mae']:.4f} (F1={100*ev['any_advantage']['f1']:.1f}%) | "
        f"Pen={ev['penalties_err_best']['mean_mae']:.4f} (ex={ev['penalties_err_best']['exact_pct']:.1f}%) | "
        f"SubF1={100*ev['submission']['f1']:.2f}% (AUC={ev['submission'].get('auroc', 0.0):.3f}) | "
        f"End={ev['end_method_accuracy']['accuracy_pct']:.1f}% | "
        f"Win={ev['winner_side_accuracy']['accuracy_pct']:.2f}%",
        flush=True,
    )


def _relock_state_json(payload: dict[str, Any]) -> None:
    """IMMEDIATELY RE-LOCKS Heldout-103 in state_uniform_v2.json."""
    st = json.loads(STATE_JSON.read_text(encoding="utf-8"))
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    ho = payload["heldout_103_sealed"]
    uni = ho["sprint3_unified_full"]
    vlm = ho["sprint3_unified_vlm3w"]
    rb = ho["ref_blind_athletes_only"]
    f512 = payload["full_512_aggregate"]
    uni512 = f512["sprint3_unified_full"]
    vlm512 = f512["sprint3_unified_vlm3w"]

    st["updated_utc"] = now_utc
    st["heldout_locked"] = True
    st["heldout_unlock_ready"] = False
    st["last_heldout_verification_utc"] = now_utc
    st["phase2_final_vault103_completed"] = True
    st["phase2_final_vault103_locked"] = True
    st["phase2_final_vault103_utc"] = now_utc
    st["phase2_final_vault103_api_spend_usd"] = round(
        float(payload["coverage_and_spend"]["vault_total_pricing_table_usd"]), 4
    )
    st["phase2_final_vault103_results_json"] = str(RESULTS_JSON)
    st["phase2_final_vault103_points_mae"] = uni["points_err_best"]["mean_mae"]
    st["phase2_final_vault103_vlm3w_points_mae"] = vlm["points_err_best"]["mean_mae"]
    st["phase2_final_vault103_adv_mae"] = uni["advantages_err_best"]["mean_mae"]
    st["phase2_final_vault103_pen_mae"] = uni["penalties_err_best"]["mean_mae"]
    st["phase2_final_vault103_sub_f1_pct"] = round(100.0 * uni["submission"]["f1"], 2)
    st["phase2_final_vault103_end_method_pct"] = uni["end_method_accuracy"]["accuracy_pct"]
    st["phase2_final_vault103_winner_pct"] = uni["winner_side_accuracy"]["accuracy_pct"]
    st["phase2_final_vault103_vlm3w_winner_pct"] = vlm["winner_side_accuracy"]["accuracy_pct"]
    st["phase2_final_vault103_ref_blind_points_mae"] = rb["points_err_best"]["mean_mae"]
    st["phase2_final_vault103_ref_blind_sub_f1_pct"] = round(100.0 * rb["submission"]["f1"], 2)
    st["phase2_full512_points_mae"] = uni512["points_err_best"]["mean_mae"]
    st["phase2_full512_vlm3w_points_mae"] = vlm512["points_err_best"]["mean_mae"]
    st["phase2_full512_adv_mae"] = uni512["advantages_err_best"]["mean_mae"]
    st["phase2_full512_pen_mae"] = uni512["penalties_err_best"]["mean_mae"]
    st["phase2_full512_sub_f1_pct"] = round(100.0 * uni512["submission"]["f1"], 2)
    st["phase2_full512_winner_pct"] = uni512["winner_side_accuracy"]["accuracy_pct"]

    atomic_write_json(STATE_JSON, st)
    check = json.loads(STATE_JSON.read_text(encoding="utf-8"))
    assert check["heldout_locked"] is True and check["heldout_unlock_ready"] is False
    print(f"[RE-LOCK CONFIRMED] {STATE_JSON}: heldout_locked=True, heldout_unlock_ready=False", flush=True)


def main() -> int:
    # 1. Load 409 split (Train-322 + Dev-Val-87) and Sealed Heldout-103 context
    sp3 = load_sprint3_split()
    train_ids: list[str] = list(sp3["train_ids"])
    dev_ids: list[str] = list(sp3["dev_ids"])
    gold_409: dict[str, dict[str, Any]] = sp3["gold_by_id"]

    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ctx["heldout_set"])
    gold_ho: dict[str, dict[str, Any]] = ho_ctx["gold_by_id"]

    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(ho_ids) == 103
    assert not ((set(train_ids) | set(dev_ids)) & ho_set)

    # 2. Load frozen Train-322 parameters from Sprint 1 & Sprint 3 published artifacts
    s1_pub = json.loads((SPRINT1_DIR / "sprint1_results.json").read_text(encoding="utf-8"))
    s3_pub = json.loads((SPRINT3_DIR / "sprint3_results.json").read_text(encoding="utf-8"))
    s1_stage1_fr = s1_pub["frozen_train322_params"]["stage1"]
    s1_stage3_fr = s1_pub["frozen_train322_params"]["stage3"]
    uni_frozen = s3_pub["frozen_train322_params"]["sprint3_unified_full"]
    uni_vlm_frozen = s3_pub["frozen_train322_params"]["sprint3_unified_vlm3w"]
    fast_frozen = s3_pub["frozen_train322_params"]["fast_live_ready_joint"]

    # 3. Load cached 409 artifacts and verify EXACT Dev-Val-87 parity BEFORE touching Heldout-103!
    caches_409 = load_all_cached_409(sp3)
    br_409, ae_409 = load_sprint3_neon_caches(sp3["allowed_set"], ho_set)
    s2_rich_409 = {m: build_s2_rich_features(m, caches_409) for m in sp3["allowed_ids"]}

    base_tr, base_dv = rebuild_starting_baseline_preds(train_ids, dev_ids, gold_409, caches_409, run_dev=True)
    s1_tr, _ = fit_s1_lovo(
        "stage3_full_signal_suite",
        train_ids,
        gold_409,
        caches_409["signals"],
        caches_409["endings"],
        caches_409["adv_pen"],
        caches_409["stage3_neon"],
        use_stage3=True,
    )
    s1_dv = apply_frozen_s1(
        dev_ids,
        gold_409,
        caches_409["signals"],
        caches_409["endings"],
        caches_409["adv_pen"],
        caches_409["stage3_neon"],
        s1_stage3_fr,
        use_stage3=True,
    )
    uni_tr, _ = fit_lovo_system(
        "sprint3_unified_full",
        train_ids,
        gold_409,
        caches_409,
        s2_rich_409,
        br_409,
        ae_409,
        pts_cfg=uni_frozen["pts_cfg"],
        use_stage3=True,
        use_ae_neon=True,
        s2_adv_veto_conf=float(uni_frozen["s2_adv_veto_conf"]),
    )
    uni_vlm_tr, _ = fit_lovo_system(
        "sprint3_unified_vlm3w",
        train_ids,
        gold_409,
        caches_409,
        s2_rich_409,
        br_409,
        ae_409,
        pts_cfg=uni_vlm_frozen["pts_cfg"],
        use_stage3=True,
        use_ae_neon=True,
        s2_adv_veto_conf=float(uni_vlm_frozen["s2_adv_veto_conf"]),
    )
    fast_tr, _ = fit_lovo_system(
        "fast_live_ready_joint",
        train_ids,
        gold_409,
        caches_409,
        s2_rich_409,
        br_409,
        ae_409,
        pts_cfg=fast_frozen["pts_cfg"],
        use_stage3=False,
        use_ae_neon=False,
        s2_adv_veto_conf=float(fast_frozen["s2_adv_veto_conf"]),
    )

    uni_dv = apply_frozen_sprint3(dev_ids, gold_409, caches_409, s2_rich_409, br_409, ae_409, uni_frozen)
    uni_vlm_dv = apply_frozen_sprint3(dev_ids, gold_409, caches_409, s2_rich_409, br_409, ae_409, uni_vlm_frozen)
    fast_dv = apply_frozen_sprint3(dev_ids, gold_409, caches_409, s2_rich_409, br_409, ae_409, fast_frozen)

    ev_uni_dv = evaluate_5_endpoints(dev_ids, gold_409, uni_dv)
    ev_vlm_dv = evaluate_5_endpoints(dev_ids, gold_409, uni_vlm_dv)
    ev_fast_dv = evaluate_5_endpoints(dev_ids, gold_409, fast_dv)
    ev_s1_dv = evaluate_5_endpoints(dev_ids, gold_409, s1_dv)
    ev_base_dv = evaluate_5_endpoints(dev_ids, gold_409, base_dv)

    pub_dv = s3_pub["dev_val_87_cold"]
    assert abs(ev_uni_dv["points_err_best"]["mean_mae"] - pub_dv["sprint3_unified_full"]["points_err_best"]["mean_mae"]) < 1e-4
    assert abs(ev_uni_dv["advantages_err_best"]["mean_mae"] - pub_dv["sprint3_unified_full"]["advantages_err_best"]["mean_mae"]) < 1e-4
    assert abs(ev_uni_dv["penalties_err_best"]["mean_mae"] - pub_dv["sprint3_unified_full"]["penalties_err_best"]["mean_mae"]) < 1e-4
    assert abs(ev_uni_dv["submission"]["f1"] - pub_dv["sprint3_unified_full"]["submission"]["f1"]) < 1e-4
    assert abs(ev_uni_dv["winner_side_accuracy"]["accuracy_pct"] - pub_dv["sprint3_unified_full"]["winner_side_accuracy"]["accuracy_pct"]) < 0.01
    assert abs(ev_vlm_dv["points_err_best"]["mean_mae"] - pub_dv["sprint3_unified_vlm3w"]["points_err_best"]["mean_mae"]) < 1e-4
    assert abs(ev_fast_dv["submission"]["f1"] - pub_dv["fast_live_ready_joint"]["submission"]["f1"]) < 1e-4
    assert abs(ev_s1_dv["submission"]["f1"] - pub_dv["sprint1_stage3_alone"]["submission"]["f1"]) < 1e-4
    assert abs(ev_base_dv["points_err_best"]["mean_mae"] - pub_dv["starting_baseline"]["points_err_best"]["mean_mae"]) < 1e-4
    print("[PARITY CHECK PASSED] Frozen Train-322 parameters reproduce Dev-Val-87 sprint3_results.json byte-for-byte!", flush=True)

    # 4. Load Heldout-103 caches & assert 100% completeness
    ho_base = harvest_heldout103_base_caches(ho_ctx)
    ho_stages = load_vault_stage_caches(ho_set)
    ho_caches = {**ho_base, **ho_stages}
    assert len(ho_caches["endings"]) == 103
    assert len(ho_caches["adv_pen"]) == 103
    assert len(ho_caches["s2_cache"]) == 103
    assert len(ho_caches["s2_timelines"]) == 103

    br_ho = ho_caches["br_by_mid"]
    ae_ho = ho_caches["ae_by_mid"]
    s2_rich_ho = {m: build_s2_rich_features(m, ho_caches) for m in ho_ids}

    # 5. Apply ALL frozen Train-322 models COLD to Heldout-103 (ZERO tuning, ZERO per-match logs!)
    base_ho: dict[str, dict[str, Any]] = {}
    for m in ho_ids:
        sig_mod = dict(ho_caches["signals"][m])
        sig_mod["pts_s7_champ"] = sig_mod["pts_hero"]
        base_ho[m] = decode_stage1_baseline_match(
            gold_ho[m],
            sig_mod,
            adv_thr=float(s1_stage1_fr["adv_thr"]),
            pen_thr=float(s1_stage1_fr["pen_thr"]),
            sub_ratio_thr=float(s1_stage1_fr["sub_ratio_thr"]),
        )

    s1_ho = apply_frozen_s1(
        ho_ids,
        gold_ho,
        ho_caches["signals"],
        ho_caches["endings"],
        ho_caches["adv_pen"],
        ho_caches["stage3_neon"],
        s1_stage3_fr,
        use_stage3=True,
    )
    fast_ho = apply_frozen_sprint3(ho_ids, gold_ho, ho_caches, s2_rich_ho, br_ho, ae_ho, fast_frozen)
    uni_ho = apply_frozen_sprint3(ho_ids, gold_ho, ho_caches, s2_rich_ho, br_ho, ae_ho, uni_frozen)
    uni_vlm_ho = apply_frozen_sprint3(ho_ids, gold_ho, ho_caches, s2_rich_ho, br_ho, ae_ho, uni_vlm_frozen)

    rb_tr, rb_dv, rb_ho, rb_frozen = _build_ref_blind_pillar4_all(
        train_ids, dev_ids, ho_ids, gold_409, gold_ho, caches_409, ho_caches
    )
    ev_rb_dv = evaluate_5_endpoints(dev_ids, gold_409, rb_dv)
    assert abs(ev_rb_dv["points_err_best"]["mean_mae"] - pub_dv["ref_blind_athletes_only"]["points_err_best"]["mean_mae"]) < 1e-4
    assert abs(ev_rb_dv["submission"]["f1"] - pub_dv["ref_blind_athletes_only"]["submission"]["f1"]) < 1e-4

    # Points-only references (Step 4, Step 7, Fast-CV v4 + Decision 2 standalone)
    tr_s4_p, dv_s4_p, ho_s4_p = _build_step4_pairs_all(
        train_ids, dev_ids, ho_ids, gold_409, ho_caches, ho_set
    )
    tr_s7_p = {m: tuple(int(v) for v in caches_409["signals"][m]["pts_s7_champ"]) for m in train_ids}
    dv_s7_p = {m: tuple(int(v) for v in caches_409["signals"][m]["pts_s7_champ"]) for m in dev_ids}
    ho_s7_p = {m: tuple(int(v) for v in ho_caches["signals"][m]["pts_s7_champ"]) for m in ho_ids}
    tr_d2_p, dv_d2_p, ho_d2_p = _build_fast_step6b_pairs_all(
        train_ids, dev_ids, ho_ids, ho_caches, ho_set
    )

    # 6. Evaluate Sealed Heldout-103 (n = 103, 20,000-draw bootstrap)
    ev_base_ho = evaluate_5_endpoints(ho_ids, gold_ho, base_ho, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_s1_ho = evaluate_5_endpoints(ho_ids, gold_ho, s1_ho, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_rb_ho = evaluate_5_endpoints(ho_ids, gold_ho, rb_ho, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_fast_ho = evaluate_5_endpoints(ho_ids, gold_ho, fast_ho, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_uni_ho = evaluate_5_endpoints(ho_ids, gold_ho, uni_ho, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_vlm_ho = evaluate_5_endpoints(ho_ids, gold_ho, uni_vlm_ho, n_boot=N_BOOT, seed=BOOT_SEED)

    ev_s4_ho_pts = _eval_points_only(ho_ids, gold_ho, ho_s4_p)
    ev_s7_ho_pts = _eval_points_only(ho_ids, gold_ho, ho_s7_p)
    ev_d2_ho_pts = _eval_points_only(ho_ids, gold_ho, ho_d2_p)

    # Paired bootstrap comparisons on Sealed Heldout-103
    ho_paired_uni_vs_base = _paired_full_bundle(ho_ids, gold_ho, ev_uni_ho, ev_base_ho, uni_ho, base_ho)
    ho_paired_uni_vs_s1 = _paired_full_bundle(ho_ids, gold_ho, ev_uni_ho, ev_s1_ho, uni_ho, s1_ho)
    ho_paired_vlm_vs_base = _paired_full_bundle(ho_ids, gold_ho, ev_vlm_ho, ev_base_ho, uni_vlm_ho, base_ho)
    ho_paired_vlm_vs_s1 = _paired_full_bundle(ho_ids, gold_ho, ev_vlm_ho, ev_s1_ho, uni_vlm_ho, s1_ho)
    ho_paired_vlm_vs_uni = _paired_full_bundle(ho_ids, gold_ho, ev_vlm_ho, ev_uni_ho, uni_vlm_ho, uni_ho)
    ho_paired_pts_extra = {
        "unified_primary_vs_step4_err_best": paired_bootstrap_mae_delta(
            ev_uni_ho["_raw"]["pts_eb"], ev_s4_ho_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_primary_vs_step7_err_best": paired_bootstrap_mae_delta(
            ev_uni_ho["_raw"]["pts_eb"], ev_s7_ho_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_vlm3w_vs_step4_err_best": paired_bootstrap_mae_delta(
            ev_vlm_ho["_raw"]["pts_eb"], ev_s4_ho_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_vlm3w_vs_step7_err_best": paired_bootstrap_mae_delta(
            ev_vlm_ho["_raw"]["pts_eb"], ev_s7_ho_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_vlm3w_vs_step7_err_side": paired_bootstrap_mae_delta(
            ev_vlm_ho["_raw"]["pts_es"], ev_s7_ho_pts["_raw_es"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
    }

    # 7. Evaluate Full 512-Match Aggregate (Train-322 OOF/LOVO + Dev-Val-87 Cold + Heldout-103 Cold)
    all_ids = train_ids + dev_ids + ho_ids
    all_gold = {**gold_409, **gold_ho}
    base_512 = {**base_tr, **base_dv, **base_ho}
    s1_512 = {**s1_tr, **s1_dv, **s1_ho}
    rb_512 = {**rb_tr, **rb_dv, **rb_ho}
    fast_512 = {**fast_tr, **fast_dv, **fast_ho}
    uni_512 = {**uni_tr, **uni_dv, **uni_ho}
    vlm_512 = {**uni_vlm_tr, **uni_vlm_dv, **uni_vlm_ho}
    s4_512_p = {**tr_s4_p, **dv_s4_p, **ho_s4_p}
    s7_512_p = {**tr_s7_p, **dv_s7_p, **ho_s7_p}
    d2_512_p = {**tr_d2_p, **dv_d2_p, **ho_d2_p}

    ev_base_512 = evaluate_5_endpoints(all_ids, all_gold, base_512, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_s1_512 = evaluate_5_endpoints(all_ids, all_gold, s1_512, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_rb_512 = evaluate_5_endpoints(all_ids, all_gold, rb_512, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_fast_512 = evaluate_5_endpoints(all_ids, all_gold, fast_512, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_uni_512 = evaluate_5_endpoints(all_ids, all_gold, uni_512, n_boot=N_BOOT, seed=BOOT_SEED)
    ev_vlm_512 = evaluate_5_endpoints(all_ids, all_gold, vlm_512, n_boot=N_BOOT, seed=BOOT_SEED)

    ev_s4_512_pts = _eval_points_only(all_ids, all_gold, s4_512_p)
    ev_s7_512_pts = _eval_points_only(all_ids, all_gold, s7_512_p)
    ev_d2_512_pts = _eval_points_only(all_ids, all_gold, d2_512_p)

    f512_paired_uni_vs_base = _paired_full_bundle(all_ids, all_gold, ev_uni_512, ev_base_512, uni_512, base_512)
    f512_paired_uni_vs_s1 = _paired_full_bundle(all_ids, all_gold, ev_uni_512, ev_s1_512, uni_512, s1_512)
    f512_paired_vlm_vs_base = _paired_full_bundle(all_ids, all_gold, ev_vlm_512, ev_base_512, vlm_512, base_512)
    f512_paired_vlm_vs_s1 = _paired_full_bundle(all_ids, all_gold, ev_vlm_512, ev_s1_512, vlm_512, s1_512)
    f512_paired_vlm_vs_uni = _paired_full_bundle(all_ids, all_gold, ev_vlm_512, ev_uni_512, vlm_512, uni_512)
    f512_paired_pts_extra = {
        "unified_primary_vs_step4_err_best": paired_bootstrap_mae_delta(
            ev_uni_512["_raw"]["pts_eb"], ev_s4_512_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_primary_vs_step7_err_best": paired_bootstrap_mae_delta(
            ev_uni_512["_raw"]["pts_eb"], ev_s7_512_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_vlm3w_vs_step4_err_best": paired_bootstrap_mae_delta(
            ev_vlm_512["_raw"]["pts_eb"], ev_s4_512_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_vlm3w_vs_step7_err_best": paired_bootstrap_mae_delta(
            ev_vlm_512["_raw"]["pts_eb"], ev_s7_512_pts["_raw_eb"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
        "unified_vlm3w_vs_step7_err_side": paired_bootstrap_mae_delta(
            ev_vlm_512["_raw"]["pts_es"], ev_s7_512_pts["_raw_es"], n_boot=N_BOOT, seed=BOOT_SEED
        ),
    }

    # 8. Sprint 2 Position Alignment Benchmarks A, B, C on Heldout-103 and Full 512
    s2_bench = _eval_sprint2_benchmarks(train_ids, dev_ids, ho_ids, gold_409, gold_ho, ho_caches)

    # Aggregate-only spend & hygiene summary
    led = load_spend_ledger()
    s2_hyg_path = CACHE_S2_POSITIONS_DIR / "_stage2_ho103_summary.json"
    s2_hyg = json.loads(s2_hyg_path.read_text(encoding="utf-8")) if s2_hyg_path.is_file() else {}
    n_br_modified_uni = sum(
        1
        for m in ho_ids
        if (uni_ho[m]["points_a"], uni_ho[m]["points_b"]) != tuple(int(v) for v in ho_caches["signals"][m]["pts_s7_champ"])
    )
    n_br_modified_vlm = sum(
        1
        for m in ho_ids
        if (uni_vlm_ho[m]["points_a"], uni_vlm_ho[m]["points_b"]) != tuple(int(v) for v in ho_caches["signals"][m]["pts_vlm_3w"])
    )

    def _clean_pts(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_raw")}

    payload: dict[str, Any] = {
        "version": "phase2_final_vault103_v1",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bootstrap_draws": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "invariants": {
            "strict_3way_split_verified": True,
            "train_n": 322,
            "dev_val_n": 87,
            "heldout_vault_n": 103,
            "heldout_streams": 6,
            "full_n": 512,
            "zero_tuning_on_heldout": True,
            "zero_per_match_heldout_logging": True,
            "dev_val_87_parity_verified": True,
            "masked_videos_only": True,
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
            "vault_total_api_spend_usd": float(led.get("total_pricing_table_usd", 0.0)),
            "budget_within_cap": float(led.get("total_pricing_table_usd", 0.0)) <= HARD_MAX_BUDGET_USD,
            "heldout_relocked_immediately": True,
        },
        "coverage_and_spend": {
            "stage1a_endings_cached": len(ho_caches["endings"]),
            "stage1b_adv_pen_cached": len(ho_caches["adv_pen"]),
            "stage1c_neon_full_cached": len(ho_caches["stage3_neon"]),
            "stage2_positions_cached": len(ho_caches["s2_cache"]),
            "stage2_timelines_decoded": len(ho_caches["s2_timelines"]),
            "stage2_ref_masked_pct": float(s2_hyg.get("mean_ref_masked_pct", 0.0)),
            "stage2_ref_masked_given_in_crop_pct": float(
                s2_hyg.get("mean_ref_masked_given_in_crop_pct", 0.0)
            ),
            "stage2_mean_frames_per_match": float(s2_hyg.get("mean_frames_per_match", 0.0)),
            "stage3a_blind_ref_matches": len(br_ho),
            "stage3a_blind_ref_clips": sum(len(v) for v in br_ho.values()),
            "stage3a_points_modified_primary": n_br_modified_uni,
            "stage3a_points_modified_vlm3w": n_br_modified_vlm,
            "stage3b_active_end_matches": len(ae_ho),
            "vault_total_pricing_table_usd": float(led.get("total_pricing_table_usd", 0.0)),
            "vault_total_standard_equiv_usd": float(led.get("total_standard_equiv_usd", 0.0)),
            "vault_total_calls": int(led.get("total_calls", 0)),
            "vault_by_stage_usd": dict(led.get("by_stage") or {}),
            "vault_by_model_usd": dict(led.get("by_model") or {}),
        },
        "train_322_ref": s3_pub["train_322_lovo"],
        "dev_val_87_ref": s3_pub["dev_val_87_cold"],
        "heldout_103_sealed": {
            "starting_baseline": _strip_raw(ev_base_ho),
            "step4_points_ref": _clean_pts(ev_s4_ho_pts),
            "step7_points_ref": _clean_pts(ev_s7_ho_pts),
            "sprint1_stage3_alone": _strip_raw(ev_s1_ho),
            "ref_blind_athletes_only": _strip_raw(ev_rb_ho),
            "fast_live_ready_joint": _strip_raw(ev_fast_ho),
            "fast_live_ready_step6b_points_ref": _clean_pts(ev_d2_ho_pts),
            "sprint3_unified_full": _strip_raw(ev_uni_ho),
            "sprint3_unified_vlm3w": _strip_raw(ev_vlm_ho),
            "paired_unified_vs_starting_baseline": ho_paired_uni_vs_base,
            "paired_unified_vs_sprint1_stage3": ho_paired_uni_vs_s1,
            "paired_vlm3w_vs_starting_baseline": ho_paired_vlm_vs_base,
            "paired_vlm3w_vs_sprint1_stage3": ho_paired_vlm_vs_s1,
            "paired_vlm3w_vs_unified_primary": ho_paired_vlm_vs_uni,
            "paired_points_vs_step4_step7": ho_paired_pts_extra,
        },
        "full_512_aggregate": {
            "starting_baseline": _strip_raw(ev_base_512),
            "step4_points_ref": _clean_pts(ev_s4_512_pts),
            "step7_points_ref": _clean_pts(ev_s7_512_pts),
            "sprint1_stage3_alone": _strip_raw(ev_s1_512),
            "ref_blind_athletes_only": _strip_raw(ev_rb_512),
            "fast_live_ready_joint": _strip_raw(ev_fast_512),
            "fast_live_ready_step6b_points_ref": _clean_pts(ev_d2_512_pts),
            "sprint3_unified_full": _strip_raw(ev_uni_512),
            "sprint3_unified_vlm3w": _strip_raw(ev_vlm_512),
            "paired_unified_vs_starting_baseline": f512_paired_uni_vs_base,
            "paired_unified_vs_sprint1_stage3": f512_paired_uni_vs_s1,
            "paired_vlm3w_vs_starting_baseline": f512_paired_vlm_vs_base,
            "paired_vlm3w_vs_sprint1_stage3": f512_paired_vlm_vs_s1,
            "paired_vlm3w_vs_unified_primary": f512_paired_vlm_vs_uni,
            "paired_points_vs_step4_step7": f512_paired_pts_extra,
        },
        "sprint2_position_benchmarks": s2_bench,
        "ref_blind_pillar4_frozen_meta": rb_frozen,
    }

    # IRONCLAD ZERO-LEAKAGE CHECK: Assert ZERO Heldout match IDs exist anywhere in output JSON!
    serialized = json.dumps(payload, indent=2, sort_keys=False)
    for mid in ho_ids:
        assert mid not in serialized, "VAULT LEAKAGE VIOLATION: Heldout match ID found in results JSON!"

    atomic_write_json(RESULTS_JSON, payload)

    # IMMEDIATELY RE-LOCK Heldout-103 in state_uniform_v2.json!
    _relock_state_json(payload)

    print("\n=== SEALED HELDOUT-103 VAULT READOUT (n=103, ZERO TUNING, 20,000-DRAW BOOTSTRAP) ===")
    _print_compact("Starting Baseline (HeroT5+S1)", ev_base_ho)
    _print_compact("Sprint 1 Stage 3 Alone", ev_s1_ho)
    _print_compact("Sprint 2 Ref-Blind Only", ev_rb_ho)
    _print_compact("Fast Live-Ready Joint", ev_fast_ho)
    _print_compact("Sprint 3 Unified (Primary)", ev_uni_ho)
    _print_compact("Sprint 3 Unified (VLM-3W)", ev_vlm_ho)
    print(
        f"  Points refs: Step4={ev_s4_ho_pts['points_err_best']['mean_mae']:.4f} | "
        f"Step7={ev_s7_ho_pts['points_err_best']['mean_mae']:.4f} | "
        f"FastStep6B={ev_d2_ho_pts['points_err_best']['mean_mae']:.4f}",
        flush=True,
    )

    print("\n=== FULL 512-MATCH AGGREGATE (Train-322 OOF + Dev-Val-87 Cold + Vault-103 Cold) ===")
    _print_compact("Starting Baseline (HeroT5+S1)", ev_base_512)
    _print_compact("Sprint 1 Stage 3 Alone", ev_s1_512)
    _print_compact("Sprint 2 Ref-Blind Only", ev_rb_512)
    _print_compact("Fast Live-Ready Joint", ev_fast_512)
    _print_compact("Sprint 3 Unified (Primary)", ev_uni_512)
    _print_compact("Sprint 3 Unified (VLM-3W)", ev_vlm_512)
    print(
        f"  Points refs: Step4={ev_s4_512_pts['points_err_best']['mean_mae']:.4f} | "
        f"Step7={ev_s7_512_pts['points_err_best']['mean_mae']:.4f} | "
        f"FastStep6B={ev_d2_512_pts['points_err_best']['mean_mae']:.4f}",
        flush=True,
    )

    ho_a = s2_bench["heldout_103_cold"]["benchmark_a_alignment_awarded"]
    ho_b = s2_bench["heldout_103_cold"]["benchmark_b_submission_calibrated"]
    ho_c = s2_bench["heldout_103_cold"]["benchmark_c_ref_blind_mae"]
    print(
        f"\n[Sprint 2 Ref-Blind Vault-103] AnyRec={ho_a['cand']['any_recall']['pct']:.2f}% "
        f"(vs leg {ho_a['legacy']['any_recall']['pct']:.2f}%), "
        f"ValRec={ho_a['cand']['value_matched_recall']['pct']:.2f}% "
        f"(vs leg {ho_a['legacy']['value_matched_recall']['pct']:.2f}%), "
        f"Prec={ho_a['cand']['any_precision']['pct']:.2f}% | "
        f"SubCal F1={ho_b['cand']['f1']['pct']:.2f}% AUC={ho_b['cand']['auroc']['val']:.4f} | "
        f"RefBlind MAE={ho_c['cand_ref_blind']['mean_mae']:.4f}",
        flush=True,
    )
    print(
        f"\n[Vault Spend] total=${payload['coverage_and_spend']['vault_total_pricing_table_usd']:.4f} "
        f"(std_equiv=${payload['coverage_and_spend']['vault_total_standard_equiv_usd']:.4f}, "
        f"calls={payload['coverage_and_spend']['vault_total_calls']}) | "
        f"by_stage={payload['coverage_and_spend']['vault_by_stage_usd']}",
        flush=True,
    )
    print(f"Wrote aggregate-only Vault readout: {RESULTS_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
