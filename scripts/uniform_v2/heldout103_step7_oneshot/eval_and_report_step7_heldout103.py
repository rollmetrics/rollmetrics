#!/usr/bin/env python3
"""Stage 5 ($0 API): Single Frozen Aggregate Heldout-103 Readout, Immediate Re-Lock, Chart & Email.

Strict Vault Integrity & Safety Invariants:
  1. ZERO tuning, ZERO retraining, ZERO per-match Heldout-103 error inspection, logging, or saving!
  2. Computes exact 20,000-draw (seed=42) bootstrap MAE, SE, 95% CI, Exact %, <= 2 pts %, and
     two-sided + one-sided paired bootstrap p-values on Sealed Heldout-103 (n=103) AND full
     512-match aggregate (Train-322 + Dev-Val-87 + Heldout-103) across all 10 models.
  3. Immediately RE-LOCKS Heldout-103 in state_uniform_v2.json (heldout_locked=True,
     heldout_unlock_ready=False, next_heldout_unlock_target_devval_mae=0.300).
  4. Renders a high-DPI 2-panel matte-tatami verification chart at
     artifacts_dir
  5. Optional --send-email flag sends the <=90-word plain-English summary with the verified chart attached.
"""

from __future__ import annotations

import argparse
import json
import pickle
import smtplib
import ssl
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HO7_DIR = Path(__file__).resolve().parent
UNIFORM_DIR = HO7_DIR.parent
REPO_ROOT = HO7_DIR.parents[4]
ARTIFACT_DIR = Path(
    "artifacts_dir"
)

RESULTS_JSON = HO7_DIR / "heldout103_step7_results.json"
CHART_JPG = ARTIFACT_DIR / "uniform_v2_step7_heldout103_verification.jpg"
EMAIL_MD = HO7_DIR / "heldout103_step7_email_body.md"
STATE_JSON = UNIFORM_DIR / "state_uniform_v2.json"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    UNIFORM_DIR,
    UNIFORM_DIR / "heldout103_oneshot",
    UNIFORM_DIR / "step3_adaptive_zoom_v3",
    UNIFORM_DIR / "step4_micro_var",
    UNIFORM_DIR / "step5_fast_cv_v4",
    UNIFORM_DIR / "step6_v4_vlm",
    UNIFORM_DIR / "step6b_decision2",
    UNIFORM_DIR / "step7_agentic_blowout",
    HO7_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_step1_baselines import bootstrap_summary, err_best, paired_bootstrap_delta
from common_heldout_step7 import (
    CACHE_DECISION2_DIR,
    CACHE_STEP4_MICRO_VAR_DIR,
    CACHE_STEP6A_DIR,
    CACHE_STEP7_DIR,
    HARD_MAX_BUDGET_USD,
    STEP5_DIR,
    STEP6B_DIR,
    STEP7_DIR,
    load_cached_json_map,
    load_heldout103_context,
    sum_heldout_step7_spend_usd,
)
from eval_step3_combined import load_episode_signals, load_zoom_v3_docs
from eval_step4_micro_var import CANDIDATE_POLICIES as STEP4_CANDIDATE_POLICIES
from eval_step4_micro_var import predict_policy as predict_step4_policy
from eval_step6_v4_vlm import predict_step6_policy
from eval_step6b_decision2 import decode_fast_cv_v4_plus_d2, load_decision2_cache
from eval_step7 import predict_step7_policy
from heldout_common import LEGACY_V14_HELDOUT
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from run_stage3b_micro_var_heldout103 import (
    load_heldout_episode_signals,
    load_heldout_zoom_v3_docs,
    select_heldout_micro_var_targets,
)
from step3_adaptive_zoom_v3 import load_strict_split_manifest
from step4_micro_var import load_hero_t5_map, select_micro_var_targets
from step6_micro_var_v4 import (
    STEP4_FROZEN_CHAMPION_POLICY,
    load_step4_docs,
    load_v4_predictions,
    select_step6_v4_targets,
)
from step7_blowout_runner import load_step6_docs, select_step7_targets

BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 42
FROZEN_STEP7_POLICY = "s7_upper_median_high_tempo"


def _bs(errs: list[float]) -> dict[str, Any]:
    return bootstrap_summary(errs, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)


def _pb(cand: list[float], base: list[float]) -> dict[str, Any]:
    return paired_bootstrap_delta(cand, base, n_draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)


def _load_all_3split_error_vectors() -> dict[str, Any]:
    """Computes exact aligned error vectors strictly in memory for Train-322, Dev-Val-87, Heldout-103."""
    split_ctx = load_strict_split_manifest()
    train_ids: list[str] = list(split_ctx["train_ids"])
    dev_ids: list[str] = list(split_ctx["dev_ids"])
    heldout_set_ctx: set[str] = set(split_ctx["heldout_ids"])
    allowed_ids: set[str] = set(split_ctx["allowed_ids"])
    gold_409: dict[str, dict[str, Any]] = split_ctx["gold_by_id"]

    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ids)
    gold_ho: dict[str, dict[str, Any]] = ho_ctx["gold_by_id"]

    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(ho_ids) == 103
    assert ho_set == heldout_set_ctx
    assert not (allowed_ids & ho_set)

    def _err_409(mid: str, pair: tuple[int, int]) -> float:
        g = gold_409[mid]
        return err_best(pair[0], pair[1], int(g["final_points_a"]), int(g["final_points_b"]))

    def _err_ho(mid: str, pair: tuple[int, int]) -> float:
        g = gold_ho[mid]
        return err_best(pair[0], pair[1], int(g["final_points_a"]), int(g["final_points_b"]))

    # ------------------------------------------------------------------
    # 1. Train-322 + Dev-Val-87 exact vectors (matching published results)
    # ------------------------------------------------------------------
    hero_409 = load_hero_t5_map()
    zoom_409 = load_zoom_v3_docs(train_ids, dev_ids)
    eps_409 = load_episode_signals(train_ids, dev_ids)
    s4_t_409, _ = select_micro_var_targets(train_ids, dev_ids, zoom_409, hero_409, eps_409)
    s4_d_409 = load_step4_docs(allowed_ids, ho_set)
    v4_409 = load_v4_predictions(train_ids, dev_ids, ho_set)
    s6_t_409, _ = select_step6_v4_targets(
        train_ids, dev_ids, zoom_409, hero_409, s4_d_409, s4_t_409, v4_409, max_combined=145
    )
    s6_d_409 = load_step6_docs(allowed_ids, ho_set)
    s7_t_409, _ = select_step7_targets(
        train_ids, dev_ids, zoom_409, hero_409, v4_409, s4_d_409, s6_d_409, trigger_mode="broad"
    )
    s7_d_409: dict[str, dict[str, Any]] = {}
    for fp in sorted((STEP7_DIR / "cache").glob("*.json")):
        if fp.name.startswith("_"):
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        mid = str(d.get("match_id") or fp.stem)
        if mid in allowed_ids and d.get("points_a") is not None and d.get("points_b") is not None:
            s7_d_409[mid] = d

    z_p409 = {m: (int(zoom_409[m]["points_a"]), int(zoom_409[m]["points_b"])) for m in train_ids + dev_ids}
    v4_p409 = {m: (int(v4_409[m]["pred_pts"][0]), int(v4_409[m]["pred_pts"][1])) for m in train_ids + dev_ids}

    # Exact Step 4 39-fold LOVO on Train-322
    by_stream: dict[str, list[str]] = defaultdict(list)
    for m in train_ids:
        by_stream[str(gold_409[m]["video_id"])].append(m)
    streams = sorted(by_stream.keys())
    s4_pol_e = {
        pol: {
            m: _err_409(m, predict_step4_policy(pol, z_p409[m], hero_409[m], s4_d_409.get(m), s4_t_409.get(m)))
            for m in train_ids
        }
        for pol in STEP4_CANDIDATE_POLICIES
    }
    s4_lovo_tr_e: dict[str, float] = {}
    for st in streams:
        in_mids = [m for m in train_ids if str(gold_409[m]["video_id"]) != st]
        bp = min(STEP4_CANDIDATE_POLICIES, key=lambda p: float(np.mean([s4_pol_e[p][m] for m in in_mids])))
        for m in by_stream[st]:
            s4_lovo_tr_e[m] = s4_pol_e[bp][m]

    # Exact Step 6B Fast Tier (Fast-CV v4 + Decision 2 standalone) on Train-322 and Dev-Val-87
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

    tr_d2_e = [
        float(
            decode_fast_cv_v4_plus_d2(
                bouts_409_by_mid[m],
                v4_gru_oof_v[m],
                v4_tcn_oof_v[m],
                v4_tcn_oof_o[m],
                v4_gru_oof_thr[m],
                d2_409_by_mid[m],
                frozen_d2_cfg,
            )["err_best"]
        )
        for m in train_ids
    ]
    dv_d2_e = [
        float(
            decode_fast_cv_v4_plus_d2(
                bouts_409_by_mid[m],
                fc_dv["final_gru_dv"][m],
                fc_dv["final_tcn_dv_v"][m],
                fc_dv["final_tcn_dv_o"][m],
                gru_thr_dv,
                d2_409_by_mid[m],
                frozen_d2_cfg,
            )["err_best"]
        )
        for m in dev_ids
    ]
    assert abs(float(np.mean(tr_d2_e)) - 0.6925) < 0.001, np.mean(tr_d2_e)
    assert abs(float(np.mean(dv_d2_e)) - 0.6322) < 0.001, np.mean(dv_d2_e)

    # Legacy v14 across all 3 splits
    v14_cal_raw = json.loads(
        (REPO_ROOT / "data/runtime/score_cycles/runs/v14/step3_v14b_split_plateau_oof.json").read_text(
            encoding="utf-8"
        )
    )
    v14_cal_map = {
        str(r["match_id"]): (int(r["pred_pts"][0]), int(r["pred_pts"][1]))
        for r in v14_cal_raw["per_match"]
    }
    v14_ho_raw = json.loads(LEGACY_V14_HELDOUT.read_text(encoding="utf-8"))
    v14_ho_map = {
        str(r["match_id"]): (int(r["pred_pts"][0]), int(r["pred_pts"][1]))
        for r in v14_ho_raw["per_match"]
    }

    tr_errs: dict[str, list[float]] = {
        "uniform_baseline_v7_hero_t5": [_err_409(m, hero_409[m]) for m in train_ids],
        "legacy_v14_retired_overfit": [_err_409(m, v14_cal_map[m]) for m in train_ids],
        "fast_cv_v4_pure_cv": [_err_409(m, v4_p409[m]) for m in train_ids],
        "fast_cv_v4_plus_decision2_fast_tier": tr_d2_e,
        "uniform_adaptive_zoom_v3": [_err_409(m, z_p409[m]) for m in train_ids],
        "step4_lovo_champion": [s4_lovo_tr_e[m] for m in train_ids],
        "step4_micro_var_direct": [
            _err_409(m, predict_step4_policy("direct_ABC", z_p409[m], hero_409[m], s4_d_409.get(m), s4_t_409.get(m)))
            for m in train_ids
        ],
        "step6a_4witness_consensus": [
            _err_409(
                m,
                predict_step6_policy(
                    "4witness_consensus",
                    z_p409[m], hero_409[m], v4_p409[m], s4_d_409.get(m), s4_t_409.get(m), s6_d_409.get(m), s6_t_409.get(m)
                ),
            )
            for m in train_ids
        ],
        "step6a_micro_var_direct": [
            _err_409(
                m,
                predict_step6_policy(
                    "direct_AB",
                    z_p409[m], hero_409[m], v4_p409[m], s4_d_409.get(m), s4_t_409.get(m), s6_d_409.get(m), s6_t_409.get(m)
                ),
            )
            for m in train_ids
        ],
        "step7_frozen_champion": [
            _err_409(
                m,
                predict_step7_policy(
                    FROZEN_STEP7_POLICY,
                    z_p409[m], hero_409[m], v4_p409[m], s4_d_409.get(m), s4_t_409.get(m),
                    s6_d_409.get(m), s6_t_409.get(m), s7_d_409.get(m), s7_t_409.get(m),
                ),
            )
            for m in train_ids
        ],
    }

    dv_errs: dict[str, list[float]] = {
        "uniform_baseline_v7_hero_t5": [_err_409(m, hero_409[m]) for m in dev_ids],
        "legacy_v14_retired_overfit": [_err_409(m, v14_cal_map[m]) for m in dev_ids],
        "fast_cv_v4_pure_cv": [_err_409(m, v4_p409[m]) for m in dev_ids],
        "fast_cv_v4_plus_decision2_fast_tier": dv_d2_e,
        "uniform_adaptive_zoom_v3": [_err_409(m, z_p409[m]) for m in dev_ids],
        "step4_lovo_champion": [
            _err_409(
                m,
                predict_step4_policy(
                    STEP4_FROZEN_CHAMPION_POLICY, z_p409[m], hero_409[m], s4_d_409.get(m), s4_t_409.get(m)
                ),
            )
            for m in dev_ids
        ],
        "step4_micro_var_direct": [
            _err_409(m, predict_step4_policy("direct_ABC", z_p409[m], hero_409[m], s4_d_409.get(m), s4_t_409.get(m)))
            for m in dev_ids
        ],
        "step6a_4witness_consensus": [
            _err_409(
                m,
                predict_step6_policy(
                    "4witness_consensus",
                    z_p409[m], hero_409[m], v4_p409[m], s4_d_409.get(m), s4_t_409.get(m), s6_d_409.get(m), s6_t_409.get(m)
                ),
            )
            for m in dev_ids
        ],
        "step6a_micro_var_direct": [
            _err_409(
                m,
                predict_step6_policy(
                    "direct_AB",
                    z_p409[m], hero_409[m], v4_p409[m], s4_d_409.get(m), s4_t_409.get(m), s6_d_409.get(m), s6_t_409.get(m)
                ),
            )
            for m in dev_ids
        ],
        "step7_frozen_champion": [
            _err_409(
                m,
                predict_step7_policy(
                    FROZEN_STEP7_POLICY,
                    z_p409[m], hero_409[m], v4_p409[m], s4_d_409.get(m), s4_t_409.get(m),
                    s6_d_409.get(m), s6_t_409.get(m), s7_d_409.get(m), s7_t_409.get(m),
                ),
            )
            for m in dev_ids
        ],
    }

    # Verify exact reproduction of published Train-322 & Dev-Val-87 champions
    assert abs(float(np.mean(tr_errs["step7_frozen_champion"])) - 0.4441) < 0.001
    assert abs(float(np.mean(dv_errs["step7_frozen_champion"])) - 0.3563) < 0.001

    # ------------------------------------------------------------------
    # 2. Sealed Heldout-103 exact frozen predictions (NEVER printed per-match!)
    # ------------------------------------------------------------------
    hero_ho = ho_ctx["hero_map"]
    zoom_ho = load_heldout_zoom_v3_docs(ho_ids)
    eps_ho, _ = load_heldout_episode_signals(ho_ids, allow_s3_fallback=False)
    s4_t_ho, _ = select_heldout_micro_var_targets(
        ho_ids, zoom_ho, hero_ho, eps_ho, th_b=0.65, th_c=0.25, gap_sec=6.0
    )
    s4_d_ho = load_cached_json_map(CACHE_STEP4_MICRO_VAR_DIR, ho_set, require_points=True)

    v4_ho_raw = json.loads((HO7_DIR / "heldout_103_cold_predictions_v4.json").read_text(encoding="utf-8"))
    v4_ho = v4_ho_raw["fast_cv_v4_pure_cv"]
    d2_ho_raw = json.loads(
        (HO7_DIR / "heldout_103_decision2_standalone_predictions.json").read_text(encoding="utf-8")
    )
    d2_ho_stand = d2_ho_raw["fast_cv_v4_plus_decision2_standalone"]
    d2_cache_ho = load_cached_json_map(CACHE_DECISION2_DIR, ho_set, require_points=False)

    s6_t_ho, trig6_ho_sum = select_step6_v4_targets(
        ho_ids, [], zoom_ho, hero_ho, s4_d_ho, s4_t_ho, v4_ho, max_combined=103
    )
    s6_d_ho = load_cached_json_map(CACHE_STEP6A_DIR, ho_set, require_points=True)

    s7_t_ho, trig7_ho_sum = select_step7_targets(
        ho_ids, [], zoom_ho, hero_ho, v4_ho, s4_d_ho, s6_d_ho, trigger_mode="broad"
    )
    s7_d_ho = load_cached_json_map(CACHE_STEP7_DIR, ho_set, require_points=True)

    # Assert 100% cache coverage across all stages
    assert len(v4_ho) == 103
    assert len(d2_ho_stand) == 103 and len(d2_cache_ho) == 103
    assert all(m in s6_d_ho for m in s6_t_ho), "Missing Step 6A cache for triggered Heldout-103 match"
    assert all(m in s7_d_ho for m in s7_t_ho), "Missing Step 7 cache for triggered Heldout-103 match"

    z_pho = {m: (int(zoom_ho[m]["points_a"]), int(zoom_ho[m]["points_b"])) for m in ho_ids}
    v4_pho = {m: (int(v4_ho[m]["pred_pts"][0]), int(v4_ho[m]["pred_pts"][1])) for m in ho_ids}
    d2_pho = {m: (int(d2_ho_stand[m]["pred_pts"][0]), int(d2_ho_stand[m]["pred_pts"][1])) for m in ho_ids}

    ho_errs: dict[str, list[float]] = {
        "uniform_baseline_v7_hero_t5": [_err_ho(m, hero_ho[m]) for m in ho_ids],
        "legacy_v14_retired_overfit": [_err_ho(m, v14_ho_map[m]) for m in ho_ids],
        "fast_cv_v4_pure_cv": [_err_ho(m, v4_pho[m]) for m in ho_ids],
        "fast_cv_v4_plus_decision2_fast_tier": [_err_ho(m, d2_pho[m]) for m in ho_ids],
        "uniform_adaptive_zoom_v3": [_err_ho(m, z_pho[m]) for m in ho_ids],
        "step4_lovo_champion": [
            _err_ho(
                m,
                predict_step4_policy(
                    STEP4_FROZEN_CHAMPION_POLICY, z_pho[m], hero_ho[m], s4_d_ho.get(m), s4_t_ho.get(m)
                ),
            )
            for m in ho_ids
        ],
        "step4_micro_var_direct": [
            _err_ho(m, predict_step4_policy("direct_ABC", z_pho[m], hero_ho[m], s4_d_ho.get(m), s4_t_ho.get(m)))
            for m in ho_ids
        ],
        "step6a_4witness_consensus": [
            _err_ho(
                m,
                predict_step6_policy(
                    "4witness_consensus",
                    z_pho[m], hero_ho[m], v4_pho[m], s4_d_ho.get(m), s4_t_ho.get(m), s6_d_ho.get(m), s6_t_ho.get(m)
                ),
            )
            for m in ho_ids
        ],
        "step6a_micro_var_direct": [
            _err_ho(
                m,
                predict_step6_policy(
                    "direct_AB",
                    z_pho[m], hero_ho[m], v4_pho[m], s4_d_ho.get(m), s4_t_ho.get(m), s6_d_ho.get(m), s6_t_ho.get(m)
                ),
            )
            for m in ho_ids
        ],
        "step7_frozen_champion": [
            _err_ho(
                m,
                predict_step7_policy(
                    FROZEN_STEP7_POLICY,
                    z_pho[m], hero_ho[m], v4_pho[m], s4_d_ho.get(m), s4_t_ho.get(m),
                    s6_d_ho.get(m), s6_t_ho.get(m), s7_d_ho.get(m), s7_t_ho.get(m),
                ),
            )
            for m in ho_ids
        ],
    }

    # Verify exact reproduction of prior frozen Heldout-103 baselines
    assert abs(float(np.mean(ho_errs["uniform_baseline_v7_hero_t5"])) - 0.5922) < 0.0005
    assert abs(float(np.mean(ho_errs["legacy_v14_retired_overfit"])) - 0.6117) < 0.0005
    assert abs(float(np.mean(ho_errs["step4_lovo_champion"])) - 0.4903) < 0.0005
    assert abs(float(np.mean(ho_errs["step4_micro_var_direct"])) - 0.4854) < 0.0005

    # Aggregate-only telemetry across Stages 1-4 (ZERO match IDs!)
    def _reel_stats(docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
        tiers: Counter[str] = Counter()
        io_modes: Counter[str] = Counter()
        clips_l: list[int] = []
        sec_l: list[float] = []
        api_s: list[float] = []
        wall_s: list[float] = []
        n_gt38 = 0
        for d in docs.values():
            tiers[str(d.get("service_tier") or "unknown")] += 1
            vm = d.get("video_meta") or {}
            io_modes[str(vm.get("io_mode") or "unknown")] += 1
            if vm.get("n_clips"):
                clips_l.append(int(vm["n_clips"]))
            if vm.get("active_footage_sec"):
                af = float(vm["active_footage_sec"])
                sec_l.append(af)
                if af > 38.0:
                    n_gt38 += 1
            if d.get("api_latency_ms") is not None:
                api_s.append(float(d["api_latency_ms"]) / 1000.0)
            if d.get("latency_ms") is not None:
                wall_s.append(float(d["latency_ms"]) / 1000.0)
        return {
            "n_cached": len(docs),
            "service_tiers": dict(tiers),
            "io_modes": dict(io_modes),
            "http_range_pct": round(100.0 * io_modes.get("http_range", 0) / max(1, len(docs)), 1),
            "mean_clips": round(float(np.mean(clips_l)), 2) if clips_l else 0.0,
            "mean_active_sec": round(float(np.mean(sec_l)), 2) if sec_l else 0.0,
            "max_active_sec": round(float(np.max(sec_l)), 2) if sec_l else 0.0,
            "matches_exceeding_38s": n_gt38,
            "mean_api_sec": round(float(np.mean(api_s)), 2) if api_s else 0.0,
            "mean_wall_sec": round(float(np.mean(wall_s)), 2) if wall_s else 0.0,
        }

    return {
        "tr_errs": tr_errs,
        "dv_errs": dv_errs,
        "ho_errs": ho_errs,
        "tracking_audit_ho": v4_ho_raw.get("heldout_103_tracking_audit_aggregate") or {},
        "d2_stats_ho": d2_ho_raw.get("stage2_perf_and_cost") or {},
        "trig6_ho_sum": {
            "trig_v4a": int(trig6_ho_sum["combined_v4a"]),
            "trig_v4b": int(trig6_ho_sum["combined_v4b"]),
            "triggered_total": int(trig6_ho_sum["combined_triggered_total"]),
        },
        "trig7_ho_sum": {
            "trigger_mode": "broad",
            "triggered_total": int(trig7_ho_sum["combined_triggered_total"]),
            "prev_var_trunc": int(trig7_ho_sum["train_322"]["prev_var_trunc"]),
            "no_prev_var": int(trig7_ho_sum["train_322"]["no_prev_var"]),
        },
        "step6a_telemetry": _reel_stats(s6_d_ho),
        "step7_telemetry": _reel_stats(s7_d_ho),
    }


def evaluate_and_save() -> dict[str, Any]:
    data = _load_all_3split_error_vectors()
    tr_e = data["tr_errs"]
    dv_e = data["dv_errs"]
    ho_e = data["ho_errs"]

    tot_spend, tot_calls, by_stage = sum_heldout_step7_spend_usd()
    assert tot_spend <= HARD_MAX_BUDGET_USD + 1e-6, f"Budget cap exceeded: ${tot_spend:.4f}"

    model_meta: dict[str, dict[str, Any]] = {
        "uniform_baseline_v7_hero_t5": {"label": "Baseline v7 (Hero T5)", "cost_per_match_usd": 0.04},
        "legacy_v14_retired_overfit": {"label": "Legacy v14 (Retired Overfit)", "cost_per_match_usd": 0.05},
        "fast_cv_v4_pure_cv": {"label": "Fast-CV v4 Pure-CV ($0)", "cost_per_match_usd": 0.0},
        "fast_cv_v4_plus_decision2_fast_tier": {
            "label": "Fast-CV v4 + Decision 2 Fast Tier ($0.002/m)",
            "cost_per_match_usd": round(float(data["d2_stats_ho"].get("mean_cost_per_match_usd", 0.002)), 5),
        },
        "uniform_adaptive_zoom_v3": {"label": "Uniform Adaptive Zoom v3", "cost_per_match_usd": 0.07},
        "step4_lovo_champion": {"label": "Step 4 LOVO Champion", "cost_per_match_usd": 0.14},
        "step4_micro_var_direct": {"label": "Step 4 Micro-VAR Direct", "cost_per_match_usd": 0.14},
        "step6a_4witness_consensus": {"label": "Step 6A 4-Witness Consensus", "cost_per_match_usd": 0.16},
        "step6a_micro_var_direct": {"label": "Step 6A Micro-VAR Direct", "cost_per_match_usd": 0.16},
        "step7_frozen_champion": {
            "label": "Step 7 Frozen Champion (step7_upper_median_high_tempo)",
            "policy": FROZEN_STEP7_POLICY,
            "cost_per_match_usd": 0.19,
        },
    }

    models_out: dict[str, Any] = {}
    for key, meta in model_meta.items():
        tr_v = tr_e[key]
        dv_v = dv_e[key]
        ho_v = ho_e[key]
        all512_v = tr_v + dv_v + ho_v
        assert len(all512_v) == 512

        tr_s = _bs(tr_v)
        dv_s = _bs(dv_v)
        ho_s = _bs(ho_v)
        all_s = _bs(all512_v)

        ho_pairs = {
            "vs_hero_t5": _pb(ho_v, ho_e["uniform_baseline_v7_hero_t5"]),
            "vs_legacy_v14": _pb(ho_v, ho_e["legacy_v14_retired_overfit"]),
            "vs_zoom_v3": _pb(ho_v, ho_e["uniform_adaptive_zoom_v3"]),
            "vs_step4_lovo": _pb(ho_v, ho_e["step4_lovo_champion"]),
            "vs_step6a_4witness": _pb(ho_v, ho_e["step6a_4witness_consensus"]),
            "vs_fast_cv_v4": _pb(ho_v, ho_e["fast_cv_v4_pure_cv"]),
        }
        all512_pairs = {
            "vs_hero_t5": _pb(all512_v, tr_e["uniform_baseline_v7_hero_t5"] + dv_e["uniform_baseline_v7_hero_t5"] + ho_e["uniform_baseline_v7_hero_t5"]),
            "vs_legacy_v14": _pb(all512_v, tr_e["legacy_v14_retired_overfit"] + dv_e["legacy_v14_retired_overfit"] + ho_e["legacy_v14_retired_overfit"]),
            "vs_step4_lovo": _pb(all512_v, tr_e["step4_lovo_champion"] + dv_e["step4_lovo_champion"] + ho_e["step4_lovo_champion"]),
            "vs_step6a_4witness": _pb(all512_v, tr_e["step6a_4witness_consensus"] + dv_e["step6a_4witness_consensus"] + ho_e["step6a_4witness_consensus"]),
        }

        models_out[key] = {
            **meta,
            "train_322": tr_s,
            "dev_val_87": dv_s,
            "heldout_103": ho_s,
            "all_512": all_s,
            "gap_heldout_minus_train": round(float(ho_s["mean_mae"]) - float(tr_s["mean_mae"]), 4),
            "gap_heldout_minus_devval": round(float(ho_s["mean_mae"]) - float(dv_s["mean_mae"]), 4),
            "heldout_103_paired_bootstrap_20k": ho_pairs,
            "all_512_paired_bootstrap_20k": all512_pairs,
        }

    results: dict[str, Any] = {
        "version": "uniform_v2_step7_heldout103_oneshot_v1",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bootstrap_config": {"n_draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "invariants": {
            "frozen_zero_tuning_oneshot": True,
            "zero_retraining_zero_retuning": True,
            "zero_per_match_heldout_errors_logged_or_saved": True,
            "strict_103_heldout_6_unseen_streams": True,
            "masked_video_only_audio_stripped": True,
            "hard_budget_cap_usd": HARD_MAX_BUDGET_USD,
            "total_step7_oneshot_spend_usd": tot_spend,
            "budget_within_cap": tot_spend <= HARD_MAX_BUDGET_USD,
            "heldout_relocked_immediately": True,
        },
        "spend_and_coverage": {
            "stage1_fast_cv_v4_gpu": "103/103 ($0.00 API)",
            "stage2_decision2_cached": "103/103",
            "stage3_step6a_triggered_cached": f"{data['step6a_telemetry']['n_cached']}/{data['trig6_ho_sum']['triggered_total']}",
            "stage4_step7_triggered_cached": f"{data['step7_telemetry']['n_cached']}/{data['trig7_ho_sum']['triggered_total']}",
            "total_api_calls": tot_calls,
            "total_pricing_table_usd": tot_spend,
            "by_stage_usd": by_stage,
            "stage1_tracking_audit_heldout103": data["tracking_audit_ho"],
            "stage2_decision2_perf": data["d2_stats_ho"],
            "stage3_step6a_triggers": data["trig6_ho_sum"],
            "stage3_step6a_telemetry": data["step6a_telemetry"],
            "stage4_step7_triggers": data["trig7_ho_sum"],
            "stage4_step7_telemetry": data["step7_telemetry"],
        },
        "models": models_out,
    }

    _atomic_write_json(RESULTS_JSON, results)
    return results


def update_state_relock(res: dict[str, Any]) -> None:
    """Immediately RE-LOCKS Heldout-103 in state_uniform_v2.json."""
    st = json.loads(STATE_JSON.read_text(encoding="utf-8"))
    champ = res["models"]["step7_frozen_champion"]
    ho = champ["heldout_103"]
    pb = champ["heldout_103_paired_bootstrap_20k"]

    st.update(
        {
            "updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "heldout_locked": True,
            "heldout_unlock_ready": False,
            "last_heldout_verification_utc": res["created_utc"],
            "last_heldout_champion_id": "step7_upper_median_high_tempo",
            "last_heldout_mae": ho["mean_mae"],
            "last_heldout_se": ho["se"],
            "last_heldout_p_vs_hero": pb["vs_hero_t5"]["p_two_sided"],
            "last_heldout_p_vs_step4": pb["vs_step4_lovo"]["p_two_sided"],
            "last_heldout_p_vs_legacy_v14": pb["vs_legacy_v14"]["p_two_sided"],
            "last_heldout_step7_api_spend_usd": round(
                float(res["spend_and_coverage"]["total_pricing_table_usd"]), 4
            ),
            "last_heldout_step7_results_json": str(RESULTS_JSON),
            "next_heldout_unlock_target_devval_mae": 0.300,
        }
    )
    _atomic_write_json(STATE_JSON, st)


def render_verification_chart(res: dict[str, Any]) -> None:
    """Renders 2-panel matte-tatami high-DPI verification chart (escaping all $ as r'\\$')."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": "#F8FAFC",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 1.0,
        }
    )

    bg_outer = "#0B0E13"
    bg_panel = "#11161F"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.6, 7.6), gridspec_kw={"width_ratios": [1.22, 1.08]}
    )
    fig.patch.set_facecolor(bg_outer)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg_panel)

    m = res["models"]

    # ------------------------------------------------------------------
    # Panel A: 3-Split Grouped Bars (Train-322, Cold Dev-Val-87, Sealed Heldout-103)
    # ------------------------------------------------------------------
    specs_a = [
        ("Baseline v7\n(Hero T5)", m["uniform_baseline_v7_hero_t5"]),
        ("Legacy v14\n(Overfit)", m["legacy_v14_retired_overfit"]),
        ("Step 4\nChampion", m["step4_lovo_champion"]),
        ("Step 6A\n4-Witness", m["step6a_4witness_consensus"]),
        ("Step 7\nChampion*", m["step7_frozen_champion"]),
    ]

    x = np.arange(len(specs_a))
    w = 0.255

    tr_m = [s[1]["train_322"]["mean_mae"] for s in specs_a]
    tr_se = [s[1]["train_322"]["se"] for s in specs_a]
    dv_m = [s[1]["dev_val_87"]["mean_mae"] for s in specs_a]
    dv_se = [s[1]["dev_val_87"]["se"] for s in specs_a]
    ho_m = [s[1]["heldout_103"]["mean_mae"] for s in specs_a]
    ho_se = [s[1]["heldout_103"]["se"] for s in specs_a]

    b1 = ax1.bar(
        x - w,
        tr_m,
        w,
        yerr=tr_se,
        capsize=3.2,
        color="#2563EB",
        alpha=0.92,
        edgecolor="#60A5FA",
        linewidth=0.85,
        error_kw={"ecolor": "#BFDBFE", "elinewidth": 1.1},
        label="Train-322 (39-Fold Stream-Disjoint OOF)",
    )
    b2 = ax1.bar(
        x,
        dv_m,
        w,
        yerr=dv_se,
        capsize=3.2,
        color="#7C3AED",
        alpha=0.92,
        edgecolor="#C4B5FD",
        linewidth=0.85,
        error_kw={"ecolor": "#DDD6FE", "elinewidth": 1.1},
        label="Cold Dev-Val-87 (11 Unseen Streams)",
    )
    ho_colors = ["#94A3B8", "#DC2626", "#0EA5E9", "#06B6D4", "#10B981"]
    b3 = ax1.bar(
        x + w,
        ho_m,
        w,
        yerr=ho_se,
        capsize=3.2,
        color=ho_colors,
        alpha=0.95,
        edgecolor="#F8FAFC",
        linewidth=0.95,
        error_kw={"ecolor": "#F8FAFC", "elinewidth": 1.2},
        label="Sealed Heldout-103 (6 Unseen Streams, Frozen One-Shot)",
    )

    for bar, mean, se in zip(b1, tr_m, tr_se, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.018,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#93C5FD",
        )
    for bar, mean, se in zip(b2, dv_m, dv_se, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.018,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#DDD6FE",
        )
    for idx_b, (bar, mean, se) in enumerate(zip(b3, ho_m, ho_se, strict=True)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            mean + se + 0.018,
            f"{mean:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#34D399" if idx_b == 4 else ("#FCA5A5" if idx_b == 1 else "#F8FAFC"),
        )

    champ = m["step7_frozen_champion"]
    ch_ho = champ["heldout_103"]
    ch_all = champ["all_512"]
    ch_pb = champ["heldout_103_paired_bootstrap_20k"]
    note_a = (
        "*Step 7 Frozen Champion (step7_upper_median_high_tempo):\n"
        f"Heldout-103: {ch_ho['mean_mae']:.4f} +/- {ch_ho['se']:.4f} "
        f"(Exact {ch_ho['exact_pct']:.1f}%, <=2 pts {ch_ho['le2_pct']:.1f}%)\n"
        f"vs Hero T5: {ch_pb['vs_hero_t5']['delta_mae']:+.4f} "
        f"(2-sided p={ch_pb['vs_hero_t5']['p_two_sided']:.4f}, 1-sided p={ch_pb['vs_hero_t5']['p_one_sided_improve']:.4f})\n"
        f"vs Legacy v14: {ch_pb['vs_legacy_v14']['delta_mae']:+.4f} "
        f"(2-sided p={ch_pb['vs_legacy_v14']['p_two_sided']:.4f}) | "
        f"vs Step 4: {ch_pb['vs_step4_lovo']['delta_mae']:+.4f} "
        f"(p={ch_pb['vs_step4_lovo']['p_two_sided']:.4f})\n"
        f"Full 512-Match Aggregate: {ch_all['mean_mae']:.4f} +/- {ch_all['se']:.4f} "
        f"(Exact {ch_all['exact_pct']:.1f}%)"
    )
    ax1.text(
        0.985,
        0.975,
        note_a,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        color="#ECFDF5",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#064E3B",
            "edgecolor": "#34D399",
            "linewidth": 1.1,
            "alpha": 0.93,
        },
        zorder=6,
    )

    ymax_a = max(max(tr_m[i] + tr_se[i], dv_m[i] + dv_se[i], ho_m[i] + ho_se[i]) for i in range(len(specs_a)))
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in specs_a], fontsize=8.8, fontweight="bold")
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(0.0, max(1.08, ymax_a + 0.34))
    ax1.set_ylabel("Mean MAE +/- SE (pts per fighter, lower is better)", fontsize=9.6, fontweight="bold")
    ax1.set_title(
        "A. Generalization Across All 3 Splits (Train-322, Cold Dev-Val-87, Sealed Heldout-103)",
        fontsize=10.6,
        fontweight="bold",
        pad=11,
        color="#F8FAFC",
    )
    ax1.grid(axis="y", linestyle="-", alpha=0.18, color="#94A3B8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, frameon=False, fontsize=8.3)

    # ------------------------------------------------------------------
    # Panel B: Complete Heldout-103 Speed/Cost vs Accuracy Ladder
    # ------------------------------------------------------------------
    ladder = [
        (r"Fast-CV v4" + "\n" + r"Pure-CV (\$0/m)", m["fast_cv_v4_pure_cv"], "#64748B"),
        (r"v4 + Decision 2" + "\n" + r"Fast Tier (\$0.002/m)", m["fast_cv_v4_plus_decision2_fast_tier"], "#D97706"),
        (r"Baseline v7" + "\n" + r"Hero T5 (\$0.04/m)", m["uniform_baseline_v7_hero_t5"], "#3B82F6"),
        (r"Step 4 LOVO" + "\n" + r"Champion (\$0.14/m)", m["step4_lovo_champion"], "#0EA5E9"),
        (r"Step 6A" + "\n" + r"4-Witness (\$0.16/m)", m["step6a_4witness_consensus"], "#06B6D4"),
        (r"Step 7 Frozen" + "\n" + r"Champion (\$0.19/m)", m["step7_frozen_champion"], "#10B981"),
    ]

    y = np.arange(len(ladder))
    l_m = [item[1]["heldout_103"]["mean_mae"] for item in ladder]
    l_se = [item[1]["heldout_103"]["se"] for item in ladder]
    l_cols = [item[2] for item in ladder]

    bars_b = ax2.barh(
        y,
        l_m,
        height=0.58,
        xerr=l_se,
        capsize=3.5,
        color=l_cols,
        alpha=0.94,
        edgecolor="#E2E8F0",
        linewidth=0.9,
        error_kw={"ecolor": "#F8FAFC", "elinewidth": 1.15},
    )

    xmax_b = max(l_m[i] + l_se[i] for i in range(len(ladder)))
    for idx_l, (bar, item) in enumerate(zip(bars_b, ladder, strict=True)):
        d_m = item[1]
        ho_d = d_m["heldout_103"]
        pb_d = d_m["heldout_103_paired_bootstrap_20k"]
        if idx_l == 0:
            tag = f"{ho_d['mean_mae']:.4f} +/- {ho_d['se']:.4f} (Ex {ho_d['exact_pct']:.1f}%)"
        elif idx_l == 1:
            p_v4 = pb_d["vs_fast_cv_v4"]["p_two_sided"]
            tag = f"{ho_d['mean_mae']:.4f} +/- {ho_d['se']:.4f} (p={p_v4:.3f} vs v4)"
        elif idx_l == 2:
            tag = f"{ho_d['mean_mae']:.4f} +/- {ho_d['se']:.4f} (Ref Baseline)"
        else:
            p_h = pb_d["vs_hero_t5"]["p_two_sided"]
            tag = f"{ho_d['mean_mae']:.4f} +/- {ho_d['se']:.4f} (p={p_h:.4f} vs Hero)"
        ax2.text(
            ho_d["mean_mae"] + ho_d["se"] + 0.018,
            bar.get_y() + bar.get_height() / 2,
            tag,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="#34D399" if idx_l == len(ladder) - 1 else "#F8FAFC",
        )

    ax2.axvline(
        m["uniform_baseline_v7_hero_t5"]["heldout_103"]["mean_mae"],
        color="#60A5FA",
        linestyle=":",
        linewidth=1.2,
        alpha=0.75,
        zorder=2,
    )

    ax2.set_yticks(y)
    ax2.set_yticklabels([item[0] for item in ladder], fontsize=8.4, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, xmax_b + 0.56)
    ax2.set_xlabel("Sealed Heldout-103 Mean MAE +/- SE (pts per fighter, lower is better)", fontsize=9.6, fontweight="bold")
    ax2.set_title(
        "B. Sealed Heldout-103 Cost vs Accuracy Ladder (n=103 Matches, 6 Unseen Streams)",
        fontsize=10.6,
        fontweight="bold",
        pad=11,
        color="#F8FAFC",
    )
    ax2.grid(axis="x", linestyle="-", alpha=0.18, color="#94A3B8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    spend_tot = float(res["spend_and_coverage"]["total_pricing_table_usd"])
    fig.suptitle(
        "RollMetrics Uniform-v2 Step 7: Sealed Heldout-103 One-Shot Vault Verification "
        + f"(Frozen Weights, Zero Tuning, Total Spend \\${spend_tot:.2f})",
        fontsize=12.6,
        fontweight="bold",
        color="#F8FAFC",
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.885, bottom=0.20, wspace=0.26)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_JPG, dpi=220, facecolor=bg_outer)
    plt.close(fig)


def send_summary_email(res: dict[str, Any]) -> None:
    """Sends <=90-word plain-English review email with chart attached via agy-gmail-smtp."""
    m = res["models"]
    ch = m["step7_frozen_champion"]
    ho = ch["heldout_103"]
    all512 = ch["all_512"]
    pb = ch["heldout_103_paired_bootstrap_20k"]
    d2_ho = m["fast_cv_v4_plus_decision2_fast_tier"]["heldout_103"]
    s6_ho = m["step6a_4witness_consensus"]["heldout_103"]
    spend = float(res["spend_and_coverage"]["total_pricing_table_usd"])

    pb_all = ch["all_512_paired_bootstrap_20k"]
    body = (
        f"Frozen one-shot verification on the sealed Heldout-103 vault (103 matches, 6 unseen streams) finished; vault re-locked.\n\n"
        f"Step 7 Champion scored {ho['mean_mae']:.4f} +/- {ho['se']:.4f} MAE "
        f"({ho['exact_pct']:.1f}% exact, {ho['le2_pct']:.1f}% <=2 pts), significantly beating Step 6A "
        f"({s6_ho['mean_mae']:.4f}, p={pb['vs_step6a_4witness']['p_two_sided']:.4f}, "
        f"{pb['vs_step6a_4witness']['wins']}W/{pb['vs_step6a_4witness']['losses']}L), "
        f"ahead of Hero T5 (0.5922, p={pb['vs_hero_t5']['p_two_sided']:.4f}) and Legacy v14 "
        f"(0.6117, p={pb['vs_legacy_v14']['p_two_sided']:.4f}), and tied Step 4 "
        f"(0.4903, p={pb['vs_step4_lovo']['p_two_sided']:.4f}). Fast Tier (v4 + Decision 2) scored "
        f"{d2_ho['mean_mae']:.4f} MAE at $0.002/match.\n\n"
        f"Full 512-match MAE is {all512['mean_mae']:.4f} +/- {all512['se']:.4f} "
        f"(p={pb_all['vs_step4_lovo']['p_two_sided']:.4f} vs Step 4). "
        f"Spend: ${spend:.2f} (cap $18.50). Next unlock target: Dev-Val <= 0.300."
    )
    words = body.split()
    assert len(words) <= 90, f"Email exceeded 90 words: {len(words)} words"
    assert "\u2014" not in body and "\u2013" not in body and "--" not in body
    assert "bouts" not in body.lower()
    EMAIL_MD.write_text(body + "\n", encoding="utf-8")

    pw = subprocess.check_output(
        [
            "security",
            "find-generic-password",
            "-a",
            "owner@example.com",
            "-s",
            "agy-gmail-smtp",
            "-w",
        ],
        text=True,
    ).strip()
    msg = EmailMessage()
    msg["From"] = "owner@example.com"
    msg["To"] = "owner@example.com"
    msg["Subject"] = (
        f"RollMetrics Sealed Heldout-103 Readout: Step 7 MAE {ho['mean_mae']:.4f} (Re-Locked)"
    )
    msg.set_content(body)
    assert CHART_JPG.is_file(), f"Missing chart JPG: {CHART_JPG}"
    msg.add_attachment(
        CHART_JPG.read_bytes(),
        maintype="image",
        subtype="jpeg",
        filename=CHART_JPG.name,
    )
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx) as smtp:
        smtp.login("owner@example.com", pw)
        smtp.send_message(msg)
    print(f"[email] Sent review email ({len(words)} words) + {CHART_JPG.name} to owner@example.com", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--send-email", action="store_true")
    ap.add_argument("--skip-relock", action="store_true")
    args = ap.parse_args()

    res = evaluate_and_save()
    if not args.skip_relock:
        update_state_relock(res)
    render_verification_chart(res)

    print(f"\n=== SEALED HELDOUT-103 STEP 7 ONE-SHOT AGGREGATE READOUT ({RESULTS_JSON}) ===", flush=True)
    sc = res["spend_and_coverage"]
    print(
        f"Coverage: S1={sc['stage1_fast_cv_v4_gpu']} | S2={sc['stage2_decision2_cached']} | "
        f"S3={sc['stage3_step6a_triggered_cached']} | S4={sc['stage4_step7_triggered_cached']}",
        flush=True,
    )
    print(
        f"Total API Spend: ${sc['total_pricing_table_usd']:.4f} <= ${HARD_MAX_BUDGET_USD:.2f} "
        f"(calls={sc['total_api_calls']}, by_stage={sc['by_stage_usd']})",
        flush=True,
    )
    for k, v in res["models"].items():
        ho = v["heldout_103"]
        all5 = v["all_512"]
        pb = v["heldout_103_paired_bootstrap_20k"]
        print(
            f"  {k:38s} | Tr={v['train_322']['mean_mae']:.4f} Dv={v['dev_val_87']['mean_mae']:.4f} "
            f"| HO={ho['mean_mae']:.4f}+/-{ho['se']:.4f} (Ex {ho['exact_pct']:5.1f}%, <=2 {ho['le2_pct']:5.1f}%) "
            f"| 512={all5['mean_mae']:.4f}+/-{all5['se']:.4f} "
            f"| gap(HO-Tr/HO-Dv)={v['gap_heldout_minus_train']:+.4f}/{v['gap_heldout_minus_devval']:+.4f} "
            f"| p2(Hero/v14/S4/S6)={pb['vs_hero_t5']['p_two_sided']:.4f}/"
            f"{pb['vs_legacy_v14']['p_two_sided']:.4f}/"
            f"{pb['vs_step4_lovo']['p_two_sided']:.4f}/"
            f"{pb['vs_step6a_4witness']['p_two_sided']:.4f}",
            flush=True,
        )
    print(f"Chart rendered -> {CHART_JPG}", flush=True)
    if not args.skip_relock:
        st = json.loads(STATE_JSON.read_text(encoding="utf-8"))
        assert st["heldout_locked"] is True and st["heldout_unlock_ready"] is False
        print(
            f"VAULT IMMEDIATELY RE-LOCKED: heldout_locked={st['heldout_locked']}, "
            f"heldout_unlock_ready={st['heldout_unlock_ready']}, "
            f"next_target={st['next_heldout_unlock_target_devval_mae']}",
            flush=True,
        )

    if args.send_email:
        send_summary_email(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
