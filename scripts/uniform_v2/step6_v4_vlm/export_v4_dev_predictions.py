#!/usr/bin/env python3
"""Export frozen Train-322 Fast-CV v4 cold predictions for Dev-Val-87 (zero retuning).

Hard Invariants:
  1. Uses split_manifest_v2.json strictly (Train-322 = 39 streams, Dev-Val-87 = 11 unseen streams,
     Heldout-103 LOCKED). Asserts 0 Heldout-103 overlap and 0 stream overlap.
  2. Re-runs the exact frozen Train-322 BiGRU-TCN + TCN fit from step5_fast_cv_v4/eval_fast_cv_v4.py
     with frozen w_gru=1.0, hij_pen=0.0 from step5_results.json (ZERO re-tuning).
  3. ZERO Dev-Val-87 per-match inspection: prints ONLY aggregate bootstrap metrics and writes
     GT-free prediction records (pred_pts, events, mu_r, mu_l, pz_r, pz_l) to
     step6_v4_vlm/dev_val_87_cold_predictions_v4.json.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"
STEP6_DIR = UNIFORM_DIR / "step6_v4_vlm"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    REPO_ROOT / "data/runtime/score_cycles/runs/v12",
    REPO_ROOT / "data/runtime/score_cycles/runs/v13",
    REPO_ROOT / "data/runtime/score_cycles/runs/v14",
    REPO_ROOT / "data/runtime/score_cycles/runs/v17",
    UNIFORM_DIR,
    STEP5_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_v17_cv_backbone as rv17cv
from build_step1_baselines import bootstrap_summary
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from train_seq_decoder_and_eval_v3 import (
    decode_bout_pure_cv,
    fit_and_predict_bigru_tcn,
    load_strict_split_rows,
    load_train322_only_burst_anchors,
)
from train_temporal_decoder import FastTreeDPHelper, fit_single_model, load_refined_train_events

V4_PREP_PKL = STEP5_DIR / "v4_bouts_409_prep.pkl"
STEP5_RESULTS_JSON = STEP5_DIR / "step5_results.json"
OUT_JSON = STEP6_DIR / "dev_val_87_cold_predictions_v4.json"


def main() -> int:
    t0 = time.perf_counter()
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    split_doc = json.loads((UNIFORM_DIR / "split_manifest_v2.json").read_text(encoding="utf-8"))
    heldout_ids = set(split_doc["heldout_locked_match_ids"])
    assert len(heldout_ids) == 103

    tr_rows, dv_rows, tr_streams, dv_streams = load_strict_split_rows()
    tr_ids = {str(r["match_id"]) for r in tr_rows}
    dv_ids = {str(r["match_id"]) for r in dv_rows}
    assert len(tr_ids) == 322 and len(dv_ids) == 87
    assert not ((tr_ids | dv_ids) & heldout_ids), "HELDOUT-103 LEAKAGE BLOCKED"
    assert not (tr_ids & dv_ids)
    assert not (tr_streams & dv_streams)

    s5 = json.loads(STEP5_RESULTS_JSON.read_text(encoding="utf-8"))
    frozen_cfg = s5["phase_5c_match_level_pure_cv_v4"]["frozen_train322_config"]
    best_w_gru = float(frozen_cfg["pure_cv_w_gru"])
    best_hij_pen = float(frozen_cfg["pure_cv_hijack_penalty"])
    ref_dv = s5["phase_5c_match_level_pure_cv_v4"]["models"]["fast_cv_v4_pure_cv"]["dev_val_87"]

    bouts_raw = pickle.loads(V4_PREP_PKL.read_bytes())
    bouts_by_mid = {str(b["match_id"]): b for b in bouts_raw}
    for mid in bouts_by_mid:
        assert mid not in heldout_ids, f"HELDOUT-103 LEAKAGE BLOCKED: {mid}"

    tr_bouts = [bouts_by_mid[str(r["match_id"])] for r in tr_rows]
    dv_bouts = [bouts_by_mid[str(r["match_id"])] for r in dv_rows]

    anchors_all = load_train322_only_burst_anchors(tr_ids, dv_ids, dv_streams)
    dp_helper = FastTreeDPHelper(device)
    ref_map_train322 = load_refined_train_events(tr_ids)

    for b in tr_bouts:
        mid_b = str(b["match_id"])
        b["train_hud_evs"] = (
            ref_map_train322[mid_b]
            if (
                mid_b in ref_map_train322
                and sum(x["value"] for x in ref_map_train322[mid_b]) == b["ga"] + b["gb"]
            )
            else b["gt_evs"]
        )

    final_anc = rv17cv.build_strict_fold_burst_anchors(anchors_all, tr_ids, dv_streams)
    assert not ({b["match_id"] for b in tr_bouts} & dv_ids)
    assert not ({b["vid"] for b in tr_bouts} & dv_streams)

    print(
        f"[export_v4_dev] device={device} frozen w_gru={best_w_gru} hij_pen={best_hij_pen} "
        f"(Train-322 -> Cold Dev-Val-87 inference only, zero retuning)...",
        flush=True,
    )

    final_gru_dv, final_gru_meta = fit_and_predict_bigru_tcn(
        tr_bouts,
        dv_bouts,
        fold_anchors=final_anc,
        device=device,
        dp_helper=dp_helper,
        n_seeds=5,
        epochs=55,
        seed=2026,
    )
    final_tcn = fit_single_model(
        tr_bouts,
        device=device,
        dp_helper=dp_helper,
        fold_burst_anchors=final_anc,
        use_p6=True,
        use_sg=True,
        use_p4=True,
        use_p4_occluded=True,
        use_p7=False,
        use_tcn=True,
        emb_mode="sup8",
        use_em_align=True,
        use_bout_loss=True,
        ensemble_k=5,
        ensemble_avg_mode="postcal_median",
        use_oof_cal=True,
        decoder_for_cal="joint_bayes",
        epochs=55,
        seed=2026,
        diverse_ens_specs=True,
        under_count_weight=1.15,
        dp_l1_weight=0.18,
        em_miss_prob=0.10,
        expanded_cal_grid=True,
    )
    final_tcn_thr = float(final_tcn.meta.get("event_threshold", 0.44))

    dv_preds_sanitized: dict[str, dict[str, Any]] = {}
    dv_errs: list[float] = []
    for b in dv_bouts:
        mid = str(b["match_id"])
        assert mid not in heldout_ids
        p4_all = final_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
        nv = len(b["episodes"])
        tv = p4_all[:nv]
        to = p4_all[nv:]
        gv = final_gru_dv[mid]
        blended = []
        for k in range(len(tv)):
            p = (1.0 - best_w_gru) * np.asarray(tv[k], dtype=np.float64) + best_w_gru * np.asarray(
                gv[k], dtype=np.float64
            )
            p /= max(1e-9, float(np.sum(p)))
            blended.append(p.astype(np.float32))
        thr = final_tcn_thr if best_w_gru < 0.5 else float(final_gru_meta["event_thr"])
        pred = decode_bout_pure_cv(b, blended, to, event_thr=thr, hijack_penalty=best_hij_pen)
        dv_errs.append(float(pred["err_best"]))
        # Store strictly GT-free prediction payload for Dev-Val-87 (zero per-match GT or error stored!)
        dv_preds_sanitized[mid] = {
            "match_id": mid,
            "pred_pts": [int(pred["pred_pts"][0]), int(pred["pred_pts"][1])],
            "mu_r": float(pred["mu_r"]),
            "mu_l": float(pred["mu_l"]),
            "pz_r": float(pred["pz_r"]),
            "pz_l": float(pred["pz_l"]),
            "events": list(pred["events"]),
            "ref_vis_pct": float(pred.get("ref_vis_pct", 0.0)),
            "bout_hijack_frac": float(pred.get("bout_hijack_frac", 0.0)),
        }

    agg = bootstrap_summary(dv_errs)
    payload = {
        "version": "fast_cv_v4_cold_dev_val_87_predictions",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_train322_config": {
            "pure_cv_w_gru": best_w_gru,
            "pure_cv_hijack_penalty": best_hij_pen,
            "pure_cv_tcn_event_thr": round(final_tcn_thr, 4),
            "pure_cv_bigru_meta": final_gru_meta,
        },
        "aggregate_verification_dev_val_87": agg,
        "step5_reference_dev_val_87": ref_dv,
        "invariants": {
            "train_322_only_fit": True,
            "zero_retuning": True,
            "zero_dev_val_per_match_gt_saved": True,
            "heldout_103_touched": 0,
        },
        "fast_cv_v4_pure_cv": dv_preds_sanitized,
    }
    STEP6_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(OUT_JSON, payload)

    print(
        f"[export_v4_dev] done in {time.perf_counter() - t0:.1f}s -> {OUT_JSON}\n"
        f"  Reproduced Cold Dev-Val-87: MAE={agg['mean_mae']:.4f} +/- {agg['se']:.4f} "
        f"(Exact {agg['exact_pct']:.2f}%, <=2 {agg['le2_pct']:.2f}%)\n"
        f"  Step 5 Reference Dev-Val-87: MAE={ref_dv['mean_mae']:.4f} +/- {ref_dv['se']:.4f} "
        f"(Exact {ref_dv['exact_pct']:.2f}%, <=2 {ref_dv['le2_pct']:.2f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
