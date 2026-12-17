#!/usr/bin/env python3
"""Stage 1C ($0 API): Prepare Heldout-103 Fast-CV v4 bouts & export frozen Train-322 BiGRU-TCN + TCN predictions.

Hard Integrity & Anti-Leakage Invariants:
  1. Trains BiGRU-TCN + TCN STRICTLY on Train-322 ONLY (322 matches, 39 streams). ZERO Dev-Val-87
     and ZERO Heldout-103 matches or streams ever enter training, standardization, EM alignment,
     anchors, or calibration.
  2. Uses frozen Step 5 config (w_gru=1.0, hij_pen=0.0, n_seeds=5, epochs=55, seed=2026) byte-for-byte
     matching step6_v4_vlm/export_v4_dev_predictions.py.
  3. Strips GT fields (ga, gb, gt_evs, train_hud_evs) from Heldout-103 bout dicts BEFORE inference
     and BEFORE pickling so GT leakage is physically impossible.
  4. Verifies exact reproduction of Cold Dev-Val-87 aggregate MAE (0.6494 +/- 0.1243) as a frozen
     parity check, and NEVER computes, prints, or saves any Heldout-103 error or GT here.
"""

from __future__ import annotations

import concurrent.futures
import json
import pickle
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

HO7_DIR = Path(__file__).resolve().parent
UNIFORM_DIR = HO7_DIR.parent
REPO_ROOT = HO7_DIR.parents[4]
STEP5_DIR = UNIFORM_DIR / "step5_fast_cv_v4"

for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    REPO_ROOT / "data/runtime/score_cycles/runs/v12",
    REPO_ROOT / "data/runtime/score_cycles/runs/v13",
    REPO_ROOT / "data/runtime/score_cycles/runs/v14",
    REPO_ROOT / "data/runtime/score_cycles/runs/v17",
    UNIFORM_DIR,
    STEP5_DIR,
    HO7_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_v17_cv_backbone as rv17cv
from build_step1_baselines import bootstrap_summary
from common_heldout_step7 import (
    FX2_HELDOUT_LOCAL_DIR,
    FX4_HELDOUT_LOCAL_DIR,
    load_heldout103_context,
)
from eval_fast_cv_v4 import _aggregate_tracking_audit, _prep_v4_bout_worker
from rollmetrics.video.cv_neon_hybrid import _atomic_write_json
from train_seq_decoder_and_eval_v3 import (
    BLIND_STATE_KEYFRAME_REASONS,
    STATES_PATH,
    decode_bout_pure_cv,
    extract_blind_state_changes_from_decoded_frames,
    fit_and_predict_bigru_tcn,
    load_strict_split_rows,
    load_train322_only_burst_anchors,
)
from train_temporal_decoder import FastTreeDPHelper, fit_single_model, load_refined_train_events

V4_PREP_409_PKL = STEP5_DIR / "v4_bouts_409_prep.pkl"
STEP5_RESULTS_JSON = STEP5_DIR / "step5_results.json"

HO_PREP_PKL = HO7_DIR / "v4_bouts_heldout103_prep.pkl"
HO_POSTERIORS_PKL = HO7_DIR / "frozen_train322_v4_heldout103_posteriors.pkl"
OUT_PREDS_JSON = HO7_DIR / "heldout_103_cold_predictions_v4.json"


def _load_heldout_blind_rows(ho_ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Builds Heldout-103 feature-prep rows with exact blind state changes (GT stripped)."""
    ho_ids: list[str] = list(ho_ctx["heldout_ids"])
    ho_set: set[str] = set(ho_ids)
    gold_by_id: dict[str, dict[str, Any]] = ho_ctx["gold_by_id"]

    states_by_id: dict[str, dict[str, Any]] = {}
    for ln in STATES_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        s = json.loads(ln)
        mid = str(s.get("match_id") or "")
        if mid in ho_set:
            states_by_id[mid] = s
    assert len(states_by_id) == 103, f"Expected 103 blind states for Heldout-103, got {len(states_by_id)}"

    rows: list[dict[str, Any]] = []
    for mid in sorted(ho_ids):
        src = gold_by_id[mid]
        s = states_by_id[mid]
        blind_trs = extract_blind_state_changes_from_decoded_frames(s.get("decoded_frames"))
        assert all(str(tr.get("reason", "")).lower() in BLIND_STATE_KEYFRAME_REASONS for tr in blind_trs)
        # Copy strictly GT-free fields (zero out points & scoring_moments!)
        r = {
            "match_id": mid,
            "video_id": str(src.get("video_id") or ""),
            "split": "heldout",
            "hud_template": str(src.get("hud_template") or src.get("hud_family") or "unknown"),
            "resolution_height": int(src.get("resolution_height") or 1080),
            "age_group": str(src.get("age_group") or "adult_master"),
            "camera_angle_bucket": str(
                src.get("camera_angle_bucket") or s.get("camera_angle_bucket") or "matside_low"
            ),
            "uniform": str(src.get("uniform") or "gi"),
            "duration_sec": float(src.get("duration_sec") or 0.0),
            "gcs_masked_uri": str(src.get("gcs_masked_uri") or ""),
            "state_changes": blind_trs,
            "blind_state_changes": blind_trs,
            "final_points_a": 0,
            "final_points_b": 0,
            "scoring_moments": [],
        }
        rows.append(r)
    return rows


def _prepare_heldout_v4_bouts(ho_rows: list[dict[str, Any]], workers: int = 8) -> list[dict[str, Any]]:
    if HO_PREP_PKL.is_file():
        bouts = pickle.loads(HO_PREP_PKL.read_bytes())
        if len(bouts) == 103:
            print(f"[export_v4_ho] loaded 103 cached GT-free Heldout-103 bouts from {HO_PREP_PKL}", flush=True)
            return bouts

    t0 = time.perf_counter()
    tasks: list[tuple[dict[str, Any], str, str]] = []
    for r in ho_rows:
        mid = str(r["match_id"])
        p4 = FX4_HELDOUT_LOCAL_DIR / mid / "features.npz"
        p2 = FX2_HELDOUT_LOCAL_DIR / mid / "features.npz"
        if not p4.is_file():
            raise FileNotFoundError(f"Missing Heldout-103 fx4 features.npz at {p4}")
        if not p2.is_file():
            raise FileNotFoundError(f"Missing Heldout-103 fx2 features.npz at {p2}")
        tasks.append((r, str(p4), str(p2)))

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        bouts = list(pool.map(_prep_v4_bout_worker, tasks, chunksize=4))

    # Double-enforce zero GT stored inside Heldout-103 bouts
    for b in bouts:
        b["ga"] = 0
        b["gb"] = 0
        b["gt_evs"] = []
        b["train_hud_evs"] = []

    HO_PREP_PKL.write_bytes(pickle.dumps(bouts))
    print(f"[export_v4_ho] prepared 103 GT-free Heldout-103 Fast-CV v4 bouts in {time.perf_counter() - t0:.1f}s", flush=True)
    return bouts


def main() -> int:
    t0 = time.perf_counter()
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    ho_ctx = load_heldout103_context(verify_hero_baseline=True)
    ho_ids = list(ho_ctx["heldout_ids"])
    ho_set = set(ho_ids)
    assert len(ho_ids) == 103

    tr_rows, dv_rows, tr_streams, dv_streams = load_strict_split_rows()
    tr_ids = {str(r["match_id"]) for r in tr_rows}
    dv_ids = {str(r["match_id"]) for r in dv_rows}
    ho_streams = set(ho_ctx["heldout_streams"])
    assert len(tr_ids) == 322 and len(dv_ids) == 87
    assert not ((tr_ids | dv_ids) & ho_set)
    assert not ((tr_streams | dv_streams) & ho_streams)

    s5 = json.loads(STEP5_RESULTS_JSON.read_text(encoding="utf-8"))
    frozen_cfg = s5["phase_5c_match_level_pure_cv_v4"]["frozen_train322_config"]
    best_w_gru = float(frozen_cfg["pure_cv_w_gru"])
    best_hij_pen = float(frozen_cfg["pure_cv_hijack_penalty"])
    ref_dv = s5["phase_5c_match_level_pure_cv_v4"]["models"]["fast_cv_v4_pure_cv"]["dev_val_87"]
    assert abs(best_w_gru - 1.0) < 1e-9 and abs(best_hij_pen - 0.0) < 1e-9

    # Prepare 103 GT-free Heldout-103 Fast-CV v4 bouts
    ho_rows = _load_heldout_blind_rows(ho_ctx)
    ho_bouts = _prepare_heldout_v4_bouts(ho_rows, workers=8)
    ho_bouts_by_mid = {str(b["match_id"]): b for b in ho_bouts}
    assert set(ho_bouts_by_mid.keys()) == ho_set
    ho_bouts_ordered = [ho_bouts_by_mid[m] for m in ho_ids]
    ho_tracking_audit = _aggregate_tracking_audit(ho_bouts_ordered)

    # Load frozen Train-322 + Dev-Val-87 prepared bouts (strictly Train-322 used for fitting!)
    bouts_409 = pickle.loads(V4_PREP_409_PKL.read_bytes())
    bouts_409_by_mid = {str(b["match_id"]): b for b in bouts_409}
    assert not (set(bouts_409_by_mid.keys()) & ho_set)
    tr_bouts = [bouts_409_by_mid[str(r["match_id"])] for r in tr_rows]
    dv_bouts = [bouts_409_by_mid[str(r["match_id"])] for r in dv_rows]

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

    final_anc = rv17cv.build_strict_fold_burst_anchors(anchors_all, tr_ids, dv_streams | ho_streams)
    assert not ({b["match_id"] for b in tr_bouts} & (dv_ids | ho_set))
    assert not ({b["vid"] for b in tr_bouts} & (dv_streams | ho_streams))

    print(
        f"[export_v4_ho] device={device} frozen w_gru={best_w_gru} hij_pen={best_hij_pen} "
        f"(Train-322 ONLY fit -> Cold Dev-Val-87 parity + Sealed Heldout-103 inference)...",
        flush=True,
    )

    eval_bouts = dv_bouts + ho_bouts_ordered
    final_gru_eval, final_gru_meta = fit_and_predict_bigru_tcn(
        tr_bouts,
        eval_bouts,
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
    thr_decode = final_tcn_thr if best_w_gru < 0.5 else float(final_gru_meta["event_thr"])

    # 1. Parity check strictly on Cold Dev-Val-87 (aggregate only!)
    dv_errs: list[float] = []
    for b in dv_bouts:
        mid = str(b["match_id"])
        p4_all = final_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
        nv = len(b["episodes"])
        tv = p4_all[:nv]
        to = p4_all[nv:]
        gv = final_gru_eval[mid]
        blended = []
        for k in range(len(tv)):
            p = (1.0 - best_w_gru) * np.asarray(tv[k], dtype=np.float64) + best_w_gru * np.asarray(
                gv[k], dtype=np.float64
            )
            p /= max(1e-9, float(np.sum(p)))
            blended.append(p.astype(np.float32))
        pred = decode_bout_pure_cv(b, blended, to, event_thr=thr_decode, hijack_penalty=best_hij_pen)
        dv_errs.append(float(pred["err_best"]))
    dv_agg = bootstrap_summary(dv_errs)
    assert abs(float(dv_agg["mean_mae"]) - float(ref_dv["mean_mae"])) < 0.005, (
        f"Frozen Dev-Val-87 parity mismatch: got {dv_agg['mean_mae']}, expected {ref_dv['mean_mae']}"
    )

    # 2. GT-free inference on Sealed Heldout-103 (ZERO GT accessed, ZERO Heldout errors printed!)
    final_gru_ho: dict[str, list[np.ndarray]] = {}
    final_tcn_ho_v: dict[str, list[np.ndarray]] = {}
    final_tcn_ho_o: dict[str, list[np.ndarray]] = {}
    ho_preds_sanitized: dict[str, dict[str, Any]] = {}

    for b in ho_bouts_ordered:
        mid = str(b["match_id"])
        assert mid in ho_set
        p4_all = final_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
        nv = len(b["episodes"])
        tv = p4_all[:nv]
        to = p4_all[nv:]
        gv = final_gru_eval[mid]
        final_gru_ho[mid] = gv
        final_tcn_ho_v[mid] = tv
        final_tcn_ho_o[mid] = to

        blended = []
        for k in range(len(tv)):
            p = (1.0 - best_w_gru) * np.asarray(tv[k], dtype=np.float64) + best_w_gru * np.asarray(
                gv[k], dtype=np.float64
            )
            p /= max(1e-9, float(np.sum(p)))
            blended.append(p.astype(np.float32))
        pred = decode_bout_pure_cv(b, blended, to, event_thr=thr_decode, hijack_penalty=best_hij_pen)
        ho_preds_sanitized[mid] = {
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

    HO_POSTERIORS_PKL.write_bytes(
        pickle.dumps(
            {
                "final_gru_ho": final_gru_ho,
                "final_gru_meta": final_gru_meta,
                "final_tcn_ho_v": final_tcn_ho_v,
                "final_tcn_ho_o": final_tcn_ho_o,
                "final_tcn_thr": final_tcn_thr,
            }
        )
    )

    payload = {
        "version": "fast_cv_v4_cold_heldout_103_predictions",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_train322_config": {
            "pure_cv_w_gru": best_w_gru,
            "pure_cv_hijack_penalty": best_hij_pen,
            "pure_cv_tcn_event_thr": round(final_tcn_thr, 4),
            "pure_cv_bigru_meta": final_gru_meta,
        },
        "dev_val_87_parity_check": dv_agg,
        "step5_reference_dev_val_87": ref_dv,
        "heldout_103_tracking_audit_aggregate": ho_tracking_audit,
        "invariants": {
            "train_322_only_fit": True,
            "zero_retuning": True,
            "zero_heldout_gt_accessed_or_saved": True,
            "n_heldout_predicted": len(ho_preds_sanitized),
        },
        "fast_cv_v4_pure_cv": ho_preds_sanitized,
    }
    _atomic_write_json(OUT_PREDS_JSON, payload)

    print(
        f"[export_v4_ho] COMPLETE in {time.perf_counter() - t0:.1f}s -> {OUT_PREDS_JSON}\n"
        f"  Dev-Val-87 Parity Check: MAE={dv_agg['mean_mae']:.4f} +/- {dv_agg['se']:.4f} "
        f"(ref={ref_dv['mean_mae']:.4f})\n"
        f"  Heldout-103 Tracking Audit: fx2 hijack={ho_tracking_audit['fx2_mean_hijack_pct']:.2f}% -> "
        f"fx4 hijack={ho_tracking_audit['fx4_mean_hijack_pct']:.2f}% "
        f"({ho_tracking_audit['hijack_rel_reduction_pct']:.1f}% reduction), "
        f"ref_vis={ho_tracking_audit['fx4_mean_ref_vis_pct']:.2f}%\n"
        f"  Saved 103/103 GT-free Heldout-103 predictions + raw posteriors (zero Heldout errors inspected).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
