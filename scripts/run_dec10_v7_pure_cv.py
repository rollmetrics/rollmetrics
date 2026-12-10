#!/usr/bin/env python3
"""DEC10 Pure-CV v7 Training, Ablation, and OOF Export on Dec10_Data_Pin train_cal (410 Gold HD).

Strict zero-leakage guarantees:
- Loads ONLY `split == "train_cal"` (410 Gold HD matches across 50 unique streams) from
  `knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl`.
- Hard-asserts zero overlap with the 6 locked heldout streams:
  `9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk, sbbnwGeUhfI, yKYIlLbQMvk`.
- Evaluates every ablation with BOTH:
  1) Stratified 5-Fold Stream-Grouped CV across all 410 train_cal matches (zero stream overlap)
  2) Strict Zero-Family-Overlap 4-Fold LOFO across all 410 train_cal matches (zero HUD-family overlap)
- Also reports the apples-to-apples Cal v2.4 (216) OOF slice, Adult/Master (283) vs Kids (127),
  1080p (267) vs 720p (143), all 4 HUD families, and all 5 scoring buckets (0, 2-4, 5-9, 10-14, 15+).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from rollmetrics.video.temporal_match_decoder import (
    BLIND_STATE_KEYFRAME_REASONS,
    NumpyTemporalEpisodeClassifier,
    TemporalDecoderSettings,
    attach_state_context_to_episodes,
    build_tally_from_episode_posteriors,
    extract_blind_state_changes_from_decoded_frames,
)
from train_temporal_decoder import (
    FastTreeDPHelper,
    build_unlabeled_feature_cache,
    fit_single_model,
    load_allowed_burst_anchors,
    load_refined_train_events,
    load_self_train_bouts,
    prepare_bouts_parallel,
)

LOCKED_HELDOUT_STREAMS: frozenset[str] = frozenset({
    "9HbgUSGukyQ",
    "LJaD3OXjecM",
    "htAqXZc6p_E",
    "rUXoseEaeuk",
    "sbbnwGeUhfI",
    "yKYIlLbQMvk",
})

GOLD_PIN_PATH = REPO / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
STATES_PATH = REPO / "knowledge_base/evals/scoreboard_v2/cv_decision1_states.jsonl"
MATSIDE_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/train_v1/dataset_matside_1075.jsonl"

DEFAULT_CACHE_DIRS: list[Path] = [
    REPO / "data/runtime/feature_cache/fx2-cal-a518b42-scaleaug-6fps",
    REPO / "data/runtime/feature_cache/fx2-train-v1-a518b42-scaleaug-6fps",
    REPO / "data/runtime/feature_cache/fx2-heldout-a518b42-scaleaug-6fps",
]

HUD_FAMILIES: tuple[str, ...] = (
    "cbjj_hud",
    "ibjjf_hud",
    "smoothcomp_pbjjf",
    "smoothcomp_sauevents",
)

SCORE_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("zero_0", 0, 0),
    ("low_2_4", 2, 4),
    ("mid_5_9", 5, 9),
    ("high_10_14", 10, 14),
    ("blowout_15p", 15, 999),
)


def load_dec10_train_cal_rows() -> list[dict[str, Any]]:
    """Loads strictly `split == 'train_cal'` Gold HD matches and asserts zero heldout leakage."""
    rows: list[dict[str, Any]] = []
    for line in GOLD_PIN_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split") != "train_cal":
            continue
        vid = str(r.get("video_id") or "")
        assert vid not in LOCKED_HELDOUT_STREAMS, f"LEAKAGE BLOCKED: locked heldout stream {vid}"
        rows.append(r)

    assert len(rows) == 410, f"Expected 410 train_cal rows, found {len(rows)}"
    assert all(r.get("split") == "train_cal" for r in rows)
    assert not ({str(r["video_id"]) for r in rows} & LOCKED_HELDOUT_STREAMS)

    # Replace state_changes strictly with BLIND keyframe transitions from cv_decision1_states.jsonl
    # (dropping all GT-anchored pre_score/at_score keyframes for 100% zero-leakage inference parity!)
    tc_ids = {str(r["match_id"]) for r in rows}
    assert STATES_PATH.is_file(), f"Missing {STATES_PATH}"
    states_by_id: dict[str, dict[str, Any]] = {}
    for line in STATES_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        mid = str(s.get("match_id") or "")
        if mid in tc_ids:
            states_by_id[mid] = s
    assert len(states_by_id) == len(tc_ids), (
        f"Expected all {len(tc_ids)} train_cal rows in cv_decision1_states.jsonl, got {len(states_by_id)}"
    )
    total_blind_trs = 0
    for r in rows:
        s = states_by_id[str(r["match_id"])]
        blind_trs = extract_blind_state_changes_from_decoded_frames(s.get("decoded_frames"))
        assert all(str(tr.get("reason", "")).lower() in BLIND_STATE_KEYFRAME_REASONS for tr in blind_trs)
        r["state_changes"] = blind_trs
        r["blind_state_changes"] = blind_trs
        total_blind_trs += len(blind_trs)
        if not r.get("camera_angle_bucket"):
            r["camera_angle_bucket"] = s.get("camera_angle_bucket")
    print(
        f"[dec10_v7] re-derived {total_blind_trs} STRICTLY BLIND transitions across 410 train_cal matches "
        "(0 pre_score/at_score keyframes used)",
        flush=True,
    )
    return rows


def build_stratified_stream_folds(bouts: list[dict[str, Any]], n_folds: int = 5) -> dict[str, int]:
    """Assigns every `video_id` stream to one of `n_folds` folds, stratified by `hud_template`."""
    stream_fam: dict[str, str] = {}
    stream_counts: Counter[str] = Counter()
    for b in bouts:
        vid = str(b["vid"])
        stream_counts[vid] += 1
        stream_fam[vid] = str(b["fam"])

    by_fam: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for vid, cnt in stream_counts.items():
        by_fam[stream_fam[vid]].append((-cnt, vid))

    fold_of_stream: dict[str, int] = {}
    fold_total = [0] * n_folds
    fold_fam_total: dict[str, list[int]] = {fam: [0] * n_folds for fam in HUD_FAMILIES}

    for fam in HUD_FAMILIES:
        items = sorted(by_fam.get(fam, []))
        for neg_cnt, vid in items:
            cnt = -neg_cnt
            best_f = min(
                range(n_folds),
                key=lambda f: (fold_fam_total[fam][f], fold_total[f], f),
            )
            fold_of_stream[vid] = best_f
            fold_fam_total[fam][best_f] += cnt
            fold_total[best_f] += cnt

    # Verify zero stream overlap across folds
    assert len(fold_of_stream) == len(stream_counts)
    return fold_of_stream


def _match_error_metrics(ga: int, gb: int, pa: int, pb: int) -> dict[str, Any]:
    err_exact = 0.5 * (abs(ga - pa) + abs(gb - pb))
    err_swap = 0.5 * (abs(ga - pb) + abs(gb - pa))
    err_best = min(err_exact, err_swap)
    swapped = err_swap + 1e-9 < err_exact
    # Side consistency is well-defined when both GT and pred have nonzero asymmetric scores
    side_defined = (ga != gb) and (pa != pb)
    side_ok = (not swapped) if side_defined else None
    return {
        "err_best": float(err_best),
        "err_exact_side": float(err_exact),
        "swapped": bool(swapped),
        "side_defined": bool(side_defined),
        "side_ok": side_ok,
    }


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    errs = np.array([float(r["err_best"]) for r in rows], dtype=np.float64)
    errs_ex = np.array([float(r["err_exact_side"]) for r in rows], dtype=np.float64)
    side_defs = [r["side_ok"] for r in rows if r["side_defined"]]
    side_cons = (100.0 * sum(1 for x in side_defs if x) / len(side_defs)) if side_defs else 100.0
    b15 = [float(r["err_best"]) for r in rows if (int(r["gt_pts"][0]) + int(r["gt_pts"][1])) >= 15]
    return {
        "n": len(rows),
        "mean_mae": round(float(np.mean(errs)), 4),
        "exact_side_mae": round(float(np.mean(errs_ex)), 4),
        "median": round(float(np.median(errs)), 2),
        "p75": round(float(np.percentile(errs, 75)), 2),
        "p90": round(float(np.percentile(errs, 90)), 2),
        "p95": round(float(np.percentile(errs, 95)), 2),
        "exact_count": f"{int(np.sum(errs == 0.0))}/{len(rows)}",
        "exact_pct": round(100.0 * float(np.mean(errs == 0.0)), 1),
        "le1_pct": round(100.0 * float(np.mean(errs <= 1.0)), 1),
        "le2_pct": round(100.0 * float(np.mean(errs <= 2.0)), 1),
        "big_misses_gt2": int(np.sum(errs > 2.0)),
        "side_consistency_pct": round(side_cons, 1),
        "blowout_15p_mae": round(float(np.mean(b15)), 3) if b15 else None,
    }


def compute_full_slice_metrics(
    pred_records: list[dict[str, Any]],
    ev_stats: dict[str, Any],
) -> dict[str, Any]:
    """Computes full 410 metrics plus all requested breakdowns."""
    by_age = {
        "adult_master": _aggregate_rows([r for r in pred_records if r["age_group"] == "adult_master"]),
        "kids": _aggregate_rows([r for r in pred_records if r["age_group"] == "kids"]),
    }
    by_res = {
        "1080p": _aggregate_rows([r for r in pred_records if int(r["resolution_height"]) > 720]),
        "720p": _aggregate_rows([r for r in pred_records if int(r["resolution_height"]) <= 720]),
    }
    by_fam = {
        fam: _aggregate_rows([r for r in pred_records if r["hud_template"] == fam])
        for fam in HUD_FAMILIES
    }
    by_bucket = {
        bname: _aggregate_rows([
            r for r in pred_records if lo <= (int(r["gt_pts"][0]) + int(r["gt_pts"][1])) <= hi
        ])
        for bname, lo, hi in SCORE_BUCKETS
    }
    by_legacy = {
        "cal_v24_216": _aggregate_rows([r for r in pred_records if r["legacy_split"] == "calibration_v24"]),
        "train_v1_127": _aggregate_rows([r for r in pred_records if r["legacy_split"] == "train_v1"]),
        "promoted_67": _aggregate_rows([r for r in pred_records if r["legacy_split"] == "heldout_v22"]),
    }
    return {
        "overall_410": _aggregate_rows(pred_records),
        "event_metrics": ev_stats,
        "by_age_group": by_age,
        "by_resolution": by_res,
        "by_hud_family": by_fam,
        "by_score_bucket": by_bucket,
        "by_legacy_slice": by_legacy,
    }


def _apply_sample_weights(
    bouts: list[dict[str, Any]],
    *,
    w_720p: float = 1.0,
    w_kids: float = 1.0,
    w_both: float | None = None,
) -> None:
    for b in bouts:
        row = b["row"]
        is_720 = int(row.get("resolution_height") or 1080) <= 720
        is_kids = str(row.get("age_group") or "").lower() == "kids"
        if is_720 and is_kids:
            w = float(w_both) if w_both is not None else float(max(w_720p, w_kids))
        elif is_720:
            w = float(w_720p)
        elif is_kids:
            w = float(w_kids)
        else:
            w = 1.0
        b["sample_weight"] = w


def score_bouts_with_classifier(
    bouts: list[dict[str, Any]],
    clf: NumpyTemporalEpisodeClassifier,
    *,
    cv_group_key: str,
    held_out_group: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Scores validation bouts with `clf` and returns metric rows, shard dicts, and event match counters."""
    t_cfg = TemporalDecoderSettings(
        decoder="joint_bayes",
        use_state_graph_potentials=True,
        use_cross_arm_potentials=True,
        use_pillar7_guard=False,
        include_occluded_transitions=bool(clf.meta.get("use_p4_occluded", False)),
    )
    default_thr = float(clf.meta.get("event_threshold", 0.42))
    rows: list[dict[str, Any]] = []
    shards: list[dict[str, Any]] = []
    ev_counts = {"gt_evs": 0, "cv_evs": 0, "tp": 0, "val_ok": 0, "val_tot": 0}

    for b in bouts:
        t0 = time.perf_counter()
        eps = b["episodes"] + (b["occ_episodes"] if t_cfg.include_occluded_transitions else [])
        p4_list = clf.predict_episodes(eps)
        tally, extras = build_tally_from_episode_posteriors(
            b["bf"], eps, p4_list, b["sg"], t_cfg, default_event_threshold=default_thr
        )
        wall = time.perf_counter() - t0
        pa, pb = int(tally.pts_right), int(tally.pts_left)
        ga, gb = int(b["ga"]), int(b["gb"])
        em = _match_error_metrics(ga, gb, pa, pb)

        # Greedy +/-16s event-level recall/precision/value accuracy against GT scoring moments
        pt_trs = [tr for tr in tally.state_transitions if int(tr.get("pts", 0)) > 0]
        gt_evs = b["gt_evs"]
        ev_counts["gt_evs"] += len(gt_evs)
        ev_counts["cv_evs"] += len(pt_trs)
        used_c: set[int] = set()
        for g in gt_evs:
            best_j, best_dt = None, 999.0
            for j, tr in enumerate(pt_trs):
                if j in used_c:
                    continue
                dt = float(tr["t_sec"]) - float(g["t"])
                if -16.0 <= dt <= 4.0 and abs(dt + 3.0) < best_dt:
                    best_dt, best_j = abs(dt + 3.0), j
            if best_j is not None:
                used_c.add(best_j)
                ev_counts["tp"] += 1
                if not g.get("merged", False) and int(g["value"]) in (2, 3, 4):
                    ev_counts["val_tot"] += 1
                    if int(pt_trs[best_j]["pts"]) == int(g["value"]):
                        ev_counts["val_ok"] += 1

        row = b["row"]
        rows.append({
            "match_id": str(b["match_id"]),
            "video_id": str(b["vid"]),
            "hud_template": str(b["fam"]),
            "legacy_split": str(row.get("legacy_split") or ""),
            "age_group": str(row.get("age_group") or "adult_master"),
            "resolution_height": int(row.get("resolution_height") or 1080),
            "camera_angle_bucket": str(row.get("camera_angle_bucket") or "matside_low"),
            "gt_pts": [ga, gb],
            "pred_pts": [pa, pb],
            "events": pt_trs,
            "posterior_mean_right": extras["posterior_mean_right"],
            "posterior_mean_left": extras["posterior_mean_left"],
            "p_zero_right": extras["p_zero_right"],
            "p_zero_left": extras["p_zero_left"],
            **em,
        })

        shards.append({
            "match_id": str(b["match_id"]),
            "video_id": str(b["vid"]),
            "hud_template": str(b["fam"]),
            "uniform": str(row.get("uniform") or "gi"),
            "duration_sec": float(row.get("duration_sec") or 0.0),
            "gt_pts": [ga, gb],
            "cv_pts": [pa, pb],
            "cv_adv": [int(tally.adv_right), int(tally.adv_left)],
            "cv_pen": [int(tally.pen_right), int(tally.pen_left)],
            "dq": bool(tally.dq),
            "parou_count": int(tally.parou_count),
            "pts_mae_best_side": round(float(em["err_best"]), 2),
            "exact_pts": bool(em["err_best"] == 0.0),
            "ref_visible_pct": float(tally.ref_visible_pct),
            "frames_processed": int(tally.frames_processed),
            "rtmw_calls": int(tally.rtmw_calls),
            "wall_sec": round(wall, 3),
            "api_cost_usd": 0.0,
            "uncertainty_codes": [],
            "uncertainty_flags": [],
            "state_transitions": tally.state_transitions,
            "events": [
                {
                    "t_start": e.t_start,
                    "t_end": e.t_end,
                    "duration_sec": e.duration_sec,
                    "kind": e.kind,
                    "arm": e.arm,
                    "confidence": e.confidence,
                }
                for e in tally.events
            ],
            "temporal_decoder": {
                "cv_group_key": cv_group_key,
                "held_out_group": held_out_group,
                **extras,
            },
        })
    return rows, shards, ev_counts


def _apply_state_ctx_mode(bouts: list[dict[str, Any]], *, meta_only: bool = False) -> None:
    """Re-attaches either strictly blind transitions+metadata or metadata-only state_ctx_feats."""
    for b in bouts:
        row = b["row"]
        sc_list = [] if meta_only else (row.get("blind_state_changes") or [])
        res_h = row.get("resolution_height")
        age_grp = row.get("age_group")
        cam_bkt = row.get("camera_angle_bucket")
        attach_state_context_to_episodes(
            b["episodes"],
            sc_list,
            resolution_height=int(res_h) if res_h is not None else None,
            age_group=str(age_grp) if age_grp is not None else None,
            camera_angle_bucket=str(cam_bkt) if cam_bkt is not None else None,
        )
        attach_state_context_to_episodes(
            b["occ_episodes"],
            sc_list,
            resolution_height=int(res_h) if res_h is not None else None,
            age_group=str(age_grp) if age_grp is not None else None,
            camera_angle_bucket=str(cam_bkt) if cam_bkt is not None else None,
        )


def run_cv_ablation(
    name: str,
    bouts: list[dict[str, Any]],
    fold_of_stream: dict[str, int],
    *,
    st_cache: dict[str, Any] | None,
    device: str,
    dp_helper: FastTreeDPHelper,
    use_state_ctx: bool = False,
    use_state_ctx_val: bool = False,
    state_ctx_meta_only: bool = False,
    w_720p: float = 1.0,
    w_kids: float = 1.0,
    w_both: float | None = None,
    ensemble_k: int = 5,
    epochs: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Runs BOTH Stratified 5-Fold Stream-Grouped CV AND Strict 4-Fold LOFO on all 410 train_cal bouts."""
    _apply_sample_weights(bouts, w_720p=w_720p, w_kids=w_kids, w_both=w_both)
    if use_state_ctx:
        _apply_state_ctx_mode(bouts, meta_only=state_ctx_meta_only)

    base_fit_kw: dict[str, Any] = {
        "device": device,
        "dp_helper": dp_helper,
        "use_p6": True,
        "use_sg": True,
        "use_p4": True,
        "use_p4_occluded": True,
        "use_p7": False,
        "use_tcn": True,
        "emb_mode": "sup8",
        "use_em_align": True,
        "use_bout_loss": True,
        "pose_mp_only": False,
        "ensemble_k": ensemble_k,
        "ensemble_avg_mode": "postcal_median",
        "use_oof_cal": True,
        "decoder_for_cal": "joint_bayes",
        "epochs": epochs,
        "seed": seed,
        "use_burst_stats": False,
        "use_state_ctx": use_state_ctx,
        "use_state_ctx_val": use_state_ctx_val,
        "diverse_ens_specs": True,
        "under_count_weight": 1.15,
        "dp_l1_weight": 0.18,
        "em_miss_prob": 0.10,
        "expanded_cal_grid": True,
        "st_cache": st_cache,
        "st_pos_thr": 0.85,
        "st_val_thr": 0.80,
        "st_neg_thr": 0.08,
        "st_weight": 0.30,
        "st_neg_ratio": 3.0,
        "st_emb_weight": 0.25,
        "st_epochs": 25,
        "st_val_class_balance": True,
        "extra_train_weight": 1.0,
        "norm_on_cal_only": False,
    }

    results: dict[str, Any] = {"name": name, "config": {
        "use_state_ctx": use_state_ctx,
        "use_state_ctx_val": use_state_ctx_val,
        "state_ctx_meta_only": state_ctx_meta_only,
        "w_720p": w_720p,
        "w_kids": w_kids,
        "w_both": w_both,
        "ensemble_k": ensemble_k,
        "epochs": epochs,
        "seed": seed,
    }}

    for scheme_key, fold_specs in (
        (
            "stream_5fold",
            [(f"fold_{fi}", [b for b in bouts if fold_of_stream[str(b["vid"])] != fi], [b for b in bouts if fold_of_stream[str(b["vid"])] == fi]) for fi in range(5)],
        ),
        (
            "lofo_4fold",
            [(fam, [b for b in bouts if str(b["fam"]) != fam], [b for b in bouts if str(b["fam"]) == fam]) for fam in HUD_FAMILIES],
        ),
    ):
        t_start = time.perf_counter()
        all_rows: list[dict[str, Any]] = []
        all_shards: list[dict[str, Any]] = []
        agg_ev = Counter()

        for fi, (fold_label, tr_bouts, va_bouts) in enumerate(fold_specs):
            # Strict leak assertions
            tr_vids = {str(b["vid"]) for b in tr_bouts}
            va_vids = {str(b["vid"]) for b in va_bouts}
            assert not (tr_vids & va_vids), f"Stream overlap in {scheme_key} {fold_label}"
            assert not ((tr_vids | va_vids) & LOCKED_HELDOUT_STREAMS), "Locked heldout stream leak!"
            if scheme_key == "lofo_4fold":
                assert all(str(b["fam"]) != fold_label for b in tr_bouts), "HUD family leak in LOFO!"

            fold_anchors, _ = load_allowed_burst_anchors({str(b["match_id"]) for b in tr_bouts})
            clf = fit_single_model(
                tr_bouts,
                cal_bouts=tr_bouts,
                fold_burst_anchors=fold_anchors,
                log_st_stats=(fi == 0 and scheme_key == "stream_5fold"),
                **base_fit_kw,
            )
            f_rows, f_shards, f_ev = score_bouts_with_classifier(
                va_bouts, clf, cv_group_key=scheme_key, held_out_group=fold_label
            )
            all_rows.extend(f_rows)
            all_shards.extend(f_shards)
            for k, v in f_ev.items():
                agg_ev[k] += v

        wall = time.perf_counter() - t_start
        rec = agg_ev["tp"] / max(1, agg_ev["gt_evs"])
        prec = agg_ev["tp"] / max(1, agg_ev["cv_evs"])
        f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
        val_acc = agg_ev["val_ok"] / max(1, agg_ev["val_tot"])
        ev_stats = {
            "gt_events": int(agg_ev["gt_evs"]),
            "cv_events": int(agg_ev["cv_evs"]),
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "value_acc": round(val_acc, 4),
            "wall_sec": round(wall, 1),
        }
        metrics = compute_full_slice_metrics(all_rows, ev_stats)
        ov = metrics["overall_410"]
        c216 = metrics["by_legacy_slice"]["cal_v24_216"]
        ad = metrics["by_age_group"]["adult_master"]
        kd = metrics["by_age_group"]["kids"]
        r1080 = metrics["by_resolution"]["1080p"]
        r720 = metrics["by_resolution"]["720p"]
        print(
            f"  [{name:14s}] {scheme_key:12s} | ALL410={ov['mean_mae']:.4f} (Ex={ov['exact_pct']:.1f}% <=1={ov['le1_pct']:.1f}% <=2={ov['le2_pct']:.1f}% p95={ov['p95']:.2f} >2={ov['big_misses_gt2']} 15+={ov['blowout_15p_mae']:.3f}) "
            f"| C216={c216['mean_mae']:.4f} | Ad={ad['mean_mae']:.4f} Kd={kd['mean_mae']:.4f} | 1080={r1080['mean_mae']:.4f} 720={r720['mean_mae']:.4f} "
            f"| Rec={rec*100:.1f}% F1={f1*100:.1f}% Val={val_acc*100:.1f}% [{wall:.1f}s]",
            flush=True,
        )
        results[scheme_key] = {
            "metrics": metrics,
            "rows": all_rows,
            "shards": all_shards,
        }
    return results


def eval_v62_reference_on_cal216(rows_410: list[dict[str, Any]]) -> dict[str, Any]:
    """Loads exact frozen v6.2 OOF LOVO and LOFO metrics on the Cal v2.4 (216) slice."""
    out: dict[str, Any] = {}
    row_by_id = {str(r["match_id"]): r for r in rows_410}
    cal216_ids = [str(r["match_id"]) for r in rows_410 if r.get("legacy_split") == "calibration_v24"]
    for key, sdir in (
        ("lovo", REPO / "benchmarks/scoreboard_v2/cloud_runs/v62_a518b42_scaleaug_w050/shards"),
        ("lofo", REPO / "benchmarks/scoreboard_v2/cloud_runs/v62_a518b42_scaleaug_w050/shards_lofo"),
    ):
        if not sdir.is_dir():
            continue
        recs = []
        for mid in cal216_ids:
            sd = json.loads((sdir / f"{mid}.json").read_text(encoding="utf-8"))
            r = row_by_id[mid]
            ga, gb = int(r["final_points_a"]), int(r["final_points_b"])
            pa, pb = int(sd["cv_pts"][0]), int(sd["cv_pts"][1])
            em = _match_error_metrics(ga, gb, pa, pb)
            recs.append({
                "match_id": mid,
                "hud_template": str(r["hud_template"]),
                "age_group": str(r["age_group"]),
                "resolution_height": int(r["resolution_height"]),
                "legacy_split": str(r["legacy_split"]),
                "gt_pts": [ga, gb],
                "pred_pts": [pa, pb],
                **em,
            })
        out[key] = _aggregate_rows(recs)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="DEC10 Pure-CV v7 Ablation and Training on train_cal (410)")
    parser.add_argument("--matside-cache-dir", default="/tmp/fx_matside_952_v7")
    parser.add_argument("--prep-cache", default="/tmp/dec10_train_cal_410_prep.pkl")
    parser.add_argument("--matside-prep-cache", default="/tmp/dec10_matside_952_prep.pkl")
    parser.add_argument("--device", default="mps", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", default=str(REPO / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv"))
    parser.add_argument("--eval-prefix", default=str(REPO / "benchmarks/scoreboard_v2/dec10_v7_pure_cv_eval"))
    parser.add_argument("--ablations", default="v7a,v7b_blind_tab,v7b_blind_tabval,v7b_meta_only,v7c_w135,v7c_ens10")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    print(f"[dec10_v7] device={device}, epochs={args.epochs}", flush=True)

    rows_410 = load_dec10_train_cal_rows()
    print(f"[dec10_v7] loaded {len(rows_410)} Gold HD train_cal rows across {len({r['video_id'] for r in rows_410})} streams (0 heldout overlap)", flush=True)

    prep_path = Path(args.prep_cache)
    if prep_path.is_file():
        bouts_410 = pickle.loads(prep_path.read_bytes())
        print(f"[dec10_v7] loaded {len(bouts_410)} prepped train_cal bouts from {prep_path}", flush=True)
    else:
        t0 = time.perf_counter()
        refined_map = load_refined_train_events({str(r["match_id"]) for r in rows_410})
        bouts_410 = prepare_bouts_parallel(
            rows_410, DEFAULT_CACHE_DIRS, refined_evs_map=refined_map, merge_gap_sec=1.6, workers=args.workers
        )
        prep_path.write_bytes(pickle.dumps(bouts_410))
        print(f"[dec10_v7] prepared {len(bouts_410)} train_cal bouts in {time.perf_counter()-t0:.1f}s -> {prep_path}", flush=True)

    # Hard check zero heldout stream leakage in prepared bouts
    assert len(bouts_410) == 410
    assert not ({str(b["vid"]) for b in bouts_410} & LOCKED_HELDOUT_STREAMS)

    # Prepare 952 Pillar 8 matside bouts
    mat_prep = Path(args.matside_prep_cache)
    if mat_prep.is_file():
        st_bouts = pickle.loads(mat_prep.read_bytes())
        print(f"[dec10_v7] loaded {len(st_bouts)} prepped Pillar 8 matside bouts from {mat_prep}", flush=True)
    else:
        t0 = time.perf_counter()
        mat_dir = Path(args.matside_cache_dir)
        forbidden_vids = {str(b["vid"]) for b in bouts_410} | set(LOCKED_HELDOUT_STREAMS)
        st_bouts = load_self_train_bouts(
            [MATSIDE_DATASET],
            mat_dir,
            forbidden_vids,
            merge_gap_sec=1.6,
            min_height=720,
            workers=args.workers,
        )
        mat_prep.write_bytes(pickle.dumps(st_bouts))
        print(f"[dec10_v7] prepared {len(st_bouts)} Pillar 8 matside bouts in {time.perf_counter()-t0:.1f}s -> {mat_prep}", flush=True)

    fold_of_stream = build_stratified_stream_folds(bouts_410, n_folds=5)
    fold_dist = Counter(fold_of_stream[str(b["vid"])] for b in bouts_410)
    print(f"[dec10_v7] 5-fold stream-grouped sizes: {dict(sorted(fold_dist.items()))}", flush=True)

    dp_helper = FastTreeDPHelper(device)
    st_cache_base = build_unlabeled_feature_cache(
        st_bouts, use_p6=True, use_sg=True, use_burst_stats=False, pose_mp_only=False, use_state_ctx=False, use_state_ctx_val=False
    )
    st_cache_ctx_tab = build_unlabeled_feature_cache(
        st_bouts, use_p6=True, use_sg=True, use_burst_stats=False, pose_mp_only=False, use_state_ctx=True, use_state_ctx_val=False
    )
    st_cache_ctx_tv = build_unlabeled_feature_cache(
        st_bouts, use_p6=True, use_sg=True, use_burst_stats=False, pose_mp_only=False, use_state_ctx=True, use_state_ctx_val=True
    )

    wanted = [x.strip() for x in args.ablations.split(",") if x.strip()]
    ablation_results: dict[str, dict[str, Any]] = {}

    if "v7a" in wanted:
        ablation_results["v7a"] = run_cv_ablation(
            "v7a", bouts_410, fold_of_stream,
            st_cache=st_cache_base, device=device, dp_helper=dp_helper,
            use_state_ctx=False, use_state_ctx_val=False,
            epochs=args.epochs,
        )

    if "v7b_blind_tab" in wanted:
        ablation_results["v7b_blind_tab"] = run_cv_ablation(
            "v7b_blind_tab", bouts_410, fold_of_stream,
            st_cache=st_cache_ctx_tab, device=device, dp_helper=dp_helper,
            use_state_ctx=True, use_state_ctx_val=False, state_ctx_meta_only=False,
            epochs=args.epochs,
        )

    if "v7b_blind_tabval" in wanted:
        ablation_results["v7b_blind_tabval"] = run_cv_ablation(
            "v7b_blind_tabval", bouts_410, fold_of_stream,
            st_cache=st_cache_ctx_tv, device=device, dp_helper=dp_helper,
            use_state_ctx=True, use_state_ctx_val=True, state_ctx_meta_only=False,
            epochs=args.epochs,
        )

    if "v7b_meta_only" in wanted:
        ablation_results["v7b_meta_only"] = run_cv_ablation(
            "v7b_meta_only", bouts_410, fold_of_stream,
            st_cache=st_cache_ctx_tab, device=device, dp_helper=dp_helper,
            use_state_ctx=True, use_state_ctx_val=False, state_ctx_meta_only=True,
            epochs=args.epochs,
        )

    # Select best state-ctx configuration (strictly requiring improvement on BOTH 5-fold AND LOFO over v7a)
    base_res = ablation_results["v7a"]
    base_s5 = base_res["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
    base_lf = base_res["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]

    best_for_c = "v7a"
    for cand in ("v7b_blind_tab", "v7b_blind_tabval", "v7b_meta_only"):
        if cand not in ablation_results:
            continue
        r = ablation_results[cand]
        s5 = r["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
        lf = r["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]
        cur_best = ablation_results[best_for_c]
        cur_s5 = cur_best["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
        cur_lf = cur_best["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]
        if s5 < cur_s5 and lf < cur_lf:
            best_for_c = cand

    c_cfg = ablation_results[best_for_c]["config"]
    c_st_cache = (
        st_cache_ctx_tv if (c_cfg["use_state_ctx"] and c_cfg["use_state_ctx_val"])
        else (st_cache_ctx_tab if c_cfg["use_state_ctx"] else st_cache_base)
    )
    print(f"[dec10_v7] base for v7c weighting/ensemble: {best_for_c} (s5={ablation_results[best_for_c]['stream_5fold']['metrics']['overall_410']['mean_mae']:.4f}, lofo={ablation_results[best_for_c]['lofo_4fold']['metrics']['overall_410']['mean_mae']:.4f})", flush=True)

    if "v7c_w135" in wanted:
        ablation_results["v7c_w135"] = run_cv_ablation(
            "v7c_w135", bouts_410, fold_of_stream,
            st_cache=c_st_cache, device=device, dp_helper=dp_helper,
            use_state_ctx=bool(c_cfg["use_state_ctx"]),
            use_state_ctx_val=bool(c_cfg["use_state_ctx_val"]),
            state_ctx_meta_only=bool(c_cfg.get("state_ctx_meta_only", False)),
            w_720p=1.35, w_kids=1.35, w_both=1.50,
            epochs=args.epochs,
        )

    if "v7c_ens10" in wanted:
        # Use best weighting between 1.0 and w135 if w135 beat base on BOTH splits
        e_base = best_for_c
        if "v7c_w135" in ablation_results:
            r_w = ablation_results["v7c_w135"]
            b_r = ablation_results[best_for_c]
            if (
                r_w["stream_5fold"]["metrics"]["overall_410"]["mean_mae"] < b_r["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
                and r_w["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"] < b_r["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]
            ):
                e_base = "v7c_w135"
        e_cfg = ablation_results[e_base]["config"]
        ablation_results["v7c_ens10"] = run_cv_ablation(
            "v7c_ens10", bouts_410, fold_of_stream,
            st_cache=c_st_cache, device=device, dp_helper=dp_helper,
            use_state_ctx=bool(e_cfg["use_state_ctx"]),
            use_state_ctx_val=bool(e_cfg["use_state_ctx_val"]),
            state_ctx_meta_only=bool(e_cfg.get("state_ctx_meta_only", False)),
            w_720p=float(e_cfg["w_720p"]),
            w_kids=float(e_cfg["w_kids"]),
            w_both=e_cfg["w_both"],
            ensemble_k=10,
            epochs=args.epochs,
        )

    # Pick final winner strictly requiring improvement over v7a on BOTH 5-Fold Stream-CV AND 4-Fold LOFO
    winner_name = "v7a"
    for cand_name, res in ablation_results.items():
        if cand_name == "v7a":
            continue
        s5 = res["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
        lf = res["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]
        w_s5 = ablation_results[winner_name]["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
        w_lf = ablation_results[winner_name]["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]
        if (s5 < base_s5 and lf < base_lf) and ((s5 + lf) < (w_s5 + w_lf)) and (s5 <= w_s5 + 0.002 and lf <= w_lf + 0.002):
            winner_name = cand_name

    win_res = ablation_results[winner_name]
    win_cfg = win_res["config"]
    print(
        f"\n[dec10_v7] SELECTED WINNER: {winner_name} "
        f"(Stream-5F={win_res['stream_5fold']['metrics']['overall_410']['mean_mae']:.4f}, "
        f"LOFO-4F={win_res['lofo_4fold']['metrics']['overall_410']['mean_mae']:.4f})",
        flush=True,
    )

    # Train final frozen v7 production checkpoint on ALL 410 train_cal bouts + 952 matside (zero heldout!)
    _apply_sample_weights(
        bouts_410,
        w_720p=float(win_cfg["w_720p"]),
        w_kids=float(win_cfg["w_kids"]),
        w_both=win_cfg["w_both"],
    )
    if win_cfg["use_state_ctx"]:
        _apply_state_ctx_mode(bouts_410, meta_only=bool(win_cfg.get("state_ctx_meta_only", False)))
    win_st_cache = (
        st_cache_ctx_tv if (win_cfg["use_state_ctx"] and win_cfg["use_state_ctx_val"])
        else (st_cache_ctx_tab if win_cfg["use_state_ctx"] else st_cache_base)
    )
    full_anchors, _ = load_allowed_burst_anchors({str(b["match_id"]) for b in bouts_410})
    t0 = time.perf_counter()
    final_clf = fit_single_model(
        bouts_410,
        cal_bouts=bouts_410,
        device=device,
        dp_helper=dp_helper,
        fold_burst_anchors=full_anchors,
        use_p6=True,
        use_sg=True,
        use_p4=True,
        use_p4_occluded=True,
        use_p7=False,
        use_tcn=True,
        emb_mode="sup8",
        use_em_align=True,
        use_bout_loss=True,
        pose_mp_only=False,
        ensemble_k=int(win_cfg["ensemble_k"]),
        ensemble_avg_mode="postcal_median",
        use_oof_cal=True,
        decoder_for_cal="joint_bayes",
        epochs=int(win_cfg["epochs"]),
        seed=int(win_cfg["seed"]),
        use_burst_stats=False,
        use_state_ctx=bool(win_cfg["use_state_ctx"]),
        use_state_ctx_val=bool(win_cfg["use_state_ctx_val"]),
        diverse_ens_specs=True,
        under_count_weight=1.15,
        dp_l1_weight=0.18,
        em_miss_prob=0.10,
        expanded_cal_grid=True,
        st_cache=win_st_cache,
        st_pos_thr=0.85,
        st_val_thr=0.80,
        st_neg_thr=0.08,
        st_weight=0.30,
        st_neg_ratio=3.0,
        st_emb_weight=0.25,
        st_epochs=25,
        st_val_class_balance=True,
        extra_train_weight=1.0,
        norm_on_cal_only=False,
        log_st_stats=True,
    )
    final_clf.meta["dec10_v7_winner"] = winner_name
    final_clf.meta["dec10_state_ctx_meta_only"] = bool(win_cfg.get("state_ctx_meta_only", False))
    final_clf.meta["dec10_blind_state_keyframes_only"] = True
    final_clf.meta["dec10_train_cal_count"] = len(bouts_410)
    final_clf.meta["dec10_train_cal_streams"] = len({str(b["vid"]) for b in bouts_410})
    final_clf.meta["dec10_matside_count"] = len(st_bouts)
    final_clf.meta["dec10_locked_heldout_overlap"] = 0
    print(f"[dec10_v7] trained final frozen v7 checkpoint on 410 train_cal in {time.perf_counter()-t0:.1f}s", flush=True)

    # Save frozen checkpoint, per-match OOF shards, and consolidated oof_train_cal_410.json
    out_dir = Path(args.out_dir)
    model_path = out_dir / "model/temporal_decoder_v7.npz"
    final_clf.save(model_path)
    (out_dir / "model/temporal_decoder_v7.json").write_text(
        json.dumps(final_clf.meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    for sub_name, shards_list in (
        ("shards", win_res["stream_5fold"]["shards"]),
        ("shards_lofo", win_res["lofo_4fold"]["shards"]),
    ):
        sdir = out_dir / sub_name
        sdir.mkdir(parents=True, exist_ok=True)
        for sd in shards_list:
            (sdir / f"{sd['match_id']}.json").write_text(json.dumps(sd, indent=2) + "\n", encoding="utf-8")

    # Consolidated OOF JSON for Track 2 & Track 3 fusion
    lofo_by_id = {r["match_id"]: r for r in win_res["lofo_4fold"]["rows"]}
    oof_matches = []
    for r in sorted(win_res["stream_5fold"]["rows"], key=lambda x: x["match_id"]):
        lf = lofo_by_id[r["match_id"]]
        oof_matches.append({
            "match_id": r["match_id"],
            "video_id": r["video_id"],
            "hud_template": r["hud_template"],
            "legacy_split": r["legacy_split"],
            "age_group": r["age_group"],
            "resolution_height": r["resolution_height"],
            "camera_angle_bucket": r["camera_angle_bucket"],
            "gt_pts": r["gt_pts"],
            "pts_a": r["pred_pts"][0],
            "pts_b": r["pred_pts"][1],
            "err_best": r["err_best"],
            "err_exact_side": r["err_exact_side"],
            "events": r["events"],
            "confidences": [float(e.get("confidence", 0.0)) for e in r["events"]],
            "posterior_mean_right": r["posterior_mean_right"],
            "posterior_mean_left": r["posterior_mean_left"],
            "p_zero_right": r["p_zero_right"],
            "p_zero_left": r["p_zero_left"],
            "lofo_pts_a": lf["pred_pts"][0],
            "lofo_pts_b": lf["pred_pts"][1],
            "lofo_err_best": lf["err_best"],
            "lofo_events": lf["events"],
        })
    oof_payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "winner": winner_name,
        "config": win_cfg,
        "model_path": str(model_path.relative_to(REPO)),
        "train_cal_count": len(oof_matches),
        "unique_streams": len({m["video_id"] for m in oof_matches}),
        "locked_heldout_overlap": 0,
        "stream_5fold_summary": win_res["stream_5fold"]["metrics"]["overall_410"],
        "lofo_4fold_summary": win_res["lofo_4fold"]["metrics"]["overall_410"],
        "matches": oof_matches,
    }
    oof_path = out_dir / "oof_train_cal_410.json"
    oof_path.write_text(json.dumps(oof_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[dec10_v7] wrote {oof_path} ({oof_path.stat().st_size:,} bytes) and {model_path}", flush=True)

    # Write compact eval JSON and Markdown report
    v62_cal216 = eval_v62_reference_on_cal216(rows_410)
    eval_report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "pin_dataset": str(GOLD_PIN_PATH.relative_to(REPO)),
        "train_cal_count": len(bouts_410),
        "unique_streams": len({str(b["vid"]) for b in bouts_410}),
        "matside_count": len(st_bouts),
        "locked_heldout_overlap": 0,
        "api_cost_usd": 0.0,
        "selected_winner": winner_name,
        "winner_config": win_cfg,
        "model_checkpoint": str(model_path.relative_to(REPO)),
        "oof_predictions_path": str(oof_path.relative_to(REPO)),
        "v62_cal216_reference": v62_cal216,
        "ablations": {
            k: {
                "config": v["config"],
                "stream_5fold": v["stream_5fold"]["metrics"],
                "lofo_4fold": v["lofo_4fold"]["metrics"],
            }
            for k, v in ablation_results.items()
        },
    }
    eval_prefix = Path(args.eval_prefix)
    eval_json_path = eval_prefix.with_suffix(".json")
    eval_md_path = eval_prefix.with_suffix(".md")
    eval_json_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    eval_md_path.write_text(render_markdown(eval_report), encoding="utf-8")
    print(f"[dec10_v7] wrote {eval_json_path} and {eval_md_path}", flush=True)
    return 0


def _fmt_metrics_row(label: str, m: dict[str, Any], ev: dict[str, Any] | None = None) -> str:
    b15 = f"{m['blowout_15p_mae']:.3f}" if m.get("blowout_15p_mae") is not None else "n/a"
    ev_tail = (
        f" {ev['recall']*100:.1f}% | {ev['f1']*100:.1f}% | {ev['value_acc']*100:.1f}% |"
        if ev is not None
        else ""
    )
    return (
        f"| {label} | {m['n']} | **{m['mean_mae']:.4f}** | {m['exact_side_mae']:.4f} | "
        f"{m['median']:.2f} | {m['p75']:.2f} | {m['p90']:.2f} | {m['p95']:.2f} | "
        f"{m['exact_pct']:.1f}% | {m['le1_pct']:.1f}% | {m['le2_pct']:.1f}% | "
        f"{m['big_misses_gt2']} | {m['side_consistency_pct']:.1f}% | {b15} |{ev_tail}"
    )


def render_markdown(rep: dict[str, Any]) -> str:
    win = rep["selected_winner"]
    abls = rep["ablations"]
    w_s5 = abls[win]["stream_5fold"]
    w_lf = abls[win]["lofo_4fold"]
    v62 = rep["v62_cal216_reference"]

    lines = [
        "# RollMetrics DEC10 Pure-CV v7 Evaluation Report (`train_cal` 410 Gold HD, `$0.00`/Match)",
        "",
        f"Generated UTC: `{rep['generated_utc']}`",
        "",
        "## Executive Summary",
        f"- **Dataset & Zero-Leakage Guardrail**: Trained and evaluated strictly on `Dec10_Data_Pin` `split == \"train_cal\"` (`{rep['train_cal_count']}` Gold HD matches across `{rep['unique_streams']}` streams = `216` `calibration_v24` + `127` `train_v1` + `67` newly promoted HD matches) plus `{rep['matside_count']}` Pillar 8 matside bouts. Zero overlap (`0`) with the 6 locked heldout streams (`9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk, sbbnwGeUhfI, yKYIlLbQMvk`). Total API and cloud spend: `$0.00` (local Apple Silicon MPS).",
        f"- **Selected Winner**: **`{win}`** (`use_state_ctx={rep['winner_config']['use_state_ctx']}`, `use_state_ctx_val={rep['winner_config']['use_state_ctx_val']}`, `w_720p={rep['winner_config']['w_720p']}`, `w_kids={rep['winner_config']['w_kids']}`, `ensemble_k={rep['winner_config']['ensemble_k']}`).",
        f"- **Full `410` `train_cal` Headline**: 5-Fold Stream-Grouped CV **`{w_s5['overall_410']['mean_mae']:.4f}`** (`Exact {w_s5['overall_410']['exact_pct']:.1f}%`, `<=1pt {w_s5['overall_410']['le1_pct']:.1f}%`, `<=2pt {w_s5['overall_410']['le2_pct']:.1f}%`, `p95 {w_s5['overall_410']['p95']:.2f}`, `15+` MAE `{w_s5['overall_410']['blowout_15p_mae']:.3f}`, Val Acc `{w_s5['event_metrics']['value_acc']*100:.1f}%`); Strict Zero-Family-Overlap 4-Fold LOFO **`{w_lf['overall_410']['mean_mae']:.4f}`** (`Exact {w_lf['overall_410']['exact_pct']:.1f}%`, `<=2pt {w_lf['overall_410']['le2_pct']:.1f}%`, `p95 {w_lf['overall_410']['p95']:.2f}`, Val Acc `{w_lf['event_metrics']['value_acc']*100:.1f}%`).",
        f"- **Apples-to-Apples `Cal v2.4 (216)` Slice**: **`{w_s5['by_legacy_slice']['cal_v24_216']['mean_mae']:.4f}`** 5-Fold Stream-CV / **`{w_lf['by_legacy_slice']['cal_v24_216']['mean_mae']:.4f}`** Strict LOFO (vs frozen `v6.2` `0.8866` LOVO / `0.8935` LOFO and `v5+v6.2` `0.8380` LOVO).",
        f"- **Frozen Production Checkpoint & OOF Export**: `{rep['model_checkpoint']}` and `{rep['oof_predictions_path']}`.",
        "",
        "## 1. Ablation Ladder on Full `410` `train_cal` (5-Fold Stream-CV & Strict 4-Fold LOFO)",
        "",
        "### Stratified 5-Fold Stream-Grouped CV (`410` Matches, `50` Streams)",
        "| Model | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE | Rec | F1 | Val Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in abls.items():
        lbl = f"**{name} (Winner)**" if name == win else name
        lines.append(_fmt_metrics_row(lbl, data["stream_5fold"]["overall_410"], data["stream_5fold"]["event_metrics"]))

    lines += [
        "",
        "### Strict Zero-Family-Overlap 4-Fold LOFO (`410` Matches, `4` HUD Families)",
        "| Model | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE | Rec | F1 | Val Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in abls.items():
        lbl = f"**{name} (Winner)**" if name == win else name
        lines.append(_fmt_metrics_row(lbl, data["lofo_4fold"]["overall_410"], data["lofo_4fold"]["event_metrics"]))

    lines += [
        "",
        "## 2. Apples-to-Apples `Cal v2.4 (216)` Slice Comparison (`v6.2` vs `v7` Ablations)",
        "",
        "| Model | Protocol | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if "lovo" in v62:
        m = v62["lovo"]
        lines.append(f"| `v6.2` baseline (`scaleaug`) | 12-Fold LOVO | {m['n']} | **{m['mean_mae']:.4f}** | {m['exact_side_mae']:.4f} | {m['median']:.2f} | {m['p75']:.2f} | {m['p90']:.2f} | {m['p95']:.2f} | {m['exact_pct']:.1f}% | {m['le1_pct']:.1f}% | {m['le2_pct']:.1f}% | {m['big_misses_gt2']} | {m['side_consistency_pct']:.1f}% | {m['blowout_15p_mae']:.3f} |")
    if "lofo" in v62:
        m = v62["lofo"]
        lines.append(f"| `v6.2` baseline (`scaleaug`) | Strict 4-Fold LOFO | {m['n']} | **{m['mean_mae']:.4f}** | {m['exact_side_mae']:.4f} | {m['median']:.2f} | {m['p75']:.2f} | {m['p90']:.2f} | {m['p95']:.2f} | {m['exact_pct']:.1f}% | {m['le1_pct']:.1f}% | {m['le2_pct']:.1f}% | {m['big_misses_gt2']} | {m['side_consistency_pct']:.1f}% | {m['blowout_15p_mae']:.3f} |")
    for name, data in abls.items():
        for pk, plbl in (("stream_5fold", "5-Fold Stream-CV"), ("lofo_4fold", "Strict 4-Fold LOFO")):
            m = data[pk]["by_legacy_slice"]["cal_v24_216"]
            lbl = f"**{name}**" if name == win else name
            lines.append(f"| {lbl} | {plbl} | {m['n']} | **{m['mean_mae']:.4f}** | {m['exact_side_mae']:.4f} | {m['median']:.2f} | {m['p75']:.2f} | {m['p90']:.2f} | {m['p95']:.2f} | {m['exact_pct']:.1f}% | {m['le1_pct']:.1f}% | {m['le2_pct']:.1f}% | {m['big_misses_gt2']} | {m['side_consistency_pct']:.1f}% | {m['blowout_15p_mae']:.3f} |")

    for title, blk in (("3. Winner (`" + win + "`) Detailed Breakdown: 5-Fold Stream-CV", w_s5), ("4. Winner (`" + win + "`) Detailed Breakdown: Strict 4-Fold LOFO", w_lf)):
        lines += [
            "",
            f"## {title}",
            "",
            "| Slice | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _fmt_metrics_row("**Overall `train_cal` (410)**", blk["overall_410"]),
            _fmt_metrics_row("Age: `adult_master`", blk["by_age_group"]["adult_master"]),
            _fmt_metrics_row("Age: `kids`", blk["by_age_group"]["kids"]),
            _fmt_metrics_row("Resolution: `1080p`", blk["by_resolution"]["1080p"]),
            _fmt_metrics_row("Resolution: `720p`", blk["by_resolution"]["720p"]),
        ]
        for fam in HUD_FAMILIES:
            lines.append(_fmt_metrics_row(f"HUD: `{fam}`", blk["by_hud_family"][fam]))
        for bname, _, _ in SCORE_BUCKETS:
            lines.append(_fmt_metrics_row(f"Bucket: `{bname}`", blk["by_score_bucket"][bname]))
        for skey, slbl in (("cal_v24_216", "Slice: `Cal v2.4 (216)`"), ("train_v1_127", "Slice: `train_v1 (127)`"), ("promoted_67", "Slice: `Promoted HD (67)`")):
            lines.append(_fmt_metrics_row(slbl, blk["by_legacy_slice"][skey]))

    text = "\n".join(lines) + "\n"
    assert "\u2014" not in text and "\u2013" not in text, "Forbidden dash character in report!"
    return text


if __name__ == "__main__":
    raise SystemExit(main())
