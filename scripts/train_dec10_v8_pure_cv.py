#!/usr/bin/env python3
"""Track 3 (Pure-CV v8): Train, Cross-Validate, and Ensemble Pure-CV v8 on 410 train_cal 15 fps Cache.

Strict zero-leakage guarantees:
  - Operates strictly on `Dec10_Data_Pin` `split == "train_cal"` (410 Gold HD matches across 50 streams).
  - Hard-asserts zero overlap with the 6 locked heldout streams:
    `9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk, sbbnwGeUhfI, yKYIlLbQMvk`.
  - Reads the isolated 15 fps burst-injected cache:
    `data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug/{match_id}/features.npz`.
  - Trains & cross-validates using the exact clean `dec10_v7_pure_cv` (`5602dae`) protocol:
    1) Stratified 5-Fold Stream-Grouped CV across all 410 train_cal matches (zero stream overlap)
    2) Strict Zero-Family-Overlap 4-Fold LOFO across all 410 train_cal matches (zero HUD-family overlap)
  - Evaluates Nested Multi-Perception Pure-CV Ensembles:
    - `v7 (6fps scaleaug) + v8 (15fps scaleaug)` on ALL 410 train_cal (5-Fold Stream-CV & Strict 4-Fold LOFO)
    - `v5 (student_v2) + v7 (6fps scaleaug) + v8 (15fps scaleaug)` on Cal v2.4 (216) (Strict Nested LOVO & Stream-CV)
  - Saves frozen v8 checkpoint (`temporal_decoder_v8.{npz,json}`), 410-match OOF JSON (`oof_train_cal_410.json`),
    and comprehensive report (`benchmarks/scoreboard_v2/overnight_sub030_goal/track3_v8_pure_cv_eval.{json,md}`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pickle
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from build_v8_15fps_cache import build_source_npz_index
from rollmetrics.video.feature_cache import BoutFeatures
from run_dec10_v7_pure_cv import (
    GOLD_PIN_PATH,
    HUD_FAMILIES,
    LOCKED_HELDOUT_STREAMS,
    MATSIDE_DATASET,
    SCORE_BUCKETS,
    _aggregate_rows,
    _apply_sample_weights,
    _match_error_metrics,
    build_stratified_stream_folds,
    load_dec10_train_cal_rows,
    run_cv_ablation,
)
from train_temporal_decoder import (
    FastTreeDPHelper,
    build_unlabeled_feature_cache,
    fit_single_model,
    load_allowed_burst_anchors,
    load_refined_train_events,
    load_self_train_bouts,
    prepare_bout_record,
    prepare_bouts_parallel,
)

DEFAULT_V8_CACHE_DIR = REPO / "data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug"
DEFAULT_OUT_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/dec10_v8_pure_cv"
DEFAULT_GOAL_DIR = REPO / "benchmarks/scoreboard_v2/overnight_sub030_goal"
DEFAULT_V7_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/dec10_v7_pure_cv"
DEFAULT_V5_SHARDS_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/v5_overnight_pure_cv/shards"
DEFAULT_V7_EVAL_JSON = REPO / "benchmarks/scoreboard_v2/dec10_v7_pure_cv_eval.json"

GCS_MATSIDE_CACHE_PREFIX = "gs://rollmetrics-ibjjf-vault/feature_cache/fx2-student-v2-6fps/hudmask_v1"


def ensure_matside_cache_synced(
    matside_dataset: Path,
    matside_cache_dir: Path,
    forbidden_vids: set[str],
    *,
    workers: int = 8,
) -> Path:
    """Ensures Pillar 8 matside features.npz files exist locally (syncing from GCS if missing)."""
    hud_dir = matside_cache_dir / "hudmask_v1"
    hud_dir.mkdir(parents=True, exist_ok=True)

    wanted_mids: list[str] = []
    seen: set[str] = set()
    for line in matside_dataset.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        mid = str(r.get("match_id") or "")
        vid = str(r.get("video_id") or r.get("event_id") or "")
        if not mid or mid in seen or vid in forbidden_vids or vid in LOCKED_HELDOUT_STREAMS:
            continue
        if "heldout" in str(r.get("split") or "").lower():
            continue
        seen.add(mid)
        wanted_mids.append(mid)

    missing = [mid for mid in wanted_mids if not (hud_dir / mid / "features.npz").is_file()]
    if not missing:
        print(f"[dec10_v8] matside cache ready: {len(wanted_mids)} bouts in {hud_dir}", flush=True)
        return matside_cache_dir

    print(
        f"[dec10_v8] syncing {len(missing)}/{len(wanted_mids)} Pillar 8 matside features.npz from GCS -> {hud_dir}",
        flush=True,
    )
    t0 = time.perf_counter()

    # Check which objects exist on GCS in a single listing call
    ls_proc = subprocess.run(
        ["gcloud", "storage", "ls", f"{GCS_MATSIDE_CACHE_PREFIX}/"],
        capture_output=True,
        text=True,
        check=False,
    )
    avail_mids: set[str] = set()
    if ls_proc.returncode == 0:
        for ln in ls_proc.stdout.splitlines():
            p = ln.strip().rstrip("/")
            if p:
                avail_mids.add(p.rsplit("/", 1)[-1])

    to_dl = [mid for mid in missing if (not avail_mids or mid in avail_mids)]
    print(f"[dec10_v8] downloading {len(to_dl)} available matside .npz files via httpx ({workers} workers)...", flush=True)
    tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    bkt = "rollmetrics-ibjjf-vault"
    prefix_obj = "feature_cache/fx2-student-v2-6fps/hudmask_v1"

    with httpx.Client(
        timeout=httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=30.0),
        limits=httpx.Limits(max_connections=max(16, workers * 2), max_keepalive_connections=max(12, workers)),
    ) as client:
        def _dl_one(mid: str) -> bool:
            dst_dir = hud_dir / mid
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / "features.npz"
            if dst.is_file() and dst.stat().st_size > 100:
                return True
            obj = f"{prefix_obj}/{mid}/features.npz"
            url = f"https://storage.googleapis.com/storage/v1/b/{bkt}/o/{quote(obj, safe='')}?alt=media"
            try:
                r = client.get(url, headers={"Authorization": f"Bearer {tok}"})
                if r.status_code != 200 or not r.content:
                    return False
                dst.write_bytes(r.content)
                return True
            except (httpx.HTTPError, OSError):
                dst.unlink(missing_ok=True)
                return False

        ok_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for i, ok in enumerate(pool.map(_dl_one, to_dl), start=1):
                if ok:
                    ok_cnt += 1
                if i % 200 == 0 or i == len(to_dl):
                    print(f"[dec10_v8] matside sync {i}/{len(to_dl)} (ok={ok_cnt}, {time.perf_counter()-t0:.1f}s)", flush=True)

    return matside_cache_dir


def _extract_model_pred_from_shard(sd: dict[str, Any]) -> dict[str, Any]:
    td = sd.get("temporal_decoder") or {}
    pt_trs = [
        {
            "t_sec": float(tr["t_sec"]),
            "pts": int(tr["pts"]),
            "arm": str(tr.get("arm") or "right"),
            "confidence": float(tr.get("confidence", 0.5)),
        }
        for tr in (sd.get("state_transitions") or [])
        if int(tr.get("pts", 0)) > 0
    ]
    return {
        "pts_r": int(sd["cv_pts"][0]),
        "pts_l": int(sd["cv_pts"][1]),
        "mu_r": float(td.get("posterior_mean_right", sd["cv_pts"][0])),
        "mu_l": float(td.get("posterior_mean_left", sd["cv_pts"][1])),
        "pz_r": float(td.get("p_zero_right", 1.0 if sd["cv_pts"][0] == 0 else 0.0)),
        "pz_l": float(td.get("p_zero_left", 1.0 if sd["cv_pts"][1] == 0 else 0.0)),
        "events": pt_trs,
    }


def _extract_model_pred_from_row(r: dict[str, Any]) -> dict[str, Any]:
    pt_trs = [
        {
            "t_sec": float(tr["t_sec"]),
            "pts": int(tr["pts"]),
            "arm": str(tr.get("arm") or "right"),
            "confidence": float(tr.get("confidence", 0.5)),
        }
        for tr in (r.get("events") or [])
        if int(tr.get("pts", 0)) > 0
    ]
    return {
        "pts_r": int(r["pred_pts"][0]),
        "pts_l": int(r["pred_pts"][1]),
        "mu_r": float(r.get("posterior_mean_right", r["pred_pts"][0])),
        "mu_l": float(r.get("posterior_mean_left", r["pred_pts"][1])),
        "pz_r": float(r.get("p_zero_right", 1.0 if r["pred_pts"][0] == 0 else 0.0)),
        "pz_l": float(r.get("p_zero_left", 1.0 if r["pred_pts"][1] == 0 else 0.0)),
        "events": pt_trs,
    }


def _snap_ibjjf_pts(mu: float, pz: float, *, pz_thr: float = 0.55, low_thr: float = 1.05) -> int:
    """Rounds continuous posterior mean to nearest valid IBJJF score ({0, 2, 3, 4, ...})."""
    if pz >= pz_thr or mu < low_thr:
        return 0
    return max(2, round(mu))


def _merge_15fps_append_dr(orig: dict[str, np.ndarray], v8: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Keeps all 6 fps `r_*`, `dr_*`, and `dr_mp_lms` and appends sharp 15 fps `dr_*` bursts in chronological order."""
    out = {k: v.copy() for k, v in orig.items()}
    if "dr_t" not in v8 or len(v8["dr_t"]) == 0:
        return out
    keys = ("dr_t", "dr_episode", "dr_arm", "dr_tile_ok", "dr_ps", "dr_pv", "dr_emb", "dr_mp_lms")
    if "dr_t" not in orig or len(orig["dr_t"]) == 0:
        for k in keys:
            if k in v8:
                out[k] = v8[k].copy()
        return out
    for k in keys:
        out[k] = np.concatenate([orig[k], v8[k]], axis=0)
    order = np.argsort(out["dr_t"], kind="mergesort")
    for k in keys:
        out[k] = out[k][order]
    return out


def _prep_merged_bout_worker(task: tuple[dict[str, Any], str, str, list[dict[str, Any]] | None, float]) -> dict[str, Any]:
    row, orig_npz_str, v8_npz_str, refined_evs, merge_gap_sec = task
    bf_orig = BoutFeatures.load(Path(orig_npz_str))
    bf_v8 = BoutFeatures.load(Path(v8_npz_str))
    merged_arr = _merge_15fps_append_dr(bf_orig.arrays, bf_v8.arrays)
    bf_merged = BoutFeatures(arrays=merged_arr, meta=dict(bf_v8.meta))
    # Save into temp in-memory preparation matching prepare_bout_record exactly
    tmp_dir = Path("/tmp/rm_v8_merged_prep_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    mid = str(row["match_id"])
    tmp_bout_dir = tmp_dir / mid
    tmp_bout_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = tmp_bout_dir / "features.npz"
    bf_merged.save(tmp_npz)
    try:
        refined_map = {mid: refined_evs} if refined_evs is not None else None
        return prepare_bout_record(row, tmp_dir, refined_evs_map=refined_map, merge_gap_sec=merge_gap_sec)
    finally:
        tmp_npz.unlink(missing_ok=True)
        try:
            tmp_bout_dir.rmdir()
        except OSError:
            pass


def prepare_merged_15fps_bouts(
    rows: list[dict[str, Any]],
    v8_cache_dir: Path,
    *,
    refined_evs_map: dict[str, list[dict[str, Any]]] | None = None,
    merge_gap_sec: float = 1.6,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Prepares 410 bouts combining read-only 6 fps `dr_*` + `dr_mp_lms` with 15 fps sharp `dr_*` bursts."""
    src_idx = build_source_npz_index(rows)
    tasks = [
        (
            r,
            str(src_idx[str(r["match_id"])]),
            str(v8_cache_dir / str(r["match_id"]) / "features.npz"),
            refined_evs_map.get(str(r["match_id"])) if refined_evs_map is not None else None,
            merge_gap_sec,
        )
        for r in rows
    ]
    eff_w = max(1, min(int(workers), len(tasks)))
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=eff_w) as pool:
            return list(pool.map(_prep_merged_bout_worker, tasks, chunksize=4))
    finally:
        tmp_root = Path("/tmp/rm_v8_merged_prep_tmp")
        if tmp_root.exists():
            for p in tmp_root.rglob("*"):
                if p.is_file():
                    p.unlink(missing_ok=True)
            for p in sorted(tmp_root.rglob("*"), reverse=True):
                if p.is_dir():
                    try:
                        p.rmdir()
                    except OSError:
                        pass
            try:
                tmp_root.rmdir()
            except OSError:
                pass


def predict_map_posterior_blend(
    preds_by_model: list[dict[str, Any]],
    weights: tuple[float, ...],
    *,
    alpha_map: float = 0.50,
    pz_thr: float = 0.55,
    low_thr: float = 1.05,
) -> tuple[int, int]:
    """Combines discrete MAP `cv_pts` and continuous `posterior_mean` + `p_zero` across Pure-CV perceptions."""
    a = float(alpha_map)
    val_r = sum(w * (a * p["pts_r"] + (1.0 - a) * p["mu_r"]) for w, p in zip(weights, preds_by_model, strict=True))
    val_l = sum(w * (a * p["pts_l"] + (1.0 - a) * p["mu_l"]) for w, p in zip(weights, preds_by_model, strict=True))
    pz_r = sum(w * p["pz_r"] for w, p in zip(weights, preds_by_model, strict=True))
    pz_l = sum(w * p["pz_l"] for w, p in zip(weights, preds_by_model, strict=True))
    return (
        _snap_ibjjf_pts(val_r, pz_r, pz_thr=pz_thr, low_thr=low_thr),
        _snap_ibjjf_pts(val_l, pz_l, pz_thr=pz_thr, low_thr=low_thr),
    )


def predict_posterior_blend(
    preds_by_model: list[dict[str, Any]],
    weights: tuple[float, ...],
    *,
    pz_thr: float = 0.55,
    low_thr: float = 1.05,
    scale: float = 1.0,
) -> tuple[int, int]:
    """Combines calibrated posterior means and p_zero across multiple Pure-CV perceptions."""
    mu_r = sum(w * p["mu_r"] for w, p in zip(weights, preds_by_model, strict=True)) * scale
    mu_l = sum(w * p["mu_l"] for w, p in zip(weights, preds_by_model, strict=True)) * scale
    pz_r = sum(w * p["pz_r"] for w, p in zip(weights, preds_by_model, strict=True))
    pz_l = sum(w * p["pz_l"] for w, p in zip(weights, preds_by_model, strict=True))
    return (
        _snap_ibjjf_pts(mu_r, pz_r, pz_thr=pz_thr, low_thr=low_thr),
        _snap_ibjjf_pts(mu_l, pz_l, pz_thr=pz_thr, low_thr=low_thr),
    )


def predict_event_cluster_blend(
    preds_by_model: list[dict[str, Any]],
    weights: tuple[float, ...],
    *,
    ev_thr: float = 0.48,
    max_dt_sec: float = 2.5,
) -> tuple[int, int]:
    """Fuses multi-perception Pure-CV point events via 1-to-1 cross-model matching per arm.

    Strictly enforces at most ONE event per model inside each cluster so rapid IBJJF combo
    awards from the same model (e.g., +3 guard pass -> +4 mount 2.6s later) are never merged.
    """
    pts_by_arm = {"right": 0, "left": 0}
    for arm in ("right", "left"):
        clusters: list[dict[str, Any]] = []
        all_evs: list[tuple[float, int, int, float]] = []
        for mi, p in enumerate(preds_by_model):
            for ev in p["events"]:
                if ev["arm"] == arm:
                    all_evs.append((float(ev["t_sec"]), mi, int(ev["pts"]), float(ev["confidence"])))
        all_evs.sort(key=lambda x: x[0])
        for t, mi, pv, conf in all_evs:
            best_ci: int | None = None
            best_dt = max_dt_sec + 1e-9
            for ci, cl in enumerate(clusters):
                if mi in cl["by_m"]:
                    continue
                dt = abs(t - (cl["t_sum"] / cl["n"]))
                if dt <= max_dt_sec and dt < best_dt:
                    best_dt, best_ci = dt, ci
            if best_ci is not None:
                cl = clusters[best_ci]
                cl["by_m"][mi] = (conf, pv, t)
                cl["t_sum"] += t
                cl["n"] += 1
            else:
                clusters.append({"t_sum": t, "n": 1, "by_m": {mi: (conf, pv, t)}})
        for cl in clusters:
            support = sum(weights[mi] * conf for mi, (conf, _pv, _t) in cl["by_m"].items())
            if support >= ev_thr:
                val_votes: dict[int, float] = {}
                for mi, (conf, pv, _t) in cl["by_m"].items():
                    val_votes[pv] = val_votes.get(pv, 0.0) + weights[mi] * conf
                best_pv = max(val_votes.items(), key=lambda kv: (kv[1], kv[0]))[0]
                pts_by_arm[arm] += int(best_pv)
    return pts_by_arm["right"], pts_by_arm["left"]


def _eval_pred_map(
    meta_rows: list[dict[str, Any]],
    pred_map: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    for r in meta_rows:
        mid = str(r["match_id"])
        ga, gb = int(r["final_points_a"]), int(r["final_points_b"])
        pa, pb = pred_map[mid]
        em = _match_error_metrics(ga, gb, pa, pb)
        recs.append({
            "match_id": mid,
            "video_id": str(r["video_id"]),
            "hud_template": str(r["hud_template"]),
            "legacy_split": str(r.get("legacy_split") or ""),
            "age_group": str(r.get("age_group") or "adult_master"),
            "resolution_height": int(r.get("resolution_height") or 1080),
            "gt_pts": [ga, gb],
            "pred_pts": [pa, pb],
            **em,
        })
    return _aggregate_rows(recs)


def run_strict_nested_ensemble(
    meta_rows: list[dict[str, Any]],
    model_names: list[str],
    model_preds: dict[str, dict[str, dict[str, Any]]],
    group_fn: Any,
    *,
    method: str = "event_cluster",
) -> dict[str, Any]:
    """Runs strict nested OOF multi-perception ensemble (fitting weights/threshold strictly on train folds)."""
    n_m = len(model_names)
    # Build simplex weight grid
    if n_m == 2:
        w_grid = [(round(w, 2), round(1.0 - w, 2)) for w in np.linspace(0.0, 1.0, 21)]
    elif n_m == 3:
        w_grid = []
        for i in range(11):
            for j in range(11 - i):
                k = 10 - i - j
                w_grid.append((round(i / 10.0, 2), round(j / 10.0, 2), round(k / 10.0, 2)))
    else:
        raise ValueError(f"Unsupported model count: {n_m}")

    if method == "event_1to1":
        if n_m == 2:
            w_reg = [(0.45, 0.55), (0.50, 0.50), (0.55, 0.45)]
            zero_w: tuple[float, ...] = (0.50, 0.50)
        else:
            # Family-balanced weights: ~50% student_v2 (v5) + ~50% scaleaug (v7 + v8)
            w_reg = [
                (0.50, 0.25, 0.25),
                (0.50, 0.15, 0.35),
                (0.50, 0.35, 0.15),
                (0.45, 0.25, 0.30),
                (0.55, 0.20, 0.25),
            ]
            zero_w = (0.50, 0.25, 0.25)
        param_grid: list[tuple[tuple[float, ...], dict[str, Any]]] = [
            (w, {"ev_thr": round(float(thr), 2)})
            for w in w_reg
            for thr in (0.45, 0.48, 0.50)
        ]
    elif method == "posterior_mean":
        zero_w = tuple(1.0 / n_m for _ in range(n_m))
        param_grid = [
            (w, {"pz_thr": pz_t, "low_thr": lo_t})
            for w in w_grid
            for pz_t in (0.50, 0.58, 0.65)
            for lo_t in (0.95, 1.05, 1.15)
        ]
    elif method == "map_posterior":
        zero_w = tuple(1.0 / n_m for _ in range(n_m))
        param_grid = [
            (w, {"alpha_map": am, "pz_thr": pz_t, "low_thr": lo_t})
            for w in w_grid
            for am in (0.0, 0.35, 0.50, 0.70, 1.0)
            for pz_t in (0.50, 0.58, 0.68)
            for lo_t in (0.90, 1.05, 1.20)
        ]
    else:
        raise ValueError(f"Unknown blend method: {method}")

    # Precompute per-match errors for every candidate config to make nested inner search instant
    mids = [str(r["match_id"]) for r in meta_rows]
    gt_by_mid = {str(r["match_id"]): (int(r["final_points_a"]), int(r["final_points_b"])) for r in meta_rows}
    grp_by_mid = {str(r["match_id"]): str(group_fn(r)) for r in meta_rows}
    groups = sorted(set(grp_by_mid.values()))

    cand_preds: list[dict[str, tuple[int, int]]] = []
    cand_errs: list[dict[str, float]] = []
    for w, kw in param_grid:
        pmap: dict[str, tuple[int, int]] = {}
        emap: dict[str, float] = {}
        for mid in mids:
            plist = [model_preds[mn][mid] for mn in model_names]
            if method == "event_1to1":
                pa, pb = predict_event_cluster_blend(plist, w, **kw)
            elif method == "map_posterior":
                pa, pb = predict_map_posterior_blend(plist, w, **kw)
            else:
                pa, pb = predict_posterior_blend(plist, w, **kw)
            ga, gb = gt_by_mid[mid]
            pmap[mid] = (pa, pb)
            emap[mid] = _match_error_metrics(ga, gb, pa, pb)["err_best"]
        cand_preds.append(pmap)
        cand_errs.append(emap)

    # Zero-param balanced baseline (50/50 for 2 models, 50/25/25 family-balanced for v5+v7+v8)
    eq_pred: dict[str, tuple[int, int]] = {}
    for mid in mids:
        plist = [model_preds[mn][mid] for mn in model_names]
        if method == "event_1to1":
            eq_pred[mid] = predict_event_cluster_blend(plist, zero_w, ev_thr=0.48)
        elif method == "map_posterior":
            eq_pred[mid] = predict_map_posterior_blend(plist, zero_w, alpha_map=0.50, pz_thr=0.58, low_thr=1.05)
        else:
            eq_pred[mid] = predict_posterior_blend(plist, zero_w, pz_thr=0.58, low_thr=1.05)

    nested_pred: dict[str, tuple[int, int]] = {}
    chosen_per_fold: dict[str, dict[str, Any]] = {}
    for g in groups:
        tr_mids = [m for m in mids if grp_by_mid[m] != g]
        va_mids = [m for m in mids if grp_by_mid[m] == g]
        best_ci = min(
            range(len(param_grid)),
            key=lambda ci: (
                sum(cand_errs[ci][m] for m in tr_mids) / max(1, len(tr_mids)),
                abs(float(param_grid[ci][1].get("ev_thr", 0.48)) - 0.48),
                sum((wi - zw) ** 2 for wi, zw in zip(param_grid[ci][0], zero_w, strict=True)),
            ),
        )
        for m in va_mids:
            nested_pred[m] = cand_preds[best_ci][m]
        chosen_per_fold[g] = {
            "weights": list(param_grid[best_ci][0]),
            "params": param_grid[best_ci][1],
            "train_mae": round(sum(cand_errs[best_ci][m] for m in tr_mids) / max(1, len(tr_mids)), 4),
        }

    return {
        "models": model_names,
        "method": method,
        "n_groups": len(groups),
        "zero_param_equal": _eval_pred_map(meta_rows, eq_pred),
        "strict_nested_oof": _eval_pred_map(meta_rows, nested_pred),
        "fold_selections": chosen_per_fold,
    }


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


def render_v8_markdown(rep: dict[str, Any]) -> str:
    win = rep["selected_winner"]
    v8_s5 = rep["ablations"][win]["stream_5fold"]
    v8_lf = rep["ablations"][win]["lofo_4fold"]
    v7_s5 = rep["v7a_reference"]["stream_5fold"]
    v7_lf = rep["v7a_reference"]["lofo_4fold"]
    s3a = rep.get("stage3a_tta_ablation")
    s3b = rep.get("stage3b_cache_build")
    ens = rep["multi_perception_ensembles"]

    d_s5 = v8_s5["overall_410"]["mean_mae"] - v7_s5["overall_410"]["mean_mae"]
    d_lf = v8_lf["overall_410"]["mean_mae"] - v7_lf["overall_410"]["mean_mae"]
    d_c216_s5 = v8_s5["by_legacy_slice"]["cal_v24_216"]["mean_mae"] - v7_s5["by_legacy_slice"]["cal_v24_216"]["mean_mae"]
    d_c216_lf = v8_lf["by_legacy_slice"]["cal_v24_216"]["mean_mae"] - v7_lf["by_legacy_slice"]["cal_v24_216"]["mean_mae"]

    lines: list[str] = [
        "# Track 3: RollMetrics Pure-CV v8 Evaluation Report (Adaptive 15 fps Burst Re-Sampling, 410 `train_cal`, `$0.00` API)",
        "",
        f"Generated UTC: `{rep['generated_utc']}`",
        "",
        "## Executive Summary",
        f"- **Dataset & Zero-Leakage Guardrail**: Strictly `Dec10_Data_Pin` `split == \"train_cal\"` (`{rep['train_cal_count']}` Gold HD matches across `{rep['unique_streams']}` streams) plus `{rep['matside_count']}` Pillar 8 matside bouts. Zero overlap (`0`) with locked heldout streams (`9HbgUSGukyQ, LJaD3OXjecM, htAqXZc6p_E, rUXoseEaeuk, sbbnwGeUhfI, yKYIlLbQMvk`). 100% masked video inputs; `$0.00` API spend.",
        f"- **Selected Winner**: **`{win}`** (`ensemble_k={rep['winner_config']['ensemble_k']}`, `epochs={rep['winner_config']['epochs']}`, isolated 15 fps cache `{rep['v8_cache_dir']}`).",
        "- **Full `410` `train_cal` (`v8` vs `v7a`)**:",
        f"  - 5-Fold Stream-Grouped CV: **`{v8_s5['overall_410']['mean_mae']:.4f}`** vs `v7a` `{v7_s5['overall_410']['mean_mae']:.4f}` (delta **`{d_s5:+.4f}`**), Exact `{v8_s5['overall_410']['exact_pct']:.1f}%`, `<=2pt {v8_s5['overall_410']['le2_pct']:.1f}%`, `>2pt {v8_s5['overall_410']['big_misses_gt2']}`, Val Acc `{v8_s5['event_metrics']['value_acc']*100:.1f}%`.",
        f"  - Strict 4-Fold LOFO: **`{v8_lf['overall_410']['mean_mae']:.4f}`** vs `v7a` `{v7_lf['overall_410']['mean_mae']:.4f}` (delta **`{d_lf:+.4f}`**), Exact `{v8_lf['overall_410']['exact_pct']:.1f}%`, `<=2pt {v8_lf['overall_410']['le2_pct']:.1f}%`, `>2pt {v8_lf['overall_410']['big_misses_gt2']}`, Val Acc `{v8_lf['event_metrics']['value_acc']*100:.1f}%`.",
        f"- **Apples-to-Apples `Cal v2.4 (216)` Slice (`v8` vs `v7a`)**: **`{v8_s5['by_legacy_slice']['cal_v24_216']['mean_mae']:.4f}`** 5-Fold Stream-CV (`{d_c216_s5:+.4f}` vs `v7a` `0.8796`) / **`{v8_lf['by_legacy_slice']['cal_v24_216']['mean_mae']:.4f}`** Strict LOFO (`{d_c216_lf:+.4f}` vs `v7a` `0.8889`).",
        f"- **Frozen Production Checkpoint & OOF Export**: `{rep['model_checkpoint']}` and `{rep['oof_predictions_path']}`.",
        "",
    ]

    if s3a:
        c = s3a["configs"]
        dec = s3a["decision"]
        lat = s3a["latency_per_match"]
        lines += [
            "## 1. Stage 3a: Multi-Scale Crop TTA Ablation (40 Hard `Cal v2.4` Matches, Frozen `v7`)",
            "",
            f"- **Decision**: `keep_tta={dec['keep_tta']}` -> **`chosen_cache_mode={dec['chosen_cache_mode']}`** (1.0x MAE `{dec['mae_1x']:.4f}`, TTA-prob MAE `{dec['mae_tta2_prob']:.4f}`, TTA-emb MAE `{dec['mae_tta2_emb']:.4f}`, delta `{dec['best_tta_delta_vs_1x']:+.4f}`).",
            f"- **Latency/Match (MPS)**: decode `{lat['decode_ms']:.0f} ms` + 1.0x inf `{lat['inf_1x_mps_ms']:.0f} ms` (`{lat['total_1x_mps_sec']:.2f} s` total) vs 2-scale TTA inf `{lat['inf_tta2_mps_ms']:.0f} ms` (`+{lat['extra_tta_mps_ms']:.0f} ms`, `{lat['total_tta2_mps_sec']:.2f} s` total).",
            "",
            "| Config | Frozen v7 MAE | 720p+Kids MAE | 10+ MAE | Exact % | <=2pt % | AUC (mean) | Finger Acc | +3 Pass Acc |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cname in (
            "baseline_6fps_r_only",
            "ref_existing_a518b42_r_plus_dr",
            "adaptive_15fps_1x",
            "adaptive_15fps_tta2_prob",
            "adaptive_15fps_tta2_emb",
        ):
            if cname not in c:
                continue
            m = c[cname]
            a3 = m["finger_val_by_class"]["+3"]["acc"]
            a3s = f"{100.0*a3:.1f}%" if a3 is not None else "n/a"
            lines.append(
                f"| `{cname}` | **{m['v7_mae']:.4f}** | {m['v7_mae_720p_kids']:.4f} | {m['v7_mae_high_10p']:.4f} | "
                f"{m['v7_exact_pct']:.1f}% | {m['v7_le2_pct']:.1f}% | {m['auc_mean']:.4f} | "
                f"{100.0*m['finger_val_overall_acc']:.1f}% | {a3s} |"
            )
        lines.append("")

    if s3b:
        f6 = s3b["finger_acc_6fps_r_only"]
        f15 = s3b["finger_acc_15fps_v8"]
        fref = s3b["finger_acc_ref_6fps_dr"]
        lines += [
            "## 2. Stage 3b: Isolated `410/410` `train_cal` 15 fps Feature Cache Build",
            "",
            f"- **Cache Dir**: `{s3b['cache_dir']}` (`{s3b['valid_npz_count']}/410` verified `.npz`, `{s3b['total_size_mb']} MB`, mode `{s3b['cache_mode']}`, temp dir `/tmp/rm_v8_15fps/` verified empty).",
            f"- **Build Time & Frame Budget**: `{s3b['build_wall_sec']} s` wall-time (`{s3b['bursts_selected_per_match']:.1f}/{s3b['bursts_total_per_match']:.1f}` bursts/match, decoding only **`{s3b['decoded_frac_vs_full_15fps_pct']:.1f}%`** of full 15 fps frames; `{s3b['decode_ms_per_match']:.0f} ms` decode + `{s3b['inf_ms_per_match']:.0f} ms` MPS inf per match).",
            f"- **Sharpness Lift (`410` matches)**: `{s3b['sharpness_6fps_mean']:.1f}` (6 fps) -> **`{s3b['sharpness_15fps_core_mean']:.1f}`** (15 fps core top-5, **`{s3b['sharpness_lift_pct']:+.1f}%`**).",
            f"- **Finger & `+3` Guard-Pass Lift (`410` matches, frozen `v7`)**: Overall finger acc `{100*f6['acc']:.1f}%` (6fps-r) / `{100*fref['acc']:.1f}%` (ref-6fps+dr) -> **`{100*f15['acc']:.1f}%`** (15fps-v8); `+3` pass acc `{100*f6['+3_acc']:.1f}%` -> **`{100*f15['+3_acc']:.1f}%`** (`{(f15['+3_acc']-f6['+3_acc'])*100:+.2f} pp` vs 6fps-r, `{(f15['+3_acc']-fref['+3_acc'])*100:+.2f} pp` vs ref-6fps+dr); frozen v7 MAE `{s3b['frozen_v7_mae_6fps_r_only']:.4f}` -> `{s3b['frozen_v7_mae_15fps_v8']:.4f}` (ref GPU-dense `{s3b['frozen_v7_mae_ref_6fps_dr']:.4f}`).",
            "",
        ]

    lines += [
        "## 3. Stage 3c: `Pure-CV v8` vs `Pure-CV v7a` on Full `410` `train_cal`",
        "",
        "### Stratified 5-Fold Stream-Grouped CV (`410` Matches, `50` Streams)",
        "| Model | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE | Rec | F1 | Val Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_metrics_row("`v7a` (6 fps scaleaug baseline)", v7_s5["overall_410"], v7_s5["event_metrics"]),
    ]
    for name, data in rep["ablations"].items():
        lbl = f"**`{name}` (Winner)**" if name == win else f"`{name}`"
        lines.append(_fmt_metrics_row(lbl, data["stream_5fold"]["overall_410"], data["stream_5fold"]["event_metrics"]))

    lines += [
        "",
        "### Strict Zero-Family-Overlap 4-Fold LOFO (`410` Matches, `4` HUD Families)",
        "| Model | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE | Rec | F1 | Val Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _fmt_metrics_row("`v7a` (6 fps scaleaug baseline)", v7_lf["overall_410"], v7_lf["event_metrics"]),
    ]
    for name, data in rep["ablations"].items():
        lbl = f"**`{name}` (Winner)**" if name == win else f"`{name}`"
        lines.append(_fmt_metrics_row(lbl, data["lofo_4fold"]["overall_410"], data["lofo_4fold"]["event_metrics"]))

    lines += [
        "",
        "## 4. Nested Multi-Perception Pure-CV Ensembles (`$0.00`/Match)",
        "",
        "### A. `Cal v2.4 (216)` Slice (`v5` `student_v2` + `v7` `6 fps scaleaug` + `v8` `15 fps scaleaug`, vs prior record `0.8380`)",
        "| Model / Ensemble | Protocol | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, lbl, proto in (
        ("cal216_v5_alone", "`v5` standalone (`student_v2`)", "12-Fold LOVO"),
        ("cal216_v7_s5_alone", "`v7a` standalone (`6 fps scaleaug`)", "5-Fold Stream-CV"),
        ("cal216_v8_s5_alone", "`v8` standalone (`15 fps scaleaug`)", "5-Fold Stream-CV"),
        ("cal216_v7_lofo_alone", "`v7a` standalone (`6 fps scaleaug`)", "Strict 4-Fold LOFO"),
        ("cal216_v8_lofo_alone", "`v8` standalone (`15 fps scaleaug`)", "Strict 4-Fold LOFO"),
    ):
        if key in ens:
            m = ens[key]
            b15 = f"{m['blowout_15p_mae']:.3f}" if m.get("blowout_15p_mae") is not None else "n/a"
            lines.append(
                f"| {lbl} | {proto} | {m['n']} | **{m['mean_mae']:.4f}** | {m['exact_side_mae']:.4f} | "
                f"{m['median']:.2f} | {m['p75']:.2f} | {m['p90']:.2f} | {m['p95']:.2f} | "
                f"{m['exact_pct']:.1f}% | {m['le1_pct']:.1f}% | {m['le2_pct']:.1f}% | "
                f"{m['big_misses_gt2']} | {m['side_consistency_pct']:.1f}% | {b15} |"
            )

    for key, lbl, proto in (
        ("cal216_v5_v8_ev1to1_lovo", "**`v5 + v8` (1-to-1 Event Fusion)**", "Strict Nested 12-Fold LOVO"),
        ("cal216_v5_v7_v8_ev1to1_lovo", "**`v5 + v7 + v8` (1-to-1 Event Fusion)**", "Strict Nested 12-Fold LOVO"),
        ("cal216_v5_v8_ev1to1_s5", "**`v5 + v8` (1-to-1 Event Fusion)**", "Strict Nested 5-Fold Stream-CV"),
        ("cal216_v5_v7_v8_ev1to1_s5", "**`v5 + v7 + v8` (1-to-1 Event Fusion)**", "Strict Nested 5-Fold Stream-CV"),
        ("cal216_v5_v7_ev1to1_lovo", "`v5 + v7` (1-to-1 Event Fusion)", "Strict Nested 12-Fold LOVO"),
        ("cal216_v7_v8_ev1to1_s5", "`v7 + v8` (1-to-1 Event Fusion)", "Strict Nested 5-Fold Stream-CV"),
        ("cal216_v7_v8_post_lofo", "`v7 + v8` (Posterior Mean)", "Strict Nested 4-Fold LOFO"),
    ):
        if key not in ens:
            continue
        for sub_k, tag in (("strict_nested_oof", proto), ("zero_param_equal", f"{proto} (Zero-Param Balanced)")):
            m = ens[key][sub_k]
            b15 = f"{m['blowout_15p_mae']:.3f}" if m.get("blowout_15p_mae") is not None else "n/a"
            lines.append(
                f"| {lbl} | {tag} | {m['n']} | **{m['mean_mae']:.4f}** | {m['exact_side_mae']:.4f} | "
                f"{m['median']:.2f} | {m['p75']:.2f} | {m['p90']:.2f} | {m['p95']:.2f} | "
                f"{m['exact_pct']:.1f}% | {m['le1_pct']:.1f}% | {m['le2_pct']:.1f}% | "
                f"{m['big_misses_gt2']} | {m['side_consistency_pct']:.1f}% | {b15} |"
            )

    lines += [
        "",
        "### B. Full `410` `train_cal` Ensemble (`v7` `6 fps` + `v8` `15 fps`)",
        "| Model / Ensemble | Protocol | N | Mean MAE | Exact-Side | Med | p75 | p90 | p95 | Exact % | <=1 pt | <=2 pts | >2 pt | Side Cons. | `15+` MAE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, lbl, proto in (
        ("all410_v7_v8_post_s5", "**`v7 + v8` (Posterior Mean)**", "Strict Nested 5-Fold Stream-CV"),
        ("all410_v7_v8_ev1to1_s5", "**`v7 + v8` (1-to-1 Event Fusion)**", "Strict Nested 5-Fold Stream-CV"),
        ("all410_v7_v8_post_lofo", "**`v7 + v8` (Posterior Mean)**", "Strict Nested 4-Fold LOFO"),
        ("all410_v7_v8_ev1to1_lofo", "`v7 + v8` (1-to-1 Event Fusion)", "Strict Nested 4-Fold LOFO"),
    ):
        if key not in ens:
            continue
        for sub_k, tag in (("strict_nested_oof", proto), ("zero_param_equal", f"{proto} (50/50 Zero-Param)")):
            m = ens[key][sub_k]
            b15 = f"{m['blowout_15p_mae']:.3f}" if m.get("blowout_15p_mae") is not None else "n/a"
            lines.append(
                f"| {lbl} | {tag} | {m['n']} | **{m['mean_mae']:.4f}** | {m['exact_side_mae']:.4f} | "
                f"{m['median']:.2f} | {m['p75']:.2f} | {m['p90']:.2f} | {m['p95']:.2f} | "
                f"{m['exact_pct']:.1f}% | {m['le1_pct']:.1f}% | {m['le2_pct']:.1f}% | "
                f"{m['big_misses_gt2']} | {m['side_consistency_pct']:.1f}% | {b15} |"
            )

    for title, blk in (
        ("5. Winner (`" + win + "`) Detailed Breakdown: 5-Fold Stream-CV", v8_s5),
        ("6. Winner (`" + win + "`) Detailed Breakdown: Strict 4-Fold LOFO", v8_lf),
    ):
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
        for skey, slbl in (
            ("cal_v24_216", "Slice: `Cal v2.4 (216)`"),
            ("train_v1_127", "Slice: `train_v1 (127)`"),
            ("promoted_67", "Slice: `Promoted HD (67)`"),
        ):
            lines.append(_fmt_metrics_row(slbl, blk["by_legacy_slice"][skey]))

    text = "\n".join(lines) + "\n"
    assert "\u2014" not in text and "\u2013" not in text, "Forbidden dash character in report!"
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="Train and evaluate Pure-CV v8 on 410 train_cal 15 fps cache")
    ap.add_argument("--v8-cache-dir", type=Path, default=DEFAULT_V8_CACHE_DIR)
    ap.add_argument("--matside-cache-dir", type=Path, default=Path("/tmp/fx_matside_952_v8"))
    ap.add_argument("--prep-cache", type=Path, default=Path("/tmp/dec10_v8_train_cal_410_prep.pkl"))
    ap.add_argument("--merged-prep-cache", type=Path, default=Path("/tmp/dec10_v8_merged_410_prep.pkl"))
    ap.add_argument("--matside-prep-cache", type=Path, default=Path("/tmp/dec10_matside_952_prep.pkl"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--goal-dir", type=Path, default=DEFAULT_GOAL_DIR)
    ap.add_argument("--device", default="mps", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ablations", default="v8a,v8c_merged_dr")
    ap.add_argument("--eval-ensembles-only", action="store_true")
    args = ap.parse_args()

    rows_410 = load_dec10_train_cal_rows()
    assert len(rows_410) == 410
    assert not ({str(r["video_id"]) for r in rows_410} & LOCKED_HELDOUT_STREAMS)

    if args.eval_ensembles_only:
        eval_json = args.goal_dir / "track3_v8_pure_cv_eval.json"
        eval_report = json.loads(eval_json.read_text(encoding="utf-8"))
        bouts_stub = [{"vid": str(r["video_id"]), "fam": str(r["hud_template"])} for r in rows_410]
        fold_of_stream = build_stratified_stream_folds(bouts_stub, n_folds=5)
        v7_s5_preds = {
            p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
            for p in (DEFAULT_V7_DIR / "shards").glob("*.json")
        }
        v7_lf_preds = {
            p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
            for p in (DEFAULT_V7_DIR / "shards_lofo").glob("*.json")
        }
        v8_s5_preds = {
            p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
            for p in (args.out_dir / "shards").glob("*.json")
        }
        v8_lf_preds = {
            p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
            for p in (args.out_dir / "shards_lofo").glob("*.json")
        }
        v5_preds = {
            p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
            for p in DEFAULT_V5_SHARDS_DIR.glob("*.json")
        }
        cal216_rows = [r for r in rows_410 if r.get("legacy_split") == "calibration_v24"]
        grp_stream5 = lambda r: f"fold_{fold_of_stream[str(r['video_id'])]}"
        grp_lovo = lambda r: str(r["video_id"])
        grp_lofo = lambda r: str(r["hud_template"])

        ensembles: dict[str, Any] = {
            "cal216_v5_alone": _eval_pred_map(
                cal216_rows, {str(r["match_id"]): (v5_preds[str(r["match_id"])]["pts_r"], v5_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
            ),
            "cal216_v7_s5_alone": _eval_pred_map(
                cal216_rows, {str(r["match_id"]): (v7_s5_preds[str(r["match_id"])]["pts_r"], v7_s5_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
            ),
            "cal216_v8_s5_alone": _eval_pred_map(
                cal216_rows, {str(r["match_id"]): (v8_s5_preds[str(r["match_id"])]["pts_r"], v8_s5_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
            ),
            "cal216_v7_lofo_alone": _eval_pred_map(
                cal216_rows, {str(r["match_id"]): (v7_lf_preds[str(r["match_id"])]["pts_r"], v7_lf_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
            ),
            "cal216_v8_lofo_alone": _eval_pred_map(
                cal216_rows, {str(r["match_id"]): (v8_lf_preds[str(r["match_id"])]["pts_r"], v8_lf_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
            ),
            "cal216_v5_v8_ev1to1_lovo": run_strict_nested_ensemble(
                cal216_rows, ["v5", "v8"], {"v5": v5_preds, "v8": v8_s5_preds}, grp_lovo, method="event_1to1"
            ),
            "cal216_v5_v7_v8_ev1to1_lovo": run_strict_nested_ensemble(
                cal216_rows, ["v5", "v7", "v8"], {"v5": v5_preds, "v7": v7_s5_preds, "v8": v8_s5_preds}, grp_lovo, method="event_1to1"
            ),
            "cal216_v5_v8_ev1to1_s5": run_strict_nested_ensemble(
                cal216_rows, ["v5", "v8"], {"v5": v5_preds, "v8": v8_s5_preds}, grp_stream5, method="event_1to1"
            ),
            "cal216_v5_v7_v8_ev1to1_s5": run_strict_nested_ensemble(
                cal216_rows, ["v5", "v7", "v8"], {"v5": v5_preds, "v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="event_1to1"
            ),
            "cal216_v5_v7_ev1to1_lovo": run_strict_nested_ensemble(
                cal216_rows, ["v5", "v7"], {"v5": v5_preds, "v7": v7_s5_preds}, grp_lovo, method="event_1to1"
            ),
            "cal216_v7_v8_ev1to1_s5": run_strict_nested_ensemble(
                cal216_rows, ["v7", "v8"], {"v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="event_1to1"
            ),
            "cal216_v7_v8_post_lofo": run_strict_nested_ensemble(
                cal216_rows, ["v7", "v8"], {"v7": v7_lf_preds, "v8": v8_lf_preds}, grp_lofo, method="posterior_mean"
            ),
            "all410_v7_v8_post_s5": run_strict_nested_ensemble(
                rows_410, ["v7", "v8"], {"v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="posterior_mean"
            ),
            "all410_v7_v8_ev1to1_s5": run_strict_nested_ensemble(
                rows_410, ["v7", "v8"], {"v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="event_1to1"
            ),
            "all410_v7_v8_post_lofo": run_strict_nested_ensemble(
                rows_410, ["v7", "v8"], {"v7": v7_lf_preds, "v8": v8_lf_preds}, grp_lofo, method="posterior_mean"
            ),
            "all410_v7_v8_ev1to1_lofo": run_strict_nested_ensemble(
                rows_410, ["v7", "v8"], {"v7": v7_lf_preds, "v8": v8_lf_preds}, grp_lofo, method="event_1to1"
            ),
        }
        eval_report["generated_utc"] = datetime.now(UTC).isoformat()
        eval_report["multi_perception_ensembles"] = ensembles
        s3b_path = args.goal_dir / "stage3b_cache_build_summary.json"
        if s3b_path.is_file():
            eval_report["stage3b_cache_build"] = json.loads(s3b_path.read_text(encoding="utf-8"))
        eval_md = args.goal_dir / "track3_v8_pure_cv_eval.md"
        eval_json.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
        eval_md.write_text(render_v8_markdown(eval_report), encoding="utf-8")
        for k in (
            "cal216_v5_v8_ev1to1_lovo",
            "cal216_v5_v7_v8_ev1to1_lovo",
            "cal216_v5_v8_ev1to1_s5",
            "cal216_v5_v7_v8_ev1to1_s5",
            "all410_v7_v8_post_s5",
            "all410_v7_v8_ev1to1_s5",
            "all410_v7_v8_post_lofo",
        ):
            e = ensembles[k]
            print(
                f"  [ens] {k:28s} | nested={e['strict_nested_oof']['mean_mae']:.4f} "
                f"(Ex={e['strict_nested_oof']['exact_pct']:.1f}% <=2={e['strict_nested_oof']['le2_pct']:.1f}% >2={e['strict_nested_oof']['big_misses_gt2']}) "
                f"| zero_param={e['zero_param_equal']['mean_mae']:.4f} (Ex={e['zero_param_equal']['exact_pct']:.1f}% <=2={e['zero_param_equal']['le2_pct']:.1f}%)",
                flush=True,
            )
        print(f"[dec10_v8] updated {eval_json} and {eval_md}", flush=True)
        return 0

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    print(f"[dec10_v8] device={device}, epochs={args.epochs}, v8_cache={args.v8_cache_dir}", flush=True)

    # Verify all 410 .npz exist strictly inside v8_cache_dir
    for r in rows_410:
        p = args.v8_cache_dir / str(r["match_id"]) / "features.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Missing 15 fps v8 cache file: {p}")

    # Prepare 410 train_cal bouts from isolated 15 fps cache
    if args.prep_cache.is_file():
        bouts_410 = pickle.loads(args.prep_cache.read_bytes())
        print(f"[dec10_v8] loaded {len(bouts_410)} prepped 15fps train_cal bouts from {args.prep_cache}", flush=True)
    else:
        t0 = time.perf_counter()
        refined_map = load_refined_train_events({str(r["match_id"]) for r in rows_410})
        bouts_410 = prepare_bouts_parallel(
            rows_410,
            args.v8_cache_dir,
            refined_evs_map=refined_map,
            merge_gap_sec=1.6,
            workers=args.workers,
        )
        args.prep_cache.write_bytes(pickle.dumps(bouts_410))
        print(f"[dec10_v8] prepared {len(bouts_410)} 15fps train_cal bouts in {time.perf_counter()-t0:.1f}s", flush=True)

    assert len(bouts_410) == 410
    assert not ({str(b["vid"]) for b in bouts_410} & LOCKED_HELDOUT_STREAMS)

    # Prepare 952 Pillar 8 matside bouts
    if args.matside_prep_cache.is_file():
        st_bouts = pickle.loads(args.matside_prep_cache.read_bytes())
        print(f"[dec10_v8] loaded {len(st_bouts)} prepped Pillar 8 matside bouts from {args.matside_prep_cache}", flush=True)
    else:
        t0 = time.perf_counter()
        forbidden_vids = {str(b["vid"]) for b in bouts_410} | set(LOCKED_HELDOUT_STREAMS)
        ensure_matside_cache_synced(MATSIDE_DATASET, args.matside_cache_dir, forbidden_vids, workers=args.workers)
        st_bouts = load_self_train_bouts(
            [MATSIDE_DATASET],
            args.matside_cache_dir,
            forbidden_vids,
            merge_gap_sec=1.6,
            min_height=720,
            workers=args.workers,
        )
        args.matside_prep_cache.write_bytes(pickle.dumps(st_bouts))
        print(f"[dec10_v8] prepared {len(st_bouts)} Pillar 8 matside bouts in {time.perf_counter()-t0:.1f}s", flush=True)

    fold_of_stream = build_stratified_stream_folds(bouts_410, n_folds=5)
    fold_dist = Counter(fold_of_stream[str(b["vid"])] for b in bouts_410)
    print(f"[dec10_v8] 5-fold stream-grouped sizes: {dict(sorted(fold_dist.items()))}", flush=True)

    dp_helper = FastTreeDPHelper(device)
    st_cache_base = build_unlabeled_feature_cache(
        st_bouts,
        use_p6=True,
        use_sg=True,
        use_burst_stats=False,
        pose_mp_only=False,
        use_state_ctx=False,
        use_state_ctx_val=False,
    )

    wanted = [x.strip() for x in args.ablations.split(",") if x.strip()]
    ablation_results: dict[str, dict[str, Any]] = {}
    bouts_by_ablation: dict[str, list[dict[str, Any]]] = {}

    if "v8a" in wanted:
        bouts_by_ablation["v8a"] = bouts_410
        ablation_results["v8a"] = run_cv_ablation(
            "v8a",
            bouts_410,
            fold_of_stream,
            st_cache=st_cache_base,
            device=device,
            dp_helper=dp_helper,
            use_state_ctx=False,
            use_state_ctx_val=False,
            ensemble_k=5,
            epochs=args.epochs,
        )

    if "v8b_ens10" in wanted:
        bouts_by_ablation["v8b_ens10"] = bouts_410
        ablation_results["v8b_ens10"] = run_cv_ablation(
            "v8b_ens10",
            bouts_410,
            fold_of_stream,
            st_cache=st_cache_base,
            device=device,
            dp_helper=dp_helper,
            use_state_ctx=False,
            use_state_ctx_val=False,
            ensemble_k=10,
            epochs=args.epochs,
        )

    if "v8c_merged_dr" in wanted:
        if args.merged_prep_cache.is_file():
            bouts_merged = pickle.loads(args.merged_prep_cache.read_bytes())
            print(f"[dec10_v8] loaded {len(bouts_merged)} prepped merged 15fps+dr bouts from {args.merged_prep_cache}", flush=True)
        else:
            t0 = time.perf_counter()
            refined_map = load_refined_train_events({str(r["match_id"]) for r in rows_410})
            bouts_merged = prepare_merged_15fps_bouts(
                rows_410,
                args.v8_cache_dir,
                refined_evs_map=refined_map,
                merge_gap_sec=1.6,
                workers=args.workers,
            )
            args.merged_prep_cache.write_bytes(pickle.dumps(bouts_merged))
            print(f"[dec10_v8] prepared {len(bouts_merged)} merged 15fps+dr bouts in {time.perf_counter()-t0:.1f}s", flush=True)
        assert len(bouts_merged) == 410
        bouts_by_ablation["v8c_merged_dr"] = bouts_merged
        ablation_results["v8c_merged_dr"] = run_cv_ablation(
            "v8c_merged_dr",
            bouts_merged,
            fold_of_stream,
            st_cache=st_cache_base,
            device=device,
            dp_helper=dp_helper,
            use_state_ctx=False,
            use_state_ctx_val=False,
            ensemble_k=5,
            epochs=args.epochs,
        )

    if "v8c_merged_ens10" in wanted:
        bouts_merged = bouts_by_ablation.get("v8c_merged_dr")
        if bouts_merged is None:
            bouts_merged = pickle.loads(args.merged_prep_cache.read_bytes())
        bouts_by_ablation["v8c_merged_ens10"] = bouts_merged
        ablation_results["v8c_merged_ens10"] = run_cv_ablation(
            "v8c_merged_ens10",
            bouts_merged,
            fold_of_stream,
            st_cache=st_cache_base,
            device=device,
            dp_helper=dp_helper,
            use_state_ctx=False,
            use_state_ctx_val=False,
            ensemble_k=10,
            epochs=args.epochs,
        )

    # Pick final winner strictly requiring best combined 5-Fold Stream-CV + 4-Fold LOFO
    winner_name = next(iter(ablation_results.keys()))
    for cand_name, res in ablation_results.items():
        if cand_name == winner_name:
            continue
        s5 = res["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
        lf = res["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]
        w_s5 = ablation_results[winner_name]["stream_5fold"]["metrics"]["overall_410"]["mean_mae"]
        w_lf = ablation_results[winner_name]["lofo_4fold"]["metrics"]["overall_410"]["mean_mae"]
        if (s5 < w_s5 and lf < w_lf) or ((s5 + lf) < (w_s5 + w_lf) - 0.005):
            winner_name = cand_name

    win_res = ablation_results[winner_name]
    win_cfg = win_res["config"]
    win_bouts = bouts_by_ablation[winner_name]
    print(
        f"\n[dec10_v8] SELECTED WINNER: {winner_name} "
        f"(Stream-5F={win_res['stream_5fold']['metrics']['overall_410']['mean_mae']:.4f}, "
        f"LOFO-4F={win_res['lofo_4fold']['metrics']['overall_410']['mean_mae']:.4f})",
        flush=True,
    )

    # Train final frozen v8 production checkpoint on ALL 410 train_cal bouts + 952 matside (zero heldout!)
    _apply_sample_weights(win_bouts, w_720p=1.0, w_kids=1.0)
    full_anchors, _ = load_allowed_burst_anchors({str(b["match_id"]) for b in win_bouts})
    t0 = time.perf_counter()
    final_clf = fit_single_model(
        win_bouts,
        cal_bouts=win_bouts,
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
        use_state_ctx=False,
        use_state_ctx_val=False,
        diverse_ens_specs=True,
        under_count_weight=1.15,
        dp_l1_weight=0.18,
        em_miss_prob=0.10,
        expanded_cal_grid=True,
        st_cache=st_cache_base,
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
    final_clf.meta["dec10_v8_winner"] = winner_name
    final_clf.meta["dec10_v8_cache_dir"] = str(args.v8_cache_dir.resolve().relative_to(REPO))
    final_clf.meta["dec10_v8_adaptive_15fps"] = True
    final_clf.meta["dec10_train_cal_count"] = len(bouts_410)
    final_clf.meta["dec10_train_cal_streams"] = len({str(b["vid"]) for b in bouts_410})
    final_clf.meta["dec10_matside_count"] = len(st_bouts)
    final_clf.meta["dec10_locked_heldout_overlap"] = 0
    print(f"[dec10_v8] trained final frozen v8 checkpoint on 410 train_cal in {time.perf_counter()-t0:.1f}s", flush=True)

    # Save frozen checkpoint, per-match OOF shards, and consolidated oof_train_cal_410.json
    out_dir: Path = args.out_dir
    model_path = out_dir / "model/temporal_decoder_v8.npz"
    final_clf.save(model_path)
    (out_dir / "model/temporal_decoder_v8.json").write_text(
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
            "lofo_posterior_mean_right": lf["posterior_mean_right"],
            "lofo_posterior_mean_left": lf["posterior_mean_left"],
            "lofo_p_zero_right": lf["p_zero_right"],
            "lofo_p_zero_left": lf["p_zero_left"],
        })
    oof_payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "winner": winner_name,
        "config": win_cfg,
        "model_path": str(model_path.relative_to(REPO)),
        "cache_dir": str(args.v8_cache_dir.resolve().relative_to(REPO)),
        "train_cal_count": len(oof_matches),
        "unique_streams": len({m["video_id"] for m in oof_matches}),
        "locked_heldout_overlap": 0,
        "stream_5fold_summary": win_res["stream_5fold"]["metrics"]["overall_410"],
        "lofo_4fold_summary": win_res["lofo_4fold"]["metrics"]["overall_410"],
        "matches": oof_matches,
    }
    oof_path = out_dir / "oof_train_cal_410.json"
    oof_path.write_text(json.dumps(oof_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[dec10_v8] wrote {oof_path} ({oof_path.stat().st_size:,} bytes) and {model_path}", flush=True)

    # Nested Multi-Perception Pure-CV Ensemble (v8 15fps + v7 6fps + v5 student_v2)
    print("[dec10_v8] running Nested Multi-Perception Pure-CV Ensembles...", flush=True)
    v7_s5_preds = {
        p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
        for p in (DEFAULT_V7_DIR / "shards").glob("*.json")
    }
    v7_lf_preds = {
        p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
        for p in (DEFAULT_V7_DIR / "shards_lofo").glob("*.json")
    }
    v8_s5_preds = {r["match_id"]: _extract_model_pred_from_row(r) for r in win_res["stream_5fold"]["rows"]}
    v8_lf_preds = {r["match_id"]: _extract_model_pred_from_row(r) for r in win_res["lofo_4fold"]["rows"]}
    v5_preds = {
        p.stem: _extract_model_pred_from_shard(json.loads(p.read_text(encoding="utf-8")))
        for p in DEFAULT_V5_SHARDS_DIR.glob("*.json")
    }

    cal216_rows = [r for r in rows_410 if r.get("legacy_split") == "calibration_v24"]
    assert len(cal216_rows) == 216
    assert all(str(r["match_id"]) in v5_preds for r in cal216_rows)

    grp_stream5 = lambda r: f"fold_{fold_of_stream[str(r['video_id'])]}"
    grp_lovo = lambda r: str(r["video_id"])
    grp_lofo = lambda r: str(r["hud_template"])

    ensembles: dict[str, Any] = {
        "cal216_v5_alone": _eval_pred_map(
            cal216_rows, {str(r["match_id"]): (v5_preds[str(r["match_id"])]["pts_r"], v5_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
        ),
        "cal216_v7_s5_alone": _eval_pred_map(
            cal216_rows, {str(r["match_id"]): (v7_s5_preds[str(r["match_id"])]["pts_r"], v7_s5_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
        ),
        "cal216_v8_s5_alone": _eval_pred_map(
            cal216_rows, {str(r["match_id"]): (v8_s5_preds[str(r["match_id"])]["pts_r"], v8_s5_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
        ),
        "cal216_v7_lofo_alone": _eval_pred_map(
            cal216_rows, {str(r["match_id"]): (v7_lf_preds[str(r["match_id"])]["pts_r"], v7_lf_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
        ),
        "cal216_v8_lofo_alone": _eval_pred_map(
            cal216_rows, {str(r["match_id"]): (v8_lf_preds[str(r["match_id"])]["pts_r"], v8_lf_preds[str(r["match_id"])]["pts_l"]) for r in cal216_rows}
        ),
        # Cal v2.4 (216) 3-perception ensembles: v5 + v7 + v8
        "cal216_v5_v7_v8_mappost_lovo": run_strict_nested_ensemble(
            cal216_rows, ["v5", "v7", "v8"], {"v5": v5_preds, "v7": v7_s5_preds, "v8": v8_s5_preds}, grp_lovo, method="map_posterior"
        ),
        "cal216_v5_v7_v8_post_lovo": run_strict_nested_ensemble(
            cal216_rows, ["v5", "v7", "v8"], {"v5": v5_preds, "v7": v7_s5_preds, "v8": v8_s5_preds}, grp_lovo, method="posterior_mean"
        ),
        "cal216_v5_v7_v8_mappost_s5": run_strict_nested_ensemble(
            cal216_rows, ["v5", "v7", "v8"], {"v5": v5_preds, "v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="map_posterior"
        ),
        "cal216_v5_v7_v8_post_s5": run_strict_nested_ensemble(
            cal216_rows, ["v5", "v7", "v8"], {"v5": v5_preds, "v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="posterior_mean"
        ),
        # Cal v2.4 (216) 2-perception ensembles
        "cal216_v5_v8_mappost_lovo": run_strict_nested_ensemble(
            cal216_rows, ["v5", "v8"], {"v5": v5_preds, "v8": v8_s5_preds}, grp_lovo, method="map_posterior"
        ),
        "cal216_v5_v8_post_lovo": run_strict_nested_ensemble(
            cal216_rows, ["v5", "v8"], {"v5": v5_preds, "v8": v8_s5_preds}, grp_lovo, method="posterior_mean"
        ),
        "cal216_v7_v8_mappost_s5": run_strict_nested_ensemble(
            cal216_rows, ["v7", "v8"], {"v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="map_posterior"
        ),
        "cal216_v7_v8_post_s5": run_strict_nested_ensemble(
            cal216_rows, ["v7", "v8"], {"v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="posterior_mean"
        ),
        "cal216_v7_v8_mappost_lofo": run_strict_nested_ensemble(
            cal216_rows, ["v7", "v8"], {"v7": v7_lf_preds, "v8": v8_lf_preds}, grp_lofo, method="map_posterior"
        ),
        "cal216_v7_v8_post_lofo": run_strict_nested_ensemble(
            cal216_rows, ["v7", "v8"], {"v7": v7_lf_preds, "v8": v8_lf_preds}, grp_lofo, method="posterior_mean"
        ),
        # Full 410 train_cal ensembles: v7 + v8
        "all410_v7_v8_mappost_s5": run_strict_nested_ensemble(
            rows_410, ["v7", "v8"], {"v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="map_posterior"
        ),
        "all410_v7_v8_post_s5": run_strict_nested_ensemble(
            rows_410, ["v7", "v8"], {"v7": v7_s5_preds, "v8": v8_s5_preds}, grp_stream5, method="posterior_mean"
        ),
        "all410_v7_v8_mappost_lofo": run_strict_nested_ensemble(
            rows_410, ["v7", "v8"], {"v7": v7_lf_preds, "v8": v8_lf_preds}, grp_lofo, method="map_posterior"
        ),
        "all410_v7_v8_post_lofo": run_strict_nested_ensemble(
            rows_410, ["v7", "v8"], {"v7": v7_lf_preds, "v8": v8_lf_preds}, grp_lofo, method="posterior_mean"
        ),
    }

    for k in (
        "cal216_v5_v7_v8_mappost_lovo",
        "cal216_v5_v7_v8_post_lovo",
        "cal216_v5_v7_v8_mappost_s5",
        "cal216_v5_v7_v8_post_s5",
        "cal216_v5_v8_mappost_lovo",
        "all410_v7_v8_mappost_s5",
        "all410_v7_v8_post_s5",
        "all410_v7_v8_mappost_lofo",
        "all410_v7_v8_post_lofo",
    ):
        e = ensembles[k]
        print(
            f"  [ens] {k:28s} | nested={e['strict_nested_oof']['mean_mae']:.4f} "
            f"(Ex={e['strict_nested_oof']['exact_pct']:.1f}% <=2={e['strict_nested_oof']['le2_pct']:.1f}% >2={e['strict_nested_oof']['big_misses_gt2']}) "
            f"| zero_param={e['zero_param_equal']['mean_mae']:.4f}",
            flush=True,
        )

    v7_eval_ref = json.loads(DEFAULT_V7_EVAL_JSON.read_text(encoding="utf-8"))["ablations"]["v7a"]
    s3a_path = args.goal_dir / "stage3a_tta_ablation.json"
    s3b_path = args.goal_dir / "stage3b_cache_build_summary.json"
    s3a_data = json.loads(s3a_path.read_text(encoding="utf-8")) if s3a_path.is_file() else None
    s3b_data = json.loads(s3b_path.read_text(encoding="utf-8")) if s3b_path.is_file() else None

    eval_report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "pin_dataset": str(GOLD_PIN_PATH.relative_to(REPO)),
        "v8_cache_dir": str(args.v8_cache_dir.resolve().relative_to(REPO)),
        "train_cal_count": len(bouts_410),
        "unique_streams": len({str(b["vid"]) for b in bouts_410}),
        "matside_count": len(st_bouts),
        "locked_heldout_overlap": 0,
        "api_cost_usd": 0.0,
        "selected_winner": winner_name,
        "winner_config": win_cfg,
        "model_checkpoint": str(model_path.relative_to(REPO)),
        "oof_predictions_path": str(oof_path.relative_to(REPO)),
        "stage3a_tta_ablation": s3a_data,
        "stage3b_cache_build": s3b_data,
        "v7a_reference": v7_eval_ref,
        "ablations": {
            k: {
                "config": v["config"],
                "stream_5fold": v["stream_5fold"]["metrics"],
                "lofo_4fold": v["lofo_4fold"]["metrics"],
            }
            for k, v in ablation_results.items()
        },
        "multi_perception_ensembles": ensembles,
    }

    args.goal_dir.mkdir(parents=True, exist_ok=True)
    eval_json = args.goal_dir / "track3_v8_pure_cv_eval.json"
    eval_md = args.goal_dir / "track3_v8_pure_cv_eval.md"
    eval_json.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    eval_md.write_text(render_v8_markdown(eval_report), encoding="utf-8")
    print(f"[dec10_v8] wrote {eval_json} and {eval_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
