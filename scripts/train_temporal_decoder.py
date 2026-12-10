#!/usr/bin/env python3
"""Train, cross-validate (12-fold LOVO + 4-fold LOFO), and export the Pure-CV Temporal IBJJF Match Decoder v2.

Evaluates all ablations strictly out-of-fold on the 254 cached calibration bouts (never accessing heldout),
integrates Exact Constrained Forward-Backward Lattice EM (latent-lag & multi-instance HUD jump decomposition),
5-level Binary-Tree Differentiable 1D-Convolution DP Score Loss, IBJJF 3.0s Positional-Progression Combo NMS,
cross-arm simultaneous co-occurrence potentials, and within-fold inner-OOF supervised `r_emb` projection.

Writes venue-held-out (12-fold LOVO) benchmark shards + summary.json + ablation_report.json to
`benchmarks/scoreboard_v2/cloud_runs/cache_v23_fx2_temporal_v2/`, verifies PyTorch-to-NumPy numerical parity,
and saves the runtime NumPy checkpoint to `data/runtime/models/temporal_decoder_v1/temporal_decoder_v1.npz`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "scripts"))

from eval_event_level import match_events
from rollmetrics.video.cv_batch_job import aggregate_shard_results, evaluate_bout_result
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.feature_extractor import mask_version_for_uri
from rollmetrics.video.temporal_match_decoder import (
    BURST_STATS_DIM,
    CORE_FEAT_DIM,
    DEFAULT_TEMPORAL_MODEL_REL,
    P4_BOUT_DELTA_DIM,
    P4_HEAD_DIM,
    P4_SEQ_CHANNELS,
    P7_INV4_DIM,
    SEQ_BASE_CHANNELS,
    SEQ_CHANNELS,
    STATE_CTX_VAL_IDX,
    CandidateRaiseEpisode,
    NumpyTemporalEpisodeClassifier,
    SoftIBJJFStateGraph,
    StateGraphTrajectory,
    TemporalDecoderSettings,
    apply_cross_arm_cooccurrence_potentials,
    apply_logit_calibration,
    apply_pillar7_coverage_guard,
    apply_soft_state_graph_potentials,
    attach_state_context_to_episodes,
    build_bout_p4_head_inputs,
    build_bout_p7_head_inputs,
    build_tally_from_episode_posteriors,
    cluster_arm_episodes,
    compute_pillar4_kinematics,
    compute_pillar7_coverage,
    decode_joint_order_bayes,
    exact_dp_arm_posterior,
    extract_candidate_episodes,
    extract_occluded_position_episodes,
    legal_median,
)

_V24_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.4/dataset_hd_cal_verified.jsonl"
_V23_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
_V22_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"
DEFAULT_DATASET = _V24_DATASET if _V24_DATASET.is_file() else (_V23_DATASET if _V23_DATASET.is_file() else _V22_DATASET)
DEFAULT_IDS_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards"
DEFAULT_CACHE_DIR = REPO / "data/runtime/feature_cache/fx2-wide-prox-raise-6fps"
EV_LABELS_PATH = REPO / "knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl"
TRAIN_EV_LABELS_PATH = REPO / "knowledge_base/evals/scoreboard_v2/train_v1/event_labels_train_v1.jsonl"
HAND_LABELS_PATH = REPO / "knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"
PRELABELS_PATH = REPO / "data/runtime/hand_crops/vlm_pilot_v1/prelabels_v1.jsonl"

NEG_INF = -1e18

FAST_NPZ_KEYS: tuple[str, ...] = (
    "meta_json", "t", "cut_score", "thumb",
    "det_off", "det_xyxy", "det_tid", "det_conf", "det_dark",
    "ref_tid", "ath_tid", "ath_box", "sam_used",
    "ath_kp", "ath_sc", "ath_has_pose",
    "ref_box", "ref_crop", "ref_kp", "ref_sc", "ref_has_kp",
    "r_frame", "r_arm", "r_strict", "r_mp_found", "r_mp_lms",
    "r_tile_ok", "r_tile_center", "r_tile_side", "r_pv", "r_ps", "r_emb",
    "dr_t", "dr_episode", "dr_arm", "dr_mp_lms", "dr_tile_ok", "dr_pv", "dr_ps", "dr_emb",
)

NON_POINT_BURST_LABELS: frozenset[str] = frozenset({
    "advantage", "penalty", "fist", "open_palm", "procedural",
    "not_signal", "winner_raise", "cancel_score", "deduction", "dq", "other_mat_ref",
})


def _ep_time(ep: CandidateRaiseEpisode) -> float:
    return float(ep.t_award) if ep.t_award > 0.0 else float(ep.t0)


def fast_load_bout_features(path: Path) -> BoutFeatures:
    """Loads numeric arrays needed for scoring while skipping compressed JPEG/polygon blobs."""
    with np.load(str(path), allow_pickle=False) as z:
        files = set(z.files)
        arrays = {k: z[k] for k in FAST_NPZ_KEYS if k in files and k != "meta_json"}
        meta = json.loads(bytes(z["meta_json"]).decode("utf-8")) if "meta_json" in files else {}
    return BoutFeatures(arrays=arrays, meta=meta)


def load_calibration_bouts(dataset_path: Path, ids_dir: Path) -> list[dict[str, Any]]:
    """Loads strictly calibration-split rows matching the 254 benchmark IDs (zero heldout access)."""
    keep = {p.stem for p in ids_dir.glob("*.json")}
    rows: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("split") or "") != "calibration":
            raise ValueError(f"Refusing non-calibration row: {row.get('match_id')} (split={row.get('split')})")
        if row["match_id"] in keep:
            rows.append(row)
    rows.sort(key=lambda r: str(r["match_id"]))
    return rows


def resolve_bout_npz_path(row: dict[str, Any], cache_dir: Path) -> Path:
    """Resolves per-row features.npz across direct mask dirs or extractor-version roots (`hudmask_v1` / `hudmask_v2`)."""
    mid = str(row["match_id"])
    mv = mask_version_for_uri(str(row.get("gcs_masked_uri") or ""))
    raw_field_mv = str(row.get("mask_version") or "").strip()
    if raw_field_mv.startswith("hudmask_"):
        field_mv = raw_field_mv
    elif raw_field_mv.startswith("v"):
        field_mv = f"hudmask_{raw_field_mv}"
    else:
        field_mv = ""
    candidates: list[str] = []
    for cand_mv in (mv, field_mv, "hudmask_v2", "hudmask_v1"):
        if cand_mv and cand_mv not in candidates:
            candidates.append(cand_mv)
    for cand_mv in candidates:
        root = cache_dir if (cache_dir / cand_mv).is_dir() else cache_dir.parent
        versioned = root / cand_mv / mid / "features.npz"
        if versioned.is_file():
            return versioned
    direct = cache_dir / mid / "features.npz"
    if direct.is_file():
        return direct
    root = cache_dir if (cache_dir / mv).is_dir() else cache_dir.parent
    return root / mv / mid / "features.npz"


def load_v24_clean_metadata(v24_path: Path | None = None) -> tuple[set[str], set[str], dict[str, tuple[int, int]]]:
    """Loads v2.4 verification flags: `(ocr_clean_mids, gold_clean_mids, verified_pts_by_mid)`."""
    path = v24_path if (v24_path is not None and v24_path.is_file()) else _V24_DATASET
    ocr_clean: set[str] = set()
    gold_clean: set[str] = set()
    verified_pts: dict[str, tuple[int, int]] = {}
    if not path.is_file():
        return ocr_clean, gold_clean, verified_pts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        mid = str(row.get("match_id") or "")
        if not mid:
            continue
        if bool(row.get("ocr_verified_clean", False)):
            ocr_clean.add(mid)
        if bool(row.get("gold_hd_singlecam_ocr_clean", False)):
            gold_clean.add(mid)
        va = row.get("in_clip_verified_points_a")
        vb = row.get("in_clip_verified_points_b")
        if va is not None and vb is not None:
            verified_pts[mid] = (int(va), int(vb))
    return ocr_clean, gold_clean, verified_pts


def compute_score_distribution(
    shards: list[dict[str, Any]],
    keep_mids: set[str] | None = None,
) -> dict[str, Any]:
    """Computes Mean MAE, Median, p75, p90, p95, Exact %, <=1pt %, <=2pt % on a shard slice."""
    sub = [s for s in shards if keep_mids is None or str(s["match_id"]) in keep_mids]
    if not sub:
        return {
            "n": 0,
            "mean_mae": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "exact_count": "0/0",
            "exact_pct": 0.0,
            "le1_pct": 0.0,
            "le2_pct": 0.0,
        }
    arr = np.array([float(s["pts_mae_best_side"]) for s in sub], dtype=np.float64)
    n = len(arr)
    n_exact = int(np.sum(arr == 0.0))
    return {
        "n": n,
        "mean_mae": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "exact_count": f"{n_exact}/{n}",
        "exact_pct": round(100.0 * n_exact / n, 1),
        "le1_pct": round(100.0 * float(np.mean(arr <= 1.0)), 1),
        "le2_pct": round(100.0 * float(np.mean(arr <= 2.0)), 1),
    }


def load_refined_train_events(allowed_mids: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Loads sub-second refined HUD events strictly restricted to `allowed_mids` (training-fold supervision only)."""
    ev_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev_path in (EV_LABELS_PATH, TRAIN_EV_LABELS_PATH):
        if not ev_path.is_file():
            continue
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            mid = str(e.get("match_id") or "")
            if mid in allowed_mids and e.get("kind") == "points" and int(e.get("value", 0)) > 0:
                ev_by_mid[mid].append({
                    "t": float(e["hud_t"]),
                    "side": e["side"],
                    "value": int(e["value"]),
                    "merged": bool(e.get("merged", False)),
                })
    for evs in ev_by_mid.values():
        evs.sort(key=lambda x: float(x["t"]))
    return ev_by_mid


def load_allowed_burst_anchors(
    allowed_mids: set[str],
) -> tuple[dict[tuple[str, str], list[tuple[float, float, str]]], set[str]]:
    """Loads burst labels restricted strictly to `allowed_mids` so fold filtering guarantees zero leakage."""
    burst_by_mid_arm: dict[tuple[str, str], list[tuple[float, float, str]]] = defaultdict(list)
    human_mids: set[str] = set()

    if HAND_LABELS_PATH.is_file():
        hb_latest: dict[str, dict[str, Any]] = {}
        for line in HAND_LABELS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                mid_raw = str(d.get("match_id") or str(d.get("burst_id", "")).split("__")[0].split("@")[0])
                human_mids.add(mid_raw)
                if mid_raw in allowed_mids:
                    hb_latest[str(d["burst_id"])] = d
        for d in hb_latest.values():
            mid_b = str(d.get("match_id") or "")
            arm_b = str(d.get("arm") or "")
            lbl_b = str(d.get("label") or "")
            if mid_b in allowed_mids and arm_b in ("left", "right") and lbl_b != "skip":
                burst_by_mid_arm[(mid_b, arm_b)].append((float(d.get("t0", 0.0)), float(d.get("t1", 0.0)), lbl_b))

    if PRELABELS_PATH.is_file():
        pl_latest: dict[str, dict[str, Any]] = {}
        for line in PRELABELS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                bid = str(d.get("burst_id") or "")
                mid_b = bid.split("@")[0]
                if mid_b in allowed_mids:
                    pl_latest[bid] = d
        for bid, d in pl_latest.items():
            if d.get("route") != "accept" or float(d.get("confidence", 0.0)) < 0.88:
                continue
            parts = bid.split("@")
            if len(parts) >= 4:
                mid_b, arm_b, t_c = parts[0], parts[2], float(parts[3])
                if mid_b in allowed_mids and arm_b in ("left", "right") and (mid_b, arm_b) not in burst_by_mid_arm:
                    burst_by_mid_arm[(mid_b, arm_b)].append((t_c - 1.2, t_c + 1.2, str(d.get("signal") or "")))

    return burst_by_mid_arm, human_mids


def _row_video_height(row: dict[str, Any]) -> int | None:
    for key in ("hd_height", "height", "video_height"):
        val = row.get(key)
        if val is None or val == "":
            continue
        try:
            h = int(val)
        except (TypeError, ValueError):
            continue
        if h > 0:
            return h
    return None


def _prepare_bout_worker(task: tuple[dict[str, Any], Path, list[dict[str, Any]] | None, float]) -> dict[str, Any]:
    row, cache_dir, refined_evs, merge_gap_sec = task
    refined_map = {str(row["match_id"]): refined_evs} if refined_evs is not None else None
    return prepare_bout_record(row, cache_dir, refined_evs_map=refined_map, merge_gap_sec=merge_gap_sec)


def prepare_bouts_parallel(
    rows: list[dict[str, Any]],
    cache_dir: Path,
    *,
    refined_evs_map: dict[str, list[dict[str, Any]]] | None = None,
    merge_gap_sec: float = 1.6,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Prepares bout records in parallel across CPU workers when `workers > 1`."""
    if workers <= 1 or len(rows) < 8:
        return [prepare_bout_record(r, cache_dir, refined_evs_map=refined_evs_map, merge_gap_sec=merge_gap_sec) for r in rows]
    tasks = [
        (r, cache_dir, (refined_evs_map.get(str(r["match_id"])) if refined_evs_map is not None else None), merge_gap_sec)
        for r in rows
    ]
    eff_workers = max(1, min(int(workers), len(tasks)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers) as pool:
        return list(pool.map(_prepare_bout_worker, tasks, chunksize=4))


def load_extra_train_bouts(
    dataset_paths: list[Path],
    cache_dir: Path,
    forbidden_video_ids: set[str],
    *,
    merge_gap_sec: float = 1.6,
    min_height: int = 720,
    min_ref_vis: float = 0.0,
    filter_zero_signal: bool = False,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Loads strictly `split == 'train'` >= 720p rows across one or more manifests with zero calibration venue overlap."""
    rows_to_prep: list[dict[str, Any]] = []
    seen_mids: set[str] = set()
    for dataset_path in dataset_paths:
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Extra train dataset not found: {dataset_path}")
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("split") or "") != "train":
                raise ValueError(
                    f"Refusing non-train row in extra train dataset: {row.get('match_id')} (split={row.get('split')})"
                )
            vid = str(row.get("video_id") or "")
            if vid in forbidden_video_ids:
                raise ValueError(f"Train-calibration venue leakage detected for video_id={vid}")
            h = _row_video_height(row)
            if min_height > 0 and h is not None and h < min_height:
                continue
            mid = str(row["match_id"])
            if mid in seen_mids:
                continue
            if resolve_bout_npz_path(row, cache_dir).is_file():
                seen_mids.add(mid)
                rows_to_prep.append(row)
    allowed_extra_mids = {str(r["match_id"]) for r in rows_to_prep}
    refined_extra = load_refined_train_events(allowed_extra_mids)
    prepped = prepare_bouts_parallel(
        rows_to_prep,
        cache_dir,
        refined_evs_map=refined_extra,
        merge_gap_sec=merge_gap_sec,
        workers=workers,
    )
    out: list[dict[str, Any]] = []
    dropped_vis, dropped_sig = 0, 0
    for b in prepped:
        b["is_extra_train"] = True
        if min_ref_vis > 0.0:
            rtid = b["bf"].arrays["ref_tid"]
            vis = float(np.mean(rtid >= 0)) if len(rtid) > 0 else 0.0
            if vis < min_ref_vis:
                dropped_vis += 1
                continue
        if filter_zero_signal and (int(b["ga"]) + int(b["gb"]) >= 4):
            has_sig = any(float(ep.p_pts_top3) >= 0.30 for ep in b["episodes"])
            if not has_sig:
                dropped_sig += 1
                continue
        out.append(b)
    if dropped_vis or dropped_sig:
        print(
            f"[extra_train_filter] kept {len(out)}/{len(prepped)} extra train bouts "
            f"(dropped low_vis<{min_ref_vis:.2f}: {dropped_vis}, zero_signal: {dropped_sig})",
            flush=True,
        )
    return out


def prepare_unlabeled_bout_record(
    row: dict[str, Any],
    cache_dir: Path,
    *,
    merge_gap_sec: float = 1.6,
) -> dict[str, Any]:
    """Lightweight episode extractor for unlabeled matside bouts (drops frame arrays to keep RAM low)."""
    mid = str(row["match_id"])
    bf = fast_load_bout_features(resolve_bout_npz_path(row, cache_dir))
    fps = float(bf.meta.get("fps", 6.0))
    sg = SoftIBJJFStateGraph.run_on_arrays(bf.arrays, bf.frame_hw, fps=fps)
    p4_kin = compute_pillar4_kinematics(bf.arrays, bf.frame_hw, fps=fps)
    p7_cov = compute_pillar7_coverage(bf.arrays, bf.frame_hw, fps=fps, p4_kin=p4_kin)
    episodes, _ = extract_candidate_episodes(
        bf.arrays,
        bf.frame_hw,
        fps=fps,
        state_graph=sg,
        p4_kin=p4_kin,
        p7_cov=p7_cov,
        merge_gap_sec=merge_gap_sec,
        include_occluded_transitions=False,
    )
    return {
        "match_id": mid,
        "vid": str(row.get("video_id") or row.get("event_id") or ""),
        "episodes": episodes,
    }


def _prepare_unlabeled_worker(task: tuple[dict[str, Any], Path, float]) -> dict[str, Any]:
    row, cache_dir, merge_gap_sec = task
    return prepare_unlabeled_bout_record(row, cache_dir, merge_gap_sec=merge_gap_sec)


def load_self_train_bouts(
    dataset_paths: list[Path],
    cache_dir: Path,
    forbidden_video_ids: set[str],
    *,
    merge_gap_sec: float = 1.6,
    min_height: int = 720,
    workers: int = 1,
    max_bouts: int = 0,
) -> list[dict[str, Any]]:
    """Loads strictly unlabeled/train >=720p matside bouts across one or more manifests with zero calibration venue overlap."""
    rows_to_prep: list[dict[str, Any]] = []
    seen_mids: set[str] = set()
    for dataset_path in dataset_paths:
        if "heldout" in str(dataset_path).lower():
            raise ValueError(f"Refusing heldout self-train dataset path: {dataset_path}")
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Self-train dataset not found: {dataset_path}")
        for line in dataset_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            split = str(row.get("split") or "").strip().lower()
            if split not in ("train_unlabeled", "train"):
                raise ValueError(
                    f"Refusing non-train_unlabeled row in self-train dataset: {row.get('match_id')} (split={split})"
                )
            vid = str(row.get("video_id") or row.get("event_id") or "")
            if vid in forbidden_video_ids:
                raise ValueError(f"Self-train vs calibration venue leakage detected for video_id={vid}")
            h = _row_video_height(row)
            if min_height > 0 and h is not None and h < min_height:
                continue
            mid = str(row["match_id"])
            if mid in seen_mids:
                continue
            if resolve_bout_npz_path(row, cache_dir).is_file():
                seen_mids.add(mid)
                rows_to_prep.append(row)
                if max_bouts > 0 and len(rows_to_prep) >= max_bouts:
                    break
        if max_bouts > 0 and len(rows_to_prep) >= max_bouts:
            break
    if not rows_to_prep:
        return []
    if workers <= 1 or len(rows_to_prep) < 8:
        return [prepare_unlabeled_bout_record(r, cache_dir, merge_gap_sec=merge_gap_sec) for r in rows_to_prep]
    tasks = [(r, cache_dir, merge_gap_sec) for r in rows_to_prep]
    eff_workers = max(1, min(int(workers), len(tasks)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers) as pool:
        return list(pool.map(_prepare_unlabeled_worker, tasks, chunksize=8))


def build_unlabeled_feature_cache(
    st_bouts: list[dict[str, Any]],
    *,
    use_p6: bool,
    use_sg: bool,
    use_burst_stats: bool,
    pose_mp_only: bool,
    use_state_ctx: bool = False,
    use_state_ctx_val: bool = False,
) -> dict[str, Any]:
    """Pre-extracts dense NumPy arrays for unlabeled self-training episodes once across all CV folds."""
    all_eps = [ep for b in st_bouts for ep in b["episodes"]]
    if not all_eps:
        return {"n": 0}
    feats = [
        _featurize_episode(
            ep,
            use_p6=use_p6,
            use_sg=use_sg,
            use_burst_stats=use_burst_stats,
            pose_mp_only=pose_mp_only,
            use_state_ctx=use_state_ctx,
            use_state_ctx_val=use_state_ctx_val,
        )
        for ep in all_eps
    ]
    tab_raw = np.stack([f[0] for f in feats]).astype(np.float32)
    seq = np.stack([f[1] for f in feats]).astype(np.float32)
    val = np.stack([f[2] for f in feats]).astype(np.float32)
    emb = np.stack([ep.emb for ep in all_eps]).astype(np.float32)
    has_tile = np.array([bool(ep.has_tile) for ep in all_eps], dtype=bool)
    p6_outlier = np.array([bool(ep.p6_outlier) for ep in all_eps], dtype=bool)
    adv_c8 = np.array([float(ep.core_feats[8]) for ep in all_eps], dtype=np.float32)
    nonpt_c910 = np.array([float(ep.core_feats[9] + ep.core_feats[10]) for ep in all_eps], dtype=np.float32)
    p4_bout_mat = np.concatenate([build_bout_p4_head_inputs(b["episodes"]) for b in st_bouts if b["episodes"]], axis=0).astype(np.float32)
    p7_bout_mat = np.concatenate([build_bout_p7_head_inputs(b["episodes"]) for b in st_bouts if b["episodes"]], axis=0).astype(np.float32)
    bout_slices: list[tuple[int, int, list[int], list[int], list[float], list[float]]] = []
    cur = 0
    for b in st_bouts:
        eps_b = b["episodes"]
        n_b = len(eps_b)
        r_idx = [cur + i for i, ep in enumerate(eps_b) if ep.arm == "right"]
        l_idx = [cur + i for i, ep in enumerate(eps_b) if ep.arm == "left"]
        r_t = [_ep_time(eps_b[i - cur]) for i in r_idx]
        l_t = [_ep_time(eps_b[i - cur]) for i in l_idx]
        bout_slices.append((cur, cur + n_b, r_idx, l_idx, r_t, l_t))
        cur += n_b
    return {
        "n": len(all_eps),
        "n_bouts": len(st_bouts),
        "tab_raw": tab_raw,
        "seq": seq,
        "val": val,
        "emb": emb,
        "has_tile": has_tile,
        "p6_outlier": p6_outlier,
        "adv_c8": adv_c8,
        "nonpt_c910": nonpt_c910,
        "p4_bout_mat": p4_bout_mat,
        "p7_bout_mat": p7_bout_mat,
        "bout_slices": bout_slices,
    }


def _resolve_npz_from_dirs(row: dict[str, Any], cache_dir: Path | list[Path]) -> Path:
    if isinstance(cache_dir, list):
        for cd in cache_dir:
            p = resolve_bout_npz_path(row, cd)
            if p.is_file():
                return p
        raise FileNotFoundError(f"Could not locate features.npz for {row.get('match_id')} in {cache_dir}")
    return resolve_bout_npz_path(row, cache_dir)


def prepare_bout_record(
    row: dict[str, Any],
    cache_dir: Path | list[Path],
    *,
    refined_evs_map: dict[str, list[dict[str, Any]]] | None = None,
    merge_gap_sec: float = 1.6,
) -> dict[str, Any]:
    """Runs SoftIBJJFStateGraph + episode extraction and prepares legacy greedy + training HUD events."""
    mid = str(row["match_id"])
    t0 = time.perf_counter()
    bf = fast_load_bout_features(_resolve_npz_from_dirs(row, cache_dir))
    fps = float(bf.meta.get("fps", 6.0))
    sg = SoftIBJJFStateGraph.run_on_arrays(bf.arrays, bf.frame_hw, fps=fps)
    p4_kin = compute_pillar4_kinematics(bf.arrays, bf.frame_hw, fps=fps)
    p7_cov = compute_pillar7_coverage(bf.arrays, bf.frame_hw, fps=fps, p4_kin=p4_kin)
    episodes, _ = extract_candidate_episodes(
        bf.arrays,
        bf.frame_hw,
        fps=fps,
        state_graph=sg,
        p4_kin=p4_kin,
        p7_cov=p7_cov,
        merge_gap_sec=merge_gap_sec,
        include_occluded_transitions=False,
    )
    occ_episodes = extract_occluded_position_episodes(bf.arrays, bf.frame_hw, fps, sg, p4_kin, p7_cov, episodes)
    state_changes = row.get("state_changes")
    res_h = row.get("resolution_height") or _row_video_height(row)
    age_grp = row.get("age_group")
    cam_bkt = row.get("camera_angle_bucket")
    if state_changes is not None or res_h is not None or age_grp is not None or cam_bkt is not None:
        attach_state_context_to_episodes(
            episodes,
            state_changes,
            resolution_height=int(res_h) if res_h is not None else None,
            age_group=str(age_grp) if age_grp is not None else None,
            camera_angle_bucket=str(cam_bkt) if cam_bkt is not None else None,
        )
        attach_state_context_to_episodes(
            occ_episodes,
            state_changes,
            resolution_height=int(res_h) if res_h is not None else None,
            age_group=str(age_grp) if age_grp is not None else None,
            camera_angle_bucket=str(cam_bkt) if cam_bkt is not None else None,
        )
    prep_sec = time.perf_counter() - t0

    off = float(row.get("start_sec", 0.0))
    if "ground_truth" in row and isinstance(row["ground_truth"], dict):
        gt_d = row["ground_truth"]
        ga, gb = int(gt_d["points_a"]), int(gt_d["points_b"])
        gt_evs = sorted(
            [
                {
                    "t": float(g["video_sec"]) - off,
                    "side": g.get("athlete") or g.get("side"),
                    "value": int(g["pts_delta"]),
                    "merged": int(g["pts_delta"]) not in (2, 3, 4),
                }
                for g in (gt_d.get("timeline_events") or [])
                if g.get("pts_delta", 0) > 0
            ],
            key=lambda x: x["t"],
        )
    else:
        ga = int(row.get("final_points_a", row.get("in_clip_verified_points_a", 0)))
        gb = int(row.get("final_points_b", row.get("in_clip_verified_points_b", 0)))
        gt_evs = sorted(
            [
                {
                    "t": float(g["t_sec"]),
                    "side": g.get("side") or g.get("athlete"),
                    "value": int(g["value"]),
                    "merged": bool(g.get("merged", False)) or int(g["value"]) not in (2, 3, 4),
                }
                for g in (row.get("scoring_moments") or [])
                if str(g.get("kind", "points")) == "points" and int(g.get("value", 0)) > 0
            ],
            key=lambda x: x["t"],
        )
    train_hud_evs = (
        refined_evs_map[mid]
        if (refined_evs_map is not None and mid in refined_evs_map and sum(x["value"] for x in refined_evs_map[mid]) == ga + gb)
        else gt_evs
    )

    is_clean_atomic = all(not e["merged"] for e in gt_evs) and (sum(e["value"] for e in gt_evs) == ga + gb)

    # Legacy fixed-window [-16s, +3s] greedy labels retained ONLY for A2..A5b ablations
    pairs: list[tuple[float, float, int, int]] = []
    for gi, g in enumerate(gt_evs):
        for ei, ep in enumerate(episodes):
            d = _ep_time(ep) - g["t"]
            if -16.0 <= d <= 3.0:
                pairs.append((-ep.strength, abs(d + 3.5), gi, ei))
    pairs.sort()
    used_g: set[int] = set()
    used_e: set[int] = set()
    y_det = np.full(len(episodes), -1, dtype=np.int32)
    y_val = np.full(len(episodes), -1, dtype=np.int64)

    for _, _, gi, ei in pairs:
        if gi in used_g or ei in used_e:
            continue
        used_g.add(gi)
        used_e.add(ei)
        g = gt_evs[gi]
        y_det[ei] = 1
        if (not g["merged"]) and g["value"] in (2, 3, 4):
            y_val[ei] = g["value"] - 2

    max_merged_t = max((g["t"] for g in gt_evs if g["merged"]), default=-1e9)
    if not is_clean_atomic and gt_evs:
        max_merged_t = max(max_merged_t, max(g["t"] for g in gt_evs))

    for ei, ep in enumerate(episodes):
        if ei in used_e:
            continue
        near_any = any(-22.0 <= (_ep_time(ep) - g["t"]) <= 4.0 for g in gt_evs)
        if (
            ga + gb == 0
            or (is_clean_atomic and not near_any)
            or ((not is_clean_atomic) and _ep_time(ep) > max_merged_t + 5.0 and not near_any)
        ):
            y_det[ei] = 0

    # Precompute reset_evidence_between for all ordered episode pairs in this bout, then release heavy frame arrays
    all_eps_for_cache = sorted([*episodes, *occ_episodes], key=lambda e: e.t0)
    for i_ep in range(len(all_eps_for_cache)):
        for j_ep in range(i_ep + 1, len(all_eps_for_cache)):
            sg.reset_evidence_between(all_eps_for_cache[i_ep].t0, all_eps_for_cache[j_ep].t0)
            sg.reset_evidence_between(_ep_time(all_eps_for_cache[i_ep]), _ep_time(all_eps_for_cache[j_ep]))
    slim_sg = StateGraphTrajectory(
        t=np.zeros(0, dtype=np.float64),
        lifecycle=np.zeros((0, 4), dtype=np.float32),
        position=np.zeros((0, 9), dtype=np.float32),
        top_ema=np.zeros(0, dtype=np.float32),
        reversal_score=np.zeros(0, dtype=np.float32),
        stab_sec=np.zeros(0, dtype=np.float32),
        stalling_sec=np.zeros(0, dtype=np.float32),
        adv_right=sg.adv_right,
        adv_left=sg.adv_left,
        pen_right=sg.pen_right,
        pen_left=sg.pen_left,
        parou_count=sg.parou_count,
        non_point_events=sg.non_point_events,
        non_point_transitions=sg.non_point_transitions,
        _reset_cache=dict(sg._reset_cache),
    )
    n_f = bf.n_frames
    ref_vis_mask = (bf.arrays["ref_tid"] >= 0).astype(np.int8)
    slim_bf = BoutFeatures(
        arrays={"t": np.zeros(n_f, dtype=np.float32), "ref_tid": np.where(ref_vis_mask > 0, 1, -1).astype(np.int32)},
        meta={"fps": fps, "frame_hw": list(bf.frame_hw)},
    )

    return {
        "match_id": mid,
        "row": row,
        "bf": slim_bf,
        "sg": slim_sg,
        "episodes": episodes,
        "occ_episodes": occ_episodes,
        "y_det": y_det,
        "y_val": y_val,
        "fam": str(row["hud_template"]),
        "vid": str(row.get("video_id") or row.get("event_id") or ""),
        "ga": ga,
        "gb": gb,
        "gt_evs": gt_evs,
        "train_hud_evs": train_hud_evs,
        "prep_sec": prep_sec,
    }


# ------------------------------------ Exact Constrained Forward-Backward Lattice EM & Tree Differentiable DP
def arm_lattice_forward_backward(
    clusters: list[dict[str, Any]],
    target_pts: int,
    hud_evs: list[dict[str, Any]],
    *,
    miss_prob: float = 0.10,
    lead_tol: float = 3.8,
) -> tuple[float, np.ndarray]:
    """Vectorized log-space Forward-Backward Lattice DP over `{0, 2, 3, 4}` constrained by monotonic HUD events.

    Decomposes merged scoreboard jumps (`+4, +5, +6, +7, +8, +10, ...`) into legal `{2, 3, 4}` combinations,
    accommodates delayed Smoothcomp table-operator lag (`> 18s`), and models occluded-raise slack (`miss_prob`)
    so off-camera raises never corrupt low-confidence negatives.
    """
    m_cl = len(clusters)
    g_tot = int(target_pts)
    gamma = np.zeros((m_cl, 4), dtype=np.float64)
    if m_cl == 0:
        if g_tot == 0:
            return 0.0, gamma
        return max(1, (g_tot + 3) // 4) * math.log(max(1e-8, miss_prob)), gamma
    if g_tot == 0:
        p0s = np.clip([float(cl["p4"][0]) for cl in clusters], 1e-5, 1.0)
        gamma[:, 0] = 1.0
        return float(np.sum(np.log(p0s))), gamma

    evs = sorted([e for e in hud_evs if int(e["value"]) > 0], key=lambda x: float(x["t"]))
    ev_sum = sum(int(e["value"]) for e in evs)
    checkpoints: list[tuple[float, int]] = []
    running = 0
    for e in evs:
        running = min(g_tot, running + int(e["value"]))
        checkpoints.append((float(e["t"]) + lead_tol, running))
    exact_timeline = (ev_sum == g_tot) and len(evs) > 0
    max_valid_t = (float(evs[-1]["t"]) + lead_tol + 1.0) if exact_timeline else 1e9

    pts_vals = (0, 2, 3, 4)
    log_phi = np.full((m_cl, 4), NEG_INF, dtype=np.float64)
    for k, cl in enumerate(clusters):
        tau = float(cl["t0"])
        p4 = np.clip(np.asarray(cl["p4"], dtype=np.float64), 1e-5, 1.0 - 1e-5)
        p4 /= np.sum(p4)
        log_phi[k, 0] = math.log(p4[0])
        if tau > max_valid_t:
            continue
        for vi in (1, 2, 3):
            v_pts = pts_vals[vi]
            if v_pts > g_tot:
                continue
            best_mult = 0.65 if not evs else 0.0
            for e in evs:
                dt = float(e["t"]) - tau
                if dt < -lead_tol:
                    continue
                if dt <= 18.0:
                    mult = 1.30 * math.exp(-max(0.0, dt - 2.0) / 20.0)
                    if (not e.get("merged", False)) and int(e["value"]) == v_pts:
                        mult *= 2.10
                else:
                    mult = 0.65 * math.exp(-(dt - 18.0) / 55.0)
                best_mult = max(best_mult, mult)
            if best_mult > 0.0:
                log_phi[k, vi] = math.log(p4[vi] * best_mult)

    ops: list[tuple[str, int]] = []
    chk_idx = 0
    n_slack_total = max(1, (g_tot + 2) // 3)
    slack_used = 0
    for k, cl in enumerate(clusters):
        tau = float(cl["t0"])
        while chk_idx < len(checkpoints) and checkpoints[chk_idx][0] < tau:
            _, c_pts = checkpoints[chk_idx]
            need_slots = min(n_slack_total - slack_used, max(1, (c_pts + 3) // 4))
            for _ in range(need_slots):
                ops.append(("slack", 0))
                slack_used += 1
            ops.append(("check", c_pts))
            chk_idx += 1
        ops.append(("cluster", k))
    while chk_idx < len(checkpoints):
        _, c_pts = checkpoints[chk_idx]
        need_slots = min(n_slack_total - slack_used, max(1, (c_pts + 3) // 4))
        for _ in range(need_slots):
            ops.append(("slack", 0))
            slack_used += 1
        ops.append(("check", c_pts))
        chk_idx += 1
    while slack_used < n_slack_total:
        ops.append(("slack", 0))
        slack_used += 1

    n_ops = len(ops)
    alpha = np.full((n_ops + 1, g_tot + 1), NEG_INF, dtype=np.float64)
    alpha[0, 0] = 0.0
    sl_lp = np.array(
        [math.log(1.0 - miss_prob), math.log(miss_prob / 3.0), math.log(miss_prob / 3.0), math.log(miss_prob / 3.0)],
        dtype=np.float64,
    )

    for step, (kind, arg) in enumerate(ops):
        prev = alpha[step]
        if kind == "check":
            cur = np.full(g_tot + 1, NEG_INF, dtype=np.float64)
            cur[arg:] = prev[arg:]
        else:
            lp = log_phi[arg] if kind == "cluster" else sl_lp
            cur = prev + lp[0] if lp[0] > NEG_INF * 0.5 else np.full(g_tot + 1, NEG_INF, dtype=np.float64)
            for vi, vp in ((1, 2), (2, 3), (3, 4)):
                if vp <= g_tot and lp[vi] > NEG_INF * 0.5:
                    cur[vp:] = np.logaddexp(cur[vp:], prev[:-vp] + lp[vi])
        alpha[step + 1] = cur

    log_z = float(alpha[n_ops, g_tot])
    if log_z <= NEG_INF * 0.5 or not np.isfinite(log_z):
        return arm_lattice_forward_backward(clusters, g_tot, [], miss_prob=miss_prob, lead_tol=lead_tol)

    beta = np.full((n_ops + 1, g_tot + 1), NEG_INF, dtype=np.float64)
    beta[n_ops, g_tot] = 0.0
    for step in range(n_ops - 1, -1, -1):
        kind, arg = ops[step]
        nxt = beta[step + 1]
        if kind == "check":
            cur = np.full(g_tot + 1, NEG_INF, dtype=np.float64)
            cur[arg:] = nxt[arg:]
        else:
            lp = log_phi[arg] if kind == "cluster" else sl_lp
            cur = nxt + lp[0] if lp[0] > NEG_INF * 0.5 else np.full(g_tot + 1, NEG_INF, dtype=np.float64)
            for vi, vp in ((1, 2), (2, 3), (3, 4)):
                if vp <= g_tot and lp[vi] > NEG_INF * 0.5:
                    cur[:-vp] = np.logaddexp(cur[:-vp], nxt[vp:] + lp[vi])
        beta[step] = cur

    for step, (kind, arg) in enumerate(ops):
        if kind != "cluster":
            continue
        k = arg
        lp = log_phi[k]
        prev = alpha[step]
        nxt = beta[step + 1]
        log_post = np.full(4, NEG_INF, dtype=np.float64)
        for vi, vp in enumerate(pts_vals):
            if vp <= g_tot and lp[vi] > NEG_INF * 0.5:
                arr_s = (prev + nxt)[0 : g_tot + 1] if vp == 0 else (prev[:-vp] + nxt[vp:])
                m_s = float(np.max(arr_s))
                if m_s > NEG_INF * 0.5:
                    log_post[vi] = lp[vi] + m_s + float(np.log(np.sum(np.exp(arr_s - m_s))))
        m_p = float(np.max(log_post))
        if m_p > NEG_INF * 0.5:
            ex = np.exp(log_post - m_p)
            gamma[k] = ex / np.sum(ex)
        else:
            gamma[k, 0] = 1.0

    return log_z, gamma


def visual_prior_p4(ep: CandidateRaiseEpisode, *, pose_mp_only: bool = False) -> np.ndarray:
    """Initial fold-internal visual prior for Round-0 E-step before neural M-step 1."""
    out_pen = 0.25 if ep.p6_outlier else 1.0
    mp_pt = float(ep.core_feats[28])
    if pose_mp_only:
        wr_up = float(np.clip(ep.core_feats[32], 0.0, 1.2))
        raw_q = np.clip((0.50 * mp_pt + 0.35 * wr_up) * (0.65 + 0.35 * ep.strict_frac) * out_pen, 0.01, 0.92)
        mp_v = np.clip(ep.val_feats[8:11], 0.0, 1.0)
        pv = mp_v + 0.15
    else:
        dual_pen = 0.45 if (ep.dual_strict_frac > 0.45 and float(ep.core_feats[59]) < 0.15) else 1.0
        raw_q = np.clip(
            (0.48 * ep.p_pts_top3 + 0.32 * ep.p_pts_mean + 0.20 * mp_pt)
            * (0.72 + 0.28 * ep.strict_frac)
            * min(1.0, 0.35 + 0.15 * ep.n_r)
            * out_pen
            * dual_pen,
            0.008,
            0.96,
        )
        pv = np.clip(np.asarray(ep.pv_wmean, dtype=np.float64), 0.05, 0.95)
    pv = pv / np.sum(pv)
    return np.array([1.0 - raw_q, raw_q * pv[0], raw_q * pv[1], raw_q * pv[2]], dtype=np.float64)


def compute_fold_em_targets(
    tr_bouts: list[dict[str, Any]],
    prior_p4_map: dict[str, list[np.ndarray]],
    *,
    burst_anchors: dict[tuple[str, str], list[tuple[float, float, str]]] | None = None,
    miss_prob: float = 0.10,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Computes strictly within-fold EM episode posteriors `(gamma4, det_weight, rep_mask, p_right_is_a)`."""
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for b in tr_bouts:
        mid = b["match_id"]
        eps: list[CandidateRaiseEpisode] = b["episodes"]
        n_e = len(eps)
        gamma4 = np.zeros((n_e, 4), dtype=np.float32)
        gamma4[:, 0] = 1.0
        det_w = np.zeros(n_e, dtype=np.float32)
        rep_m = np.zeros(n_e, dtype=np.float32)
        if n_e == 0:
            out[mid] = (gamma4, det_w, rep_m, 0.5)
            continue

        ga, gb = int(b["ga"]), int(b["gb"])
        p4_raw = [np.asarray(p, dtype=np.float64).copy() for p in prior_p4_map[mid]]

        hard_neg = np.zeros(n_e, dtype=bool)
        hard_val = np.full(n_e, -1, dtype=np.int32)
        if burst_anchors is not None:
            for ei, ep in enumerate(eps):
                for bt0, bt1, blbl in burst_anchors.get((mid, ep.arm), ()):
                    if min(ep.t1, bt1) - max(ep.t0, bt0) >= -0.6:
                        if blbl in NON_POINT_BURST_LABELS:
                            p4_raw[ei] = np.array([0.995, 0.002, 0.002, 0.001], dtype=np.float64)
                            hard_neg[ei] = True
                        elif blbl in ("two", "three", "four"):
                            vi = {"two": 0, "three": 1, "four": 2}[blbl]
                            hard_val[ei] = vi
                            q_cur = max(0.75, 1.0 - float(p4_raw[ei][0]))
                            v_vec = np.full(3, 0.02, dtype=np.float64)
                            v_vec[vi] = 0.96
                            p4_raw[ei] = np.array([1.0 - q_cur, q_cur * v_vec[0], q_cur * v_vec[1], q_cur * v_vec[2]], dtype=np.float64)

        r_cl = cluster_arm_episodes([(i, _ep_time(eps[i]), p4_raw[i]) for i in range(n_e) if eps[i].arm == "right"])
        l_cl = cluster_arm_episodes([(i, _ep_time(eps[i]), p4_raw[i]) for i in range(n_e) if eps[i].arm == "left"])

        for cl in r_cl + l_cl:
            rep_m[int(cl["best_ei"])] = 1.0

        if ga == 0 and gb == 0:
            det_w[:] = 1.0
            out[mid] = (gamma4, det_w, rep_m, 0.5)
            continue

        evs = b.get("train_hud_evs") or b["gt_evs"]
        evs_a = [e for e in evs if e["side"] == "A"]
        evs_b = [e for e in evs if e["side"] == "B"]

        lz_ra, g_ra = arm_lattice_forward_backward(r_cl, ga, evs_a, miss_prob=miss_prob)
        lz_lb, g_lb = arm_lattice_forward_backward(l_cl, gb, evs_b, miss_prob=miss_prob)
        lz_rb, g_rb = arm_lattice_forward_backward(r_cl, gb, evs_b, miss_prob=miss_prob)
        lz_la, g_la = arm_lattice_forward_backward(l_cl, ga, evs_a, miss_prob=miss_prob)

        ll0 = lz_ra + lz_lb
        ll1 = lz_rb + lz_la
        m_ll = max(ll0, ll1)
        w0 = math.exp(ll0 - m_ll) / (math.exp(ll0 - m_ll) + math.exp(ll1 - m_ll))
        w1 = 1.0 - w0

        g_r = w0 * g_ra + w1 * g_rb
        g_l = w0 * g_lb + w1 * g_la

        if (ga == 0 and w0 > 0.97) or (gb == 0 and w1 > 0.97):
            for ei in range(n_e):
                if eps[ei].arm == "right":
                    det_w[ei] = 1.0
        if (gb == 0 and w0 > 0.97) or (ga == 0 and w1 > 0.97):
            for ei in range(n_e):
                if eps[ei].arm == "left":
                    det_w[ei] = 1.0

        for cls, gm in ((r_cl, g_r), (l_cl, g_l)):
            for ci, cl in enumerate(cls):
                ei = int(cl["best_ei"])
                post = gm[ci].astype(np.float32)
                if hard_neg[ei]:
                    post = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                elif hard_val[ei] >= 0 and (1.0 - post[0]) >= 0.35:
                    q_p = 1.0 - post[0]
                    post = np.array([post[0], 0.0, 0.0, 0.0], dtype=np.float32)
                    post[1 + hard_val[ei]] = q_p
                gamma4[ei] = post
                q_post = float(1.0 - post[0])
                det_w[ei] = float(0.25 + 0.75 * ((2.0 * q_post - 1.0) ** 2))

        for ei in range(n_e):
            if hard_neg[ei]:
                gamma4[ei] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                det_w[ei] = 1.0

        out[mid] = (gamma4, det_w, rep_m, float(w0))
    return out


class FastTreeDPHelper:
    """5-level Binary-Tree Differentiable 1D-Convolution DP computing exact Expected Best-Side MAE + Slack NLL."""

    def __init__(self, device: str, s_max: int = 36) -> None:
        self.device = device
        self.s_max = s_max
        self.mats: dict[tuple[int, int], torch.Tensor] = {}

    def _get_mat(self, la: int, lb: int) -> torch.Tensor:
        key = (la, lb)
        m = self.mats.get(key)
        if m is None:
            lo = min(self.s_max + 1, la + lb - 1)
            arr = np.zeros((la, lb, lo), dtype=np.float32)
            for i in range(la):
                for j in range(lb):
                    arr[i, j, min(self.s_max, i + j)] = 1.0
            m = torch.from_numpy(arr).to(self.device)
            self.mats[key] = m
        return m

    def forward_loss(
        self,
        p4_ep: torch.Tensor,
        cl_slot_idx: torch.Tensor,
        cl_valid_mask: torch.Tensor,
        gt_a: torch.Tensor,
        gt_b: torch.Tensor,
        gt_max: torch.Tensor,
        gt_min: torch.Tensor,
        w_r_is_a: torch.Tensor,
        under_weight: float = 1.0,
        bout_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        two_b, k_max = cl_slot_idx.shape
        n_bouts = two_b // 2
        dev = p4_ep.device

        p2_k = 1
        while p2_k < max(2, k_max):
            p2_k *= 2

        gathered = p4_ep[cl_slot_idx]
        pad_p4 = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev, dtype=p4_ep.dtype).view(1, 1, 4)
        cl_p4 = torch.where(cl_valid_mask.unsqueeze(-1), gathered, pad_p4)
        if p2_k > k_max:
            cl_p4 = torch.cat([cl_p4, pad_p4.expand(two_b, p2_k - k_max, 4)], dim=1)

        z1 = torch.zeros((two_b, p2_k, 1), device=dev, dtype=p4_ep.dtype)
        cur = torch.cat([cl_p4[:, :, 0:1], z1, cl_p4[:, :, 1:4]], dim=2)

        while cur.shape[1] > 1:
            a = cur[:, 0::2, :]
            b = cur[:, 1::2, :]
            mat = self._get_mat(a.shape[2], b.shape[2])
            cur = torch.einsum("npi,npj,ijk->npk", a, b, mat)

        dp = cur.squeeze(1)
        if dp.shape[1] < self.s_max + 1:
            dp = F.pad(dp, (0, self.s_max + 1 - dp.shape[1]))

        dp_pair = dp.view(n_bouts, 2, self.s_max + 1)
        dp_r, dp_l = dp_pair[:, 0, :], dp_pair[:, 1, :]

        cdf_r = torch.clamp(torch.cumsum(dp_r, dim=1), 0.0, 1.0)
        cdf_l = torch.clamp(torch.cumsum(dp_l, dim=1), 0.0, 1.0)
        cdf_u = cdf_r * cdf_l
        cdf_v = 1.0 - (1.0 - cdf_r) * (1.0 - cdf_l)
        z_col = torch.zeros((n_bouts, 1), device=dev, dtype=p4_ep.dtype)
        pmf_u = cdf_u - torch.cat([z_col, cdf_u[:, :-1]], dim=1)
        pmf_v = cdf_v - torch.cat([z_col, cdf_v[:, :-1]], dim=1)
        grid_s = torch.arange(self.s_max + 1, device=dev, dtype=p4_ep.dtype).unsqueeze(0)
        diff_u = grid_s - gt_max.unsqueeze(1)
        diff_v = grid_s - gt_min.unsqueeze(1)
        if under_weight != 1.0:
            uw = float(under_weight)
            w_u = torch.where(diff_u < 0.0, uw, 1.0)
            w_v = torch.where(diff_v < 0.0, uw, 1.0)
            per_bout_l1 = 0.5 * (
                (pmf_u * w_u * torch.abs(diff_u)).sum(dim=1)
                + (pmf_v * w_v * torch.abs(diff_v)).sum(dim=1)
            )
        else:
            per_bout_l1 = 0.5 * (
                (pmf_u * torch.abs(diff_u)).sum(dim=1)
                + (pmf_v * torch.abs(diff_v)).sum(dim=1)
            )
        if bout_weights is not None:
            bw_sum = torch.clamp(bout_weights.sum(), min=1e-6)
            exp_l1 = (per_bout_l1 * bout_weights).sum() / bw_sum
        else:
            exp_l1 = per_bout_l1.mean()

        sl1 = torch.tensor([0.92, 0.0, 0.030, 0.028, 0.022], device=dev, dtype=p4_ep.dtype)
        m5 = self._get_mat(5, 5)
        sl2 = torch.einsum("i,j,ijk->k", sl1, sl1, m5).view(1, 1, 9).expand(two_b, 1, 9)
        m_sl = self._get_mat(dp.shape[1], 9)
        dp_sl = torch.einsum("npi,npj,ijk->npk", dp.unsqueeze(1), sl2, m_sl).squeeze(1)

        sl_pair = dp_sl.view(n_bouts, 2, self.s_max + 1)
        sl_r, sl_l = sl_pair[:, 0, :], sl_pair[:, 1, :]
        b_idx = torch.arange(n_bouts, device=dev)
        ga_c = torch.clamp(gt_a, 0, self.s_max)
        gb_c = torch.clamp(gt_b, 0, self.s_max)
        like_0 = sl_r[b_idx, ga_c] * sl_l[b_idx, gb_c]
        like_1 = sl_r[b_idx, gb_c] * sl_l[b_idx, ga_c]
        mix_like = w_r_is_a * like_0 + (1.0 - w_r_is_a) * like_1
        per_bout_nll = -torch.log(torch.clamp(mix_like, min=1e-6))
        if bout_weights is not None:
            dp_nll = (per_bout_nll * bout_weights).sum() / torch.clamp(bout_weights.sum(), min=1e-6)
        else:
            dp_nll = per_bout_nll.mean()
        return exp_l1, dp_nll


def fit_supervised_emb_projection(
    tr_eps: list[CandidateRaiseEpisode],
    gamma4_all: np.ndarray,
    *,
    emb_dim: int = 8,
    ridge_lambda: float = 260.0,
    fixed_pca_tail: np.ndarray | None = None,
    extra_emb_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits a regularized supervised Ridge + orthogonal residual-PCA projection `(768, emb_dim)` on `tr_eps`."""
    tile_idx = [i for i, ep in enumerate(tr_eps) if ep.has_tile]
    if not tile_idx:
        return np.zeros((1, 768), np.float32), np.zeros((768, emb_dim), np.float32)

    x_mat = np.stack([tr_eps[i].emb for i in tile_idx]).astype(np.float64)
    mu = x_mat.mean(axis=0, keepdims=True)
    xc = x_mat - mu

    g = gamma4_all[tile_idx].astype(np.float64)
    q_det = 1.0 - g[:, 0:1]
    adv_t = np.array([[float(tr_eps[i].core_feats[8]) * float(g[k, 0])] for k, i in enumerate(tile_idx)], dtype=np.float64)
    nonpt_t = np.array(
        [[float(tr_eps[i].core_feats[9] + tr_eps[i].core_feats[10]) * float(g[k, 0])] for k, i in enumerate(tile_idx)],
        dtype=np.float64,
    )
    y_mat = np.concatenate([q_det, g[:, 1:4], adv_t, nonpt_t], axis=1)
    y_mu = y_mat.mean(axis=0, keepdims=True)
    yc = y_mat - y_mu

    n_sup = min(emb_dim, yc.shape[1])
    a_mat = xc.T @ xc + ridge_lambda * np.eye(768, dtype=np.float64)
    b_mat = xc.T @ yc[:, :n_sup]
    if extra_emb_pack is not None:
        u_emb, u_g4, u_adv, u_nonpt, u_w = extra_emb_pack
        if len(u_emb) > 0 and u_w > 0.0:
            uxc = u_emb.astype(np.float64) - mu
            ug = u_g4.astype(np.float64)
            u_y = np.concatenate(
                [
                    1.0 - ug[:, 0:1],
                    ug[:, 1:4],
                    (u_adv.astype(np.float64) * ug[:, 0])[:, None],
                    (u_nonpt.astype(np.float64) * ug[:, 0])[:, None],
                ],
                axis=1,
            )
            uyc = u_y - y_mu
            a_mat = a_mat + float(u_w) * (uxc.T @ uxc)
            b_mat = b_mat + float(u_w) * (uxc.T @ uyc[:, :n_sup])

    w_sup = np.linalg.solve(a_mat, b_mat)
    proj_sup = xc @ w_sup
    w_sup = w_sup / (np.std(proj_sup, axis=0, keepdims=True) + 1e-5)

    if emb_dim > n_sup:
        if fixed_pca_tail is not None:
            w_pca = fixed_pca_tail.astype(np.float64)
        else:
            q_orth, _ = np.linalg.qr(w_sup)
            x_res = xc - (xc @ q_orth) @ q_orth.T
            _, _, vt = np.linalg.svd(x_res, full_matrices=False)
            w_pca = vt[: (emb_dim - n_sup)].T
            w_pca = w_pca / (np.std(xc @ w_pca, axis=0, keepdims=True) + 1e-5)
        w_out = np.concatenate([w_sup, w_pca], axis=1)
    else:
        w_out = w_sup[:, :emb_dim]
    return mu.astype(np.float32), w_out.astype(np.float32)


def compute_inner_oof_embs(
    tr_bouts: list[dict[str, Any]],
    slices: list[tuple[int, int]],
    gamma4_all: np.ndarray,
    *,
    emb_dim: int = 8,
    ridge_lambda: float = 260.0,
    extra_emb_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None,
    max_buckets: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Venue-grouped inner-OOF `r_emb` stacking strictly within `tr_bouts` + full-fold `(emb_mu, emb_W)` export."""
    tr_eps = [ep for b in tr_bouts for ep in b["episodes"]]
    full_mu, full_w = fit_supervised_emb_projection(
        tr_eps, gamma4_all, emb_dim=emb_dim, ridge_lambda=ridge_lambda, extra_emb_pack=extra_emb_pack
    )

    buckets = _partition_inner_venue_buckets(tr_bouts, n_buckets=max_buckets)
    if len(buckets) < 2:
        embs = np.stack(
            [((ep.emb[None, :] - full_mu) @ full_w)[0] if ep.has_tile else np.zeros(emb_dim, np.float32) for ep in tr_eps]
        ).astype(np.float32)
        return embs, full_mu, full_w

    # Exact O(1)-Gram-subtraction inner-OOF Ridge across <= max_buckets disjoint venue buckets
    tile_mask = np.array([bool(ep.has_tile) for ep in tr_eps], dtype=bool)
    n_tot_tiles = int(np.sum(tile_mask))
    if n_tot_tiles == 0:
        return np.zeros((len(tr_eps), emb_dim), dtype=np.float32), full_mu, full_w

    x_all = np.zeros((len(tr_eps), 768), dtype=np.float64)
    for idx_e, ep in enumerate(tr_eps):
        if ep.has_tile:
            x_all[idx_e] = ep.emb.astype(np.float64)
    g_all = gamma4_all.astype(np.float64)
    adv_all = np.array([float(ep.core_feats[8]) for ep in tr_eps], dtype=np.float64) * g_all[:, 0]
    nonpt_all = np.array([float(ep.core_feats[9] + ep.core_feats[10]) for ep in tr_eps], dtype=np.float64) * g_all[:, 0]
    y_all = np.concatenate([1.0 - g_all[:, 0:1], g_all[:, 1:4], adv_all[:, None], nonpt_all[:, None]], axis=1)
    n_sup = min(emb_dim, y_all.shape[1])
    y_sup_all = y_all[:, :n_sup]

    xt_full = x_all[tile_mask]
    yt_full = y_sup_all[tile_mask]
    sx_full = xt_full.sum(axis=0)
    sy_full = yt_full.sum(axis=0)
    gxx_full = xt_full.T @ xt_full
    gxy_full = xt_full.T @ yt_full
    eye_reg = ridge_lambda * np.eye(768, dtype=np.float64)

    # Precompute extra unlabeled pseudo-label Gram contribution (independent of inner venue bucket)
    u_has_extra = False
    u_w = 0.0
    u_n = 0
    u_sx = np.zeros(768, dtype=np.float64)
    u_sy = np.zeros(n_sup, dtype=np.float64)
    u_gxx = np.zeros((768, 768), dtype=np.float64)
    u_gxy = np.zeros((768, n_sup), dtype=np.float64)
    if extra_emb_pack is not None:
        u_emb, u_g4, u_adv, u_nonpt, u_w_val = extra_emb_pack
        if len(u_emb) > 0 and u_w_val > 0.0:
            u_has_extra = True
            u_w = float(u_w_val)
            ux = u_emb.astype(np.float64)
            ug = u_g4.astype(np.float64)
            uy = np.concatenate(
                [
                    1.0 - ug[:, 0:1],
                    ug[:, 1:4],
                    (u_adv.astype(np.float64) * ug[:, 0])[:, None],
                    (u_nonpt.astype(np.float64) * ug[:, 0])[:, None],
                ],
                axis=1,
            )[:, :n_sup]
            u_n = len(ux)
            u_sx = ux.sum(axis=0)
            u_sy = uy.sum(axis=0)
            u_gxx = ux.T @ ux
            u_gxy = ux.T @ uy

    pca_tail = full_w[:, n_sup:].astype(np.float64) if emb_dim > n_sup else None
    embs_oof = np.zeros((len(tr_eps), emb_dim), dtype=np.float32)

    for bk_vids in buckets:
        te_indices: list[int] = []
        for bi, b in enumerate(tr_bouts):
            if str(b["vid"]) in bk_vids:
                s0, s1 = slices[bi]
                te_indices.extend(range(s0, s1))
        if not te_indices:
            continue
        te_idx_arr = np.asarray(te_indices, dtype=np.int64)
        te_tile_idx = te_idx_arr[tile_mask[te_idx_arr]]
        n_sub = n_tot_tiles - len(te_tile_idx)
        if n_sub < 2:
            sub_mu, sub_w = full_mu, full_w
        else:
            if len(te_tile_idx) > 0:
                xb = x_all[te_tile_idx]
                yb = y_sup_all[te_tile_idx]
                sx_sub = sx_full - xb.sum(axis=0)
                sy_sub = sy_full - yb.sum(axis=0)
                gxx_sub = gxx_full - (xb.T @ xb)
                gxy_sub = gxy_full - (xb.T @ yb)
            else:
                sx_sub, sy_sub, gxx_sub, gxy_sub = sx_full, sy_full, gxx_full, gxy_full

            mu_sub = sx_sub / float(n_sub)
            ymu_sub = sy_sub / float(n_sub)
            xc_gram = gxx_sub - float(n_sub) * np.outer(mu_sub, mu_sub)
            xy_gram = gxy_sub - float(n_sub) * np.outer(mu_sub, ymu_sub)

            a_mat = xc_gram + eye_reg
            b_mat = xy_gram
            if u_has_extra:
                u_xc_gram = u_gxx - np.outer(u_sx, mu_sub) - np.outer(mu_sub, u_sx) + float(u_n) * np.outer(mu_sub, mu_sub)
                u_xy_gram = u_gxy - np.outer(u_sx, ymu_sub) - np.outer(mu_sub, u_sy) + float(u_n) * np.outer(mu_sub, ymu_sub)
                a_mat = a_mat + u_w * u_xc_gram
                b_mat = b_mat + u_w * u_xy_gram

            w_sup = np.linalg.solve(a_mat, b_mat)
            # Exact std of (xc_sub @ w_sup) from centered Gram matrix: var_j = (w_j^T xc_gram w_j) / n_sub
            var_sup = np.maximum(0.0, np.einsum("ij,ik,kj->j", w_sup, xc_gram, w_sup) / float(n_sub))
            w_sup = w_sup / (np.sqrt(var_sup)[None, :] + 1e-5)

            if pca_tail is not None:
                w_out = np.concatenate([w_sup, pca_tail], axis=1)
            else:
                w_out = w_sup[:, :emb_dim]
            sub_mu = mu_sub[None, :].astype(np.float32)
            sub_w = w_out.astype(np.float32)

        signs = np.where(np.sum(sub_w * full_w, axis=0, keepdims=True) >= 0.0, 1.0, -1.0).astype(np.float32)
        sub_w = sub_w * signs
        if len(te_tile_idx) > 0:
            embs_oof[te_tile_idx] = ((x_all[te_tile_idx].astype(np.float32) - sub_mu) @ sub_w).astype(np.float32)
    return embs_oof, full_mu, full_w


def fit_pillar4_transition_head(
    tr_bouts: list[dict[str, Any]],
    gamma4_all: np.ndarray,
    *,
    ridge_lambda: float = 2800.0,
    proj_scale: float = 0.35,
    min_sd: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits a damped, hold-centered 28->4 L2-regularized 2-athlete transition delta head."""
    mats = [build_bout_p4_head_inputs(b["episodes"]) for b in tr_bouts if b["episodes"]]
    if not mats:
        return (
            np.zeros((1, P4_BOUT_DELTA_DIM), np.float32),
            np.ones((1, P4_BOUT_DELTA_DIM), np.float32),
            np.zeros((P4_BOUT_DELTA_DIM, P4_HEAD_DIM), np.float32),
        )
    a_mat = np.concatenate(mats, axis=0).astype(np.float64)
    mu = a_mat.mean(axis=0, keepdims=True)
    sd = np.maximum(min_sd, a_mat.std(axis=0, keepdims=True) + 1e-3)
    ac = np.clip((a_mat - mu) / sd, -3.5, 3.5)

    g = gamma4_all.astype(np.float64)
    y_mat = np.concatenate([1.0 - g[:, 0:1], g[:, 1:4]], axis=1)
    yc = y_mat - y_mat.mean(axis=0, keepdims=True)

    reg = ac.T @ ac + ridge_lambda * np.eye(ac.shape[1], dtype=np.float64)
    w_sup = np.linalg.solve(reg, ac.T @ yc)
    proj = ac @ w_sup
    denom = np.maximum(min_sd, np.std(proj, axis=0, keepdims=True) + 1e-3)
    w_sup = (w_sup / denom) * proj_scale
    return mu.astype(np.float32), sd.astype(np.float32), w_sup.astype(np.float32)


def compute_inner_oof_p4_head(
    tr_bouts: list[dict[str, Any]],
    slices: list[tuple[int, int]],
    gamma4_all: np.ndarray,
    *,
    ridge_lambda: float = 2800.0,
    proj_scale: float = 0.35,
    min_sd: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Venue-grouped inner-OOF 28->4 hold-centered athlete transition head predictions strictly within `tr_bouts`."""
    full_mu, full_sd, full_w = fit_pillar4_transition_head(
        tr_bouts, gamma4_all, ridge_lambda=ridge_lambda, proj_scale=proj_scale, min_sd=min_sd
    )
    bout_mats = {b["match_id"]: build_bout_p4_head_inputs(b["episodes"]) for b in tr_bouts}
    n_tot = sum(len(b["episodes"]) for b in tr_bouts)

    buckets = _partition_inner_venue_buckets(tr_bouts, n_buckets=12)
    if len(buckets) < 2:
        oof_proj = np.zeros((n_tot, P4_HEAD_DIM), dtype=np.float32)
        for bi, b in enumerate(tr_bouts):
            s0, s1 = slices[bi]
            if s1 > s0:
                z = np.clip((bout_mats[b["match_id"]] - full_mu) / full_sd, -3.5, 3.5)
                oof_proj[s0:s1] = np.clip(z @ full_w, -2.5, 2.5)
        return oof_proj, full_mu, full_sd, full_w

    oof_proj = np.zeros((n_tot, P4_HEAD_DIM), dtype=np.float32)
    for bk_vids in buckets:
        sub_bouts: list[dict[str, Any]] = []
        sub_g4: list[np.ndarray] = []
        for bi, b in enumerate(tr_bouts):
            s0, s1 = slices[bi]
            if str(b["vid"]) not in bk_vids:
                sub_bouts.append(b)
                sub_g4.append(gamma4_all[s0:s1])
        sub_mu, sub_sd, sub_w = fit_pillar4_transition_head(
            sub_bouts, np.concatenate(sub_g4, axis=0), ridge_lambda=ridge_lambda, proj_scale=proj_scale, min_sd=min_sd
        )
        signs = np.where(np.sum(sub_w * full_w, axis=0, keepdims=True) >= 0.0, 1.0, -1.0).astype(np.float32)
        sub_w = sub_w * signs
        for bi, b in enumerate(tr_bouts):
            if str(b["vid"]) in bk_vids:
                s0, s1 = slices[bi]
                if s1 > s0:
                    z = np.clip((bout_mats[b["match_id"]] - sub_mu) / sub_sd, -3.5, 3.5)
                    oof_proj[s0:s1] = np.clip(z @ sub_w, -2.5, 2.5)
    return oof_proj, full_mu, full_sd, full_w


def fit_pillar7_coverage_head(
    tr_bouts: list[dict[str, Any]],
    gamma4_all: np.ndarray,
    *,
    ridge_lambda: float = 2200.0,
    proj_scale: float = 0.20,
    min_sd: float = 0.18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits a damped 4->2 camera-pan-invariant Pillar 7 coverage head without sparse-indicator z-score blowup."""
    mats = [build_bout_p7_head_inputs(b["episodes"]) for b in tr_bouts if b["episodes"]]
    if not mats:
        return (
            np.zeros((1, P7_INV4_DIM), np.float32),
            np.ones((1, P7_INV4_DIM), np.float32),
            np.zeros((P7_INV4_DIM, 2), np.float32),
        )
    c_mat = np.concatenate(mats, axis=0).astype(np.float64)
    mu = c_mat.mean(axis=0, keepdims=True)
    sd = np.maximum(min_sd, c_mat.std(axis=0, keepdims=True) + 1e-3)
    cc = np.clip((c_mat - mu) / sd, -3.5, 3.5)

    g = gamma4_all.astype(np.float64)
    bad_t = np.array(
        [[1.0 - float(ep.p7_guard_discount)] for b in tr_bouts for ep in b["episodes"]],
        dtype=np.float64,
    )
    y_mat = np.concatenate([1.0 - g[:, 0:1], g[:, 0:1] * (0.5 + bad_t)], axis=1)
    yc = y_mat - y_mat.mean(axis=0, keepdims=True)

    reg = cc.T @ cc + ridge_lambda * np.eye(cc.shape[1], dtype=np.float64)
    w_sup = np.linalg.solve(reg, cc.T @ yc)
    proj = cc @ w_sup
    denom = np.maximum(min_sd, np.std(proj, axis=0, keepdims=True) + 1e-3)
    w_sup = (w_sup / denom) * proj_scale
    return mu.astype(np.float32), sd.astype(np.float32), w_sup.astype(np.float32)


def compute_inner_oof_p7_head(
    tr_bouts: list[dict[str, Any]],
    slices: list[tuple[int, int]],
    gamma4_all: np.ndarray,
    *,
    ridge_lambda: float = 2200.0,
    proj_scale: float = 0.20,
    min_sd: float = 0.18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Venue-grouped inner-OOF 4->2 Pillar 7 coverage head predictions strictly within `tr_bouts`."""
    full_mu, full_sd, full_w = fit_pillar7_coverage_head(
        tr_bouts, gamma4_all, ridge_lambda=ridge_lambda, proj_scale=proj_scale, min_sd=min_sd
    )
    bout_mats = {b["match_id"]: build_bout_p7_head_inputs(b["episodes"]) for b in tr_bouts}
    n_tot = sum(len(b["episodes"]) for b in tr_bouts)

    buckets = _partition_inner_venue_buckets(tr_bouts, n_buckets=12)
    if len(buckets) < 2:
        oof_proj = np.zeros((n_tot, 2), dtype=np.float32)
        for bi, b in enumerate(tr_bouts):
            s0, s1 = slices[bi]
            if s1 > s0:
                z = np.clip((bout_mats[b["match_id"]] - full_mu) / full_sd, -3.5, 3.5)
                oof_proj[s0:s1] = np.clip(z @ full_w, -2.5, 2.5)
        return oof_proj, full_mu, full_sd, full_w

    oof_proj = np.zeros((n_tot, 2), dtype=np.float32)
    for bk_vids in buckets:
        sub_bouts: list[dict[str, Any]] = []
        sub_g4: list[np.ndarray] = []
        for bi, b in enumerate(tr_bouts):
            s0, s1 = slices[bi]
            if str(b["vid"]) not in bk_vids:
                sub_bouts.append(b)
                sub_g4.append(gamma4_all[s0:s1])
        sub_mu, sub_sd, sub_w = fit_pillar7_coverage_head(
            sub_bouts, np.concatenate(sub_g4, axis=0), ridge_lambda=ridge_lambda, proj_scale=proj_scale, min_sd=min_sd
        )
        signs = np.where(np.sum(sub_w * full_w, axis=0, keepdims=True) >= 0.0, 1.0, -1.0).astype(np.float32)
        sub_w = sub_w * signs
        for bi, b in enumerate(tr_bouts):
            if str(b["vid"]) in bk_vids:
                s0, s1 = slices[bi]
                if s1 > s0:
                    z = np.clip((bout_mats[b["match_id"]] - sub_mu) / sub_sd, -3.5, 3.5)
                    oof_proj[s0:s1] = np.clip(z @ sub_w, -2.5, 2.5)
    return oof_proj, full_mu, full_sd, full_w


def fit_occluded_transition_head(
    tr_bouts: list[dict[str, Any]],
    p4_mu: np.ndarray,
    p4_sd: np.ndarray,
    p4_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fits regularized logistic weights `(occ_w, occ_b)` for Pillar 4b referee-occluded candidates on `tr_bouts`."""
    in_dim = P4_HEAD_DIM + 24
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for b in tr_bouts:
        occ_eps: list[CandidateRaiseEpisode] = b.get("occ_episodes") or []
        if not occ_eps:
            continue
        ref_eps: list[CandidateRaiseEpisode] = b["episodes"]
        comb_mat = build_bout_p4_head_inputs([*ref_eps, *occ_eps])
        occ_mat = comb_mat[len(ref_eps) :]
        evs = b.get("train_hud_evs") or b["gt_evs"]
        ga, gb = int(b["ga"]), int(b["gb"])
        for oi, oep in enumerate(occ_eps):
            a_std = np.clip((occ_mat[oi : oi + 1] - p4_mu) / p4_sd, -3.5, 3.5)
            a_proj = np.clip((a_std @ p4_w)[0], -2.5, 2.5)
            feat_o = np.concatenate([a_proj, oep.p4_feats]).astype(np.float64)
            is_pos = 0.0
            if ga + gb > 0:
                for e in evs:
                    dt = float(e["t"]) - float(oep.t_award)
                    if -1.5 <= dt <= 18.0:
                        has_vis_raise = any(
                            -18.0 <= (_ep_time(rep) - float(e["t"])) <= 3.5 and rep.p_pts_top3 >= 0.30
                            for rep in ref_eps
                        )
                        if not has_vis_raise:
                            is_pos = 1.0
                            break
            xs.append(feat_o)
            ys.append(is_pos)

    if len(xs) < 6 or sum(ys) < 1.0:
        return np.zeros((1, in_dim), np.float32), np.array([-4.0], np.float32)

    x_mat = np.stack(xs)
    y_vec = np.asarray(ys, dtype=np.float64)
    w = np.zeros(in_dim, dtype=np.float64)
    p_base = float(np.clip(np.mean(y_vec), 0.02, 0.80))
    b_val = math.log(p_base / (1.0 - p_base))
    for _ in range(40):
        z = np.clip(x_mat @ w + b_val, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = (x_mat.T @ (p - y_vec)) / len(y_vec) + 0.35 * w
        grad_b = float(np.mean(p - y_vec))
        w -= 0.25 * grad_w
        b_val -= 0.25 * grad_b
    return w.reshape(1, in_dim).astype(np.float32), np.array([b_val], dtype=np.float32)


ENSEMBLE_MEMBER_SPECS: tuple[dict[str, Any], ...] = (
    {"dilations": (1, 2, 4), "hidden_dim": 32, "lr_mult": 1.00, "wd": 3.0e-2, "drop": 0.25, "s_off": 0},
    {"dilations": (1, 2, 4), "hidden_dim": 32, "lr_mult": 0.97, "wd": 3.2e-2, "drop": 0.24, "s_off": 19},
    {"dilations": (1, 2, 4), "hidden_dim": 32, "lr_mult": 1.03, "wd": 2.8e-2, "drop": 0.26, "s_off": 38},
    {"dilations": (1, 2, 4), "hidden_dim": 32, "lr_mult": 0.95, "wd": 3.4e-2, "drop": 0.23, "s_off": 57},
    {"dilations": (1, 2, 4), "hidden_dim": 32, "lr_mult": 1.04, "wd": 2.6e-2, "drop": 0.27, "s_off": 76},
)

DIVERSE_ENSEMBLE_MEMBER_SPECS: tuple[dict[str, Any], ...] = (
    {"dilations": (1, 2, 4), "hidden_dim": 32, "lr_mult": 1.00, "wd": 3.0e-2, "drop": 0.25, "s_off": 0},
    {"dilations": (1, 2, 3), "hidden_dim": 32, "lr_mult": 0.97, "wd": 3.2e-2, "drop": 0.24, "s_off": 19},
    {"dilations": (1, 3, 6), "hidden_dim": 32, "lr_mult": 1.03, "wd": 2.8e-2, "drop": 0.26, "s_off": 38},
    {"dilations": (1, 2, 4), "hidden_dim": 48, "lr_mult": 0.95, "wd": 3.5e-2, "drop": 0.28, "s_off": 57},
    {"dilations": (1, 2, 5), "hidden_dim": 40, "lr_mult": 1.02, "wd": 2.8e-2, "drop": 0.26, "s_off": 76},
)


# ------------------------------------------------------------------ Neural Architecture & Pure-NumPy Export
class TemporalEpisodeNet(nn.Module):
    """PyTorch counterpart of `NumpyTemporalEpisodeClassifier` (1D Dilated TCN + Pillar 4 + Trajectory + Value Heads)."""

    def __init__(
        self,
        tab_dim: int,
        val_dim: int,
        seq_ch: int,
        emb_dim: int = 0,
        p4_head_dim: int = 0,
        p7_head_dim: int = 0,
        export_p4_head_dim: int | None = None,
        export_p7_head_dim: int | None = None,
        use_tcn: bool = True,
        use_p4_tcn: bool = False,
        dilations: tuple[int, int, int] = (1, 2, 4),
        hidden_dim: int = 32,
        drop_p: float = 0.25,
        val_res_scale: float = 0.55,
        preserve_base_init: bool = False,
    ) -> None:
        super().__init__()
        self.use_tcn = use_tcn
        self.use_p4_tcn = use_p4_tcn
        self.tab_dim = tab_dim
        self.val_dim = val_dim
        self.emb_dim = emb_dim
        self.p4_head_dim = p4_head_dim
        self.p7_head_dim = p7_head_dim
        self.export_p4_head_dim = p4_head_dim if export_p4_head_dim is None else int(export_p4_head_dim)
        self.export_p7_head_dim = p7_head_dim if export_p7_head_dim is None else int(export_p7_head_dim)
        self.dilations = dilations
        self.val_res_scale = val_res_scale
        if use_tcn:
            d0, d1, d2 = int(dilations[0]), int(dilations[1]), int(dilations[2])
            self.conv1 = nn.Conv1d(seq_ch, 24, kernel_size=3, dilation=d0, padding=d0)
            self.conv2 = nn.Conv1d(24, 24, kernel_size=3, dilation=d1, padding=d1)
            self.conv3 = nn.Conv1d(24, 16, kernel_size=3, dilation=d2, padding=d2)
            tcn_out = 32
        else:
            tcn_out = 0
        if use_p4_tcn:
            self.p4_conv1 = nn.Conv1d(P4_SEQ_CHANNELS, 12, kernel_size=3, dilation=1, padding=1)
            self.p4_conv2 = nn.Conv1d(12, 12, kernel_size=3, dilation=2, padding=2)
            p4_tcn_out = 24
        else:
            p4_tcn_out = 0
        self.base_fc1_dim = tab_dim + tcn_out + p4_tcn_out
        self.base_val_dim = val_dim + p4_tcn_out
        if preserve_base_init and (p4_head_dim + p7_head_dim > 0):
            base_fc1 = nn.Linear(self.base_fc1_dim + emb_dim, hidden_dim)
            self.drop = nn.Dropout(drop_p)
            self.fc_det = nn.Linear(hidden_dim, 1)
            rng_st = torch.random.get_rng_state()
            self.fc1 = nn.Linear(self.base_fc1_dim + p4_head_dim + p7_head_dim + emb_dim, hidden_dim)
            with torch.no_grad():
                self.fc1.weight.zero_()
                self.fc1.weight[:, : self.base_fc1_dim].copy_(base_fc1.weight[:, : self.base_fc1_dim])
                if emb_dim > 0:
                    self.fc1.weight[:, -emb_dim:].copy_(base_fc1.weight[:, self.base_fc1_dim :])
                self.fc1.bias.copy_(base_fc1.bias)
            self.fc_val = nn.Linear(self.base_val_dim + p4_head_dim + emb_dim, 3)
            nn.init.zeros_(self.fc_val.weight)
            nn.init.zeros_(self.fc_val.bias)
            torch.random.set_rng_state(rng_st)
        else:
            self.fc1 = nn.Linear(self.base_fc1_dim + p4_head_dim + p7_head_dim + emb_dim, hidden_dim)
            self.drop = nn.Dropout(drop_p)
            self.fc_det = nn.Linear(hidden_dim, 1)
            self.fc_val = nn.Linear(self.base_val_dim + p4_head_dim + emb_dim, 3)
            nn.init.zeros_(self.fc_val.weight)
            nn.init.zeros_(self.fc_val.bias)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_seq: torch.Tensor,
        x_val: torch.Tensor,
        x_emb: torch.Tensor | None = None,
        x_p4_seq: torch.Tensor | None = None,
        x_p4_head: torch.Tensor | None = None,
        x_p7_head: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parts = [x_tab]
        if self.use_tcn:
            h1 = F.silu(self.conv1(x_seq))
            h2 = F.silu(self.conv2(h1) + h1)
            h3 = F.silu(self.conv3(h2))
            h_act = h3[:, :, 8:]
            parts.append(h_act.mean(dim=2))
            parts.append(h_act.amax(dim=2))
        p4_pool = None
        if self.use_p4_tcn and x_p4_seq is not None:
            g1 = F.silu(self.p4_conv1(x_p4_seq))
            g2 = F.silu(self.p4_conv2(g1) + g1)
            g_ear = g2[:, :, :12].mean(dim=2)
            g_hld = g2[:, :, 12:].mean(dim=2)
            p4_pool = torch.cat([g_hld, g_hld - g_ear], dim=1)
            parts.append(p4_pool)
        if self.p4_head_dim > 0 and x_p4_head is not None:
            parts.append(x_p4_head)
        if self.p7_head_dim > 0 and x_p7_head is not None:
            parts.append(x_p7_head)
        if self.emb_dim > 0 and x_emb is not None:
            parts.append(x_emb)
        z = torch.cat(parts, dim=1)
        det_logit = self.fc_det(self.drop(F.silu(self.fc1(z)))).squeeze(-1)
        q = torch.sigmoid(det_logit)

        v_parts = [x_val]
        if p4_pool is not None:
            v_parts.append(p4_pool)
        if self.p4_head_dim > 0 and x_p4_head is not None:
            v_parts.append(x_p4_head)
        if self.emb_dim > 0 and x_emb is not None:
            v_parts.append(x_emb)
        v_in = torch.cat(v_parts, dim=1)
        prior_logits = x_val[:, :3] * x_val[:, 6:7]
        val_logits = prior_logits + self.val_res_scale * self.fc_val(v_in)
        v_probs = F.softmax(val_logits, dim=-1)
        p4 = torch.cat([(1.0 - q).unsqueeze(-1), q.unsqueeze(-1) * v_probs], dim=-1)
        return det_logit, val_logits, p4

    def export_member_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        sd_cpu = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
        fc1_w = sd_cpu["fc1.weight"]
        fc_val_w = sd_cpu["fc_val.weight"]
        if self.export_p4_head_dim != self.p4_head_dim or self.export_p7_head_dim != self.p7_head_dim:
            hid = fc1_w.shape[0]
            b_d = self.base_fc1_dim
            w_base = fc1_w[:, :b_d]
            w_p4 = (
                fc1_w[:, b_d : b_d + self.p4_head_dim]
                if self.p4_head_dim > 0
                else np.zeros((hid, self.export_p4_head_dim), dtype=np.float32)
            )
            w_p7 = (
                fc1_w[:, b_d + self.p4_head_dim : b_d + self.p4_head_dim + self.p7_head_dim]
                if self.p7_head_dim > 0
                else np.zeros((hid, self.export_p7_head_dim), dtype=np.float32)
            )
            w_emb = fc1_w[:, b_d + self.p4_head_dim + self.p7_head_dim :]
            fc1_w = np.concatenate([w_base, w_p4, w_p7, w_emb], axis=1).astype(np.float32)

            vb_d = self.base_val_dim
            vw_base = fc_val_w[:, :vb_d]
            vw_p4 = (
                fc_val_w[:, vb_d : vb_d + self.p4_head_dim]
                if self.p4_head_dim > 0
                else np.zeros((3, self.export_p4_head_dim), dtype=np.float32)
            )
            vw_emb = fc_val_w[:, vb_d + self.p4_head_dim :]
            fc_val_w = np.concatenate([vw_base, vw_p4, vw_emb], axis=1).astype(np.float32)

        out: dict[str, np.ndarray] = {
            f"{prefix}fc1_w": fc1_w,
            f"{prefix}fc1_b": sd_cpu["fc1.bias"],
            f"{prefix}fc_det_w": sd_cpu["fc_det.weight"],
            f"{prefix}fc_det_b": sd_cpu["fc_det.bias"],
            f"{prefix}fc_val_w": fc_val_w,
            f"{prefix}fc_val_b": sd_cpu["fc_val.bias"],
        }
        if self.use_tcn:
            out.update({
                f"{prefix}conv1_w": sd_cpu["conv1.weight"],
                f"{prefix}conv1_b": sd_cpu["conv1.bias"],
                f"{prefix}conv2_w": sd_cpu["conv2.weight"],
                f"{prefix}conv2_b": sd_cpu["conv2.bias"],
                f"{prefix}conv3_w": sd_cpu["conv3.weight"],
                f"{prefix}conv3_b": sd_cpu["conv3.bias"],
            })
        if self.use_p4_tcn:
            out.update({
                f"{prefix}p4_conv1_w": sd_cpu["p4_conv1.weight"],
                f"{prefix}p4_conv1_b": sd_cpu["p4_conv1.bias"],
                f"{prefix}p4_conv2_w": sd_cpu["p4_conv2.weight"],
                f"{prefix}p4_conv2_b": sd_cpu["p4_conv2.bias"],
            })
        return out


def _featurize_episode(
    ep: CandidateRaiseEpisode,
    *,
    use_p6: bool,
    use_sg: bool,
    use_p4_raw: bool = False,
    use_p7_raw: bool = False,
    use_burst_stats: bool = False,
    use_state_ctx: bool = False,
    use_state_ctx_val: bool = False,
    pose_mp_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    core = ep.core_feats.copy()
    sq = (ep.seq if use_sg else ep.seq[:SEQ_BASE_CHANNELS]).copy()
    vf = (ep.val_feats if use_sg else ep.val_feats[:21]).copy()
    if pose_mp_only:
        core[6:27] = 0.0
        core[54] = 0.0
        core[57:60] = 0.0
        sq[7:13, :] = 0.0
        sq[15, :] = 0.0
        vf[:7] = 0.0
    if use_p7_raw:
        sq = np.concatenate([sq, ep.p7_seq], axis=0)
    if use_p4_raw:
        vf = np.concatenate([vf, ep.p4_val_feats])
    if use_state_ctx and use_state_ctx_val:
        vf = np.concatenate([vf, ep.state_ctx_feats[list(STATE_CTX_VAL_IDX)]])
    parts = [core]
    if use_p6:
        parts.append(ep.p6_feats)
    if use_sg:
        parts.append(ep.sg_feats)
    if use_p4_raw:
        parts.append(ep.p4_feats)
    if use_p7_raw:
        parts.append(ep.p7_feats)
    if use_burst_stats:
        bs = np.zeros(BURST_STATS_DIM, dtype=np.float32) if pose_mp_only else ep.burst_stats.copy()
        parts.append(bs)
    if use_state_ctx:
        parts.append(ep.state_ctx_feats.copy())
    return np.concatenate(parts), sq, vf


def calibrate_on_train_bouts(
    tr_bouts: list[dict[str, Any]],
    tr_raw_p4: dict[str, list[np.ndarray]],
    *,
    decoder: str,
    use_sg_potentials: bool,
    use_p7_guard: bool = False,
    bouts_eps_override: dict[str, list[CandidateRaiseEpisode]] | None = None,
    q_floor: float = 0.08,
    search_fine_grid: bool = False,
) -> tuple[float, float, float, float, float]:
    """Calibrates `(alpha, beta, q_floor_best, p7_guard_strength, event_thr)` strictly on training/inner-OOF bouts."""
    pre_clustered: list[tuple[dict[str, Any], list[CandidateRaiseEpisode], list[int], list[int]]] = []
    for b in tr_bouts:
        eps: list[CandidateRaiseEpisode] = (
            bouts_eps_override[b["match_id"]] if bouts_eps_override is not None else b["episodes"]
        )
        raw = tr_raw_p4[b["match_id"]]
        rc = cluster_arm_episodes([(i, _ep_time(eps[i]), raw[i]) for i in range(len(eps)) if eps[i].arm == "right"])
        lc = cluster_arm_episodes([(i, _ep_time(eps[i]), raw[i]) for i in range(len(eps)) if eps[i].arm == "left"])
        pre_clustered.append((b, eps, [int(c["best_ei"]) for c in rc], [int(c["best_ei"]) for c in lc]))

    best_ab = (1.05, 0.0)
    best_qf = q_floor
    best_g7 = 0.85 if use_p7_guard else 0.0
    if search_fine_grid:
        alphas = (0.95, 1.15, 1.35, 1.55)
        betas = (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8)
        qfs = (q_floor,)
    else:
        alphas = (0.9, 1.05, 1.2, 1.4)
        betas = (-0.4, -0.2, 0.0, 0.2, 0.4)
        qfs = (q_floor,)
    g7_grid = (0.0, 0.45, 0.85, 1.0) if use_p7_guard else (0.0,)

    def _bout_mae_at(
        b: dict[str, Any],
        eps: list[CandidateRaiseEpisode],
        r_cal: list[np.ndarray],
        l_cal: list[np.ndarray],
        r_eis: list[int],
        l_eis: list[int],
        g7_val: float,
    ) -> float:
        r_cl = [{"best_ei": r_eis[k], "t0": _ep_time(eps[r_eis[k]]), "p4": r_cal[k]} for k in range(len(r_eis))]
        l_cl = [{"best_ei": l_eis[k], "t0": _ep_time(eps[l_eis[k]]), "p4": l_cal[k]} for k in range(len(l_eis))]
        if g7_val > 0.0:
            r_cl = apply_pillar7_coverage_guard(r_cl, eps, guard_strength=g7_val)
            l_cl = apply_pillar7_coverage_guard(l_cl, eps, guard_strength=g7_val)
        r_cl, l_cl = apply_cross_arm_cooccurrence_potentials(r_cl, l_cl)
        if use_sg_potentials:
            sg: StateGraphTrajectory = b["sg"]
            r_cl = apply_soft_state_graph_potentials(r_cl, eps, sg)
            l_cl = apply_soft_state_graph_potentials(l_cl, eps, sg)
        pr, pl = exact_dp_arm_posterior(r_cl), exact_dp_arm_posterior(l_cl)
        sr, sl = (legal_median(pr), legal_median(pl)) if decoder == "marginal_median" else decode_joint_order_bayes(pr, pl)
        ga, gb = b["ga"], b["gb"]
        return float(min(0.5 * (abs(sr - ga) + abs(sl - gb)), 0.5 * (abs(sr - gb) + abs(sl - ga))))

    if decoder != "hard_sum":
        p7_active_bouts = [
            any(eps[i].p7_guard_discount < 0.999 for i in (*r_eis, *l_eis))
            for _, eps, r_eis, l_eis in pre_clustered
        ]
        # Evaluate in identical (g7, qf, alpha, beta) tie-break order while reusing unchanged bouts across g7 > 0
        grid_maes: dict[tuple[float, float, float, float], float] = {}
        for qf in qfs:
            for alpha in alphas:
                for beta in betas:
                    cal_cache: list[tuple[list[np.ndarray], list[np.ndarray], float]] = []
                    tot0 = 0.0
                    for b, eps, r_eis, l_eis in pre_clustered:
                        raw = tr_raw_p4[b["match_id"]]
                        r_cal = apply_logit_calibration([raw[i] for i in r_eis], alpha, beta, q_floor=qf)
                        l_cal = apply_logit_calibration([raw[i] for i in l_eis], alpha, beta, q_floor=qf)
                        m0 = _bout_mae_at(b, eps, r_cal, l_cal, r_eis, l_eis, 0.0)
                        cal_cache.append((r_cal, l_cal, m0))
                        tot0 += m0
                    grid_maes[(0.0, qf, alpha, beta)] = tot0 / max(1, len(tr_bouts))
                    for g7 in g7_grid:
                        if g7 == 0.0:
                            continue
                        tot_g = tot0
                        for bi_c, (b, eps, r_eis, l_eis) in enumerate(pre_clustered):
                            if p7_active_bouts[bi_c]:
                                r_cal, l_cal, m0 = cal_cache[bi_c]
                                tot_g += _bout_mae_at(b, eps, r_cal, l_cal, r_eis, l_eis, g7) - m0
                        grid_maes[(g7, qf, alpha, beta)] = tot_g / max(1, len(tr_bouts))

        best_mae = float("inf")
        for g7 in g7_grid:
            for qf in qfs:
                for alpha in alphas:
                    for beta in betas:
                        mae = grid_maes[(g7, qf, alpha, beta)]
                        if mae < best_mae:
                            best_mae = mae
                            best_ab = (alpha, beta)
                            best_qf = qf
                            best_g7 = g7

    cal_by_bout: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    for b, eps, r_eis, l_eis in pre_clustered:
        raw = tr_raw_p4[b["match_id"]]
        if decoder == "hard_sum":
            r_p, l_p = [raw[i] for i in r_eis], [raw[i] for i in l_eis]
        else:
            r_p = apply_logit_calibration([raw[i] for i in r_eis], best_ab[0], best_ab[1], q_floor=best_qf)
            l_p = apply_logit_calibration([raw[i] for i in l_eis], best_ab[0], best_ab[1], q_floor=best_qf)
        r_cl = [{"best_ei": r_eis[k], "t0": _ep_time(eps[r_eis[k]]), "p4": r_p[k]} for k in range(len(r_eis))]
        l_cl = [{"best_ei": l_eis[k], "t0": _ep_time(eps[l_eis[k]]), "p4": l_p[k]} for k in range(len(l_eis))]
        if best_g7 > 0.0:
            r_cl = apply_pillar7_coverage_guard(r_cl, eps, guard_strength=best_g7)
            l_cl = apply_pillar7_coverage_guard(l_cl, eps, guard_strength=best_g7)
        r_cl, l_cl = apply_cross_arm_cooccurrence_potentials(r_cl, l_cl)
        if use_sg_potentials:
            r_cl = apply_soft_state_graph_potentials(r_cl, eps, b["sg"])
            l_cl = apply_soft_state_graph_potentials(l_cl, eps, b["sg"])
        cal_by_bout.append((b, r_cl, l_cl))

    best_thr = 0.44
    best_obj = -1e9
    for thr in (0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58):
        if decoder == "hard_sum":
            tot = 0.0
            for b, r_cl, l_cl in cal_by_bout:
                sr = sum(int(np.argmax(c["p4"][1:4])) + 2 for c in r_cl if (1.0 - float(c["p4"][0])) >= thr)
                sl = sum(int(np.argmax(c["p4"][1:4])) + 2 for c in l_cl if (1.0 - float(c["p4"][0])) >= thr)
                ga, gb = b["ga"], b["gb"]
                tot += min(0.5 * (abs(sr - ga) + abs(sl - gb)), 0.5 * (abs(sr - gb) + abs(sl - ga)))
            obj = -tot / max(1, len(tr_bouts))
        else:
            tp_c, gt_c, cv_c = 0, 0, 0
            for b, r_cl, l_cl in cal_by_bout:
                cv_e = [
                    {"t": float(c["t0"]), "value": int(np.argmax(c["p4"][1:4])) + 2, "arm": arm_n}
                    for arm_n, cls in (("right", r_cl), ("left", l_cl))
                    for c in cls if (1.0 - float(c["p4"][0])) >= thr
                ]
                m, _, _ = match_events(b["gt_evs"], cv_e, -12.0, 3.0)
                tp_c += len(m)
                gt_c += len(b["gt_evs"])
                cv_c += len(cv_e)
            rec = tp_c / max(1, gt_c)
            prec = tp_c / max(1, cv_c)
            obj = 2 * rec * prec / max(1e-9, rec + prec)
        if obj > best_obj:
            best_obj = obj
            best_thr = thr
    return best_ab[0], best_ab[1], best_qf, best_g7, best_thr


def _partition_inner_venue_buckets(tr_bouts: list[dict[str, Any]], n_buckets: int = 4) -> list[set[str]]:
    """Partitions `tr_bouts` video_ids into `n_buckets` balanced disjoint venue folds for inner-OOF calibration."""
    vid_counts: dict[str, int] = defaultdict(int)
    for b in tr_bouts:
        vid_counts[str(b["vid"])] += 1
    sorted_vids = sorted(vid_counts.keys(), key=lambda v: (-vid_counts[v], v))
    k_eff = min(n_buckets, len(sorted_vids))
    if k_eff < 2:
        return []
    buckets: list[set[str]] = [set() for _ in range(k_eff)]
    loads = [0] * k_eff
    for v in sorted_vids:
        bi = int(np.argmin(loads))
        buckets[bi].add(v)
        loads[bi] += vid_counts[v]
    return [b_set for b_set in buckets if b_set]


def _fit_neural_members_on_bouts(
    tr_bouts: list[dict[str, Any]],
    *,
    device: str,
    tree_dp: FastTreeDPHelper,
    fold_burst_anchors: dict[tuple[str, str], list[tuple[float, float, str]]] | None,
    use_p6: bool,
    use_sg: bool,
    use_p4: bool,
    use_p7: bool,
    use_tcn: bool,
    emb_mode: str,
    use_em_align: bool,
    use_bout_loss: bool,
    pose_mp_only: bool,
    ensemble_k: int,
    ensemble_avg_mode: str,
    use_oof_cal: bool,
    epochs: int,
    seed: int,
    use_burst_stats: bool = False,
    use_state_ctx: bool = False,
    use_state_ctx_val: bool = False,
    diverse_ens_specs: bool = False,
    under_count_weight: float = 1.0,
    dp_l1_weight: float = 0.18,
    em_miss_prob: float = 0.10,
    st_cache: dict[str, Any] | None = None,
    st_pos_thr: float = 0.85,
    st_val_thr: float = 0.80,
    st_neg_thr: float = 0.08,
    st_weight: float = 0.30,
    st_neg_ratio: float = 3.0,
    st_emb_weight: float = 0.25,
    st_epochs: int = 25,
    st_val_class_balance: bool = False,
    extra_train_weight: float = 1.0,
    norm_on_cal_only: bool = False,
    log_st_stats: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray, list[np.ndarray], dict[str, list[np.ndarray]], list[tuple[int, int]]]:
    """Fits `K` neural members + inner-OOF projections on `tr_bouts` (plus optional Pillar 8 self-training)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_eps = [ep for b in tr_bouts for ep in b["episodes"]]
    featurized = [
        _featurize_episode(
            ep,
            use_p6=use_p6,
            use_sg=use_sg,
            use_burst_stats=use_burst_stats,
            use_state_ctx=use_state_ctx,
            use_state_ctx_val=use_state_ctx_val,
            pose_mp_only=pose_mp_only,
        )
        for ep in tr_eps
    ]
    x_tr_raw = np.stack([f[0] for f in featurized]).astype(np.float32)
    ep_is_extra = np.array([bool(b.get("is_extra_train", False)) for b in tr_bouts for _ in b["episodes"]], dtype=bool)
    if norm_on_cal_only and np.any(~ep_is_extra):
        x_norm_src = x_tr_raw[~ep_is_extra]
    else:
        x_norm_src = x_tr_raw
    tab_mu = x_norm_src.mean(axis=0, keepdims=True)
    tab_sd = x_norm_src.std(axis=0, keepdims=True) + 1e-5
    tabs = ((x_tr_raw - tab_mu) / tab_sd).astype(np.float32)
    seqs = np.stack([f[1] for f in featurized]).astype(np.float32)
    vals = np.stack([f[2] for f in featurized]).astype(np.float32)

    slices: list[tuple[int, int]] = []
    cur = 0
    for b in tr_bouts:
        s0, s1 = cur, cur + len(b["episodes"])
        slices.append((s0, s1))
        cur = s1

    eff_emb_dim = 8 if (emb_mode in ("sup8", "pca8") and not pose_mp_only) else 0
    pca_mean = np.zeros((1, 768), dtype=np.float32)
    pca_comp = np.zeros((768, max(1, eff_emb_dim)), dtype=np.float32)

    eff_p4_head_dim = P4_HEAD_DIM if use_p4 else 0
    p4_head_mu = np.zeros((1, P4_BOUT_DELTA_DIM), dtype=np.float32)
    p4_head_sd = np.ones((1, P4_BOUT_DELTA_DIM), dtype=np.float32)
    p4_head_w = np.zeros((P4_BOUT_DELTA_DIM, max(1, eff_p4_head_dim)), dtype=np.float32)

    n_members = max(1, int(ensemble_k))
    eff_p7_head_dim = 2 if use_p7 else 0
    p7_head_mu = np.zeros((1, P7_INV4_DIM), dtype=np.float32)
    p7_head_sd = np.ones((1, P7_INV4_DIM), dtype=np.float32)
    p7_head_w = np.zeros((P7_INV4_DIM, max(1, eff_p7_head_dim)), dtype=np.float32)

    if use_em_align:
        init_p4_map = {
            b["match_id"]: [visual_prior_p4(ep, pose_mp_only=pose_mp_only) for ep in b["episodes"]]
            for b in tr_bouts
        }
        em_map = compute_fold_em_targets(tr_bouts, init_p4_map, burst_anchors=fold_burst_anchors, miss_prob=em_miss_prob)
    else:
        em_map = {}
        for b in tr_bouts:
            eps_b = b["episodes"]
            g4 = np.zeros((len(eps_b), 4), dtype=np.float32)
            g4[:, 0] = 1.0
            dw = np.zeros(len(eps_b), dtype=np.float32)
            rm = np.zeros(len(eps_b), dtype=np.float32)
            for arm_s in ("right", "left"):
                ae = [(i, _ep_time(eps_b[i]), visual_prior_p4(eps_b[i])) for i in range(len(eps_b)) if eps_b[i].arm == arm_s]
                for cl in cluster_arm_episodes(ae):
                    rm[int(cl["best_ei"])] = 1.0
            for i, yd in enumerate(b["y_det"]):
                if yd == 1:
                    dw[i] = 1.0
                    yv = int(b["y_val"][i])
                    if yv in (0, 1, 2):
                        g4[i] = 0.0
                        g4[i, 1 + yv] = 1.0
                    else:
                        pv = np.asarray(eps_b[i].pv_wmean, dtype=np.float32)
                        pv = pv / max(1e-6, float(np.sum(pv)))
                        g4[i, 0] = 0.0
                        g4[i, 1:4] = pv
                elif yd == 0:
                    dw[i] = 1.0
            em_map[b["match_id"]] = (g4, dw, rm, 0.5)

    gamma4_np = np.concatenate([em_map[b["match_id"]][0] for b in tr_bouts], axis=0)
    if eff_emb_dim > 0:
        if emb_mode == "sup8":
            embs_tr_np, pca_mean, pca_comp = compute_inner_oof_embs(tr_bouts, slices, gamma4_np, emb_dim=eff_emb_dim)
        else:
            emb_tr = np.stack([ep.emb for ep in tr_eps if ep.has_tile]).astype(np.float32)
            pca_mean = emb_tr.mean(axis=0, keepdims=True)
            _, _, vt_svd = np.linalg.svd(emb_tr - pca_mean, full_matrices=False)
            pca_comp = vt_svd[:eff_emb_dim].T.astype(np.float32)
            embs_tr_np = np.stack(
                [((ep.emb[None, :] - pca_mean) @ pca_comp)[0] if ep.has_tile else np.zeros(eff_emb_dim, np.float32) for ep in tr_eps]
            ).astype(np.float32)
    else:
        embs_tr_np = np.zeros((len(tr_eps), 1), dtype=np.float32)

    if eff_p4_head_dim > 0:
        p4_head_oof_np, p4_head_mu, p4_head_sd, p4_head_w = compute_inner_oof_p4_head(tr_bouts, slices, gamma4_np)
    else:
        p4_head_oof_np = np.zeros((len(tr_eps), 1), dtype=np.float32)

    if eff_p7_head_dim > 0:
        p7_head_oof_np, p7_head_mu, p7_head_sd, p7_head_w = compute_inner_oof_p7_head(tr_bouts, slices, gamma4_np)
    else:
        p7_head_oof_np = np.zeros((len(tr_eps), 1), dtype=np.float32)

    xt = torch.from_numpy(tabs).to(device)
    st = torch.from_numpy(seqs).to(device)
    vt_t = torch.from_numpy(vals).to(device)
    et = torch.from_numpy(embs_tr_np).to(device) if eff_emb_dim > 0 else None

    gt_a_t = torch.tensor([int(b["ga"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_b_t = torch.tensor([int(b["gb"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_max_t = torch.tensor([float(max(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)
    gt_min_t = torch.tensor([float(min(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)
    bout_w_list = [
        float(b.get("sample_weight", 1.0)) * (float(extra_train_weight) if b.get("is_extra_train", False) else 1.0)
        for b in tr_bouts
    ]
    ep_domain_w = np.array(
        [bout_w_list[bi] for bi, b in enumerate(tr_bouts) for _ in b["episodes"]],
        dtype=np.float32,
    )
    bout_w_t: torch.Tensor | None = (
        torch.tensor(bout_w_list, dtype=torch.float32, device=device)
        if any(abs(w - 1.0) > 1e-6 for w in bout_w_list)
        else None
    )

    def _build_supervision_tensors(em_cur: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]):
        g4 = np.concatenate([em_cur[b["match_id"]][0] for b in tr_bouts], axis=0)
        dw = np.concatenate([em_cur[b["match_id"]][1] for b in tr_bouts], axis=0) * ep_domain_w
        w0_arr = np.array([em_cur[b["match_id"]][3] for b in tr_bouts], dtype=np.float32)
        arm_slots: list[list[int]] = []
        for bi, b in enumerate(tr_bouts):
            s0, _ = slices[bi]
            rm = em_cur[b["match_id"]][2]
            arm_slots.append([s0 + i for i, ep in enumerate(b["episodes"]) if ep.arm == "right" and rm[i] > 0.5])
            arm_slots.append([s0 + i for i, ep in enumerate(b["episodes"]) if ep.arm == "left" and rm[i] > 0.5])
        k_max = max(1, max(len(x) for x in arm_slots))
        slot_np = np.zeros((2 * len(tr_bouts), k_max), dtype=np.int64)
        mask_np = np.zeros((2 * len(tr_bouts), k_max), dtype=bool)
        for ri, sl in enumerate(arm_slots):
            for ci, idx_ep in enumerate(sl):
                slot_np[ri, ci] = idx_ep
                mask_np[ri, ci] = True
        val_sum = np.maximum(1e-6, np.sum(g4[:, 1:4], axis=1, keepdims=True))
        val_w_np = (
            (1.0 - g4[:, 0]).astype(np.float32)
            if use_em_align
            else np.concatenate([(b["y_val"] >= 0).astype(np.float32) for b in tr_bouts])
        ) * ep_domain_w
        return (
            torch.from_numpy((1.0 - g4[:, 0]).astype(np.float32)).to(device),
            torch.from_numpy(dw.astype(np.float32)).to(device),
            torch.from_numpy((g4[:, 1:4] / val_sum).astype(np.float32)).to(device),
            torch.from_numpy(val_w_np).to(device),
            torch.from_numpy(slot_np).to(device),
            torch.from_numpy(mask_np).to(device),
            torch.from_numpy(w0_arr).to(device),
        )

    y_det_t, det_w_t, y_val_dist_t, val_w_t, slot_t, mask_t, w0_t = _build_supervision_tensors(em_map)

    val_res_scale = 0.55
    base_lr = 3.2e-3 if use_em_align else 3.5e-3
    realign_ep = max(15, epochs // 2)

    models: list[TemporalEpisodeNet] = []
    member_dilations: list[list[int]] = []
    dl_eval_list: list[np.ndarray] = []
    vl_eval_list: list[np.ndarray] = []
    p4_eval_list: list[np.ndarray] = []
    member_proj_weights: dict[str, np.ndarray] = {}
    member_states: list[dict[str, Any]] = []
    ens_specs = DIVERSE_ENSEMBLE_MEMBER_SPECS if diverse_ens_specs else ENSEMBLE_MEMBER_SPECS

    def _member_profile(m_i: int) -> tuple[int, int, float, float, float, bool, dict[str, Any]]:
        # Returns (m_p4_d, m_p7_d, p4_scale, p4_min_sd, p7_scale, preserve_base_init, spec)
        if use_p4 and use_p7 and n_members == 3:
            if m_i == 0:
                return eff_p4_head_dim, 0, 0.35, 0.001, 0.0, False, ens_specs[0]
            if m_i == 1:
                return eff_p4_head_dim, eff_p7_head_dim, 0.22, 0.08, 0.16, True, ens_specs[0]
            return 0, 0, 0.0, 0.001, 0.0, False, ens_specs[0]
        if use_p4 and use_p7 and n_members >= 5:
            role = m_i % 5
            if role == 0:
                return eff_p4_head_dim, 0, 0.35, 0.001, 0.0, False, ens_specs[0]
            if role == 1:
                return eff_p4_head_dim, eff_p7_head_dim, 0.22, 0.08, 0.16, True, ens_specs[0]
            if role == 2:
                return eff_p4_head_dim, eff_p7_head_dim, 0.22, 0.08, 0.16, True, ens_specs[1]
            if role == 3:
                return 0, 0, 0.0, 0.001, 0.0, False, ens_specs[0]
            return 0, 0, 0.0, 0.001, 0.0, False, ens_specs[2]
        if use_p4 and (not use_p7) and n_members >= 5:
            role = m_i % 5
            if role in (0, 1, 2):
                return eff_p4_head_dim, 0, 0.35, 0.001, 0.0, False, ens_specs[role]
            return 0, 0, 0.0, 0.001, 0.0, False, ens_specs[role]
        spec_m = ens_specs[m_i % len(ens_specs)] if n_members > 1 else ens_specs[0]
        return eff_p4_head_dim, eff_p7_head_dim, 0.35, 0.001, 0.20, False, spec_m

    p4_r0_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if eff_p4_head_dim > 0:
        p4_r0_cache[(0.35, 0.001)] = (p4_head_oof_np, p4_head_mu, p4_head_sd, p4_head_w)
    p7_r0_cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if eff_p7_head_dim > 0:
        p7_r0_cache[0.20] = (p7_head_oof_np, p7_head_mu, p7_head_sd, p7_head_w)

    p4_bout_all = (
        np.concatenate([build_bout_p4_head_inputs(b["episodes"]) for b in tr_bouts if b["episodes"]], axis=0).astype(np.float32)
        if eff_p4_head_dim > 0
        else None
    )
    p7_bout_all = (
        np.concatenate([build_bout_p7_head_inputs(b["episodes"]) for b in tr_bouts if b["episodes"]], axis=0).astype(np.float32)
        if eff_p7_head_dim > 0
        else None
    )

    y_det_r0, det_w_r0, y_val_r0, val_w_r0, slot_r0, mask_r0, w0_r0 = y_det_t, det_w_t, y_val_dist_t, val_w_t, slot_t, mask_t, w0_t

    for m_idx in range(n_members):
        m_p4_d, m_p7_d, p4_sc, p4_msd, p7_sc, pres_init, spec = _member_profile(m_idx)
        m_seed = seed + int(spec.get("s_off", 19 * m_idx))
        torch.manual_seed(m_seed)
        np.random.seed(m_seed)
        dils = tuple(int(d) for d in spec["dilations"])
        net_m = TemporalEpisodeNet(
            tab_dim=tabs.shape[1],
            val_dim=vals.shape[1],
            seq_ch=seqs.shape[1],
            emb_dim=eff_emb_dim,
            p4_head_dim=m_p4_d,
            p7_head_dim=m_p7_d,
            export_p4_head_dim=eff_p4_head_dim,
            export_p7_head_dim=eff_p7_head_dim,
            use_tcn=use_tcn,
            use_p4_tcn=False,
            dilations=dils,  # type: ignore[arg-type]
            hidden_dim=int(spec["hidden_dim"]),
            drop_p=float(spec["drop"]),
            val_res_scale=val_res_scale,
            preserve_base_init=pres_init,
        ).to(device)
        opt_m = torch.optim.AdamW(net_m.parameters(), lr=base_lr * float(spec["lr_mult"]), weight_decay=float(spec["wd"]))
        models.append(net_m)
        member_dilations.append(list(dils))

        et_m = et
        pmu_m, pcomp_m = pca_mean, pca_comp

        if m_p4_d > 0:
            key4 = (p4_sc, p4_msd)
            if key4 not in p4_r0_cache:
                p4_r0_cache[key4] = compute_inner_oof_p4_head(tr_bouts, slices, gamma4_np, proj_scale=p4_sc, min_sd=p4_msd)
            p4_oof_m, p4_mu_m, p4_sd_m, p4_w_m = p4_r0_cache[key4]
            p4_in_m: torch.Tensor | None = torch.from_numpy(p4_oof_m).to(device)
        else:
            p4_mu_m, p4_sd_m, p4_w_m = p4_head_mu, p4_head_sd, p4_head_w
            p4_in_m = None

        if m_p7_d > 0:
            if p7_sc not in p7_r0_cache:
                p7_r0_cache[p7_sc] = compute_inner_oof_p7_head(tr_bouts, slices, gamma4_np, proj_scale=p7_sc)
            p7_oof_m, p7_mu_m, p7_sd_m, p7_w_m = p7_r0_cache[p7_sc]
            p7_in_m: torch.Tensor | None = torch.from_numpy(p7_oof_m).to(device)
        else:
            p7_mu_m, p7_sd_m, p7_w_m = p7_head_mu, p7_head_sd, p7_head_w
            p7_in_m = None

        yd_m, dw_m, yvd_m, vw_m, sl_m, mk_m, w0_m = y_det_r0, det_w_r0, y_val_r0, val_w_r0, slot_r0, mask_r0, w0_r0
        g4_latest_m = gamma4_np

        for ep_num in range(epochs):
            if use_em_align and ep_num == realign_ep:
                net_m.eval()
                with torch.no_grad():
                    p4_mid_m = net_m(xt, st, vt_t, et_m, None, p4_in_m, p7_in_m)[2].detach().cpu().numpy()
                mid_map_m = {
                    b["match_id"]: [p4_mid_m[k].astype(np.float64) for k in range(slices[bi][0], slices[bi][1])]
                    for bi, b in enumerate(tr_bouts)
                }
                em_m = compute_fold_em_targets(
                    tr_bouts, mid_map_m, burst_anchors=fold_burst_anchors, miss_prob=em_miss_prob
                )
                g4_m = np.concatenate([em_m[b["match_id"]][0] for b in tr_bouts], axis=0)
                g4_latest_m = g4_m
                if eff_emb_dim > 0 and emb_mode == "sup8":
                    embs_m1, pmu_m, pcomp_m = compute_inner_oof_embs(tr_bouts, slices, g4_m, emb_dim=eff_emb_dim)
                    et_m = torch.from_numpy(embs_m1).to(device)
                if m_p4_d > 0:
                    p4_o1, p4_mu_m, p4_sd_m, p4_w_m = compute_inner_oof_p4_head(
                        tr_bouts, slices, g4_m, proj_scale=p4_sc, min_sd=p4_msd
                    )
                    p4_in_m = torch.from_numpy(p4_o1).to(device)
                if m_p7_d > 0:
                    p7_o1, p7_mu_m, p7_sd_m, p7_w_m = compute_inner_oof_p7_head(
                        tr_bouts, slices, g4_m, proj_scale=p7_sc
                    )
                    p7_in_m = torch.from_numpy(p7_o1).to(device)
                yd_m, dw_m, yvd_m, vw_m, sl_m, mk_m, w0_m = _build_supervision_tensors(em_m)

            net_m.train()
            opt_m.zero_grad()
            det_logits, val_logits, p4 = net_m(xt, st, vt_t, et_m, None, p4_in_m, p7_in_m)
            loss_det = (F.binary_cross_entropy_with_logits(det_logits, yd_m, reduction="none") * dw_m).sum() / torch.clamp(dw_m.sum(), min=1.0)
            loss_val = (-(yvd_m * F.log_softmax(val_logits, dim=-1)).sum(dim=-1) * vw_m).sum() / torch.clamp(vw_m.sum(), min=1.0)
            loss = loss_det + 0.45 * loss_val
            if use_bout_loss and ep_num >= 8:
                exp_l1, dp_nll = tree_dp.forward_loss(
                    p4,
                    sl_m,
                    mk_m,
                    gt_a_t,
                    gt_b_t,
                    gt_max_t,
                    gt_min_t,
                    w0_m,
                    under_weight=under_count_weight,
                    bout_weights=bout_w_t,
                )
                loss = loss + float(dp_l1_weight) * exp_l1 + 0.08 * dp_nll
            loss.backward()
            opt_m.step()

        member_states.append({
            "m_idx": m_idx,
            "net_m": net_m,
            "m_p4_d": m_p4_d,
            "m_p7_d": m_p7_d,
            "spec": spec,
            "pmu_m": pmu_m,
            "pcomp_m": pcomp_m,
            "p4_mu_m": p4_mu_m,
            "p4_sd_m": p4_sd_m,
            "p4_w_m": p4_w_m,
            "p7_mu_m": p7_mu_m,
            "p7_sd_m": p7_sd_m,
            "p7_w_m": p7_w_m,
            "et_m": et_m,
            "p4_in_m": p4_in_m,
            "p7_in_m": p7_in_m,
            "yd_m": yd_m,
            "dw_m": dw_m,
            "yvd_m": yvd_m,
            "vw_m": vw_m,
            "sl_m": sl_m,
            "mk_m": mk_m,
            "w0_m": w0_m,
            "g4_m": g4_latest_m,
        })

    # Pillar 8 fold-safe semi-supervised self-training (Round-1 fold teacher -> Round-2 fine-tuned student)
    if st_cache is not None and int(st_cache.get("n", 0)) > 0 and st_weight > 0.0 and st_epochs > 0:
        n_u = int(st_cache["n"])
        u_tabs_np = ((st_cache["tab_raw"] - tab_mu) / tab_sd).astype(np.float32)
        u_seqs_np = st_cache["seq"]
        u_vals_np = st_cache["val"]
        u_emb_raw = st_cache["emb"]
        u_has_tile = st_cache["has_tile"]
        u_p6_out = st_cache["p6_outlier"]
        u_p4_mat = st_cache["p4_bout_mat"]
        u_p7_mat = st_cache["p7_bout_mat"]

        u_dl_members: list[np.ndarray] = []
        u_vl_members: list[np.ndarray] = []
        batch_sz = 4096
        for mst in member_states:
            net_m = mst["net_m"]
            net_m.eval()
            dl_chunks: list[np.ndarray] = []
            vl_chunks: list[np.ndarray] = []
            with torch.no_grad():
                for b0 in range(0, n_u, batch_sz):
                    b1 = min(n_u, b0 + batch_sz)
                    xt_u = torch.from_numpy(u_tabs_np[b0:b1]).to(device)
                    st_u = torch.from_numpy(u_seqs_np[b0:b1]).to(device)
                    vt_u = torch.from_numpy(u_vals_np[b0:b1]).to(device)
                    if eff_emb_dim > 0:
                        e_sub = ((u_emb_raw[b0:b1] - mst["pmu_m"]) @ mst["pcomp_m"]).astype(np.float32)
                        e_sub[~u_has_tile[b0:b1]] = 0.0
                        et_u: torch.Tensor | None = torch.from_numpy(e_sub).to(device)
                    else:
                        et_u = None
                    if mst["m_p4_d"] > 0:
                        p4_sub = np.clip(
                            np.clip((u_p4_mat[b0:b1] - mst["p4_mu_m"]) / mst["p4_sd_m"], -3.5, 3.5) @ mst["p4_w_m"],
                            -2.5,
                            2.5,
                        ).astype(np.float32)
                        p4_u: torch.Tensor | None = torch.from_numpy(p4_sub).to(device)
                    else:
                        p4_u = None
                    if mst["m_p7_d"] > 0:
                        p7_sub = np.clip(
                            np.clip((u_p7_mat[b0:b1] - mst["p7_mu_m"]) / mst["p7_sd_m"], -3.5, 3.5) @ mst["p7_w_m"],
                            -2.5,
                            2.5,
                        ).astype(np.float32)
                        p7_u: torch.Tensor | None = torch.from_numpy(p7_sub).to(device)
                    else:
                        p7_u = None
                    dl_b, vl_b, _ = net_m(xt_u, st_u, vt_u, et_u, None, p4_u, p7_u)
                    dl_chunks.append(dl_b.detach().cpu().numpy())
                    vl_chunks.append(vl_b.detach().cpu().numpy())
            u_dl_members.append(np.concatenate(dl_chunks, axis=0))
            u_vl_members.append(np.concatenate(vl_chunks, axis=0))

        u_dl_stack = np.stack(u_dl_members, axis=0)
        u_vl_stack = np.stack(u_vl_members, axis=0)
        u_q_members = 1.0 / (1.0 + np.exp(-np.clip(u_dl_stack, -25.0, 25.0)))
        u_q_min = np.min(u_q_members, axis=0)
        u_dl_med = np.median(u_dl_stack, axis=0)
        u_vl_med = np.median(u_vl_stack, axis=0)
        u_q = 1.0 / (1.0 + np.exp(-np.clip(u_dl_med, -25.0, 25.0)))
        u_vl_sh = u_vl_med - np.max(u_vl_med, axis=-1, keepdims=True)
        u_vp = np.exp(u_vl_sh) / np.sum(np.exp(u_vl_sh), axis=-1, keepdims=True)
        u_vmax = np.max(u_vp, axis=-1)
        u_p4 = np.column_stack([1.0 - u_q, u_q[:, None] * u_vp]).astype(np.float32)

        is_rep = np.zeros(n_u, dtype=bool)
        for _, _, r_idx, l_idx, r_t, l_t in st_cache["bout_slices"]:
            if r_idx:
                for cl in cluster_arm_episodes([(r_idx[k], r_t[k], u_p4[r_idx[k]]) for k in range(len(r_idx))]):
                    is_rep[int(cl["best_ei"])] = True
            if l_idx:
                for cl in cluster_arm_episodes([(l_idx[k], l_t[k], u_p4[l_idx[k]]) for k in range(len(l_idx))]):
                    is_rep[int(cl["best_ei"])] = True

        pos_mask = (
            is_rep
            & u_has_tile
            & (~u_p6_out)
            & (u_q >= float(st_pos_thr))
            & (u_vmax >= float(st_val_thr))
            & (u_q_min >= max(0.50, float(st_pos_thr) - 0.12))
        )
        neg_mask = u_q <= float(st_neg_thr)
        pos_idx = np.where(pos_mask)[0]
        neg_idx_all = np.where(neg_mask)[0]

        if len(pos_idx) >= 20 and len(neg_idx_all) >= 20:
            rng_st = np.random.default_rng(seed + 7919)
            target_neg = max(2000, round(float(st_neg_ratio) * len(pos_idx)))
            if len(neg_idx_all) > target_neg:
                neg_idx = np.sort(rng_st.choice(neg_idx_all, size=target_neg, replace=False))
            else:
                neg_idx = neg_idx_all
            neg_scale = min(1.0, (float(st_neg_ratio) * len(pos_idx)) / max(1.0, float(len(neg_idx))))

            sel_idx = np.concatenate([pos_idx, neg_idx])
            st_yd_np = np.concatenate([
                np.clip(u_q[pos_idx], 0.85, 0.98),
                np.clip(u_q[neg_idx], 0.01, 0.08),
            ]).astype(np.float32)
            st_dw_np = np.concatenate([
                np.ones(len(pos_idx), dtype=np.float32),
                np.full(len(neg_idx), neg_scale, dtype=np.float32),
            ])
            st_yvd_np = u_vp[sel_idx].astype(np.float32)
            pos_vw = np.ones(len(pos_idx), dtype=np.float32)
            if st_val_class_balance and len(pos_idx) > 0:
                v_cls_p = np.argmax(u_vp[pos_idx], axis=-1)
                cls_cnt = np.array([max(1, int((v_cls_p == c).sum())) for c in range(3)], dtype=np.float64)
                inv_f = len(pos_idx) / (3.0 * cls_cnt)
                inv_f = np.clip(inv_f, 0.5, 2.2)
                pos_vw = inv_f[v_cls_p].astype(np.float32)
                pos_vw = pos_vw / max(1e-6, float(np.mean(pos_vw)))
            st_vw_np = np.concatenate([
                pos_vw,
                np.zeros(len(neg_idx), dtype=np.float32),
            ])

            if log_st_stats:
                v_cls = np.argmax(u_vp[pos_idx], axis=-1)
                print(
                    f"    [pillar8_self_train] n_u={n_u} ({st_cache['n_bouts']} bouts) -> "
                    f"pos={len(pos_idx)} (+2:{int((v_cls == 0).sum())}, +3:{int((v_cls == 1).sum())}, +4:{int((v_cls == 2).sum())}), "
                    f"neg={len(neg_idx)}/{len(neg_idx_all)} (neg_scale={neg_scale:.3f}, w={st_weight}, emb_w={st_emb_weight})",
                    flush=True,
                )

            st_xt_t = torch.from_numpy(u_tabs_np[sel_idx]).to(device)
            st_st_t = torch.from_numpy(u_seqs_np[sel_idx]).to(device)
            st_vt_t = torch.from_numpy(u_vals_np[sel_idx]).to(device)
            st_yd_t = torch.from_numpy(st_yd_np).to(device)
            st_dw_t = torch.from_numpy(st_dw_np).to(device)
            st_yvd_t = torch.from_numpy(st_yvd_np).to(device)
            st_vw_t = torch.from_numpy(st_vw_np).to(device)

            extra_emb_pack = None
            if eff_emb_dim > 0 and emb_mode == "sup8" and st_emb_weight > 0.0:
                tile_sel = u_has_tile[sel_idx]
                if int(np.sum(tile_sel)) >= 20:
                    ts_idx = sel_idx[tile_sel]
                    ts_q = st_yd_np[tile_sel]
                    ts_vp = st_yvd_np[tile_sel]
                    ts_g4 = np.column_stack([1.0 - ts_q, ts_q[:, None] * ts_vp]).astype(np.float32)
                    extra_emb_pack = (
                        u_emb_raw[ts_idx],
                        ts_g4,
                        st_cache["adv_c8"][ts_idx],
                        st_cache["nonpt_c910"][ts_idx],
                        float(st_emb_weight),
                    )

            for mst in member_states:
                net_m = mst["net_m"]
                spec = mst["spec"]
                if extra_emb_pack is not None:
                    embs_m2, pmu_m2, pcomp_m2 = compute_inner_oof_embs(
                        tr_bouts, slices, mst["g4_m"], emb_dim=eff_emb_dim, extra_emb_pack=extra_emb_pack
                    )
                    mst["et_m"] = torch.from_numpy(embs_m2).to(device)
                    mst["pmu_m"] = pmu_m2
                    mst["pcomp_m"] = pcomp_m2

                if eff_emb_dim > 0:
                    st_e_np = ((u_emb_raw[sel_idx] - mst["pmu_m"]) @ mst["pcomp_m"]).astype(np.float32)
                    st_e_np[~u_has_tile[sel_idx]] = 0.0
                    st_et_m: torch.Tensor | None = torch.from_numpy(st_e_np).to(device)
                else:
                    st_et_m = None
                if mst["m_p4_d"] > 0:
                    st_p4_np = np.clip(
                        np.clip((u_p4_mat[sel_idx] - mst["p4_mu_m"]) / mst["p4_sd_m"], -3.5, 3.5) @ mst["p4_w_m"],
                        -2.5,
                        2.5,
                    ).astype(np.float32)
                    st_p4_m: torch.Tensor | None = torch.from_numpy(st_p4_np).to(device)
                else:
                    st_p4_m = None
                if mst["m_p7_d"] > 0:
                    st_p7_np = np.clip(
                        np.clip((u_p7_mat[sel_idx] - mst["p7_mu_m"]) / mst["p7_sd_m"], -3.5, 3.5) @ mst["p7_w_m"],
                        -2.5,
                        2.5,
                    ).astype(np.float32)
                    st_p7_m: torch.Tensor | None = torch.from_numpy(st_p7_np).to(device)
                else:
                    st_p7_m = None

                opt_st = torch.optim.AdamW(
                    net_m.parameters(), lr=0.45 * base_lr * float(spec["lr_mult"]), weight_decay=float(spec["wd"])
                )
                for _ in range(int(st_epochs)):
                    net_m.train()
                    opt_st.zero_grad()
                    det_logits, val_logits, p4 = net_m(
                        xt, st, vt_t, mst["et_m"], None, mst["p4_in_m"], mst["p7_in_m"]
                    )
                    loss_det = (
                        F.binary_cross_entropy_with_logits(det_logits, mst["yd_m"], reduction="none") * mst["dw_m"]
                    ).sum() / torch.clamp(mst["dw_m"].sum(), min=1.0)
                    loss_val = (
                        -(mst["yvd_m"] * F.log_softmax(val_logits, dim=-1)).sum(dim=-1) * mst["vw_m"]
                    ).sum() / torch.clamp(mst["vw_m"].sum(), min=1.0)
                    loss = loss_det + 0.45 * loss_val
                    if use_bout_loss:
                        exp_l1, dp_nll = tree_dp.forward_loss(
                            p4,
                            mst["sl_m"],
                            mst["mk_m"],
                            gt_a_t,
                            gt_b_t,
                            gt_max_t,
                            gt_min_t,
                            mst["w0_m"],
                            under_weight=under_count_weight,
                            bout_weights=bout_w_t,
                        )
                        loss = loss + float(dp_l1_weight) * exp_l1 + 0.08 * dp_nll

                    st_det_l, st_val_l, _ = net_m(st_xt_t, st_st_t, st_vt_t, st_et_m, None, st_p4_m, st_p7_m)
                    loss_st_det = (
                        F.binary_cross_entropy_with_logits(st_det_l, st_yd_t, reduction="none") * st_dw_t
                    ).sum() / torch.clamp(st_dw_t.sum(), min=1.0)
                    loss_st_val = (
                        -(st_yvd_t * F.log_softmax(st_val_l, dim=-1)).sum(dim=-1) * st_vw_t
                    ).sum() / torch.clamp(st_vw_t.sum(), min=1.0)
                    loss = loss + float(st_weight) * (loss_st_det + 0.45 * loss_st_val)
                    loss.backward()
                    opt_st.step()

    for mst in member_states:
        m_idx = mst["m_idx"]
        net_m = mst["net_m"]
        m_p4_d = mst["m_p4_d"]
        m_p7_d = mst["m_p7_d"]
        pmu_m, pcomp_m = mst["pmu_m"], mst["pcomp_m"]
        p4_mu_m, p4_sd_m, p4_w_m = mst["p4_mu_m"], mst["p4_sd_m"], mst["p4_w_m"]
        p7_mu_m, p7_sd_m, p7_w_m = mst["p7_mu_m"], mst["p7_sd_m"], mst["p7_w_m"]

        if m_idx == 0:
            pca_mean, pca_comp = pmu_m, pcomp_m
            if m_p4_d > 0:
                p4_head_mu, p4_head_sd, p4_head_w = p4_mu_m, p4_sd_m, p4_w_m
            if m_p7_d > 0:
                p7_head_mu, p7_head_sd, p7_head_w = p7_mu_m, p7_sd_m, p7_w_m

        if n_members > 1:
            pref_m = f"m{m_idx}_"
            if eff_emb_dim > 0:
                member_proj_weights[f"{pref_m}pca_mean"] = pmu_m.astype(np.float32)
                member_proj_weights[f"{pref_m}pca_comp"] = pcomp_m.astype(np.float32)
            if m_p4_d > 0:
                member_proj_weights[f"{pref_m}p4_head_mu"] = p4_mu_m.astype(np.float32)
                member_proj_weights[f"{pref_m}p4_head_sd"] = p4_sd_m.astype(np.float32)
                member_proj_weights[f"{pref_m}p4_head_w"] = p4_w_m.astype(np.float32)
            if m_p7_d > 0:
                member_proj_weights[f"{pref_m}p7_head_mu"] = p7_mu_m.astype(np.float32)
                member_proj_weights[f"{pref_m}p7_head_sd"] = p7_sd_m.astype(np.float32)
                member_proj_weights[f"{pref_m}p7_head_w"] = p7_w_m.astype(np.float32)

        net_m.eval()
        with torch.no_grad():
            et_ev_m = (
                torch.from_numpy(
                    np.stack([((ep.emb[None, :] - pmu_m) @ pcomp_m)[0] if ep.has_tile else np.zeros(eff_emb_dim, np.float32) for ep in tr_eps]).astype(np.float32)
                ).to(device)
                if eff_emb_dim > 0
                else None
            )
            p4_ev_m = (
                torch.from_numpy(np.clip(np.clip((p4_bout_all - p4_mu_m) / p4_sd_m, -3.5, 3.5) @ p4_w_m, -2.5, 2.5).astype(np.float32)).to(device)
                if (m_p4_d > 0 and p4_bout_all is not None)
                else None
            )
            p7_ev_m = (
                torch.from_numpy(np.clip(np.clip((p7_bout_all - p7_mu_m) / p7_sd_m, -3.5, 3.5) @ p7_w_m, -2.5, 2.5).astype(np.float32)).to(device)
                if (m_p7_d > 0 and p7_bout_all is not None)
                else None
            )
            dl_m, vl_m, p4_m = net_m(xt, st, vt_t, et_ev_m, None, p4_ev_m, p7_ev_m)
            dl_eval_list.append(dl_m.detach().cpu().numpy())
            vl_eval_list.append(vl_m.detach().cpu().numpy())
            p4_eval_list.append(p4_m.detach().cpu().numpy().astype(np.float32))

    oof_cal_map: dict[str, list[np.ndarray]] = {}
    if n_members == 1:
        p4_tr_np = p4_eval_list[0]
    elif ensemble_avg_mode == "median":
        dl_ens = np.median(np.stack(dl_eval_list, axis=0), axis=0)
        vl_ens = np.median(np.stack(vl_eval_list, axis=0), axis=0)
        q_e = 1.0 / (1.0 + np.exp(-np.clip(dl_ens, -25.0, 25.0)))
        vl_sh = vl_ens - np.max(vl_ens, axis=-1, keepdims=True)
        vp_e = np.exp(vl_sh) / np.sum(np.exp(vl_sh), axis=-1, keepdims=True)
        p4_tr_np = np.column_stack([1.0 - q_e, q_e[:, None] * vp_e]).astype(np.float32)
    elif ensemble_avg_mode == "trim" and n_members >= 5:
        dl_ens = np.mean(np.sort(np.stack(dl_eval_list, axis=0), axis=0)[1:-1], axis=0)
        vl_ens = np.mean(np.sort(np.stack(vl_eval_list, axis=0), axis=0)[1:-1], axis=0)
        q_e = 1.0 / (1.0 + np.exp(-np.clip(dl_ens, -25.0, 25.0)))
        vl_sh = vl_ens - np.max(vl_ens, axis=-1, keepdims=True)
        vp_e = np.exp(vl_sh) / np.sum(np.exp(vl_sh), axis=-1, keepdims=True)
        p4_tr_np = np.column_stack([1.0 - q_e, q_e[:, None] * vp_e]).astype(np.float32)
    elif ensemble_avg_mode == "logit":
        dl_ens = np.mean(dl_eval_list, axis=0)
        vl_ens = np.mean(vl_eval_list, axis=0)
        q_e = 1.0 / (1.0 + np.exp(-np.clip(dl_ens, -25.0, 25.0)))
        vl_sh = vl_ens - np.max(vl_ens, axis=-1, keepdims=True)
        vp_e = np.exp(vl_sh) / np.sum(np.exp(vl_sh), axis=-1, keepdims=True)
        p4_tr_np = np.column_stack([1.0 - q_e, q_e[:, None] * vp_e]).astype(np.float32)
    else:
        p4_tr_np = np.mean(p4_eval_list, axis=0).astype(np.float32)

    weights: dict[str, np.ndarray] = {
        "tab_mu": tab_mu.astype(np.float32),
        "tab_sd": tab_sd.astype(np.float32),
    }
    weights.update(models[0].export_member_dict(prefix=""))
    if n_members > 1:
        for m_idx, net_m in enumerate(models):
            weights.update(net_m.export_member_dict(prefix=f"m{m_idx}_"))
        weights.update(member_proj_weights)
    if eff_emb_dim > 0:
        weights["pca_mean"] = pca_mean.astype(np.float32)
        weights["pca_comp"] = pca_comp.astype(np.float32)
    if eff_p4_head_dim > 0:
        weights["p4_head_mu"] = p4_head_mu.astype(np.float32)
        weights["p4_head_sd"] = p4_head_sd.astype(np.float32)
        weights["p4_head_w"] = p4_head_w.astype(np.float32)
    if eff_p7_head_dim > 0:
        weights["p7_head_mu"] = p7_head_mu.astype(np.float32)
        weights["p7_head_sd"] = p7_head_sd.astype(np.float32)
        weights["p7_head_w"] = p7_head_w.astype(np.float32)

    meta_partial: dict[str, Any] = {
        "model": "temporal_decoder_v3" if (use_p4 or use_p7 or n_members > 1) else "temporal_decoder_v2",
        "use_p6": use_p6,
        "use_sg": use_sg,
        "use_p4": use_p4,
        "use_p4_raw_tab": False,
        "use_p4_tcn": False,
        "p4_val_uncert_gate": False,
        "p4_head_dim": eff_p4_head_dim,
        "use_p7": use_p7,
        "use_p7_raw_tab": False,
        "p7_head_dim": eff_p7_head_dim,
        "use_burst_stats": use_burst_stats,
        "use_state_ctx": use_state_ctx,
        "use_state_ctx_val": use_state_ctx_val,
        "use_tcn": use_tcn,
        "n_members": n_members,
        "ensemble_avg_mode": ensemble_avg_mode,
        "member_dilations": member_dilations,
        "emb_dim": eff_emb_dim,
        "emb_mode": emb_mode,
        "pose_mp_only": pose_mp_only,
        "seq_base_channels": SEQ_BASE_CHANNELS,
        "val_residual_scale": val_res_scale,
    }
    return weights, meta_partial, p4_tr_np, p4_eval_list, oof_cal_map, slices


def fit_single_model(
    tr_bouts: list[dict[str, Any]],
    *,
    cal_bouts: list[dict[str, Any]] | None = None,
    device: str,
    dp_helper: FastTreeDPHelper | None = None,
    fold_burst_anchors: dict[tuple[str, str], list[tuple[float, float, str]]] | None = None,
    use_p6: bool = True,
    use_sg: bool = True,
    use_p4: bool = False,
    use_p4_occluded: bool = False,
    use_p7: bool = False,
    use_tcn: bool = True,
    emb_mode: str = "none",  # "none" | "sup8" | "pca8"
    use_em_align: bool = True,
    use_bout_loss: bool = True,
    pose_mp_only: bool = False,
    ensemble_k: int = 1,
    ensemble_avg_mode: str = "logit",
    use_oof_cal: bool = False,
    decoder_for_cal: str = "joint_bayes",
    epochs: int = 60,
    seed: int = 42,
    use_burst_stats: bool = False,
    use_state_ctx: bool = False,
    use_state_ctx_val: bool = False,
    diverse_ens_specs: bool = False,
    under_count_weight: float = 1.0,
    dp_l1_weight: float = 0.18,
    em_miss_prob: float = 0.10,
    expanded_cal_grid: bool = False,
    st_cache: dict[str, Any] | None = None,
    st_pos_thr: float = 0.85,
    st_val_thr: float = 0.80,
    st_neg_thr: float = 0.08,
    st_weight: float = 0.30,
    st_neg_ratio: float = 3.0,
    st_emb_weight: float = 0.25,
    st_epochs: int = 25,
    st_val_class_balance: bool = False,
    extra_train_weight: float = 1.0,
    norm_on_cal_only: bool = False,
    log_st_stats: bool = False,
) -> NumpyTemporalEpisodeClassifier:
    """Fits single or multi-seed ensemble `TemporalEpisodeNet` + Lattice EM + Differentiable DP strictly on `tr_bouts`."""
    tree_dp = dp_helper if dp_helper is not None else FastTreeDPHelper(device)
    weights, meta_partial, p4_tr_np, p4_eval_list, oof_cal_map, slices = _fit_neural_members_on_bouts(
        tr_bouts,
        device=device,
        tree_dp=tree_dp,
        fold_burst_anchors=fold_burst_anchors,
        use_p6=use_p6,
        use_sg=use_sg,
        use_p4=use_p4,
        use_p7=use_p7,
        use_tcn=use_tcn,
        emb_mode=emb_mode,
        use_em_align=use_em_align,
        use_bout_loss=use_bout_loss,
        pose_mp_only=pose_mp_only,
        ensemble_k=ensemble_k,
        ensemble_avg_mode=ensemble_avg_mode,
        use_oof_cal=(use_oof_cal and decoder_for_cal != "hard_sum"),
        epochs=epochs,
        seed=seed,
        use_burst_stats=use_burst_stats,
        use_state_ctx=use_state_ctx,
        use_state_ctx_val=use_state_ctx_val,
        diverse_ens_specs=diverse_ens_specs,
        under_count_weight=under_count_weight,
        dp_l1_weight=dp_l1_weight,
        em_miss_prob=em_miss_prob,
        st_cache=st_cache,
        st_pos_thr=st_pos_thr,
        st_val_thr=st_val_thr,
        st_neg_thr=st_neg_thr,
        st_weight=st_weight,
        st_neg_ratio=st_neg_ratio,
        st_emb_weight=st_emb_weight,
        st_epochs=st_epochs,
        st_val_class_balance=st_val_class_balance,
        extra_train_weight=extra_train_weight,
        norm_on_cal_only=norm_on_cal_only,
        log_st_stats=log_st_stats,
    )

    if use_p4 and use_p4_occluded and "p4_head_mu" in weights and "p4_head_w" in weights:
        occ_w, occ_b = fit_occluded_transition_head(
            tr_bouts, weights["p4_head_mu"], weights["p4_head_sd"], weights["p4_head_w"]
        )
        weights["occ_w"] = occ_w
        weights["occ_b"] = occ_b

    eff_cal_bouts = cal_bouts if cal_bouts is not None else tr_bouts
    slice_by_mid = {b["match_id"]: slices[bi] for bi, b in enumerate(tr_bouts)}
    cal_raw_map = oof_cal_map if oof_cal_map else {
        b["match_id"]: [p4_tr_np[k] for k in range(slice_by_mid[b["match_id"]][0], slice_by_mid[b["match_id"]][1])]
        for b in eff_cal_bouts
    }

    q_fl_init = 0.08 if decoder_for_cal != "hard_sum" else 0.0
    member_cals: list[list[float]] | None = None
    if ensemble_avg_mode == "postcal_median" and len(p4_eval_list) > 1 and decoder_for_cal != "hard_sum":
        member_cals = []
        g7_m_list: list[float] = []
        thr_m_list: list[float] = []
        for m_arr in p4_eval_list:
            m_map = {
                b["match_id"]: [m_arr[k] for k in range(slice_by_mid[b["match_id"]][0], slice_by_mid[b["match_id"]][1])]
                for b in eff_cal_bouts
            }
            am, bm, qfm, g7m, thrm = calibrate_on_train_bouts(
                eff_cal_bouts,
                m_map,
                decoder=decoder_for_cal,
                use_sg_potentials=use_sg,
                use_p7_guard=use_p7,
                q_floor=q_fl_init,
                search_fine_grid=expanded_cal_grid,
            )
            member_cals.append([round(am, 4), round(bm, 4), round(qfm, 4)])
            g7_m_list.append(g7m)
            thr_m_list.append(thrm)
        alpha, beta, best_qf = 1.0, 0.0, float(np.median([mc[2] for mc in member_cals])) if member_cals else q_fl_init
        best_g7 = float(np.median(g7_m_list)) if use_p7 else 0.0
        best_thr = float(np.mean(thr_m_list))
    else:
        alpha, beta, best_qf, best_g7, best_thr = calibrate_on_train_bouts(
            eff_cal_bouts,
            cal_raw_map,
            decoder=decoder_for_cal,
            use_sg_potentials=use_sg,
            use_p7_guard=use_p7,
            q_floor=q_fl_init,
            search_fine_grid=(use_oof_cal or expanded_cal_grid),
        )

    # Calibrate Pillar 4b `occ_q_scale` strictly on `eff_cal_bouts` MAE when `use_p4_occluded=True`
    best_occ_scale = 0.0
    if use_p4 and use_p4_occluded and "occ_w" in weights:
        probe_clf = NumpyTemporalEpisodeClassifier(
            weights=weights,
            meta={**meta_partial, "occ_q_scale": 1.0, "cal_alpha": 1.0, "cal_beta": 0.0, "q_floor": 0.0},
        )
        best_occ_mae = float("inf")
        for osc in (0.0, 0.35, 0.55, 0.75):
            tot_m = 0.0
            for b in eff_cal_bouts:
                mid = b["match_id"]
                occ_eps_b = b.get("occ_episodes") or []
                base_raw = cal_raw_map[mid]
                if osc > 0.0 and occ_eps_b:
                    comb_raw_unit = probe_clf.predict_raw_episodes([*b["episodes"], *occ_eps_b])
                    occ_raw_unit = comb_raw_unit[len(b["episodes"]) :]
                    occ_raw = [
                        np.array([1.0 - osc * (1.0 - float(p[0])), osc * float(p[1]), osc * float(p[2]), osc * float(p[3])], np.float32)
                        for p in occ_raw_unit
                    ]
                    comb_eps = [*b["episodes"], *occ_eps_b]
                    comb_raw = [*base_raw, *occ_raw]
                else:
                    comb_eps = b["episodes"]
                    comb_raw = base_raw
                cal_p = apply_logit_calibration(comb_raw, alpha=alpha, beta=beta, q_floor=best_qf)
                rc = cluster_arm_episodes([(i, _ep_time(comb_eps[i]), cal_p[i]) for i in range(len(comb_eps)) if comb_eps[i].arm == "right"])
                lc = cluster_arm_episodes([(i, _ep_time(comb_eps[i]), cal_p[i]) for i in range(len(comb_eps)) if comb_eps[i].arm == "left"])
                if best_g7 > 0.0:
                    rc = apply_pillar7_coverage_guard(rc, comb_eps, guard_strength=best_g7)
                    lc = apply_pillar7_coverage_guard(lc, comb_eps, guard_strength=best_g7)
                rc, lc = apply_cross_arm_cooccurrence_potentials(rc, lc)
                if use_sg:
                    rc = apply_soft_state_graph_potentials(rc, comb_eps, b["sg"])
                    lc = apply_soft_state_graph_potentials(lc, comb_eps, b["sg"])
                pr, pl = exact_dp_arm_posterior(rc), exact_dp_arm_posterior(lc)
                sr, sl = decode_joint_order_bayes(pr, pl)
                ga, gb = b["ga"], b["gb"]
                tot_m += min(0.5 * (abs(sr - ga) + abs(sl - gb)), 0.5 * (abs(sr - gb) + abs(sl - ga)))
            m_osc = tot_m / max(1, len(eff_cal_bouts))
            if m_osc < best_occ_mae - 1e-6:
                best_occ_mae = m_osc
                best_occ_scale = osc

    meta = {
        **meta_partial,
        "use_p4_occluded": bool(use_p4 and use_p4_occluded and best_occ_scale > 0.0),
        "occ_q_scale": round(best_occ_scale, 4),
        "p7_guard_strength": round(best_g7, 4),
        "use_oof_cal": use_oof_cal,
        "cal_alpha": round(alpha, 4) if decoder_for_cal != "hard_sum" else 1.0,
        "cal_beta": round(beta, 4) if decoder_for_cal != "hard_sum" else 0.0,
        "q_floor": round(best_qf, 4) if decoder_for_cal != "hard_sum" else 0.0,
        "event_threshold": round(best_thr, 4),
        "decoder": decoder_for_cal,
    }
    if member_cals is not None:
        meta["member_cals"] = member_cals
    clf = NumpyTemporalEpisodeClassifier(weights=weights, meta=meta)

    if not pose_mp_only and tr_bouts and tr_bouts[0]["episodes"] and ensemble_avg_mode != "postcal_median":
        sample_eps = tr_bouts[0]["episodes"]
        uncal_clf = NumpyTemporalEpisodeClassifier(
            weights=clf.weights,
            meta={**meta, "cal_alpha": 1.0, "cal_beta": 0.0, "q_floor": 0.0},
        )
        np_preds = np.stack(uncal_clf.predict_episodes(sample_eps))
        pt_preds = p4_tr_np[slices[0][0] : slices[0][1]]
        diff = float(np.max(np.abs(np_preds - pt_preds)))
        if diff > 1e-4:
            raise RuntimeError(f"PyTorch vs NumPy parity drift too large: {diff:.2e}")
    return clf


def run_oof_cv(
    bouts: list[dict[str, Any]],
    group_key: str,
    *,
    device: str,
    dp_helper: FastTreeDPHelper | None = None,
    burst_by_mid_arm: dict[tuple[str, str], list[tuple[float, float, str]]] | None = None,
    extra_train_bouts: list[dict[str, Any]] | None = None,
    clean_train_only: bool = False,
    clean_train_scope: str = "ocr_clean",
    cal_include_extra_broadcast: bool = False,
    strict_lofo_filter_extra: bool = False,
    alt_eval_by_mid: dict[str, dict[str, Any]] | None = None,
    alt_shards_out: list[dict[str, Any]] | None = None,
    use_p6: bool = True,
    use_sg: bool = True,
    use_p4: bool = False,
    use_p4_occluded: bool = False,
    use_p7: bool = False,
    use_tcn: bool = True,
    emb_mode: str = "none",
    use_burst_anchors: bool = False,
    use_em_align: bool = True,
    use_bout_loss: bool = True,
    pose_mp_only: bool = False,
    ensemble_k: int = 1,
    ensemble_avg_mode: str = "logit",
    use_oof_cal: bool = False,
    decoder: str = "joint_bayes",
    epochs: int = 60,
    seed: int = 42,
    use_burst_stats: bool = False,
    use_state_ctx: bool = False,
    use_state_ctx_val: bool = False,
    diverse_ens_specs: bool = False,
    under_count_weight: float = 1.0,
    dp_l1_weight: float = 0.18,
    em_miss_prob: float = 0.10,
    expanded_cal_grid: bool = False,
    st_cache: dict[str, Any] | None = None,
    st_pos_thr: float = 0.85,
    st_val_thr: float = 0.80,
    st_neg_thr: float = 0.08,
    st_weight: float = 0.30,
    st_neg_ratio: float = 3.0,
    st_emb_weight: float = 0.25,
    st_epochs: int = 25,
    st_val_class_balance: bool = False,
    extra_train_weight: float = 1.0,
    norm_on_cal_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs strict Out-Of-Fold CV grouped by `group_key` and returns `(shard_records, metrics_summary)`."""
    groups = sorted({b[group_key] for b in bouts})
    shard_by_mid: dict[str, dict[str, Any]] = {}
    alt_shard_by_mid: dict[str, dict[str, Any]] = {}
    ev_agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    extra_tr = list(extra_train_bouts or [])
    tree_dp = dp_helper if dp_helper is not None else FastTreeDPHelper(device)

    clean_key = (
        "gold_clean"
        if clean_train_scope == "gold_singlecam"
        else ("verified_inclip" if clean_train_scope == "verified_inclip" else "ocr_verified_clean")
    )

    for fi, g_val in enumerate(groups):
        cal_fold_bouts = [
            b for b in bouts if b[group_key] != g_val and ((not clean_train_only) or bool(b.get(clean_key, True)))
        ]
        fold_extra_tr = (
            [b for b in extra_tr if b.get(group_key) != g_val]
            if (strict_lofo_filter_extra and group_key == "fam")
            else extra_tr
        )
        fold_extra_bc = [
            b for b in fold_extra_tr if str(b.get("row", {}).get("footage_type") or "") == "broadcast_masked"
        ]
        tr_bouts = cal_fold_bouts + fold_extra_tr
        cal_for_fit = (cal_fold_bouts + fold_extra_bc) if cal_include_extra_broadcast else cal_fold_bouts
        te_bouts = [b for b in bouts if b[group_key] == g_val]
        tr_mids = {b["match_id"] for b in tr_bouts}
        te_mids = {b["match_id"] for b in te_bouts}
        if tr_mids & te_mids:
            raise RuntimeError("Train-test bout overlap detected in OOF CV")

        fold_bursts = None
        if use_burst_anchors and burst_by_mid_arm is not None:
            fold_bursts = {k: v for k, v in burst_by_mid_arm.items() if k[0] in tr_mids}

        clf = fit_single_model(
            tr_bouts,
            cal_bouts=cal_for_fit,
            device=device,
            dp_helper=tree_dp,
            fold_burst_anchors=fold_bursts,
            use_p6=use_p6,
            use_sg=use_sg,
            use_p4=use_p4,
            use_p4_occluded=use_p4_occluded,
            use_p7=use_p7,
            use_tcn=use_tcn,
            emb_mode=emb_mode,
            use_em_align=use_em_align,
            use_bout_loss=use_bout_loss,
            pose_mp_only=pose_mp_only,
            ensemble_k=ensemble_k,
            ensemble_avg_mode=ensemble_avg_mode,
            use_oof_cal=use_oof_cal,
            decoder_for_cal=decoder,
            epochs=epochs,
            seed=seed + fi,
            use_burst_stats=use_burst_stats,
            diverse_ens_specs=diverse_ens_specs,
            under_count_weight=under_count_weight,
            dp_l1_weight=dp_l1_weight,
            em_miss_prob=em_miss_prob,
            expanded_cal_grid=expanded_cal_grid,
            st_cache=st_cache,
            st_pos_thr=st_pos_thr,
            st_val_thr=st_val_thr,
            st_neg_thr=st_neg_thr,
            st_weight=st_weight,
            st_neg_ratio=st_neg_ratio,
            st_emb_weight=st_emb_weight,
            st_epochs=st_epochs,
            st_val_class_balance=st_val_class_balance,
            extra_train_weight=extra_train_weight,
            norm_on_cal_only=norm_on_cal_only,
            log_st_stats=(fi == 0 and group_key == "vid"),
        )
        settings = TemporalDecoderSettings(
            decoder=decoder,
            event_threshold=float(clf.meta["event_threshold"]),
            use_state_graph_potentials=use_sg,
            use_cross_arm_potentials=True,
            use_pillar7_guard=use_p7,
            pillar7_guard_strength=float(clf.meta.get("p7_guard_strength", 0.0)),
            include_occluded_transitions=bool(clf.meta.get("use_p4_occluded", False)),
        )

        for b in te_bouts:
            t_s0 = time.perf_counter()
            base_eps: list[CandidateRaiseEpisode] = b["episodes"]
            if use_p4 and use_p4_occluded and float(clf.meta.get("occ_q_scale", 0.0)) > 0.0 and b.get("occ_episodes"):
                eps = sorted([*base_eps, *b["occ_episodes"]], key=lambda e: (e.t0, 1 if e.arm == "right" else 0))
            else:
                eps = base_eps

            if pose_mp_only:
                masked_eps = []
                for ep in eps:
                    cf, sq, vf = _featurize_episode(ep, use_p6=use_p6, use_sg=use_sg, pose_mp_only=True)
                    masked_eps.append(
                        CandidateRaiseEpisode(
                            **{
                                **ep.__dict__,
                                "core_feats": cf[:CORE_FEAT_DIM],
                                "seq": sq if use_sg else np.pad(sq, ((0, SEQ_CHANNELS - SEQ_BASE_CHANNELS), (0, 0))),
                                "val_feats": vf if use_sg else np.pad(vf, (0, 5)),
                            }
                        )
                    )
                p4_list = clf.predict_episodes(masked_eps)
            else:
                p4_list = clf.predict_episodes(eps)

            tally, extras = build_tally_from_episode_posteriors(
                b["bf"], eps, p4_list, b["sg"], settings, default_event_threshold=float(clf.meta["event_threshold"])
            )
            wall = b["prep_sec"] + (time.perf_counter() - t_s0)
            rec = evaluate_bout_result(
                b["row"], tally, wall_sec=wall, target_fps=float(b["bf"].meta.get("fps", 6.0)), coarse_to_fine=False
            )
            rec["temporal_decoder"] = {
                "cv_group_key": group_key,
                "held_out_group": g_val,
                **extras,
            }
            shard_by_mid[b["match_id"]] = rec

            if alt_eval_by_mid is not None and b["match_id"] in alt_eval_by_mid:
                ab = alt_eval_by_mid[b["match_id"]]
                t_a0 = time.perf_counter()
                alt_base_eps: list[CandidateRaiseEpisode] = ab["episodes"]
                if use_p4 and use_p4_occluded and float(clf.meta.get("occ_q_scale", 0.0)) > 0.0 and ab.get("occ_episodes"):
                    alt_eps = sorted([*alt_base_eps, *ab["occ_episodes"]], key=lambda e: (e.t0, 1 if e.arm == "right" else 0))
                else:
                    alt_eps = alt_base_eps
                alt_p4 = clf.predict_episodes(alt_eps)
                alt_tally, alt_extras = build_tally_from_episode_posteriors(
                    ab["bf"], alt_eps, alt_p4, ab["sg"], settings, default_event_threshold=float(clf.meta["event_threshold"])
                )
                alt_wall = ab["prep_sec"] + (time.perf_counter() - t_a0)
                alt_rec = evaluate_bout_result(
                    ab["row"], alt_tally, wall_sec=alt_wall, target_fps=float(ab["bf"].meta.get("fps", 6.0)), coarse_to_fine=False
                )
                alt_rec["temporal_decoder"] = {
                    "cv_group_key": group_key,
                    "held_out_group": g_val,
                    "alt_eval_cache": True,
                    **alt_extras,
                }
                alt_shard_by_mid[b["match_id"]] = alt_rec

            cv_evs = [
                {
                    "t": float(e["t_start"]),
                    "value": {"two_fingers_vertical": 2, "three_fingers_vertical": 3, "four_fingers_vertical": 4}[e["kind"]],
                    "arm": e.get("arm", "none"),
                }
                for e in rec["events"]
                if e.get("kind") in ("two_fingers_vertical", "three_fingers_vertical", "four_fingers_vertical")
            ]
            matched, _, _ = match_events(b["gt_evs"], cv_evs, -12.0, 3.0)
            votes = {"right=A": 0, "right=B": 0}
            for g_ev, c_ev in matched:
                key_a = (c_ev["arm"] == "right") == (g_ev["side"] == "A")
                votes["right=A" if key_a else "right=B"] += 1
            side_ok = max(votes.values())
            side_n = sum(votes.values())
            for k_agg in (b["fam"], "ALL"):
                a = ev_agg[k_agg]
                a["gt"] += len(b["gt_evs"])
                a["cv"] += len(cv_evs)
                a["tp"] += len(matched)
                a["val_ok"] += sum(1 for g_ev, c_ev in matched if (not g_ev["merged"]) and g_ev["value"] == c_ev["value"])
                a["val_n"] += sum(1 for g_ev, _ in matched if not g_ev["merged"])
                a["side_ok"] += side_ok
                a["side_n"] += side_n

    ordered_shards = [shard_by_mid[b["match_id"]] for b in bouts]
    if alt_shards_out is not None and alt_shard_by_mid:
        alt_shards_out.extend(alt_shard_by_mid[b["match_id"]] for b in bouts if b["match_id"] in alt_shard_by_mid)
    agg = aggregate_shard_results(ordered_shards)
    a_all = ev_agg["ALL"]
    rec_all = a_all["tp"] / max(1.0, a_all["gt"])
    prec_all = a_all["tp"] / max(1.0, a_all["cv"])
    f1_all = 2 * rec_all * prec_all / max(1e-9, rec_all + prec_all)

    by_fam_out: dict[str, dict[str, Any]] = {}
    for f, s in agg["by_family"].items():
        fa = ev_agg[f]
        f_rec = fa["tp"] / max(1.0, fa["gt"])
        f_prec = fa["tp"] / max(1.0, fa["cv"])
        f_f1 = 2 * f_rec * f_prec / max(1e-9, f_rec + f_prec)
        by_fam_out[f] = {
            "points_mae": s["points_mae"],
            "exact_pts_count": s["exact_pts_count"],
            "exact_pts_pct": s["exact_pts_pct"],
            "recall": round(f_rec, 3),
            "precision": round(f_prec, 3),
            "f1": round(f_f1, 3),
            "value_acc": round(fa["val_ok"] / max(1.0, fa["val_n"]), 3),
            "side_consistency": round(fa["side_ok"] / max(1.0, fa["side_n"]), 3),
            "cv_events": int(fa["cv"]),
            "gt_events": int(fa["gt"]),
        }

    summary_metrics = {
        "points_mae": agg["overall"]["points_mae"],
        "exact_pts_count": agg["overall"]["exact_pts_count"],
        "exact_pts_pct": agg["overall"]["exact_pts_pct"],
        "by_family": by_fam_out,
        "cv_events": int(a_all["cv"]),
        "recall": round(rec_all, 3),
        "precision": round(prec_all, 3),
        "f1": round(f1_all, 3),
        "value_acc": round(a_all["val_ok"] / max(1.0, a_all["val_n"]), 3),
        "side_consistency": round(a_all["side_ok"] / max(1.0, a_all["side_n"]), 3),
    }
    return ordered_shards, summary_metrics


def select_train_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description="Train and cross-validate the Pure-CV Temporal IBJJF Match Decoder v3")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ids-from", type=Path, default=DEFAULT_IDS_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--extra-train-cache-dir", type=Path, default=None, help="Optional separate cache dir for --extra-train-dataset")
    ap.add_argument("--extra-train-min-ref-vis", type=float, default=0.0, help="Drop extra train bouts with referee visibility below this fraction")
    ap.add_argument("--extra-train-filter-zero-signal", action="store_true", help="Drop extra train bouts with >=4 GT pts and zero p_pts_top3>=0.30 episodes")
    ap.add_argument("--extra-train-weight", type=float, default=1.0, help="Relative loss weight for extra train bouts vs calibration bouts")
    ap.add_argument("--norm-on-cal-only", action="store_true", help="Compute tab_mu/tab_sd strictly on calibration fold bouts")
    ap.add_argument("--self-train-cache-dir", type=Path, default=None, help="Optional separate cache dir for --self-train-dataset")
    ap.add_argument("--self-train-prep-cache", type=Path, default=None, help="Optional pickle cache for prepared self-train bouts")
    ap.add_argument("--eval-alt-cache-dir", type=Path, default=None, help="Optional alternate cache dir for strict OOF A/B evaluation")
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument(
        "--strict-lofo-filter-extra",
        action="store_true",
        help="Exclude held-out broadcast family from extra_train during 4-fold LOFO for zero-family-overlap LOFO",
    )
    ap.add_argument("--run-tag", default="cache_v23_fx2_temporal_v3")
    ap.add_argument("--model-out", type=Path, default=REPO / DEFAULT_TEMPORAL_MODEL_REL)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--prep-cache", type=Path, default=None, help="Optional pickle cache for prepared episodes")
    ap.add_argument("--prep-workers", type=int, default=min(8, os.cpu_count() or 1), help="CPU workers for episode extraction")
    ap.add_argument(
        "--extra-train-dataset",
        action="append",
        default=[],
        help="Optional disjoint split=train >=720p JSONL (repeatable or comma-separated)",
    )
    ap.add_argument(
        "--clean-train-only",
        "--exclude-corrupted-train",
        dest="clean_train_only",
        action="store_true",
        help="Exclude corrupted/spliced v2.4 clips from fold training & calibration while evaluating all 254 and clean 216",
    )
    ap.add_argument(
        "--clean-train-scope",
        choices=("ocr_clean", "gold_singlecam", "verified_inclip"),
        default="ocr_clean",
        help="Clean-train filter: ocr_clean (221), gold_singlecam (216), or verified_inclip (232 with repaired in_clip_verified_points)",
    )
    ap.add_argument(
        "--cal-include-extra-broadcast",
        action="store_true",
        help="Also include broadcast extra train bouts (e.g. train_v1) in fold calibration",
    )
    ap.add_argument(
        "--self-train-dataset",
        action="append",
        default=[],
        help="Optional unlabeled/train >=720p matside JSONL for Pillar 8 self-training (repeatable or comma-separated)",
    )
    ap.add_argument("--self-train-pos-thr", type=float, default=0.85)
    ap.add_argument("--self-train-val-thr", type=float, default=0.80)
    ap.add_argument("--self-train-neg-thr", type=float, default=0.08)
    ap.add_argument("--self-train-weight", type=float, default=0.30)
    ap.add_argument("--self-train-neg-ratio", type=float, default=3.0)
    ap.add_argument("--self-train-emb-weight", type=float, default=0.25)
    ap.add_argument("--self-train-epochs", type=int, default=25)
    ap.add_argument("--self-train-val-class-balance", action="store_true")
    ap.add_argument("--under-count-weight", type=float, default=1.0, help="Asymmetric under-count weight in DP expected L1 loss")
    ap.add_argument("--dp-l1-weight", type=float, default=0.18, help="Weight on differentiable DP expected L1 loss")
    ap.add_argument("--em-miss-prob", type=float, default=0.10, help="Lattice EM occluded-raise slack probability")
    ap.add_argument("--expanded-cal-grid", action="store_true", help="Search expanded (alpha, beta, q_floor) calibration grid")
    ap.add_argument("--use-burst-stats", action="store_true", help="Include 10-d multi-frame burst peak/variance/bout-relative features")
    ap.add_argument("--diverse-ens-specs", action="store_true", help="Use multi-dilation/multi-width diverse ensemble member specs")
    ap.add_argument("--ablation-filter", default="", help="Optional substring filter for quick ablation runs")
    ap.add_argument("--merge-existing-report", action="store_true", help="Merge filtered rows into existing ablation_report.json")
    ap.add_argument("--skip-export", action="store_true", help="Skip writing shards/checkpoint during diagnostic runs")
    args = ap.parse_args()

    device = select_train_device() if args.device == "auto" else args.device
    dp_helper = FastTreeDPHelper(device)
    t0 = time.perf_counter()

    rows = load_calibration_bouts(args.dataset, args.ids_from)
    allowed_cal_mids = {str(r["match_id"]) for r in rows}
    v24_src = args.dataset if "v2.4" in str(args.dataset) else _V24_DATASET
    ocr_clean_mids, gold_clean_mids, verified_pts_map = load_v24_clean_metadata(v24_src)
    refined_evs_map = load_refined_train_events(allowed_cal_mids)
    burst_by_mid_arm, human_mids = load_allowed_burst_anchors(allowed_cal_mids)

    if args.prep_cache is not None and args.prep_cache.is_file():
        bouts = pickle.loads(args.prep_cache.read_bytes())
    else:
        bouts = prepare_bouts_parallel(
            rows, args.cache_dir, refined_evs_map=refined_evs_map, workers=args.prep_workers
        )
        if args.prep_cache is not None:
            args.prep_cache.parent.mkdir(parents=True, exist_ok=True)
            args.prep_cache.write_bytes(pickle.dumps(bouts))

    for b in bouts:
        mid = str(b["match_id"])
        b["ocr_verified_clean"] = (mid in ocr_clean_mids) if ocr_clean_mids else True
        b["gold_clean"] = (mid in gold_clean_mids) if gold_clean_mids else True
        b["verified_inclip"] = (mid in verified_pts_map) if verified_pts_map else b["ocr_verified_clean"]
        if args.clean_train_only and args.clean_train_scope == "verified_inclip" and mid in verified_pts_map:
            va, vb = verified_pts_map[mid]
            if (b["ga"], b["gb"]) != (va, vb):
                b["ga"], b["gb"] = va, vb
                if sum(int(e["value"]) for e in (b.get("train_hud_evs") or [])) != va + vb:
                    b["train_hud_evs"] = []
        elif b["ocr_verified_clean"] and mid in verified_pts_map:
            b["ga"], b["gb"] = verified_pts_map[mid]

    extra_train_paths: list[Path] = []
    for raw_ep in args.extra_train_dataset:
        for tok in str(raw_ep).split(","):
            tok_c = tok.strip()
            if tok_c:
                p_et = Path(tok_c)
                if not p_et.is_absolute() and not p_et.is_file() and (REPO / p_et).is_file():
                    p_et = REPO / p_et
                extra_train_paths.append(p_et)

    extra_cache_dir = args.extra_train_cache_dir if args.extra_train_cache_dir is not None else args.cache_dir
    extra_train: list[dict[str, Any]] = []
    cal_vids = {str(b["vid"]) for b in bouts}
    if extra_train_paths:
        extra_train = load_extra_train_bouts(
            extra_train_paths,
            extra_cache_dir,
            cal_vids,
            min_ref_vis=args.extra_train_min_ref_vis,
            filter_zero_signal=args.extra_train_filter_zero_signal,
            workers=args.prep_workers,
        )

    self_train_cache_dir = args.self_train_cache_dir if args.self_train_cache_dir is not None else args.cache_dir
    self_train_paths: list[Path] = []
    for raw_sp in args.self_train_dataset:
        for tok in str(raw_sp).split(","):
            tok_c = tok.strip()
            if tok_c:
                p_st = Path(tok_c)
                if not p_st.is_absolute() and not p_st.is_file() and (REPO / p_st).is_file():
                    p_st = REPO / p_st
                self_train_paths.append(p_st)

    self_train_bouts: list[dict[str, Any]] = []
    if args.self_train_prep_cache is not None and args.self_train_prep_cache.is_file():
        self_train_bouts = pickle.loads(args.self_train_prep_cache.read_bytes())
    elif self_train_paths:
        self_train_bouts = load_self_train_bouts(
            self_train_paths, self_train_cache_dir, cal_vids, workers=args.prep_workers
        )
        if args.self_train_prep_cache is not None:
            args.self_train_prep_cache.parent.mkdir(parents=True, exist_ok=True)
            args.self_train_prep_cache.write_bytes(pickle.dumps(self_train_bouts))

    alt_eval_by_mid: dict[str, dict[str, Any]] | None = None
    if args.eval_alt_cache_dir is not None and args.eval_alt_cache_dir.is_dir():
        alt_rows = [r for r in rows if resolve_bout_npz_path(r, args.eval_alt_cache_dir).is_file()]
        if alt_rows:
            alt_bouts = prepare_bouts_parallel(
                alt_rows, args.eval_alt_cache_dir, refined_evs_map=refined_evs_map, workers=args.prep_workers
            )
            alt_eval_by_mid = {str(ab["match_id"]): ab for ab in alt_bouts}
            print(
                f"[temporal_decoder_v5] prepared {len(alt_eval_by_mid)} alternate-cache eval bouts from {args.eval_alt_cache_dir}",
                flush=True,
            )

    n_eps = sum(len(b["episodes"]) for b in bouts)
    n_occ = sum(len(b.get("occ_episodes") or []) for b in bouts)
    n_st_eps = sum(len(b["episodes"]) for b in self_train_bouts)
    n_ocr_clean = sum(1 for b in bouts if b.get("ocr_verified_clean", True))
    n_gold_clean = sum(1 for b in bouts if b.get("gold_clean", True))
    print(
        f"[temporal_decoder_v5] prepared {len(bouts)} cal bouts (ocr_clean={n_ocr_clean}, gold_clean={n_gold_clean}, "
        f"clean_train_only={args.clean_train_only}:{args.clean_train_scope}, {n_eps} raise eps, {n_occ} occ eps) "
        f"+ {len(extra_train)} extra train bouts + {len(self_train_bouts)} self-train bouts ({n_st_eps} eps) "
        f"in {time.perf_counter() - t0:.2f}s (train_device={device})",
        flush=True,
    )

    st_cache_by_cfg: dict[tuple[bool, bool, bool, bool], dict[str, Any]] = {}

    def _get_st_cache(kw_cur: dict[str, Any]) -> dict[str, Any] | None:
        if not self_train_bouts:
            return None
        if float(kw_cur.get("st_weight", args.self_train_weight)) <= 0.0:
            return None
        key = (
            bool(kw_cur.get("use_p6", True)),
            bool(kw_cur.get("use_sg", True)),
            bool(kw_cur.get("use_burst_stats", args.use_burst_stats)),
            bool(kw_cur.get("pose_mp_only", False)),
        )
        if key not in st_cache_by_cfg:
            st_cache_by_cfg[key] = build_unlabeled_feature_cache(
                self_train_bouts,
                use_p6=key[0],
                use_sg=key[1],
                use_burst_stats=key[2],
                pose_mp_only=key[3],
            )
        return st_cache_by_cfg[key]

    base_kw = {"use_p6": True, "use_sg": True, "use_tcn": True, "use_em_align": True, "use_bout_loss": True, "pose_mp_only": False, "decoder": "joint_bayes"}
    ablations: list[tuple[str, dict[str, Any]]] = [
        ("A6_v2_baseline_no_emb", {**base_kw, "emb_mode": "none", "use_burst_anchors": False}),
        ("A7a_v2_baseline_sup_emb8_no_burst", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False}),
        ("A7_v2_baseline_sup_emb8", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P7_replay_cutaway_guard_no_emb", {**base_kw, "use_p7": True, "emb_mode": "none", "use_burst_anchors": False}),
        ("P7_replay_cutaway_guard_sup_emb8", {**base_kw, "use_p7": True, "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P4a_athlete_pos_channel_no_emb", {**base_kw, "use_p4": True, "emb_mode": "none", "use_burst_anchors": False}),
        ("P4a_athlete_pos_channel_sup_emb8", {**base_kw, "use_p4": True, "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P4ab_athlete_pos_plus_occluded_sup_emb8", {**base_kw, "use_p4": True, "use_p4_occluded": True, "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P8_ens3_postmed_on_v2_no_emb", {**base_kw, "ensemble_k": 3, "ensemble_avg_mode": "postcal_median", "emb_mode": "none", "use_burst_anchors": False}),
        ("P8_ens3_postmed_on_v2_sup_emb8", {**base_kw, "ensemble_k": 3, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P8_ens5_postmed_on_v2_sup_emb8", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P8_ens5_postmed_on_v2_sup_emb8_no_burst", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": False}),
        ("P4ab_P8_hybrid5_postmed_sup_emb8", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True}),
        ("V5_A7a_expcal", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False, "expanded_cal_grid": True}),
        ("V5_A7a_under120", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False, "under_count_weight": 1.20, "em_miss_prob": 0.06}),
        ("V5_A7a_bstats", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False, "use_burst_stats": True}),
        ("V5_A7a_combo_all", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False, "expanded_cal_grid": True, "under_count_weight": 1.20, "em_miss_prob": 0.06, "use_burst_stats": True}),
        ("V5_ens5_postmed_diverse_bstats", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "use_burst_stats": True}),
        ("V5_ens5_postmed_diverse_expcal", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True}),
        ("V5_ens5_postmed_diverse_under120", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "under_count_weight": 1.20, "em_miss_prob": 0.06}),
        ("V5_ens5_postmed_diverse_full", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True, "under_count_weight": 1.20, "em_miss_prob": 0.06, "use_burst_stats": True}),
        ("V5_P4ab_hybrid5_postmed_full", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True, "under_count_weight": 1.20, "em_miss_prob": 0.06, "use_burst_stats": True}),
        ("V5_ST0_A7a_under115", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.0}),
        ("V5_ST1_A7a_under115_w25", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.25, "st_emb_weight": 0.20}),
        ("V5_ST2_A7a_under115_w35", {**base_kw, "emb_mode": "sup8", "use_burst_anchors": False, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.35, "st_emb_weight": 0.30}),
        ("V5_ST3_ens5_postmed_under115_w30", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.30, "st_emb_weight": 0.25}),
        ("V5_ST4_P4ab_hybrid5_postmed_under115_w30", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.30, "st_emb_weight": 0.25}),
        ("V5_ens5_postmed_under115_nost", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.0}),
        ("V5_P4ab_hybrid5_postmed_under115_nost", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.0}),
        ("V5_ens5_postmed_under115_expcal_w30", {**base_kw, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.30, "st_emb_weight": 0.25}),
        ("V5_P4ab_hybrid5_postmed_under115_expcal_w30", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.30, "st_emb_weight": 0.25}),
        ("V5_E3_1_P4ab_hyb5_u115_expcal_cb_w30", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True, "under_count_weight": 1.15, "em_miss_prob": 0.07, "st_weight": 0.30, "st_emb_weight": 0.25, "st_val_class_balance": True}),
        ("V5_E3_2_P4ab_hyb5_u125_expcal_cb_w30", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True, "under_count_weight": 1.25, "em_miss_prob": 0.05, "st_weight": 0.30, "st_emb_weight": 0.25, "st_val_class_balance": True}),
        ("V5_E3_3_P4ab_hyb5_u120_expcal_p82_cb_w30", {**base_kw, "use_p4": True, "use_p4_occluded": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True, "diverse_ens_specs": True, "expanded_cal_grid": True, "under_count_weight": 1.20, "em_miss_prob": 0.06, "st_pos_thr": 0.82, "st_weight": 0.30, "st_emb_weight": 0.25, "st_val_class_balance": True}),
        ("P4a_P7_P8_spec3_median_no_emb", {**base_kw, "use_p4": True, "use_p7": True, "ensemble_k": 3, "ensemble_avg_mode": "median", "emb_mode": "none", "use_burst_anchors": False}),
        ("P4ab_P7_P8_spec3_median_sup_emb8", {**base_kw, "use_p4": True, "use_p4_occluded": True, "use_p7": True, "ensemble_k": 3, "ensemble_avg_mode": "median", "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P4a_P7_P8_hybrid5_median_no_emb", {**base_kw, "use_p4": True, "use_p7": True, "ensemble_k": 5, "ensemble_avg_mode": "median", "emb_mode": "none", "use_burst_anchors": False}),
        ("P4ab_P7_P8_hybrid5_median_sup_emb8_no_burst", {**base_kw, "use_p4": True, "use_p4_occluded": True, "use_p7": True, "ensemble_k": 5, "ensemble_avg_mode": "median", "emb_mode": "sup8", "use_burst_anchors": False}),
        ("P4ab_P7_P8_hybrid5_median_sup_emb8", {**base_kw, "use_p4": True, "use_p4_occluded": True, "use_p7": True, "ensemble_k": 5, "ensemble_avg_mode": "median", "emb_mode": "sup8", "use_burst_anchors": True}),
        ("P4ab_P7_P8_hybrid5_postmed_sup_emb8", {**base_kw, "use_p4": True, "use_p4_occluded": True, "use_p7": True, "ensemble_k": 5, "ensemble_avg_mode": "postcal_median", "emb_mode": "sup8", "use_burst_anchors": True}),
    ]
    all_kw_by_name: dict[str, dict[str, Any]] = dict(ablations)
    if args.ablation_filter:
        flt = [tok.strip() for tok in args.ablation_filter.split(",") if tok.strip()]
        exact_names = {n for n, _ in ablations}
        exact_tokens = {tok for tok in flt if tok in exact_names}
        substr_tokens = [tok for tok in flt if tok not in exact_names]
        ablations = [
            (n, kw)
            for n, kw in ablations
            if (n in exact_tokens) or any(tok in n for tok in substr_tokens)
        ]

    out_dir = REPO / "benchmarks/scoreboard_v2/cloud_runs" / args.run_tag
    full_report: dict[str, Any] = {"lovo_12fold": {}, "lofo_4fold": {}}
    if args.merge_existing_report and (out_dir / "ablation_report.json").is_file():
        existing = json.loads((out_dir / "ablation_report.json").read_text(encoding="utf-8"))
        for sk in ("lovo_12fold", "lofo_4fold"):
            full_report[sk] = {k: v for k, v in existing.get(sk, {}).items() if k in all_kw_by_name}
    lovo_shards_by_name: dict[str, list[dict[str, Any]]] = {}
    lofo_shards_by_name: dict[str, list[dict[str, Any]]] = {}
    alt_lovo_shards_by_name: dict[str, list[dict[str, Any]]] = {}
    alt_lofo_shards_by_name: dict[str, list[dict[str, Any]]] = {}
    kw_by_name: dict[str, dict[str, Any]] = all_kw_by_name

    for scheme_key, scheme_title, group_col in (
        ("lovo_12fold", "12-FOLD LEAVE-ONE-VENUE-OUT (grouped by video_id)", "vid"),
        ("lofo_4fold", "4-FOLD LEAVE-ONE-FAMILY-OUT (grouped by hud_template)", "fam"),
    ):
        print(f"\n=== {scheme_title} ===", flush=True)
        for name, kw in ablations:
            t_ab = time.perf_counter()
            eff_kw = {
                "use_burst_stats": args.use_burst_stats,
                "diverse_ens_specs": args.diverse_ens_specs,
                "under_count_weight": args.under_count_weight,
                "dp_l1_weight": args.dp_l1_weight,
                "em_miss_prob": args.em_miss_prob,
                "expanded_cal_grid": args.expanded_cal_grid,
                "st_pos_thr": args.self_train_pos_thr,
                "st_val_thr": args.self_train_val_thr,
                "st_neg_thr": args.self_train_neg_thr,
                "st_weight": args.self_train_weight,
                "st_neg_ratio": args.self_train_neg_ratio,
                "st_emb_weight": args.self_train_emb_weight,
                "st_epochs": args.self_train_epochs,
                "st_val_class_balance": args.self_train_val_class_balance,
                "extra_train_weight": args.extra_train_weight,
                "norm_on_cal_only": args.norm_on_cal_only,
                **kw,
            }
            alt_shards: list[dict[str, Any]] = []
            shards, summary = run_oof_cv(
                bouts,
                group_col,
                device=device,
                dp_helper=dp_helper,
                burst_by_mid_arm=burst_by_mid_arm,
                extra_train_bouts=extra_train,
                clean_train_only=args.clean_train_only,
                clean_train_scope=args.clean_train_scope,
                cal_include_extra_broadcast=args.cal_include_extra_broadcast,
                strict_lofo_filter_extra=args.strict_lofo_filter_extra,
                alt_eval_by_mid=alt_eval_by_mid,
                alt_shards_out=alt_shards,
                epochs=args.epochs,
                st_cache=_get_st_cache(eff_kw),
                **eff_kw,
            )
            unseen_174 = [s for s in shards if s["match_id"] not in human_mids]
            mae_174 = round(sum(float(s["pts_mae_best_side"]) for s in unseen_174) / max(1, len(unseen_174)), 4)
            summary["mae_174_no_human_burst"] = mae_174
            summary["raw_254"] = compute_score_distribution(shards, None)
            if gold_clean_mids:
                summary["clean_216"] = compute_score_distribution(shards, gold_clean_mids)
            if alt_shards:
                summary["alt_clean_216"] = compute_score_distribution(alt_shards, gold_clean_mids or None)
            summary["wall_sec"] = round(time.perf_counter() - t_ab, 1)
            full_report[scheme_key][name] = summary

            c216 = summary.get("clean_216")
            c216_str = (
                f"C216 Mean={c216['mean_mae']:.4f} Med={c216['median']:.2f} p75={c216['p75']:.2f} "
                f"p90={c216['p90']:.2f} p95={c216['p95']:.2f} Ex={c216['exact_pct']:.1f}% "
                f"<=1={c216['le1_pct']:.1f}% <=2={c216['le2_pct']:.1f}%"
                if c216
                else ""
            )
            alt_c = summary.get("alt_clean_216")
            alt_str = f" | ALT-C216 Mean={alt_c['mean_mae']:.4f} Ex={alt_c['exact_pct']:.1f}%" if alt_c else ""
            print(
                f"  {name:44s} | R254 MAE {summary['points_mae']:.4f} ({summary['exact_pts_count']:>7s}) "
                f"[174:{mae_174:.4f}] | {c216_str}{alt_str} | "
                f"Rec {100*summary['recall']:4.1f}% Prec {100*summary['precision']:4.1f}% F1 {100*summary['f1']:4.1f}% "
                f"Val {100*summary['value_acc']:4.1f}% [{summary['wall_sec']:.1f}s]",
                flush=True,
            )
            if scheme_key == "lovo_12fold":
                lovo_shards_by_name[name] = shards
                if alt_shards:
                    alt_lovo_shards_by_name[name] = alt_shards
            elif scheme_key == "lofo_4fold":
                lofo_shards_by_name[name] = shards
                if alt_shards:
                    alt_lofo_shards_by_name[name] = alt_shards

    if args.skip_export:
        return 0

    def _sel_metric(rep_entry: dict[str, Any]) -> float:
        if "clean_216" in rep_entry and rep_entry["clean_216"]["n"] > 0:
            return float(rep_entry["clean_216"]["mean_mae"])
        return float(rep_entry["points_mae"])

    best_name = min(
        lovo_shards_by_name.keys(),
        key=lambda n: (
            0.5 * (_sel_metric(full_report["lovo_12fold"][n]) + _sel_metric(full_report["lofo_4fold"][n])),
            _sel_metric(full_report["lovo_12fold"][n]),
            float(full_report["lovo_12fold"][n]["points_mae"]),
        ),
    )
    primary_lovo_shards = lovo_shards_by_name[best_name]
    print(
        f"\n[temporal_decoder_v3] selected primary winner: {best_name} "
        f"(LOVO MAE={full_report['lovo_12fold'][best_name]['points_mae']:.4f}, "
        f"LOFO MAE={full_report['lofo_4fold'][best_name]['points_mae']:.4f})",
        flush=True,
    )

    out_dir = REPO / "benchmarks/scoreboard_v2/cloud_runs" / args.run_tag
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for rec in primary_lovo_shards:
        (shard_dir / f"{rec['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    if best_name in lofo_shards_by_name:
        lofo_shard_dir = out_dir / "shards_lofo"
        lofo_shard_dir.mkdir(parents=True, exist_ok=True)
        for rec in lofo_shards_by_name[best_name]:
            (lofo_shard_dir / f"{rec['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    if best_name in alt_lovo_shards_by_name:
        alt_lovo_dir = out_dir / "shards_alt_lovo"
        alt_lovo_dir.mkdir(parents=True, exist_ok=True)
        for rec in alt_lovo_shards_by_name[best_name]:
            (alt_lovo_dir / f"{rec['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    if best_name in alt_lofo_shards_by_name:
        alt_lofo_dir = out_dir / "shards_alt_lofo"
        alt_lofo_dir.mkdir(parents=True, exist_ok=True)
        for rec in alt_lofo_shards_by_name[best_name]:
            (alt_lofo_dir / f"{rec['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")

    agg_out = aggregate_shard_results(primary_lovo_shards)
    agg_out["evaluation_protocol"] = (
        "strict_12fold_leave_one_venue_out_oof (zero_heldout_access, within_fold_inner_oof_r_emb_p4_and_bursts)"
    )
    agg_out["selected_ablation"] = best_name
    agg_out["event_level_oof"] = full_report["lovo_12fold"][best_name]
    agg_out["lofo_4fold_oof"] = full_report["lofo_4fold"][best_name]
    no_emb_candidates = (
        ("P4a_athlete_pos_channel_no_emb",)
        if best_name.startswith("P4a") and "P8" not in best_name
        else ("P4a_P7_P8_hybrid5_median_no_emb", "P4a_P7_P8_spec3_median_no_emb", "P4a_athlete_pos_channel_no_emb")
    )
    no_emb_ref = next(
        (k for k in no_emb_candidates if k in full_report["lovo_12fold"]),
        None,
    )
    if no_emb_ref is not None:
        agg_out["no_emb_oof"] = full_report["lovo_12fold"][no_emb_ref]
    (out_dir / "summary.json").write_text(json.dumps(agg_out, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ablation_report.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    clean_key_final = (
        "gold_clean"
        if args.clean_train_scope == "gold_singlecam"
        else ("verified_inclip" if args.clean_train_scope == "verified_inclip" else "ocr_verified_clean")
    )
    final_cal_bouts = [b for b in bouts if (not args.clean_train_only) or bool(b.get(clean_key_final, True))]
    extra_broadcast_final = [b for b in extra_train if str(b.get("row", {}).get("footage_type") or "") == "broadcast_masked"]
    final_cal_fit = (final_cal_bouts + extra_broadcast_final) if args.cal_include_extra_broadcast else final_cal_bouts
    win_kw = {
        "use_burst_stats": args.use_burst_stats,
        "diverse_ens_specs": args.diverse_ens_specs,
        "under_count_weight": args.under_count_weight,
        "dp_l1_weight": args.dp_l1_weight,
        "em_miss_prob": args.em_miss_prob,
        "expanded_cal_grid": args.expanded_cal_grid,
        "st_pos_thr": args.self_train_pos_thr,
        "st_val_thr": args.self_train_val_thr,
        "st_neg_thr": args.self_train_neg_thr,
        "st_weight": args.self_train_weight,
        "st_neg_ratio": args.self_train_neg_ratio,
        "st_emb_weight": args.self_train_emb_weight,
        "st_epochs": args.self_train_epochs,
        "st_val_class_balance": args.self_train_val_class_balance,
        "extra_train_weight": args.extra_train_weight,
        "norm_on_cal_only": args.norm_on_cal_only,
        **kw_by_name[best_name],
    }
    use_bursts_win = bool(win_kw.pop("use_burst_anchors", False))
    dec_win = str(win_kw.pop("decoder", "joint_bayes"))
    final_clf = fit_single_model(
        final_cal_bouts + extra_train,
        cal_bouts=final_cal_fit,
        device=device,
        dp_helper=dp_helper,
        fold_burst_anchors=burst_by_mid_arm if use_bursts_win else None,
        decoder_for_cal=dec_win,
        epochs=args.epochs,
        seed=2026,
        st_cache=_get_st_cache(win_kw),
        log_st_stats=bool(self_train_bouts),
        **win_kw,
    )
    final_clf.meta["selected_ablation"] = best_name
    final_clf.meta["trained_bouts"] = len(final_cal_bouts) + len(extra_train)
    final_clf.meta["self_train_bouts"] = len(self_train_bouts)
    final_clf.meta["clean_train_only"] = bool(args.clean_train_only)
    final_clf.meta["oof_lovo_points_mae"] = full_report["lovo_12fold"][best_name]["points_mae"]
    final_clf.meta["oof_lofo_points_mae"] = full_report["lofo_4fold"][best_name]["points_mae"]
    if "clean_216" in full_report["lovo_12fold"][best_name]:
        final_clf.meta["oof_lovo_clean216_mae"] = full_report["lovo_12fold"][best_name]["clean_216"]["mean_mae"]
        final_clf.meta["oof_lofo_clean216_mae"] = full_report["lofo_4fold"][best_name]["clean_216"]["mean_mae"]
    if no_emb_ref is not None:
        final_clf.meta["oof_lovo_no_emb_points_mae"] = full_report["lovo_12fold"][no_emb_ref]["points_mae"]
        final_clf.meta["oof_lofo_no_emb_points_mae"] = full_report["lofo_4fold"][no_emb_ref]["points_mae"]
    final_clf.save(args.model_out)
    (args.model_out.with_suffix(".json")).write_text(json.dumps(final_clf.meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[temporal_decoder_v3] wrote 254 OOF LOVO shards to {shard_dir} and NumPy checkpoint to {args.model_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
