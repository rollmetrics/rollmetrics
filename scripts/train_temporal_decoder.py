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
import json
import math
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
    CORE_FEAT_DIM,
    DEFAULT_TEMPORAL_MODEL_REL,
    SEQ_BASE_CHANNELS,
    SEQ_CHANNELS,
    CandidateRaiseEpisode,
    NumpyTemporalEpisodeClassifier,
    SoftIBJJFStateGraph,
    StateGraphTrajectory,
    TemporalDecoderSettings,
    apply_cross_arm_cooccurrence_potentials,
    apply_logit_calibration,
    apply_soft_state_graph_potentials,
    build_tally_from_episode_posteriors,
    cluster_arm_episodes,
    decode_joint_order_bayes,
    exact_dp_arm_posterior,
    extract_candidate_episodes,
    legal_median,
)

_V23_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.3/dataset_hd_cal.jsonl"
_V22_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"
DEFAULT_DATASET = _V23_DATASET if _V23_DATASET.is_file() else _V22_DATASET
DEFAULT_IDS_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards"
DEFAULT_CACHE_DIR = REPO / "data/runtime/feature_cache/fx2-wide-prox-raise-6fps"
EV_LABELS_PATH = REPO / "knowledge_base/evals/scoreboard_v2/event_labels_v1.jsonl"
HAND_LABELS_PATH = REPO / "knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"
PRELABELS_PATH = REPO / "data/runtime/hand_crops/vlm_pilot_v1/prelabels_v1.jsonl"

NEG_INF = -1e18

FAST_NPZ_KEYS: tuple[str, ...] = (
    "meta_json", "t", "cut_score",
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
    root = cache_dir if (cache_dir / mv).is_dir() else cache_dir.parent
    versioned = root / mv / mid / "features.npz"
    if versioned.is_file():
        return versioned
    direct = cache_dir / mid / "features.npz"
    return direct if direct.is_file() else versioned


def load_refined_train_events(allowed_mids: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Loads sub-second refined HUD events strictly restricted to `allowed_mids` (training-fold supervision only)."""
    ev_by_mid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not EV_LABELS_PATH.is_file():
        return ev_by_mid
    for line in EV_LABELS_PATH.read_text(encoding="utf-8").splitlines():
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


def load_extra_train_bouts(
    dataset_path: Path,
    cache_dir: Path,
    forbidden_video_ids: set[str],
    merge_gap_sec: float = 1.6,
) -> list[dict[str, Any]]:
    """Loads strictly `split == 'train'` rows that have cached `.npz` features and zero venue overlap with calibration."""
    out: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("split") or "") != "train":
            raise ValueError(f"Refusing non-train row in extra train dataset: {row.get('match_id')} (split={row.get('split')})")
        vid = str(row.get("video_id") or "")
        if vid in forbidden_video_ids:
            raise ValueError(f"Train-calibration venue leakage detected for video_id={vid}")
        if resolve_bout_npz_path(row, cache_dir).is_file():
            out.append(prepare_bout_record(row, cache_dir, merge_gap_sec=merge_gap_sec))
    return out


def prepare_bout_record(
    row: dict[str, Any],
    cache_dir: Path,
    *,
    refined_evs_map: dict[str, list[dict[str, Any]]] | None = None,
    merge_gap_sec: float = 1.6,
) -> dict[str, Any]:
    """Runs SoftIBJJFStateGraph + episode extraction and prepares legacy greedy + training HUD events."""
    mid = str(row["match_id"])
    t0 = time.perf_counter()
    bf = fast_load_bout_features(resolve_bout_npz_path(row, cache_dir))
    fps = float(bf.meta.get("fps", 6.0))
    sg = SoftIBJJFStateGraph.run_on_arrays(bf.arrays, bf.frame_hw, fps=fps)
    episodes, _ = extract_candidate_episodes(
        bf.arrays, bf.frame_hw, fps=fps, state_graph=sg, merge_gap_sec=merge_gap_sec
    )
    prep_sec = time.perf_counter() - t0

    off = float(row.get("start_sec", 0.0))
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
    for i_ep in range(len(episodes)):
        for j_ep in range(i_ep + 1, len(episodes)):
            sg.reset_evidence_between(episodes[i_ep].t0, episodes[j_ep].t0)
            sg.reset_evidence_between(_ep_time(episodes[i_ep]), _ep_time(episodes[j_ep]))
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

        lz_ra, g_ra = arm_lattice_forward_backward(r_cl, ga, evs_a, miss_prob=0.10)
        lz_lb, g_lb = arm_lattice_forward_backward(l_cl, gb, evs_b, miss_prob=0.10)
        lz_rb, g_rb = arm_lattice_forward_backward(r_cl, gb, evs_b, miss_prob=0.10)
        lz_la, g_la = arm_lattice_forward_backward(l_cl, ga, evs_a, miss_prob=0.10)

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
        exp_l1 = 0.5 * (
            (pmf_u * torch.abs(grid_s - gt_max.unsqueeze(1))).sum(dim=1)
            + (pmf_v * torch.abs(grid_s - gt_min.unsqueeze(1))).sum(dim=1)
        ).mean()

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
        dp_nll = -torch.log(torch.clamp(mix_like, min=1e-6)).mean()
        return exp_l1, dp_nll


def fit_supervised_emb_projection(
    tr_eps: list[CandidateRaiseEpisode],
    gamma4_all: np.ndarray,
    *,
    emb_dim: int = 8,
    ridge_lambda: float = 260.0,
    fixed_pca_tail: np.ndarray | None = None,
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
    yc = y_mat - y_mat.mean(axis=0, keepdims=True)

    n_sup = min(emb_dim, yc.shape[1])
    a_mat = xc.T @ xc + ridge_lambda * np.eye(768, dtype=np.float64)
    w_sup = np.linalg.solve(a_mat, xc.T @ yc[:, :n_sup])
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Venue-grouped inner-OOF `r_emb` stacking strictly within `tr_bouts` + full-fold `(emb_mu, emb_W)` export."""
    tr_eps = [ep for b in tr_bouts for ep in b["episodes"]]
    full_mu, full_w = fit_supervised_emb_projection(tr_eps, gamma4_all, emb_dim=emb_dim, ridge_lambda=ridge_lambda)

    inner_vids = sorted({str(b["vid"]) for b in tr_bouts if str(b["vid"])})
    if len(inner_vids) < 2:
        embs = np.stack(
            [((ep.emb[None, :] - full_mu) @ full_w)[0] if ep.has_tile else np.zeros(emb_dim, np.float32) for ep in tr_eps]
        ).astype(np.float32)
        return embs, full_mu, full_w

    pca_tail = full_w[:, 6:] if emb_dim > 6 else None
    embs_oof = np.zeros((len(tr_eps), emb_dim), dtype=np.float32)
    for ig in inner_vids:
        sub_eps: list[CandidateRaiseEpisode] = []
        sub_g4: list[np.ndarray] = []
        te_indices: list[int] = []
        for bi, b in enumerate(tr_bouts):
            s0, s1 = slices[bi]
            if str(b["vid"]) == ig:
                te_indices.extend(range(s0, s1))
            else:
                sub_eps.extend(b["episodes"])
                sub_g4.append(gamma4_all[s0:s1])
        sub_mu, sub_w = fit_supervised_emb_projection(
            sub_eps,
            np.concatenate(sub_g4, axis=0),
            emb_dim=emb_dim,
            ridge_lambda=ridge_lambda,
            fixed_pca_tail=pca_tail,
        )
        signs = np.where(np.sum(sub_w * full_w, axis=0, keepdims=True) >= 0.0, 1.0, -1.0).astype(np.float32)
        sub_w = sub_w * signs
        for idx_e in te_indices:
            ep = tr_eps[idx_e]
            if ep.has_tile:
                embs_oof[idx_e] = ((ep.emb[None, :] - sub_mu) @ sub_w)[0]
    return embs_oof, full_mu, full_w


# ------------------------------------------------------------------ Neural Architecture & Pure-NumPy Export
class TemporalEpisodeNet(nn.Module):
    """PyTorch counterpart of `NumpyTemporalEpisodeClassifier` (1D Dilated TCN + Trajectory + Value Heads)."""

    def __init__(
        self,
        tab_dim: int,
        val_dim: int,
        seq_ch: int,
        emb_dim: int = 0,
        use_tcn: bool = True,
        val_res_scale: float = 0.55,
    ) -> None:
        super().__init__()
        self.use_tcn = use_tcn
        self.emb_dim = emb_dim
        self.val_res_scale = val_res_scale
        if use_tcn:
            self.conv1 = nn.Conv1d(seq_ch, 24, kernel_size=3, dilation=1, padding=1)
            self.conv2 = nn.Conv1d(24, 24, kernel_size=3, dilation=2, padding=2)
            self.conv3 = nn.Conv1d(24, 16, kernel_size=3, dilation=4, padding=4)
            tcn_out = 32
        else:
            tcn_out = 0
        self.fc1 = nn.Linear(tab_dim + tcn_out + emb_dim, 32)
        self.drop = nn.Dropout(0.25)
        self.fc_det = nn.Linear(32, 1)
        self.fc_val = nn.Linear(val_dim + emb_dim, 3)
        nn.init.zeros_(self.fc_val.weight)
        nn.init.zeros_(self.fc_val.bias)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_seq: torch.Tensor,
        x_val: torch.Tensor,
        x_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parts = [x_tab]
        if self.use_tcn:
            h1 = F.silu(self.conv1(x_seq))
            h2 = F.silu(self.conv2(h1) + h1)
            h3 = F.silu(self.conv3(h2))
            h_act = h3[:, :, 8:]
            parts.append(h_act.mean(dim=2))
            parts.append(h_act.amax(dim=2))
        if self.emb_dim > 0 and x_emb is not None:
            parts.append(x_emb)
        z = torch.cat(parts, dim=1)
        det_logit = self.fc_det(self.drop(F.silu(self.fc1(z)))).squeeze(-1)
        q = torch.sigmoid(det_logit)

        v_in = torch.cat([x_val, x_emb], dim=1) if (self.emb_dim > 0 and x_emb is not None) else x_val
        prior_logits = x_val[:, :3] * x_val[:, 6:7]
        val_logits = prior_logits + self.val_res_scale * self.fc_val(v_in)
        v_probs = F.softmax(val_logits, dim=-1)
        p4 = torch.cat([(1.0 - q).unsqueeze(-1), q.unsqueeze(-1) * v_probs], dim=-1)
        return det_logit, val_logits, p4

    def export_numpy(
        self,
        *,
        tab_mu: np.ndarray,
        tab_sd: np.ndarray,
        pca_mean: np.ndarray,
        pca_comp: np.ndarray,
        meta: dict[str, Any],
    ) -> NumpyTemporalEpisodeClassifier:
        sd_cpu = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
        weights: dict[str, np.ndarray] = {
            "tab_mu": tab_mu.astype(np.float32),
            "tab_sd": tab_sd.astype(np.float32),
            "fc1_w": sd_cpu["fc1.weight"],
            "fc1_b": sd_cpu["fc1.bias"],
            "fc_det_w": sd_cpu["fc_det.weight"],
            "fc_det_b": sd_cpu["fc_det.bias"],
            "fc_val_w": sd_cpu["fc_val.weight"],
            "fc_val_b": sd_cpu["fc_val.bias"],
        }
        if self.use_tcn:
            weights.update({
                "conv1_w": sd_cpu["conv1.weight"],
                "conv1_b": sd_cpu["conv1.bias"],
                "conv2_w": sd_cpu["conv2.weight"],
                "conv2_b": sd_cpu["conv2.bias"],
                "conv3_w": sd_cpu["conv3.weight"],
                "conv3_b": sd_cpu["conv3.bias"],
            })
        if self.emb_dim > 0:
            weights["pca_mean"] = pca_mean.astype(np.float32)
            weights["pca_comp"] = pca_comp.astype(np.float32)
        return NumpyTemporalEpisodeClassifier(weights=weights, meta=meta)


def _featurize_episode(
    ep: CandidateRaiseEpisode,
    *,
    use_p6: bool,
    use_sg: bool,
    pose_mp_only: bool,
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
    parts = [core]
    if use_p6:
        parts.append(ep.p6_feats)
    if use_sg:
        parts.append(ep.sg_feats)
    return np.concatenate(parts), sq, vf


def calibrate_on_train_bouts(
    tr_bouts: list[dict[str, Any]],
    tr_raw_p4: dict[str, list[np.ndarray]],
    *,
    decoder: str,
    use_sg_potentials: bool,
    q_floor: float = 0.08,
) -> tuple[float, float, float]:
    """Calibrates `(alpha, beta)` for DP posterior MAE and `event_thr` for event F1 strictly on training bouts."""
    pre_clustered: list[tuple[dict[str, Any], list[int], list[int]]] = []
    for b in tr_bouts:
        eps: list[CandidateRaiseEpisode] = b["episodes"]
        raw = tr_raw_p4[b["match_id"]]
        rc = cluster_arm_episodes([(i, _ep_time(eps[i]), raw[i]) for i in range(len(eps)) if eps[i].arm == "right"])
        lc = cluster_arm_episodes([(i, _ep_time(eps[i]), raw[i]) for i in range(len(eps)) if eps[i].arm == "left"])
        pre_clustered.append((b, [int(c["best_ei"]) for c in rc], [int(c["best_ei"]) for c in lc]))

    best_ab = (1.05, 0.0)
    if decoder != "hard_sum":
        best_mae = float("inf")
        for alpha in (0.9, 1.05, 1.2, 1.4):
            for beta in (-0.4, -0.2, 0.0, 0.2, 0.4):
                tot = 0.0
                for b, r_eis, l_eis in pre_clustered:
                    eps = b["episodes"]
                    raw = tr_raw_p4[b["match_id"]]
                    r_cal = apply_logit_calibration([raw[i] for i in r_eis], alpha, beta, q_floor=q_floor)
                    l_cal = apply_logit_calibration([raw[i] for i in l_eis], alpha, beta, q_floor=q_floor)
                    r_cl = [{"best_ei": r_eis[k], "t0": _ep_time(eps[r_eis[k]]), "p4": r_cal[k]} for k in range(len(r_eis))]
                    l_cl = [{"best_ei": l_eis[k], "t0": _ep_time(eps[l_eis[k]]), "p4": l_cal[k]} for k in range(len(l_eis))]
                    r_cl, l_cl = apply_cross_arm_cooccurrence_potentials(r_cl, l_cl)
                    if use_sg_potentials:
                        sg: StateGraphTrajectory = b["sg"]
                        r_cl = apply_soft_state_graph_potentials(r_cl, eps, sg)
                        l_cl = apply_soft_state_graph_potentials(l_cl, eps, sg)
                    pr, pl = exact_dp_arm_posterior(r_cl), exact_dp_arm_posterior(l_cl)
                    sr, sl = (legal_median(pr), legal_median(pl)) if decoder == "marginal_median" else decode_joint_order_bayes(pr, pl)
                    ga, gb = b["ga"], b["gb"]
                    tot += min(0.5 * (abs(sr - ga) + abs(sl - gb)), 0.5 * (abs(sr - gb) + abs(sl - ga)))
                mae = tot / max(1, len(tr_bouts))
                if mae < best_mae:
                    best_mae = mae
                    best_ab = (alpha, beta)

    cal_by_bout: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    for b, r_eis, l_eis in pre_clustered:
        eps = b["episodes"]
        raw = tr_raw_p4[b["match_id"]]
        if decoder == "hard_sum":
            r_p, l_p = [raw[i] for i in r_eis], [raw[i] for i in l_eis]
        else:
            r_p = apply_logit_calibration([raw[i] for i in r_eis], best_ab[0], best_ab[1], q_floor=q_floor)
            l_p = apply_logit_calibration([raw[i] for i in l_eis], best_ab[0], best_ab[1], q_floor=q_floor)
        r_cl = [{"best_ei": r_eis[k], "t0": _ep_time(eps[r_eis[k]]), "p4": r_p[k]} for k in range(len(r_eis))]
        l_cl = [{"best_ei": l_eis[k], "t0": _ep_time(eps[l_eis[k]]), "p4": l_p[k]} for k in range(len(l_eis))]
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
    return best_ab[0], best_ab[1], best_thr


def fit_single_model(
    tr_bouts: list[dict[str, Any]],
    *,
    device: str,
    dp_helper: FastTreeDPHelper | None = None,
    fold_burst_anchors: dict[tuple[str, str], list[tuple[float, float, str]]] | None = None,
    use_p6: bool = True,
    use_sg: bool = True,
    use_tcn: bool = True,
    emb_mode: str = "none",  # "none" | "sup8" | "pca8"
    use_em_align: bool = True,
    use_bout_loss: bool = True,
    pose_mp_only: bool = False,
    decoder_for_cal: str = "joint_bayes",
    epochs: int = 60,
    seed: int = 42,
) -> NumpyTemporalEpisodeClassifier:
    """Fits `TemporalEpisodeNet` + Exact Lattice EM + Tree Differentiable DP strictly on `tr_bouts`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tree_dp = dp_helper if dp_helper is not None else FastTreeDPHelper(device)

    tr_eps = [ep for b in tr_bouts for ep in b["episodes"]]
    featurized = [_featurize_episode(ep, use_p6=use_p6, use_sg=use_sg, pose_mp_only=pose_mp_only) for ep in tr_eps]
    x_tr_raw = np.stack([f[0] for f in featurized]).astype(np.float32)
    tab_mu = x_tr_raw.mean(axis=0, keepdims=True)
    tab_sd = x_tr_raw.std(axis=0, keepdims=True) + 1e-5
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

    if use_em_align:
        init_p4_map = {
            b["match_id"]: [visual_prior_p4(ep, pose_mp_only=pose_mp_only) for ep in b["episodes"]]
            for b in tr_bouts
        }
        em_map = compute_fold_em_targets(tr_bouts, init_p4_map, burst_anchors=fold_burst_anchors)
    else:
        # Legacy greedy targets for A2..A5b ablations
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

    xt = torch.from_numpy(tabs).to(device)
    st = torch.from_numpy(seqs).to(device)
    vt_t = torch.from_numpy(vals).to(device)
    et = torch.from_numpy(embs_tr_np).to(device) if eff_emb_dim > 0 else None

    gt_a_t = torch.tensor([int(b["ga"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_b_t = torch.tensor([int(b["gb"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_max_t = torch.tensor([float(max(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)
    gt_min_t = torch.tensor([float(min(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)

    def _build_supervision_tensors(em_cur: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]):
        g4 = np.concatenate([em_cur[b["match_id"]][0] for b in tr_bouts], axis=0)
        dw = np.concatenate([em_cur[b["match_id"]][1] for b in tr_bouts], axis=0)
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
        val_w_np = (1.0 - g4[:, 0]).astype(np.float32) if use_em_align else (
            np.concatenate([(b["y_val"] >= 0).astype(np.float32) for b in tr_bouts])
        )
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
    model = TemporalEpisodeNet(
        tab_dim=tabs.shape[1],
        val_dim=vals.shape[1],
        seq_ch=seqs.shape[1],
        emb_dim=eff_emb_dim,
        use_tcn=use_tcn,
        val_res_scale=val_res_scale,
    ).to(device)
    lr = 3.2e-3 if use_em_align else 3.5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)

    realign_ep = max(15, epochs // 2)
    for ep_num in range(epochs):
        if use_em_align and ep_num == realign_ep:
            model.eval()
            with torch.no_grad():
                p4_mid_np = model(xt, st, vt_t, et)[2].detach().cpu().numpy()
            mid_map = {
                b["match_id"]: [p4_mid_np[k].astype(np.float64) for k in range(slices[bi][0], slices[bi][1])]
                for bi, b in enumerate(tr_bouts)
            }
            em_map = compute_fold_em_targets(tr_bouts, mid_map, burst_anchors=fold_burst_anchors)
            if eff_emb_dim > 0 and emb_mode == "sup8":
                g4_new = np.concatenate([em_map[b["match_id"]][0] for b in tr_bouts], axis=0)
                embs_tr_np, pca_mean, pca_comp = compute_inner_oof_embs(tr_bouts, slices, g4_new, emb_dim=eff_emb_dim)
                et = torch.from_numpy(embs_tr_np).to(device)
            y_det_t, det_w_t, y_val_dist_t, val_w_t, slot_t, mask_t, w0_t = _build_supervision_tensors(em_map)

        model.train()
        opt.zero_grad()
        det_logits, val_logits, p4 = model(xt, st, vt_t, et)
        loss_det = (F.binary_cross_entropy_with_logits(det_logits, y_det_t, reduction="none") * det_w_t).sum() / torch.clamp(det_w_t.sum(), min=1.0)
        loss_val = (-(y_val_dist_t * F.log_softmax(val_logits, dim=-1)).sum(dim=-1) * val_w_t).sum() / torch.clamp(val_w_t.sum(), min=1.0)
        loss = loss_det + 0.45 * loss_val

        if use_bout_loss and ep_num >= 8:
            exp_l1, dp_nll = tree_dp.forward_loss(p4, slot_t, mask_t, gt_a_t, gt_b_t, gt_max_t, gt_min_t, w0_t)
            loss = loss + 0.18 * exp_l1 + 0.08 * dp_nll

        loss.backward()
        opt.step()

    model.eval()
    et_eval = (
        torch.from_numpy(
            np.stack(
                [((ep.emb[None, :] - pca_mean) @ pca_comp)[0] if ep.has_tile else np.zeros(eff_emb_dim, np.float32) for ep in tr_eps]
            ).astype(np.float32)
        ).to(device)
        if eff_emb_dim > 0
        else None
    )
    with torch.no_grad():
        _, _, p4_tr = model(xt, st, vt_t, et_eval)
        p4_tr_np = p4_tr.detach().cpu().numpy()

    tr_raw_map = {
        b["match_id"]: [p4_tr_np[k] for k in range(slices[bi][0], slices[bi][1])]
        for bi, b in enumerate(tr_bouts)
    }
    q_fl = 0.08 if decoder_for_cal != "hard_sum" else 0.0
    alpha, beta, best_thr = calibrate_on_train_bouts(
        tr_bouts, tr_raw_map, decoder=decoder_for_cal, use_sg_potentials=use_sg, q_floor=q_fl
    )
    meta = {
        "model": "temporal_decoder_v2",
        "use_p6": use_p6,
        "use_sg": use_sg,
        "use_tcn": use_tcn,
        "emb_dim": eff_emb_dim,
        "emb_mode": emb_mode,
        "pose_mp_only": pose_mp_only,
        "seq_base_channels": SEQ_BASE_CHANNELS,
        "val_residual_scale": val_res_scale,
        "cal_alpha": round(alpha, 4) if decoder_for_cal != "hard_sum" else 1.0,
        "cal_beta": round(beta, 4) if decoder_for_cal != "hard_sum" else 0.0,
        "q_floor": q_fl,
        "event_threshold": round(best_thr, 4),
        "decoder": decoder_for_cal,
    }
    clf = model.export_numpy(tab_mu=tab_mu, tab_sd=tab_sd, pca_mean=pca_mean, pca_comp=pca_comp, meta=meta)

    if not pose_mp_only and tr_bouts and tr_bouts[0]["episodes"]:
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
    use_p6: bool = True,
    use_sg: bool = True,
    use_tcn: bool = True,
    emb_mode: str = "none",
    use_burst_anchors: bool = False,
    use_em_align: bool = True,
    use_bout_loss: bool = True,
    pose_mp_only: bool = False,
    decoder: str = "joint_bayes",
    epochs: int = 60,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs strict Out-Of-Fold CV grouped by `group_key` and returns `(shard_records, metrics_summary)`."""
    groups = sorted({b[group_key] for b in bouts})
    shard_by_mid: dict[str, dict[str, Any]] = {}
    ev_agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    extra_tr = list(extra_train_bouts or [])
    tree_dp = dp_helper if dp_helper is not None else FastTreeDPHelper(device)

    for fi, g_val in enumerate(groups):
        tr_bouts = [b for b in bouts if b[group_key] != g_val] + extra_tr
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
            device=device,
            dp_helper=tree_dp,
            fold_burst_anchors=fold_bursts,
            use_p6=use_p6,
            use_sg=use_sg,
            use_tcn=use_tcn,
            emb_mode=emb_mode,
            use_em_align=use_em_align,
            use_bout_loss=use_bout_loss,
            pose_mp_only=pose_mp_only,
            decoder_for_cal=decoder,
            epochs=epochs,
            seed=seed + fi,
        )
        settings = TemporalDecoderSettings(
            decoder=decoder,
            event_threshold=float(clf.meta["event_threshold"]),
            use_state_graph_potentials=use_sg,
            use_cross_arm_potentials=True,
        )

        for b in te_bouts:
            t_s0 = time.perf_counter()
            eps: list[CandidateRaiseEpisode] = b["episodes"]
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
    ap = argparse.ArgumentParser(description="Train and cross-validate the Pure-CV Temporal IBJJF Match Decoder v2")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ids-from", type=Path, default=DEFAULT_IDS_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--run-tag", default="cache_v23_fx2_temporal_v2")
    ap.add_argument("--model-out", type=Path, default=REPO / DEFAULT_TEMPORAL_MODEL_REL)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--prep-cache", type=Path, default=None, help="Optional pickle cache for prepared episodes")
    ap.add_argument("--extra-train-dataset", type=Path, default=None, help="Optional disjoint split=train JSONL")
    args = ap.parse_args()

    device = select_train_device()
    dp_helper = FastTreeDPHelper(device)
    t0 = time.perf_counter()

    rows = load_calibration_bouts(args.dataset, args.ids_from)
    allowed_cal_mids = {str(r["match_id"]) for r in rows}
    refined_evs_map = load_refined_train_events(allowed_cal_mids)
    burst_by_mid_arm, human_mids = load_allowed_burst_anchors(allowed_cal_mids)

    if args.prep_cache is not None and args.prep_cache.is_file():
        bouts = pickle.loads(args.prep_cache.read_bytes())
    else:
        bouts = [prepare_bout_record(r, args.cache_dir, refined_evs_map=refined_evs_map) for r in rows]
        if args.prep_cache is not None:
            args.prep_cache.parent.mkdir(parents=True, exist_ok=True)
            args.prep_cache.write_bytes(pickle.dumps(bouts))

    extra_train: list[dict[str, Any]] = []
    if args.extra_train_dataset is not None and args.extra_train_dataset.is_file():
        cal_vids = {str(b["vid"]) for b in bouts}
        extra_train = load_extra_train_bouts(args.extra_train_dataset, args.cache_dir, cal_vids)

    n_eps = sum(len(b["episodes"]) for b in bouts)
    print(
        f"[temporal_decoder_v2] prepared {len(bouts)} calibration bouts ({n_eps} episodes) "
        f"+ {len(extra_train)} extra train bouts in {time.perf_counter() - t0:.2f}s (train_device={device})",
        flush=True,
    )

    ablations: list[tuple[str, dict[str, Any]]] = [
        ("A1_pose_mp_stategraph_no_student", {"use_p6": True, "use_sg": True, "use_tcn": True, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": True, "use_bout_loss": True, "pose_mp_only": True, "decoder": "joint_bayes"}),
        ("A2_tabular_mlp_no_p6_no_tcn_no_sg", {"use_p6": False, "use_sg": False, "use_tcn": False, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": False, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A3_plus_p6_multimat_arm_align", {"use_p6": True, "use_sg": False, "use_tcn": False, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": False, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A4_plus_p2_dilated_tcn_fx2_strict_dual", {"use_p6": True, "use_sg": False, "use_tcn": True, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": False, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A5_plus_soft_ibjjf_state_graph", {"use_p6": True, "use_sg": True, "use_tcn": True, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": False, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A5b_plus_combo_nms_crossarm_greedy_labels", {"use_p6": True, "use_sg": True, "use_tcn": True, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": False, "use_bout_loss": True, "pose_mp_only": False, "decoder": "joint_bayes"}),
        ("A6_full_em_diffdp_joint_bayes_no_emb", {"use_p6": True, "use_sg": True, "use_tcn": True, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": True, "use_bout_loss": True, "pose_mp_only": False, "decoder": "joint_bayes"}),
        ("A6b_full_marginal_median_no_emb", {"use_p6": True, "use_sg": True, "use_tcn": True, "emb_mode": "none", "use_burst_anchors": False, "use_em_align": True, "use_bout_loss": True, "pose_mp_only": False, "decoder": "marginal_median"}),
        ("A7a_full_with_oof_sup_emb8_no_burst", {"use_p6": True, "use_sg": True, "use_tcn": True, "emb_mode": "sup8", "use_burst_anchors": False, "use_em_align": True, "use_bout_loss": True, "pose_mp_only": False, "decoder": "joint_bayes"}),
        ("A7_full_with_oof_sup_emb8", {"use_p6": True, "use_sg": True, "use_tcn": True, "emb_mode": "sup8", "use_burst_anchors": True, "use_em_align": True, "use_bout_loss": True, "pose_mp_only": False, "decoder": "joint_bayes"}),
    ]

    full_report: dict[str, Any] = {"lovo_12fold": {}, "lofo_4fold": {}}
    primary_lovo_shards: list[dict[str, Any]] = []

    for scheme_key, scheme_title, group_col in (
        ("lovo_12fold", "12-FOLD LEAVE-ONE-VENUE-OUT (grouped by video_id)", "vid"),
        ("lofo_4fold", "4-FOLD LEAVE-ONE-FAMILY-OUT (grouped by hud_template)", "fam"),
    ):
        print(f"\n=== {scheme_title} ===", flush=True)
        for name, kw in ablations:
            t_ab = time.perf_counter()
            shards, summary = run_oof_cv(
                bouts,
                group_col,
                device=device,
                dp_helper=dp_helper,
                burst_by_mid_arm=burst_by_mid_arm,
                extra_train_bouts=extra_train,
                epochs=args.epochs,
                **kw,
            )
            unseen_174 = [s for s in shards if s["match_id"] not in human_mids]
            mae_174 = round(sum(float(s["pts_mae_best_side"]) for s in unseen_174) / max(1, len(unseen_174)), 4)
            summary["mae_174_no_human_burst"] = mae_174
            summary["wall_sec"] = round(time.perf_counter() - t_ab, 1)
            full_report[scheme_key][name] = summary

            fams_str = " | ".join(
                f"{f[:6]}:{v['points_mae']:.3f}({v['exact_pts_count']})"
                for f, v in summary["by_family"].items()
            )
            print(
                f"  {name:44s} | MAE {summary['points_mae']:.4f} ({summary['exact_pts_count']:>6s}) [174-no-hum:{mae_174:.4f}] | "
                f"Rec {100*summary['recall']:4.1f}% Prec {100*summary['precision']:4.1f}% F1 {100*summary['f1']:4.1f}% "
                f"Val {100*summary['value_acc']:4.1f}% Side {100*summary['side_consistency']:4.1f}% (cv={summary['cv_events']:3d}) | "
                f"{fams_str} [{summary['wall_sec']:.1f}s]",
                flush=True,
            )
            if scheme_key == "lovo_12fold" and name == "A7_full_with_oof_sup_emb8":
                primary_lovo_shards = shards

    out_dir = REPO / "benchmarks/scoreboard_v2/cloud_runs" / args.run_tag
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for rec in primary_lovo_shards:
        (shard_dir / f"{rec['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")

    agg_out = aggregate_shard_results(primary_lovo_shards)
    agg_out["evaluation_protocol"] = (
        "strict_12fold_leave_one_venue_out_oof (zero_heldout_access, within_fold_inner_oof_r_emb_and_bursts)"
    )
    agg_out["event_level_oof"] = full_report["lovo_12fold"]["A7_full_with_oof_sup_emb8"]
    agg_out["a6_no_emb_oof"] = full_report["lovo_12fold"]["A6_full_em_diffdp_joint_bayes_no_emb"]
    (out_dir / "summary.json").write_text(json.dumps(agg_out, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ablation_report.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    final_clf = fit_single_model(
        bouts + extra_train,
        device=device,
        dp_helper=dp_helper,
        fold_burst_anchors=burst_by_mid_arm,
        use_p6=True,
        use_sg=True,
        use_tcn=True,
        emb_mode="sup8",
        use_em_align=True,
        use_bout_loss=True,
        pose_mp_only=False,
        decoder_for_cal="joint_bayes",
        epochs=args.epochs,
        seed=2026,
    )
    final_clf.meta["trained_bouts"] = len(bouts)
    final_clf.meta["oof_lovo_points_mae"] = full_report["lovo_12fold"]["A7_full_with_oof_sup_emb8"]["points_mae"]
    final_clf.meta["oof_lofo_points_mae"] = full_report["lofo_4fold"]["A7_full_with_oof_sup_emb8"]["points_mae"]
    final_clf.meta["oof_lovo_no_emb_points_mae"] = full_report["lovo_12fold"]["A6_full_em_diffdp_joint_bayes_no_emb"]["points_mae"]
    final_clf.meta["oof_lofo_no_emb_points_mae"] = full_report["lofo_4fold"]["A6_full_em_diffdp_joint_bayes_no_emb"]["points_mae"]
    final_clf.save(args.model_out)
    (args.model_out.with_suffix(".json")).write_text(json.dumps(final_clf.meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[temporal_decoder_v2] wrote 254 OOF LOVO shards to {shard_dir} and NumPy checkpoint to {args.model_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
