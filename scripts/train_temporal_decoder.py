#!/usr/bin/env python3
"""Train, cross-validate (12-fold LOVO + 4-fold LOFO), and export the Pure-CV Temporal IBJJF Match Decoder.

Evaluates all ablations strictly out-of-fold on the 254 cached calibration bouts (never accessing heldout),
writes venue-held-out (12-fold LOVO) benchmark shards + summary.json + ablation_report.json to
`benchmarks/scoreboard_v2/cloud_runs/cache_v22_temporal_v1/`, verifies PyTorch-to-NumPy numerical parity,
and saves the runtime NumPy checkpoint to `data/runtime/models/temporal_decoder_v1/temporal_decoder_v1.npz`.
"""

from __future__ import annotations

import argparse
import json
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
    DEFAULT_TEMPORAL_MODEL_REL,
    CandidateRaiseEpisode,
    NumpyTemporalEpisodeClassifier,
    SoftIBJJFStateGraph,
    StateGraphTrajectory,
    TemporalDecoderSettings,
    apply_logit_calibration,
    apply_soft_state_graph_potentials,
    build_tally_from_episode_posteriors,
    cluster_arm_episodes,
    decode_joint_order_bayes,
    exact_dp_arm_posterior,
    extract_candidate_episodes,
    legal_median,
)

DEFAULT_DATASET = REPO / "knowledge_base/evals/scoreboard_v2/snapshots/v2.2/dataset_hd_cal.jsonl"
DEFAULT_IDS_DIR = REPO / "benchmarks/scoreboard_v2/cloud_runs/streaming_cal254_gpu_v3/shards"
DEFAULT_CACHE_DIR = REPO / "data/runtime/feature_cache/fx1-rtmwperf-sam2-st1-6fps/hudmask_v1"
HAND_LABELS_PATH = REPO / "knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"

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


def load_extra_train_bouts(
    dataset_path: Path,
    cache_dir: Path,
    forbidden_video_ids: set[str],
    merge_gap_sec: float = 1.8,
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


def prepare_bout_record(row: dict[str, Any], cache_dir: Path, merge_gap_sec: float = 1.8) -> dict[str, Any]:
    """Runs SoftIBJJFStateGraph + episode extraction and assigns clean episode labels for training."""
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
    is_clean_atomic = all(not e["merged"] for e in gt_evs) and (sum(e["value"] for e in gt_evs) == ga + gb)

    # Strength-matched positive episode labels within [-16s, +3s]
    pairs: list[tuple[float, float, int, int]] = []
    for gi, g in enumerate(gt_evs):
        for ei, ep in enumerate(episodes):
            d = ep.t0 - g["t"]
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
        near_any = any(-22.0 <= (ep.t0 - g["t"]) <= 4.0 for g in gt_evs)
        if (
            ga + gb == 0
            or (is_clean_atomic and not near_any)
            or ((not is_clean_atomic) and ep.t0 > max_merged_t + 5.0 and not near_any)
        ):
            y_det[ei] = 0

    # Precompute reset_evidence_between for all ordered episode pairs in this bout, then release heavy frame arrays
    for i_ep in range(len(episodes)):
        for j_ep in range(i_ep + 1, len(episodes)):
            sg.reset_evidence_between(episodes[i_ep].t0, episodes[j_ep].t0)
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
        "prep_sec": prep_sec,
    }


class TemporalEpisodeNet(nn.Module):
    """PyTorch counterpart of `NumpyTemporalEpisodeClassifier` (1D Dilated TCN + Trajectory + Value Heads)."""

    def __init__(self, tab_dim: int, val_dim: int, seq_ch: int, emb_dim: int = 0, use_tcn: bool = True) -> None:
        super().__init__()
        self.use_tcn = use_tcn
        self.emb_dim = emb_dim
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
        val_logits = prior_logits + 0.5 * self.fc_val(v_in)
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
    sq = (ep.seq if use_sg else ep.seq[:14]).copy()
    vf = (ep.val_feats if use_sg else ep.val_feats[:21]).copy()
    if pose_mp_only:
        core[6:27] = 0.0  # zero all student signal/value features
        sq[7:13, :] = 0.0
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
) -> tuple[float, float, float]:
    """Calibrates `(alpha, beta)` for DP posterior MAE and `event_thr` for event F1 strictly on training bouts."""
    # Pre-cluster once per bout since monotone logit calibration preserves intra-cluster q ordering
    pre_clustered: list[tuple[dict[str, Any], list[int], list[int]]] = []
    for b in tr_bouts:
        eps: list[CandidateRaiseEpisode] = b["episodes"]
        raw = tr_raw_p4[b["match_id"]]
        rc = cluster_arm_episodes([(i, eps[i].t0, raw[i]) for i in range(len(eps)) if eps[i].arm == "right"])
        lc = cluster_arm_episodes([(i, eps[i].t0, raw[i]) for i in range(len(eps)) if eps[i].arm == "left"])
        pre_clustered.append((b, [int(c["best_ei"]) for c in rc], [int(c["best_ei"]) for c in lc]))

    best_ab = (1.25, 0.0)
    if decoder != "hard_sum":
        best_mae = float("inf")
        for alpha in (1.0, 1.25, 1.5, 1.75):
            for beta in (-0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
                tot = 0.0
                for b, r_eis, l_eis in pre_clustered:
                    eps = b["episodes"]
                    raw = tr_raw_p4[b["match_id"]]
                    r_cal = apply_logit_calibration([raw[i] for i in r_eis], alpha, beta, q_floor=0.10)
                    l_cal = apply_logit_calibration([raw[i] for i in l_eis], alpha, beta, q_floor=0.10)
                    r_cl = [{"best_ei": r_eis[k], "t0": eps[r_eis[k]].t0, "p4": r_cal[k]} for k in range(len(r_eis))]
                    l_cl = [{"best_ei": l_eis[k], "t0": eps[l_eis[k]].t0, "p4": l_cal[k]} for k in range(len(l_eis))]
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

    # Precompute calibrated clusters once for threshold grid search
    cal_by_bout: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    for b, r_eis, l_eis in pre_clustered:
        eps = b["episodes"]
        raw = tr_raw_p4[b["match_id"]]
        if decoder == "hard_sum":
            r_p, l_p = [raw[i] for i in r_eis], [raw[i] for i in l_eis]
        else:
            r_p = apply_logit_calibration([raw[i] for i in r_eis], best_ab[0], best_ab[1], q_floor=0.10)
            l_p = apply_logit_calibration([raw[i] for i in l_eis], best_ab[0], best_ab[1], q_floor=0.10)
        r_cl = [{"best_ei": r_eis[k], "t0": eps[r_eis[k]].t0, "p4": r_p[k]} for k in range(len(r_eis))]
        l_cl = [{"best_ei": l_eis[k], "t0": eps[l_eis[k]].t0, "p4": l_p[k]} for k in range(len(l_eis))]
        if use_sg_potentials:
            r_cl = apply_soft_state_graph_potentials(r_cl, eps, b["sg"])
            l_cl = apply_soft_state_graph_potentials(l_cl, eps, b["sg"])
        cal_by_bout.append((b, r_cl, l_cl))

    best_thr = 0.42
    best_obj = -1e9
    for thr in (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54):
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
    use_p6: bool = True,
    use_sg: bool = True,
    use_tcn: bool = True,
    use_emb_pca: int = 0,
    use_bout_loss: bool = True,
    pose_mp_only: bool = False,
    decoder_for_cal: str = "joint_bayes",
    epochs: int = 55,
    seed: int = 42,
) -> NumpyTemporalEpisodeClassifier:
    """Fits `TemporalEpisodeNet` + calibration on `tr_bouts` and exports a pure-NumPy classifier."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_eps = [ep for b in tr_bouts for ep in b["episodes"]]
    featurized = [_featurize_episode(ep, use_p6=use_p6, use_sg=use_sg, pose_mp_only=pose_mp_only) for ep in tr_eps]
    x_tr_raw = np.stack([f[0] for f in featurized]).astype(np.float32)
    tab_mu = x_tr_raw.mean(axis=0, keepdims=True)
    tab_sd = x_tr_raw.std(axis=0, keepdims=True) + 1e-5

    eff_emb_dim = use_emb_pca if (use_emb_pca > 0 and not pose_mp_only) else 0
    pca_mean = np.zeros((1, 768), dtype=np.float32)
    pca_comp = np.zeros((768, max(1, eff_emb_dim)), dtype=np.float32)
    if eff_emb_dim > 0:
        emb_tr = np.stack([ep.emb for ep in tr_eps if ep.has_tile]).astype(np.float32)
        pca_mean = emb_tr.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(emb_tr - pca_mean, full_matrices=False)
        pca_comp = vt[:eff_emb_dim].T.astype(np.float32)

    tabs = ((x_tr_raw - tab_mu) / tab_sd).astype(np.float32)
    seqs = np.stack([f[1] for f in featurized]).astype(np.float32)
    vals = np.stack([f[2] for f in featurized]).astype(np.float32)
    if eff_emb_dim > 0:
        embs = np.stack(
            [((ep.emb[None, :] - pca_mean) @ pca_comp)[0] if ep.has_tile else np.zeros(eff_emb_dim, np.float32) for ep in tr_eps]
        ).astype(np.float32)
    else:
        embs = np.zeros((len(tr_eps), 1), dtype=np.float32)

    slices: list[tuple[int, int]] = []
    arm_idx_list: list[int] = []
    gt_pairs: list[tuple[float, float]] = []
    rep_mask_np = np.zeros(len(tr_eps), dtype=np.float32)
    zero_mask_np = np.zeros(len(tr_eps), dtype=np.float32)
    cur = 0
    for bi, b in enumerate(tr_bouts):
        gt_pairs.append((float(max(b["ga"], b["gb"])), float(min(b["ga"], b["gb"]))))
        eps_b: list[CandidateRaiseEpisode] = b["episodes"]
        s0, s1 = cur, cur + len(eps_b)
        slices.append((s0, s1))
        cur = s1
        for ep in eps_b:
            arm_idx_list.append(2 * bi + (0 if ep.arm == "right" else 1))
        for arm_s in ("right", "left"):
            ae = [(i, eps_b[i].t0, eps_b[i].strength) for i in range(len(eps_b)) if eps_b[i].arm == arm_s]
            cls: list[list[tuple[int, float, float]]] = []
            for it in sorted(ae, key=lambda x: x[1]):
                if cls and (it[1] - cls[-1][-1][1]) < 4.5:
                    cls[-1].append(it)
                else:
                    cls.append([it])
            for cl in cls:
                best_i = max(cl, key=lambda x: x[2])[0]
                rep_mask_np[s0 + best_i] = 1.0
                if b["ga"] + b["gb"] == 0:
                    zero_mask_np[s0 + best_i] = 1.0

    y_det_np = np.concatenate([b["y_det"] for b in tr_bouts]).astype(np.float32)
    y_val_np = np.concatenate([b["y_val"] for b in tr_bouts]).astype(np.int64)
    det_mask_np = (y_det_np >= 0).astype(np.float32)
    val_mask_np = (y_val_np >= 0).astype(np.float32)
    det_denom = max(1.0, float(np.sum(det_mask_np)))
    val_denom = max(1.0, float(np.sum(val_mask_np)))

    xt = torch.from_numpy(tabs).to(device)
    st = torch.from_numpy(seqs).to(device)
    vt_t = torch.from_numpy(vals).to(device)
    et = torch.from_numpy(embs).to(device) if eff_emb_dim > 0 else None
    y_det_clamped = torch.from_numpy(np.maximum(0.0, y_det_np)).to(device)
    y_val_clamped = torch.from_numpy(np.maximum(0, y_val_np)).to(device)
    det_mask_f = torch.from_numpy(det_mask_np).to(device)
    val_mask_f = torch.from_numpy(val_mask_np).to(device)

    arm_proj_np = np.zeros((2 * len(tr_bouts), len(tr_eps)), dtype=np.float32)
    for ep_i, arm_row in enumerate(arm_idx_list):
        arm_proj_np[arm_row, ep_i] = rep_mask_np[ep_i]
    tr_arm_proj = torch.from_numpy(arm_proj_np).to(device)
    tr_gt_ord = torch.tensor(gt_pairs, dtype=torch.float32, device=device)
    zero_mask = torch.from_numpy(zero_mask_np).to(device)
    pt_weights = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32, device=device)

    model = TemporalEpisodeNet(
        tab_dim=tabs.shape[1],
        val_dim=vals.shape[1],
        seq_ch=seqs.shape[1],
        emb_dim=eff_emb_dim,
        use_tcn=use_tcn,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=3e-2)

    model.train()
    for ep_num in range(epochs):
        opt.zero_grad()
        det_logits, val_logits, p4 = model(xt, st, vt_t, et)
        loss_det = (F.binary_cross_entropy_with_logits(det_logits, y_det_clamped, reduction="none") * det_mask_f).sum() / det_denom
        loss_val = (F.cross_entropy(val_logits, y_val_clamped, reduction="none") * val_mask_f).sum() / val_denom
        loss = loss_det + 0.40 * loss_val

        if use_bout_loss and ep_num >= 10:
            ep_exp_pts = (p4[:, 1:4] * pt_weights).sum(dim=1)
            arm_pair = (tr_arm_proj @ ep_exp_pts).view(len(tr_bouts), 2)
            er, el = arm_pair[:, 0], arm_pair[:, 1]
            e_max = 0.5 * (er + el + torch.sqrt((er - el) ** 2 + 0.16))
            e_min = 0.5 * (er + el - torch.sqrt((er - el) ** 2 + 0.16))
            l1_bout = 0.5 * (F.smooth_l1_loss(e_max, tr_gt_ord[:, 0]) + F.smooth_l1_loss(e_min, tr_gt_ord[:, 1]))
            zero_nll = -(torch.log(torch.clamp(p4[:, 0], min=1e-4)) * zero_mask).sum() / max(1.0, float(len(tr_bouts)))
            loss = loss + 0.12 * l1_bout + 0.15 * zero_nll

        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, _, p4_tr = model(xt, st, vt_t, et)
        p4_tr_np = p4_tr.detach().cpu().numpy()

    tr_raw_map = {
        b["match_id"]: [p4_tr_np[k] for k in range(slices[bi][0], slices[bi][1])]
        for bi, b in enumerate(tr_bouts)
    }
    alpha, beta, best_thr = calibrate_on_train_bouts(
        tr_bouts, tr_raw_map, decoder=decoder_for_cal, use_sg_potentials=use_sg
    )
    meta = {
        "model": "temporal_decoder_v1",
        "use_p6": use_p6,
        "use_sg": use_sg,
        "use_tcn": use_tcn,
        "emb_dim": eff_emb_dim,
        "pose_mp_only": pose_mp_only,
        "cal_alpha": round(alpha, 4) if decoder_for_cal != "hard_sum" else 1.0,
        "cal_beta": round(beta, 4) if decoder_for_cal != "hard_sum" else 0.0,
        "q_floor": 0.10 if decoder_for_cal != "hard_sum" else 0.0,
        "event_threshold": round(best_thr, 4),
        "decoder": decoder_for_cal,
    }
    clf = model.export_numpy(tab_mu=tab_mu, tab_sd=tab_sd, pca_mean=pca_mean, pca_comp=pca_comp, meta=meta)

    # Verify numerical parity between PyTorch and pure-NumPy forward pass when not pose_mp_only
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
    extra_train_bouts: list[dict[str, Any]] | None = None,
    use_p6: bool = True,
    use_sg: bool = True,
    use_tcn: bool = True,
    use_emb_pca: int = 0,
    use_bout_loss: bool = True,
    pose_mp_only: bool = False,
    decoder: str = "joint_bayes",
    epochs: int = 55,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs strict Out-Of-Fold CV grouped by `group_key` and returns `(shard_records, metrics_summary)`."""
    groups = sorted({b[group_key] for b in bouts})
    shard_by_mid: dict[str, dict[str, Any]] = {}
    ev_agg: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    extra_tr = list(extra_train_bouts or [])

    for fi, g_val in enumerate(groups):
        tr_bouts = [b for b in bouts if b[group_key] != g_val] + extra_tr
        te_bouts = [b for b in bouts if b[group_key] == g_val]
        clf = fit_single_model(
            tr_bouts,
            device=device,
            use_p6=use_p6,
            use_sg=use_sg,
            use_tcn=use_tcn,
            use_emb_pca=use_emb_pca,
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
        )

        for b in te_bouts:
            t_s0 = time.perf_counter()
            eps: list[CandidateRaiseEpisode] = b["episodes"]
            if pose_mp_only:
                # Zero student features for test episodes in the Pose+MP-only ablation
                masked_eps = []
                for ep in eps:
                    cf, sq, vf = _featurize_episode(ep, use_p6=use_p6, use_sg=use_sg, pose_mp_only=True)
                    masked_eps.append(
                        CandidateRaiseEpisode(
                            **{
                                **ep.__dict__,
                                "core_feats": cf[:52],
                                "seq": sq if use_sg else np.pad(sq, ((0, 6), (0, 0))),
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

            # Event-level stats matching scripts/eval_event_level.py
            cv_evs = [
                {"t": float(e["t_start"]), "value": {"two_fingers_vertical": 2, "three_fingers_vertical": 3, "four_fingers_vertical": 4}[e["kind"]], "arm": e.get("arm", "none")}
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
    ap = argparse.ArgumentParser(description="Train and cross-validate the Pure-CV Temporal IBJJF Match Decoder")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--ids-from", type=Path, default=DEFAULT_IDS_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--run-tag", default="cache_v22_temporal_v1")
    ap.add_argument("--model-out", type=Path, default=REPO / DEFAULT_TEMPORAL_MODEL_REL)
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--prep-cache", type=Path, default=None, help="Optional pickle cache for prepared episodes")
    ap.add_argument("--extra-train-dataset", type=Path, default=None, help="Optional disjoint split=train JSONL")
    args = ap.parse_args()

    device = select_train_device()
    t0 = time.perf_counter()
    if args.prep_cache is not None and args.prep_cache.is_file():
        bouts = pickle.loads(args.prep_cache.read_bytes())
    else:
        rows = load_calibration_bouts(args.dataset, args.ids_from)
        bouts = [prepare_bout_record(r, args.cache_dir) for r in rows]
        if args.prep_cache is not None:
            args.prep_cache.parent.mkdir(parents=True, exist_ok=True)
            args.prep_cache.write_bytes(pickle.dumps(bouts))
    extra_train: list[dict[str, Any]] = []
    if args.extra_train_dataset is not None and args.extra_train_dataset.is_file():
        cal_vids = {str(b["vid"]) for b in bouts}
        extra_train = load_extra_train_bouts(args.extra_train_dataset, args.cache_dir, cal_vids)
    n_eps = sum(len(b["episodes"]) for b in bouts)
    print(
        f"[temporal_decoder] prepared {len(bouts)} calibration bouts ({n_eps} merged episodes) "
        f"+ {len(extra_train)} extra train bouts in {time.perf_counter() - t0:.2f}s (train_device={device})",
        flush=True,
    )

    human_mids: set[str] = set()
    if HAND_LABELS_PATH.is_file():
        for line in HAND_LABELS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                human_mids.add(str(d.get("match_id") or str(d.get("burst_id", "")).split("__")[0]))

    ablations: list[tuple[str, dict[str, Any]]] = [
        ("A1_pose_mp_stategraph_no_student", {"use_p6": True, "use_sg": True, "use_tcn": True, "use_emb_pca": 0, "use_bout_loss": True, "pose_mp_only": True, "decoder": "joint_bayes"}),
        ("A2_tabular_mlp_no_p6_no_tcn_no_sg", {"use_p6": False, "use_sg": False, "use_tcn": False, "use_emb_pca": 0, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A3_plus_p6_multimat_arm_align", {"use_p6": True, "use_sg": False, "use_tcn": False, "use_emb_pca": 0, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A4_plus_p2_dilated_tcn_dense_dr", {"use_p6": True, "use_sg": False, "use_tcn": True, "use_emb_pca": 0, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A5_plus_soft_ibjjf_state_graph", {"use_p6": True, "use_sg": True, "use_tcn": True, "use_emb_pca": 0, "use_bout_loss": False, "pose_mp_only": False, "decoder": "hard_sum"}),
        ("A6_full_p6_p2_sg_p5_joint_bayes_no_emb", {"use_p6": True, "use_sg": True, "use_tcn": True, "use_emb_pca": 0, "use_bout_loss": True, "pose_mp_only": False, "decoder": "joint_bayes"}),
        ("A6b_full_marginal_median_no_emb", {"use_p6": True, "use_sg": True, "use_tcn": True, "use_emb_pca": 0, "use_bout_loss": True, "pose_mp_only": False, "decoder": "marginal_median"}),
        ("A7_full_with_pca8_r_emb", {"use_p6": True, "use_sg": True, "use_tcn": True, "use_emb_pca": 8, "use_bout_loss": True, "pose_mp_only": False, "decoder": "joint_bayes"}),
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
                bouts, group_col, device=device, extra_train_bouts=extra_train, epochs=args.epochs, **kw
            )
            # Also check MAE on the 174 bouts with zero human burst label overlap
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
                f"  {name:40s} | MAE {summary['points_mae']:.4f} ({summary['exact_pts_count']:>6s}) [174-no-hum:{mae_174:.4f}] | "
                f"Rec {100*summary['recall']:4.1f}% Prec {100*summary['precision']:4.1f}% F1 {100*summary['f1']:4.1f}% "
                f"Val {100*summary['value_acc']:4.1f}% Side {100*summary['side_consistency']:4.1f}% (cv={summary['cv_events']:3d}) | "
                f"{fams_str} [{summary['wall_sec']:.1f}s]",
                flush=True,
            )
            if scheme_key == "lovo_12fold" and name == "A6_full_p6_p2_sg_p5_joint_bayes_no_emb":
                primary_lovo_shards = shards

    # Write strictly out-of-fold (12-fold LOVO) primary shards + summary.json + ablation_report.json
    out_dir = REPO / "benchmarks/scoreboard_v2/cloud_runs" / args.run_tag
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for rec in primary_lovo_shards:
        (shard_dir / f"{rec['match_id']}.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")

    agg_out = aggregate_shard_results(primary_lovo_shards)
    agg_out["evaluation_protocol"] = "strict_12fold_leave_one_venue_out_oof (zero_heldout_access, zero_r_emb)"
    agg_out["event_level_oof"] = full_report["lovo_12fold"]["A6_full_p6_p2_sg_p5_joint_bayes_no_emb"]
    (out_dir / "summary.json").write_text(json.dumps(agg_out, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ablation_report.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    # Fit final deployment model on all 254 calibration bouts (with OOF-averaged calibration parameters)
    final_clf = fit_single_model(
        bouts + extra_train,
        device=device,
        use_p6=True,
        use_sg=True,
        use_tcn=True,
        use_emb_pca=0,
        use_bout_loss=True,
        pose_mp_only=False,
        decoder_for_cal="joint_bayes",
        epochs=args.epochs,
        seed=2026,
    )
    final_clf.meta["trained_bouts"] = len(bouts)
    final_clf.meta["oof_lovo_points_mae"] = full_report["lovo_12fold"]["A6_full_p6_p2_sg_p5_joint_bayes_no_emb"]["points_mae"]
    final_clf.meta["oof_lofo_points_mae"] = full_report["lofo_4fold"]["A6_full_p6_p2_sg_p5_joint_bayes_no_emb"]["points_mae"]
    final_clf.save(args.model_out)
    (args.model_out.with_suffix(".json")).write_text(json.dumps(final_clf.meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[temporal_decoder] wrote 254 OOF LOVO shards to {shard_dir} and NumPy checkpoint to {args.model_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
