#!/usr/bin/env python3
"""Step 5 & Step 6: 15 fps TCN + BiGRU Sequence Decoder & Uniform Hybrid v3 (Train-322 -> Cold Dev-Val-87).

Hard anti-overfitting & zero-leakage invariants:
  - Uses ONLY split_manifest_v2.json (Train-322 = 39 streams, Dev-Val-87 = 11 unseen streams, Heldout-103 LOCKED).
  - ALL training, feature standardization, EM alignment, calibration, model selection, and uniform hybrid
    fusion weights are fit STRICTLY inside Train-322 via 39-fold stream-disjoint LOVO.
  - ZERO Dev-Val-87 matches, teacher bursts, or human labels enter training or hyperparameter selection.
  - Runs ONE SINGLE COLD EVALUATION on untouched Dev-Val-87 using the frozen Train-322 models and thresholds,
    printing and saving aggregate metrics ONLY (ZERO per-match Dev-Val-87 error inspection).
  - ZERO legacy Cal-216 caches (fmrz3, dual, zoom8, v71), ZERO arb8 locks, ZERO narrow override patches.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pickle
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[4]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
for _p in (
    REPO_ROOT / "backend",
    REPO_ROOT / "scripts",
    REPO_ROOT / "data/runtime/score_cycles/runs/v12",
    REPO_ROOT / "data/runtime/score_cycles/runs/v13",
    REPO_ROOT / "data/runtime/score_cycles/runs/v14",
    REPO_ROOT / "data/runtime/score_cycles/runs/v17",
    UNIFORM_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_v12a as rv12a
import run_v14a_cv_backbone as rv14a
import run_v17_cv_backbone as rv17cv
from build_step1_baselines import ADAPTIVE_ZOOM_SOURCES, bootstrap_summary, err_best, paired_bootstrap_delta
from build_v8_15fps_cache import build_source_npz_index
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.temporal_match_decoder import (
    BLIND_STATE_KEYFRAME_REASONS,
    CandidateRaiseEpisode,
    SoftIBJJFStateGraph,
    StateGraphTrajectory,
    TemporalDecoderSettings,
    apply_logit_calibration,
    attach_state_context_to_episodes,
    build_bout_p4_head_inputs,
    build_tally_from_episode_posteriors,
    compute_pillar4_kinematics,
    compute_pillar7_coverage,
    extract_blind_state_changes_from_decoded_frames,
    extract_candidate_episodes,
)
from run_dec10_v7_pure_cv import LOCKED_HELDOUT_STREAMS, STATES_PATH
from smoke_test_v13 import compute_fg_p85_ath_h
from smoke_test_v13_v2 import compute_fg_p85_ref_h
from train_temporal_decoder import (
    FastTreeDPHelper,
    _featurize_episode,
    calibrate_on_train_bouts,
    compute_fold_em_targets,
    compute_inner_oof_embs,
    compute_inner_oof_p4_head,
    fit_single_model,
    load_refined_train_events,
    visual_prior_p4,
)

SPLIT_MANIFEST = UNIFORM_DIR / "split_manifest_v2.json"
GOLD_PIN_JSONL = REPO_ROOT / "knowledge_base/evals/pins/Dec10_Data_Pin/matches_gold.jsonl"
PRIOR_HAND_LABELS = REPO_ROOT / "knowledge_base/evals/scoreboard_v2/hand_burst_labels_v1.jsonl"
TRAIN_CLOUD_LABELS = UNIFORM_DIR / "train_cloud_labels.jsonl"
V3_OVERLAY_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2_student_v3_train322"
COMPLETE_410_READOUT = REPO_ROOT / "benchmarks/scoreboard_v2/dec10_v7_traincal410_complete/complete_410_readout.json"
V3_PREP_PKL = UNIFORM_DIR / "v3_bouts_409_prep.pkl"

V3_EXTRA_TAB_DIM = 32
V3_EXTRA_SEQ_CH = 10
INTER_EP_CTX_DIM = 8


def load_strict_split_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], set[str]]:
    """Loads 322 Train and 87 Dev-Val intact matches with hard zero-overlap assertions."""
    sp = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    train_ids = set(sp["train_match_ids"])
    dev_ids = set(sp["dev_val_match_ids"])
    held_ids = set(sp["heldout_locked_match_ids"])
    dev_streams = set(sp["dev_val_streams"])
    assert len(train_ids) == 322 and len(dev_ids) == 87 and len(held_ids) == 103
    assert not (train_ids & dev_ids) and not (train_ids & held_ids) and not (dev_ids & held_ids)

    states_by_id: dict[str, dict[str, Any]] = {}
    for ln in STATES_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            s = json.loads(ln)
            mid = str(s.get("match_id") or "")
            if mid in (train_ids | dev_ids):
                states_by_id[mid] = s

    tr_rows: list[dict[str, Any]] = []
    dv_rows: list[dict[str, Any]] = []
    for ln in GOLD_PIN_JSONL.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        mid = str(r["match_id"])
        if mid not in (train_ids | dev_ids):
            continue
        vid = str(r.get("video_id") or "")
        assert vid not in LOCKED_HELDOUT_STREAMS, f"HELDOUT LEAK BLOCKED: {vid}"
        uri = str(r.get("gcs_masked_uri") or "")
        assert "masked" in uri and "raw.mp4" not in uri, f"Non-masked URI blocked: {uri}"
        s = states_by_id[mid]
        blind_trs = extract_blind_state_changes_from_decoded_frames(s.get("decoded_frames"))
        assert all(str(tr.get("reason", "")).lower() in BLIND_STATE_KEYFRAME_REASONS for tr in blind_trs)
        r["state_changes"] = blind_trs
        r["blind_state_changes"] = blind_trs
        if not r.get("camera_angle_bucket"):
            r["camera_angle_bucket"] = s.get("camera_angle_bucket")
        if mid in train_ids:
            assert vid not in dev_streams, f"Stream leak: {vid}"
            tr_rows.append(r)
        else:
            assert vid in dev_streams, f"Unexpected dev stream: {vid}"
            dv_rows.append(r)

    tr_rows.sort(key=lambda x: str(x["match_id"]))
    dv_rows.sort(key=lambda x: str(x["match_id"]))
    assert len(tr_rows) == 322 and len(dv_rows) == 87
    tr_streams = {str(r["video_id"]) for r in tr_rows}
    assert not (tr_streams & dev_streams)
    return tr_rows, dv_rows, tr_streams, dev_streams


def load_train322_only_burst_anchors(
    train_ids: set[str],
    dev_ids: set[str],
    dev_streams: set[str],
) -> list[dict[str, Any]]:
    """Loads Train-322 + external human hand-burst anchors, asserting 0 Dev-Val and 0 Heldout overlap."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, float]] = set()

    def _add(mid: str, ven: str, arm: str, t0: float, t1: float, lbl: str, in_gold: bool) -> None:
        if mid in dev_ids or any(ds in mid or ds == ven for ds in dev_streams if len(ds) >= 8):
            raise AssertionError(f"DEV-VAL LEAK IN ANCHORS: mid={mid} ven={ven}")
        if any(hs in mid or hs == ven for hs in LOCKED_HELDOUT_STREAMS):
            raise AssertionError(f"HELDOUT LEAK IN ANCHORS: mid={mid} ven={ven}")
        if arm not in ("right", "left") or lbl in ("", "skip", "cant_tell"):
            return
        k = (mid, arm, round(t0, 1))
        if k in seen:
            return
        seen.add(k)
        out.append({"match_id": mid, "venue": ven, "arm": arm, "t0": t0, "t1": t1, "label": lbl, "in_gold_pin": in_gold})

    for ln in PRIOR_HAND_LABELS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        mid = str(d.get("match_id") or "")
        ven = str(d.get("venue") or "")
        _add(mid, ven, str(d.get("arm") or "").lower(), float(d.get("t0", 0.0)), float(d.get("t1", 0.0)), str(d.get("label") or "").lower(), mid in train_ids)

    for ln in TRAIN_CLOUD_LABELS.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        mid = str(d.get("match_id") or "")
        assert mid in train_ids, f"Cloud train anchor outside Train-322: {mid}"
        parts = mid.split("_")
        ven = parts[-2] if len(parts) >= 2 else ""
        _add(mid, ven, str(d.get("arm") or "").lower(), float(d.get("t0", 0.0)), float(d.get("t1", 0.0)), str(d.get("label") or "").lower(), True)

    return out


def _prep_v3_bout_worker(task: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    """Merges Hand Student v3 15fps overlays with pose/tracking arrays + perspective & arm-norm features."""
    row, orig_npz_str, v3_overlay_str = task
    mid = str(row["match_id"])
    bf_orig = BoutFeatures.load(Path(orig_npz_str))
    orig = {k: v.copy() for k, v in bf_orig.arrays.items()}

    with np.load(v3_overlay_str, allow_pickle=False) as ov:
        assert len(ov["r_pv"]) == len(orig["r_frame"]), f"r len mismatch on {mid}"
        assert len(ov["dr_pv"]) == len(orig["dr_t"]), f"dr len mismatch on {mid}"
        orig["r_pv"] = ov["r_pv"].astype(np.float32)
        orig["r_ps"] = ov["r_ps"].astype(np.float32)
        orig["r_emb"] = ov["r_emb"].astype(np.float16)
        orig["dr_pv"] = ov["dr_pv"].astype(np.float32)
        orig["dr_ps"] = ov["dr_ps"].astype(np.float32)
        orig["dr_emb"] = ov["dr_emb"].astype(np.float16)
        r_phand = ov["r_phand"].astype(np.float32)
        dr_phand = ov["dr_phand"].astype(np.float32)
        r_attn = ov["r_attn_logit"].astype(np.float32) if "r_attn_logit" in ov.files else np.zeros(len(orig["r_frame"]), dtype=np.float32)
        dr_attn = ov["dr_attn_logit"].astype(np.float32) if "dr_attn_logit" in ov.files else np.zeros(len(orig["dr_t"]), dtype=np.float32)

    fh, fw = bf_orig.frame_hw
    fps = float(bf_orig.meta.get("fps", 6.0))
    t_6 = orig["t"]
    n_f = len(t_6)

    sg = SoftIBJJFStateGraph.run_on_arrays(orig, bf_orig.frame_hw, fps=fps)
    kin = compute_pillar4_kinematics(orig, bf_orig.frame_hw, fps=fps)
    cov = compute_pillar7_coverage(orig, bf_orig.frame_hw, fps=fps, p4_kin=kin)

    episodes, _ = extract_candidate_episodes(
        orig,
        bf_orig.frame_hw,
        fps=fps,
        state_graph=sg,
        p4_kin=kin,
        p7_cov=cov,
        merge_gap_sec=1.6,
        include_occluded_transitions=True,
    )
    occ_episodes = [ep for ep in episodes if ep.is_occluded_pos_candidate]
    vis_episodes = [ep for ep in episodes if not ep.is_occluded_pos_candidate]
    for lst in (vis_episodes, occ_episodes):
        attach_state_context_to_episodes(
            lst,
            row.get("blind_state_changes") or [],
            resolution_height=int(row.get("resolution_height") or 1080),
            age_group=str(row.get("age_group") or "adult_master"),
            camera_angle_bucket=str(row.get("camera_angle_bucket") or "matside_low"),
        )

    # 1. Perspective-aware referee-to-athlete proximity (protects far-corner referees next to athletes!)
    fg_p85_ath_h = compute_fg_p85_ath_h(orig)
    fg_p85_ref_h = compute_fg_p85_ref_h(orig, fh)
    sm_pair_cx, sm_pair_y1 = rv12a.precompute_smooth_fg_pair_track(fw, fh, orig)
    h_info = rv17cv.compute_perspective_aware_hijack_flags(
        orig, fw, fh, fg_p85_ath_h, fg_p85_ref_h, sm_pair_cx, sm_pair_y1
    )
    hij = h_info["hijack"]
    sm_bg = h_info["smaller_bg"]
    beh_bar = h_info["behind_bar"]
    adj_m = h_info["adj_mat"]
    h_rat = h_info["h_ratio"]
    foot_y = h_info["foot_y"]
    pair_dx = h_info["pair_dx"]
    dist_ath = h_info["dist_ath_h"]
    ydiff_ath = h_info["ydiff_ath_h"]
    near_ath = h_info["near_ath"]
    detached = h_info["detached"]
    far_fg = h_info["far_corner_fg"]
    back_t = h_info["back_turned"]

    # 2. Within-match relative arm-elevation normalization
    ref_kp = orig["ref_kp"]
    ref_has_kp = orig["ref_has_kp"].astype(bool)

    def _arm_angles(is_right: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sh_i, el_i, wr_i = (6, 8, 10) if is_right else (5, 7, 9)
        th_sh = np.zeros(n_f, dtype=np.float32)
        th_el = np.zeros(n_f, dtype=np.float32)
        n_up = np.zeros(n_f, dtype=np.float32)
        ok = np.where(ref_has_kp)[0]
        if len(ok):
            kp = ref_kp[ok]
            t_h = np.linalg.norm(0.5 * (kp[:, 11] + kp[:, 12]) - 0.5 * (kp[:, 5] + kp[:, 6]), axis=1) + 1e-4
            th_sh[ok] = (
                np.arctan2(kp[:, sh_i, 1] - kp[:, wr_i, 1], np.abs(kp[:, wr_i, 0] - kp[:, sh_i, 0]) + 0.08 * t_h)
                / (0.5 * math.pi)
            ).astype(np.float32)
            th_el[ok] = (
                np.arctan2(kp[:, el_i, 1] - kp[:, wr_i, 1], np.abs(kp[:, wr_i, 0] - kp[:, el_i, 0]) + 0.05 * t_h)
                / (0.5 * math.pi)
            ).astype(np.float32)
            n_up[ok] = np.clip((kp[:, 0, 1] - kp[:, wr_i, 1]) / t_h, -1.5, 2.0).astype(np.float32)
        return th_sh, th_el, n_up

    th_sh_r, th_el_r, nup_r = _arm_angles(True)
    th_sh_l, th_el_l, nup_l = _arm_angles(False)

    # Match-level peak arm-elevation profile across clean foreground frames
    clean_fg = ref_has_kp & (hij < 0.5)
    raised_vals: list[float] = []
    el_raised_vals: list[float] = []
    for arr_sh, arr_el in ((th_sh_r, th_el_r), (th_sh_l, th_el_l)):
        sel = clean_fg & (arr_sh > 0.10)
        if np.any(sel):
            raised_vals.extend(arr_sh[sel].tolist())
            el_raised_vals.extend(arr_el[sel].tolist())
    match_p95_sh = max(0.35, float(np.percentile(raised_vals, 95))) if len(raised_vals) >= 6 else 0.78
    match_p95_el = max(0.35, float(np.percentile(el_raised_vals, 95))) if len(el_raised_vals) >= 6 else 0.80

    # 3. Match-level Armband Polarity profile (right arm vs left arm)
    r_frame = orig["r_frame"]
    r_arm = orig["r_arm"]
    r_ok = orig["r_tile_ok"].astype(bool)
    r_ps = orig["r_ps"]
    r_pv = orig["r_pv"]
    r_emb = orig["r_emb"]
    r_mp_ok = orig["r_mp_found"].astype(bool)
    r_mp_lms = orig["r_mp_lms"]

    dr_t = orig.get("dr_t", np.zeros(0, dtype=np.float64))
    dr_arm = orig.get("dr_arm", np.zeros(0, dtype=np.int8))
    dr_ok = orig.get("dr_tile_ok", np.zeros(0, dtype=bool)).astype(bool)
    dr_ps = orig.get("dr_ps", np.zeros((0, 5), dtype=np.float32))
    dr_pv = orig.get("dr_pv", np.zeros((0, 3), dtype=np.float32))
    dr_emb = orig.get("dr_emb", np.zeros((0, 768), dtype=np.float16))
    dr_lms = orig.get("dr_mp_lms", np.zeros((0, 21, 3), dtype=np.float32))

    def _arm_dominant_armband(arm_i: int) -> float:
        vals_a: list[float] = []
        r_m = r_ok & (r_arm == arm_i) & np.isfinite(r_phand[:, 0])
        for ri in np.where(r_m)[0]:
            fk = int(r_frame[ri])
            if fk < n_f and hij[fk] < 0.5 and float(r_ps[ri, 0]) >= 0.30:
                vals_a.append(float(r_phand[ri, 0]))
        dr_m = dr_ok & (dr_arm == arm_i) & np.isfinite(dr_phand[:, 0])
        for di in np.where(dr_m)[0]:
            if float(dr_ps[di, 0]) >= 0.30:
                vals_a.append(float(dr_phand[di, 0]))
        return float(np.median(vals_a)) if vals_a else 0.5

    dom_armband_r = _arm_dominant_armband(1)
    dom_armband_l = _arm_dominant_armband(0)
    match_armband_sep = abs(dom_armband_r - dom_armband_l)

    two_act = np.where((kin.raw_contact & (~kin.bystander_pair)) | (orig["ath_has_pose"].sum(axis=1) >= 2))[0]
    t_first_act = float(t_6[int(two_act[0])]) if len(two_act) else 0.0
    ground_act = np.where(kin.raw_contact & (~kin.bystander_pair) & (kin.both_stand < 0.45))[0]
    t_last_ground = float(t_6[int(ground_act[-1])]) if len(ground_act) else (float(t_6[-1]) if n_f else 0.0)

    v3_tabs: list[np.ndarray] = []
    v3_seqs: list[np.ndarray] = []
    switch_by_ei: dict[int, dict[str, Any]] = {}
    ep_meta_extras: list[dict[str, float]] = []

    for ei, ep in enumerate(vis_episodes):
        is_right = ep.arm == "right"
        arm_i = 1 if is_right else 0
        th_sh_a, th_el_a, nup_a = (th_sh_r, th_el_r, nup_r) if is_right else (th_sh_l, th_el_l, nup_l)
        dom_ab = dom_armband_r if is_right else dom_armband_l

        ep_fks = np.where((t_6 >= ep.t0 - 0.10) & (t_6 <= ep.t1 + 0.10))[0]
        if len(ep_fks) == 0 and n_f > 0:
            ep_fks = np.array([int(np.clip(np.searchsorted(t_6, ep.t0), 0, n_f - 1))], dtype=np.int64)

        hij_f = float(np.mean(hij[ep_fks])) if len(ep_fks) else 0.0
        sm_bg_f = float(np.mean(sm_bg[ep_fks])) if len(ep_fks) else 0.0
        beh_f = float(np.mean(beh_bar[ep_fks])) if len(ep_fks) else 0.0
        adj_f = float(np.mean(adj_m[ep_fks])) if len(ep_fks) else 0.0
        med_hr = float(np.median(h_rat[ep_fks])) if len(ep_fks) else 1.0
        med_fy = float(np.median(foot_y[ep_fks])) if len(ep_fks) else 0.65
        med_pdx = float(np.median(pair_dx[ep_fks])) if len(ep_fks) else 0.15
        med_dist_h = float(np.clip(np.median(dist_ath[ep_fks]), 0.0, 5.0)) if len(ep_fks) else 2.5
        med_ydiff_h = float(np.clip(np.median(ydiff_ath[ep_fks]), 0.0, 3.0)) if len(ep_fks) else 1.0
        near_f = float(np.mean(near_ath[ep_fks])) if len(ep_fks) else 0.0
        det_f = float(np.mean(detached[ep_fks])) if len(ep_fks) else 0.0
        far_f = float(np.mean(far_fg[ep_fks])) if len(ep_fks) else 0.0
        back_f = float(np.mean(back_t[ep_fks])) if len(ep_fks) else 0.0

        th_ep = th_sh_a[ep_fks] if len(ep_fks) else np.zeros(1, dtype=np.float32)
        el_ep = th_el_a[ep_fks] if len(ep_fks) else np.zeros(1, dtype=np.float32)
        nu_ep = nup_a[ep_fks] if len(ep_fks) else np.zeros(1, dtype=np.float32)

        th_med = float(np.median(th_ep))
        th_q85 = float(np.percentile(th_ep, 85))
        th_rel_q85 = float(np.clip(th_q85 / match_p95_sh, -0.5, 1.4))
        el_rel_q85 = float(np.clip(float(np.percentile(el_ep, 85)) / match_p95_el, -0.5, 1.4))
        nu_q85 = float(np.percentile(nu_ep, 85))
        vert_hold_sec = float(np.sum((th_ep / match_p95_sh >= 0.62) & (el_ep / match_p95_el >= 0.62))) / max(1.0, fps)
        horiz_adv_frac = float(np.mean((th_ep >= -0.12) & (th_ep <= 0.38)))

        chop_fks = np.where((t_6 >= ep.t0) & (t_6 <= ep.t1 + 0.55))[0]
        chop_down_vel = float(np.min(np.diff(th_sh_a[chop_fks]) * fps)) if len(chop_fks) >= 2 else 0.0

        # Gather chronological 15fps dr_* + 6fps r_* Hand Student v3 observations
        obs_t: list[float] = []
        obs_ps: list[np.ndarray] = []
        obs_pv: list[np.ndarray] = []
        obs_ph: list[np.ndarray] = []
        obs_emb: list[np.ndarray] = []
        obs_exts: list[np.ndarray] = []
        obs_att: list[float] = []
        flat5_vals: list[float] = []

        r_mask = np.where(r_ok & (r_arm == arm_i) & (t_6[r_frame] >= ep.t0 - 0.18) & (t_6[r_frame] <= ep.t1 + 0.18))[0]
        for ri in r_mask:
            if not np.all(np.isfinite(r_ps[ri])):
                continue
            obs_t.append(float(t_6[int(r_frame[ri])]))
            obs_ps.append(r_ps[ri].astype(np.float32))
            obs_pv.append(r_pv[ri].astype(np.float32))
            ph_v = r_phand[ri] if np.all(np.isfinite(r_phand[ri])) else np.array([0.5, 0.5, 0.0], dtype=np.float32)
            obs_ph.append(ph_v.astype(np.float32))
            obs_emb.append(r_emb[ri].astype(np.float32))
            obs_att.append(float(r_attn[ri]))
            if r_mp_ok[ri] and np.all(np.isfinite(r_mp_lms[ri])):
                ex, fl5, _spn = rv14a._mp_palm_features(r_mp_lms[ri])
                obs_exts.append(ex)
                flat5_vals.append(fl5)
            else:
                obs_exts.append(np.zeros(5, dtype=np.float32))

        dr_mask = np.where(dr_ok & (dr_arm == arm_i) & (dr_t >= ep.t0 - 0.18) & (dr_t <= ep.t1 + 0.18))[0]
        for di in dr_mask:
            if not np.all(np.isfinite(dr_ps[di])):
                continue
            obs_t.append(float(dr_t[di]))
            obs_ps.append(dr_ps[di].astype(np.float32))
            obs_pv.append(dr_pv[di].astype(np.float32))
            ph_v = dr_phand[di] if np.all(np.isfinite(dr_phand[di])) else np.array([0.5, 0.5, 0.0], dtype=np.float32)
            obs_ph.append(ph_v.astype(np.float32))
            obs_emb.append(dr_emb[di].astype(np.float32))
            obs_att.append(float(dr_attn[di]))
            if di < len(dr_lms) and np.all(np.isfinite(dr_lms[di])):
                ex, fl5, _spn = rv14a._mp_palm_features(dr_lms[di])
                obs_exts.append(ex)
                flat5_vals.append(fl5)
            else:
                obs_exts.append(np.zeros(5, dtype=np.float32))

        if obs_t:
            ord_o = np.argsort(obs_t, kind="mergesort")
            dts = np.asarray([obs_t[i] for i in ord_o], dtype=np.float64)
            dps = np.stack([obs_ps[i] for i in ord_o], axis=0)
            dpv = np.stack([obs_pv[i] for i in ord_o], axis=0)
            dph = np.stack([obs_ph[i] for i in ord_o], axis=0)
            demb = np.stack([obs_emb[i] for i in ord_o], axis=0)
            dexts = np.stack([obs_exts[i] for i in ord_o], axis=0)
            datt = np.asarray([obs_att[i] for i in ord_o], dtype=np.float32)
            # Softmax attention weights for episode-level armband polarity
            w_att = np.exp(np.clip(datt - np.max(datt), -10.0, 0.0))
            w_att /= max(1e-6, float(np.sum(w_att)))
            ep_ph = (w_att[:, None] * dph).sum(axis=0)
            p_armband = float(ep_ph[0])
            p_both = float(ep_ph[2])
            dr15_adv_oth = float(np.mean(dps[:, 1] + dps[:, 3]))
            dr15_p_pts_max = float(np.max(dps[:, 0]))
            attn_max = float(np.max(datt))
        else:
            dts = np.zeros(0, dtype=np.float64)
            dps = np.zeros((0, 5), dtype=np.float32)
            dpv = np.zeros((0, 3), dtype=np.float32)
            dph = np.zeros((0, 3), dtype=np.float32)
            demb = np.zeros((0, 768), dtype=np.float32)
            dexts = np.zeros((0, 5), dtype=np.float32)
            p_armband, p_both = 0.5, 0.0
            dr15_adv_oth, dr15_p_pts_max, attn_max = 0.0, float(ep.p_pts_top3), 0.0

        ep_armband_agree = 1.0 - abs(p_armband - dom_ab)
        flat5_frac = float(np.mean(flat5_vals)) if flat5_vals else 0.0

        pre_m = (t_6 >= ep.t0 - 3.0) & (t_6 <= ep.t0 - 0.2)
        pst_m = (t_6 >= ep.t0 + 0.3) & (t_6 <= ep.t1 + 2.5)
        vel_pre = float(np.mean(kin.pair_vel[pre_m])) if np.any(pre_m) else 0.05
        vel_pst = float(np.mean(kin.pair_vel[pst_m])) if np.any(pst_m) else 0.05
        combate_ratio = float(np.clip((vel_pst - vel_pre) / (vel_pre + 0.03), -1.5, 3.0))
        is_first_3p5s = 1.0 if ep.t0 <= (t_first_act + 3.5) else 0.0
        post_parou_m = (t_6 >= ep.t0) & (t_6 <= ep.t1 + 3.5)
        post_parou = float(np.max(sg.parou_cue[post_parou_m])) if (sg.parou_cue is not None and np.any(post_parou_m)) else 0.0
        is_term_stop = 1.0 if (n_f > 30 and ep.t1 >= (t_last_ground - 2.5) and (post_parou >= 0.35 or ep.t1 >= float(t_6[-1]) - 6.0)) else 0.0

        v3_tab = np.array([
            hij_f, sm_bg_f, beh_f, adj_f, float(np.clip(med_hr, 0.2, 2.0)), med_fy, med_pdx,
            med_dist_h, med_ydiff_h, near_f, det_f, far_f, back_f,
            th_med, th_q85, th_rel_q85, el_rel_q85, match_p95_sh, nu_q85,
            math.log1p(vert_hold_sec), chop_down_vel, horiz_adv_frac,
            flat5_frac, dr15_adv_oth, dr15_p_pts_max, attn_max,
            p_armband, p_both, ep_armband_agree, match_armband_sep,
            combate_ratio, 1.0 if (is_first_3p5s > 0.5 or is_term_stop > 0.5) else 0.0,
        ], dtype=np.float32)
        v3_tab = np.nan_to_num(v3_tab, nan=0.0, posinf=0.0, neginf=0.0)
        assert len(v3_tab) == V3_EXTRA_TAB_DIM
        v3_tabs.append(v3_tab)

        grid24 = np.concatenate([
            np.linspace(ep.t0 - 2.0, ep.t0 - 0.15, 8),
            np.linspace(ep.t0, max(ep.t0 + 0.05, ep.t1), 16),
        ])
        fk_g24 = np.clip(np.searchsorted(t_6, grid24), 0, max(0, n_f - 1))
        x_seq10 = np.zeros((V3_EXTRA_SEQ_CH, 24), dtype=np.float32)
        x_seq10[0] = th_sh_a[fk_g24]
        x_seq10[1] = np.clip(th_sh_a[fk_g24] / match_p95_sh, -0.5, 1.4)
        x_seq10[2] = th_el_a[fk_g24]
        x_seq10[3] = np.clip(nup_a[fk_g24], -1.0, 1.5)
        x_seq10[4] = 1.0 - hij[fk_g24]
        x_seq10[5] = near_ath[fk_g24]
        if len(dts) >= 2:
            pv_g = np.stack([np.interp(grid24, dts, dpv[:, c]) for c in range(3)], axis=1)
            dpv_norm = np.zeros(24, dtype=np.float32)
            dpv_norm[1:] = np.sum(np.abs(np.diff(pv_g, axis=0)), axis=1)
            x_seq10[6] = dpv_norm
            x_seq10[7] = np.interp(grid24, dts, dps[:, 1] + dps[:, 3]).astype(np.float32)
            x_seq10[8] = np.interp(grid24, dts, dph[:, 0]).astype(np.float32)
            x_seq10[9] = np.interp(grid24, dts, dph[:, 2]).astype(np.float32)
        v3_seqs.append(np.nan_to_num(x_seq10, nan=0.0, posinf=0.0, neginf=0.0))

        ep_meta_extras.append({
            "hij_f": hij_f,
            "near_f": near_f,
            "p_armband": p_armband,
            "p_both": p_both,
            "armband_agree": ep_armband_agree,
            "th_rel_q85": th_rel_q85,
        })

        sw_cand = rv14a._extract_switch_candidate_for_episode(
            ep, dts, dps, dpv, demb, dexts, t_6, th_sh_a / match_p95_sh, th_el_a / match_p95_el, nup_a, hij_f, ep.p4_feats
        )
        if sw_cand is not None:
            switch_by_ei[ei] = sw_cand

    for ei, ep in enumerate(vis_episodes):
        ep.core_feats = np.concatenate([ep.core_feats, v3_tabs[ei]]).astype(np.float32)
        ep.seq = np.concatenate([ep.seq, v3_seqs[ei]], axis=0).astype(np.float32)
    for oep in occ_episodes:
        oep.core_feats = np.concatenate([oep.core_feats, np.zeros(V3_EXTRA_TAB_DIM, dtype=np.float32)]).astype(np.float32)
        oep.seq = np.concatenate([oep.seq, np.zeros((V3_EXTRA_SEQ_CH, 24), dtype=np.float32)], axis=0).astype(np.float32)

    ga, gb = int(row["final_points_a"]), int(row["final_points_b"])
    gt_evs = [
        {
            "t": float(m["t_sec"]),
            "side": str(m["side"]),
            "value": int(m["value"]),
            "merged": bool(m.get("merged", False)) or int(m["value"]) >= 5,
        }
        for m in (row.get("scoring_moments") or [])
        if m.get("kind") == "points" and int(m.get("value", 0)) > 0
    ]
    gt_evs.sort(key=lambda x: float(x["t"]))

    slim_sg = StateGraphTrajectory(
        t=sg.t,
        lifecycle=sg.lifecycle,
        position=sg.position,
        top_ema=sg.top_ema,
        reversal_score=np.zeros(0, dtype=np.float32),
        stab_sec=sg.stab_sec,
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
    ref_vis_mask = (orig["ref_tid"] >= 0).astype(np.int8)
    slim_bf = BoutFeatures(
        arrays={"t": np.zeros(n_f, dtype=np.float32), "ref_tid": np.where(ref_vis_mask > 0, 1, -1).astype(np.int32)},
        meta={"fps": fps, "frame_hw": [fh, fw]},
    )

    ref_vis_pct = float(np.mean(ref_vis_mask)) * 100.0 if n_f else 0.0
    bout_hijack_frac = float(np.mean(hij[orig["ref_tid"] >= 0])) if np.any(orig["ref_tid"] >= 0) else 0.0
    bout_near_ath_frac = float(np.mean(near_ath[orig["ref_tid"] >= 0])) if np.any(orig["ref_tid"] >= 0) else 0.0

    # Pre-warm StateGraph reset cache for fast decoding
    all_e = sorted([*vis_episodes, *occ_episodes], key=lambda e: e.t0)
    for i in range(len(all_e)):
        for j in range(i + 1, len(all_e)):
            slim_sg.reset_evidence_between(all_e[i].t0, all_e[j].t0)
            slim_sg.reset_evidence_between(float(all_e[i].t_award or all_e[i].t0), float(all_e[j].t_award or all_e[j].t0))

    return {
        "match_id": mid,
        "row": row,
        "bf": slim_bf,
        "sg": slim_sg,
        "episodes": vis_episodes,
        "occ_episodes": occ_episodes,
        "ep_meta_extras": ep_meta_extras,
        "v3_switch_by_ei": switch_by_ei,
        "ref_vis_pct": round(ref_vis_pct, 2),
        "bout_hijack_frac": round(bout_hijack_frac, 4),
        "bout_near_ath_frac": round(bout_near_ath_frac, 4),
        "match_p95_sh": round(match_p95_sh, 4),
        "match_armband_sep": round(match_armband_sep, 4),
        "duration_sec": float(t_6[-1]) if n_f else 300.0,
        "y_det": [-1] * len(vis_episodes),
        "y_val": [-1] * len(vis_episodes),
        "fam": str(row["hud_template"]),
        "vid": str(row.get("video_id") or ""),
        "ga": ga,
        "gb": gb,
        "gt_evs": gt_evs,
        "train_hud_evs": gt_evs,
        "sample_weight": 1.0,
    }


def prepare_all_v3_bouts(rows: list[dict[str, Any]], *, workers: int = 8, force: bool = False) -> dict[str, dict[str, Any]]:
    if V3_PREP_PKL.is_file() and not force:
        bouts = pickle.loads(V3_PREP_PKL.read_bytes())
        if len(bouts) == len(rows):
            print(f"[prep_v3] loaded {len(bouts)} cached Hand Student v3 matches from {V3_PREP_PKL}", flush=True)
            return {b["match_id"]: b for b in bouts}

    t0 = time.perf_counter()
    src_idx = build_source_npz_index(rows)
    tasks: list[tuple[dict[str, Any], str, str]] = []
    for r in rows:
        mid = str(r["match_id"])
        ov_p = V3_OVERLAY_DIR / f"{mid}.npz"
        if not ov_p.is_file():
            raise FileNotFoundError(f"Missing Hand Student v3 overlay: {ov_p}")
        tasks.append((r, str(src_idx[mid]), str(ov_p)))

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        bouts = list(pool.map(_prep_v3_bout_worker, tasks, chunksize=4))

    V3_PREP_PKL.write_bytes(pickle.dumps(bouts))
    print(f"[prep_v3] prepared {len(bouts)} Hand Student v3 matches in {time.perf_counter()-t0:.1f}s", flush=True)
    return {b["match_id"]: b for b in bouts}


def _inter_episode_ctx(b: dict[str, Any]) -> np.ndarray:
    """Computes match-level sequential inter-episode context features [N_ep, INTER_EP_CTX_DIM]."""
    eps: list[CandidateRaiseEpisode] = b["episodes"]
    n = len(eps)
    if n == 0:
        return np.zeros((0, INTER_EP_CTX_DIM), dtype=np.float32)
    dur = max(10.0, float(b.get("duration_sec", 300.0)))
    extras = b.get("ep_meta_extras") or [{} for _ in range(n)]
    out = np.zeros((n, INTER_EP_CTX_DIM), dtype=np.float32)
    for i, ep in enumerate(eps):
        t_cur = float(ep.t_award or ep.t0)
        dt_prev = math.log1p(max(0.0, t_cur - float(eps[i - 1].t_award or eps[i - 1].t0))) if i > 0 else 4.0
        dt_next = math.log1p(max(0.0, float(eps[i + 1].t_award or eps[i + 1].t0) - t_cur)) if i + 1 < n else 4.0
        same_prev = 1.0 if (i > 0 and eps[i - 1].arm == ep.arm) else 0.0
        same_next = 1.0 if (i + 1 < n and eps[i + 1].arm == ep.arm) else 0.0
        arm_r = 1.0 if ep.arm == "right" else -1.0
        rel_pos = float(np.clip(t_cur / dur, 0.0, 1.0))
        ex = extras[i]
        out[i] = np.array([
            dt_prev,
            dt_next,
            same_prev,
            same_next,
            arm_r,
            rel_pos,
            float(ex.get("armband_agree", 0.5)),
            float(ex.get("th_rel_q85", 0.5)),
        ], dtype=np.float32)
    return out


class BiGRUTCNSequenceDecoder(nn.Module):
    """15 fps Dilated TCN per episode + Match-Wide 2-Layer Bidirectional GRU across all episodes in a match."""

    def __init__(
        self,
        tab_dim: int,
        val_dim: int,
        seq_ch: int,
        emb_dim: int = 8,
        p4_head_dim: int = 4,
        ctx_dim: int = INTER_EP_CTX_DIM,
        hidden_dim: int = 64,
        gru_hidden: int = 48,
        drop_p: float = 0.28,
        val_res_scale: float = 0.55,
    ) -> None:
        super().__init__()
        self.val_res_scale = val_res_scale
        self.conv1 = nn.Conv1d(seq_ch, 32, kernel_size=3, dilation=1, padding=1)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=3, dilation=2, padding=2)
        self.conv3 = nn.Conv1d(32, 24, kernel_size=3, dilation=4, padding=4)
        tcn_out = 72  # mean + max + half-contrast (24 * 3)

        in_dim = tab_dim + tcn_out + emb_dim + p4_head_dim + ctx_dim
        self.ep_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(drop_p),
        )
        self.bigru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=drop_p,
        )
        self.ctx_norm = nn.LayerNorm(hidden_dim + 2 * gru_hidden)
        self.ctx_drop = nn.Dropout(drop_p)
        self.fc_det = nn.Linear(hidden_dim + 2 * gru_hidden, 1)

        val_in = val_dim + emb_dim + p4_head_dim + 2 * gru_hidden
        self.fc_val = nn.Linear(val_in, 3)
        nn.init.zeros_(self.fc_val.weight)
        nn.init.zeros_(self.fc_val.bias)

    def forward(
        self,
        x_tab: torch.Tensor,
        x_seq: torch.Tensor,
        x_val: torch.Tensor,
        x_emb: torch.Tensor,
        x_p4: torch.Tensor,
        x_ctx: torch.Tensor,
        slices: list[tuple[int, int]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = F.silu(self.conv1(x_seq))
        h2 = F.silu(self.conv2(h1) + h1)
        h3 = F.silu(self.conv3(h2))
        h_act = h3[:, :, 8:]  # active 16 steps of 15fps trajectory
        tcn_feat = torch.cat(
            [
                h_act.mean(dim=2),
                h_act.amax(dim=2),
                h_act[:, :, 8:].mean(dim=2) - h_act[:, :, :8].mean(dim=2),
            ],
            dim=1,
        )
        z_in = torch.cat([x_tab, tcn_feat, x_emb, x_p4, x_ctx], dim=1)
        h_ep = self.ep_proj(z_in)  # [N_tot, H]

        # Run match-wide BiGRU cleanly over non-empty matches via pack_padded_sequence
        non_empty = [(bi, s0, s1) for bi, (s0, s1) in enumerate(slices) if s1 > s0]
        gru_flat = torch.zeros((h_ep.shape[0], 2 * self.bigru.hidden_size), device=h_ep.device, dtype=h_ep.dtype)
        if non_empty:
            lengths = [s1 - s0 for _, s0, s1 in non_empty]
            max_l = max(lengths)
            padded = torch.zeros((len(non_empty), max_l, h_ep.shape[1]), device=h_ep.device, dtype=h_ep.dtype)
            for idx_b, (_, s0, s1) in enumerate(non_empty):
                padded[idx_b, : s1 - s0] = h_ep[s0:s1]
            packed = nn.utils.rnn.pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
            out_packed, _ = self.bigru(packed)
            out_pad, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True, total_length=max_l)
            for idx_b, (_, s0, s1) in enumerate(non_empty):
                gru_flat[s0:s1] = out_pad[idx_b, : s1 - s0]

        h_comb = self.ctx_drop(self.ctx_norm(torch.cat([h_ep, gru_flat], dim=1)))
        det_logit = self.fc_det(h_comb).squeeze(-1)
        q = torch.sigmoid(det_logit)

        prior_logits = x_val[:, :3] * x_val[:, 6:7]
        v_in = torch.cat([x_val, x_emb, x_p4, gru_flat], dim=1)
        val_logits = prior_logits + self.val_res_scale * self.fc_val(v_in)
        v_probs = F.softmax(val_logits, dim=-1)
        p4 = torch.cat([(1.0 - q).unsqueeze(-1), q.unsqueeze(-1) * v_probs], dim=-1)
        return det_logit, val_logits, p4


def _build_dp_tensors(
    tr_bouts: list[dict[str, Any]],
    slices: list[tuple[int, int]],
    em_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    device: str,
) -> tuple[torch.Tensor, ...]:
    g4 = np.concatenate([em_map[b["match_id"]][0] for b in tr_bouts], axis=0)
    dw = np.concatenate([em_map[b["match_id"]][1] for b in tr_bouts], axis=0)
    w0 = np.array([em_map[b["match_id"]][3] for b in tr_bouts], dtype=np.float32)
    arm_slots: list[list[int]] = []
    for bi, b in enumerate(tr_bouts):
        s0, _ = slices[bi]
        rm = em_map[b["match_id"]][2]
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
    val_w = (1.0 - g4[:, 0]).astype(np.float32)
    return (
        torch.from_numpy((1.0 - g4[:, 0]).astype(np.float32)).to(device),
        torch.from_numpy(dw.astype(np.float32)).to(device),
        torch.from_numpy((g4[:, 1:4] / val_sum).astype(np.float32)).to(device),
        torch.from_numpy(val_w).to(device),
        torch.from_numpy(slot_np).to(device),
        torch.from_numpy(mask_np).to(device),
        torch.from_numpy(w0).to(device),
    )


def fit_and_predict_bigru_tcn(
    tr_bouts: list[dict[str, Any]],
    te_bouts: list[dict[str, Any]],
    *,
    fold_anchors: dict[tuple[str, str], list[tuple[float, float, str]]],
    device: str,
    dp_helper: FastTreeDPHelper,
    n_seeds: int = 3,
    epochs: int = 55,
    seed: int = 42,
) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    """Trains a multi-seed 15fps TCN + Match-Wide BiGRU ensemble strictly on tr_bouts and predicts on te_bouts."""
    def _extract_raw(bouts_list: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
        tabs_l, seqs_l, vals_l, ctxs_l = [], [], [], []
        sl: list[tuple[int, int]] = []
        cur = 0
        for b in bouts_list:
            eps = b["episodes"]
            s0 = cur
            for ep in eps:
                t_f, s_f, v_f = _featurize_episode(ep, use_p6=True, use_sg=True)
                tabs_l.append(t_f)
                seqs_l.append(s_f)
                vals_l.append(v_f)
            if eps:
                ctxs_l.append(_inter_episode_ctx(b))
            cur += len(eps)
            sl.append((s0, cur))
        if not tabs_l:
            return (
                np.zeros((0, 1), dtype=np.float32),
                np.zeros((0, 1, 24), dtype=np.float32),
                np.zeros((0, 21), dtype=np.float32),
                np.zeros((0, INTER_EP_CTX_DIM), dtype=np.float32),
                sl,
            )
        return (
            np.stack(tabs_l).astype(np.float32),
            np.stack(seqs_l).astype(np.float32),
            np.stack(vals_l).astype(np.float32),
            np.concatenate(ctxs_l, axis=0).astype(np.float32),
            sl,
        )

    x_tr_raw, s_tr_np, v_tr_np, c_tr_raw, tr_slices = _extract_raw(tr_bouts)
    tab_mu = x_tr_raw.mean(axis=0, keepdims=True)
    tab_sd = x_tr_raw.std(axis=0, keepdims=True) + 1e-5
    ctx_mu = c_tr_raw.mean(axis=0, keepdims=True)
    ctx_sd = c_tr_raw.std(axis=0, keepdims=True) + 1e-5

    x_tr_np = ((x_tr_raw - tab_mu) / tab_sd).astype(np.float32)
    c_tr_np = ((c_tr_raw - ctx_mu) / ctx_sd).astype(np.float32)

    init_p4 = {b["match_id"]: [visual_prior_p4(ep) for ep in b["episodes"]] for b in tr_bouts}
    em_map = compute_fold_em_targets(tr_bouts, init_p4, burst_anchors=fold_anchors, miss_prob=0.10)
    gamma4_np = np.concatenate([em_map[b["match_id"]][0] for b in tr_bouts], axis=0)

    embs_tr_np, emb_mean, emb_comp = compute_inner_oof_embs(tr_bouts, tr_slices, gamma4_np, emb_dim=8)
    p4h_tr_np, p4h_mu, p4h_sd, p4h_w = compute_inner_oof_p4_head(tr_bouts, tr_slices, gamma4_np)

    xt = torch.from_numpy(x_tr_np).to(device)
    st = torch.from_numpy(s_tr_np).to(device)
    vt = torch.from_numpy(v_tr_np).to(device)
    et = torch.from_numpy(embs_tr_np).to(device)
    pt = torch.from_numpy(p4h_tr_np).to(device)
    ct = torch.from_numpy(c_tr_np).to(device)

    gt_a = torch.tensor([int(b["ga"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_b = torch.tensor([int(b["gb"]) for b in tr_bouts], dtype=torch.long, device=device)
    gt_max = torch.tensor([float(max(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)
    gt_min = torch.tensor([float(min(b["ga"], b["gb"])) for b in tr_bouts], dtype=torch.float32, device=device)

    y_det_t, det_w_t, y_val_t, val_w_t, slot_t, mask_t, w0_t = _build_dp_tensors(tr_bouts, tr_slices, em_map, device)

    models: list[BiGRUTCNSequenceDecoder] = []
    tr_p4_members: list[np.ndarray] = []
    realign_ep = max(15, epochs // 2)

    for m_i in range(n_seeds):
        torch.manual_seed(seed + 41 * m_i)
        np.random.seed(seed + 41 * m_i)
        net = BiGRUTCNSequenceDecoder(
            tab_dim=x_tr_np.shape[1],
            val_dim=v_tr_np.shape[1],
            seq_ch=s_tr_np.shape[1],
            emb_dim=embs_tr_np.shape[1],
            p4_head_dim=p4h_tr_np.shape[1],
            ctx_dim=INTER_EP_CTX_DIM,
            hidden_dim=64 if m_i % 2 == 0 else 48,
            gru_hidden=48 if m_i % 2 == 0 else 36,
            drop_p=0.28,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2.4e-3, weight_decay=3.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

        cur_y_det, cur_det_w, cur_y_val, cur_val_w, cur_slot, cur_mask, cur_w0 = (
            y_det_t, det_w_t, y_val_t, val_w_t, slot_t, mask_t, w0_t
        )
        net.train()
        for ep_i in range(epochs):
            if ep_i == realign_ep:
                net.eval()
                with torch.no_grad():
                    _, _, p4_mid = net(xt, st, vt, et, pt, ct, tr_slices)
                    p4_mid_np = p4_mid.detach().cpu().numpy()
                mid_map = {
                    b["match_id"]: [p4_mid_np[k] for k in range(tr_slices[bi][0], tr_slices[bi][1])]
                    for bi, b in enumerate(tr_bouts)
                }
                em_mid = compute_fold_em_targets(tr_bouts, mid_map, burst_anchors=fold_anchors, miss_prob=0.10)
                cur_y_det, cur_det_w, cur_y_val, cur_val_w, cur_slot, cur_mask, cur_w0 = _build_dp_tensors(
                    tr_bouts, tr_slices, em_mid, device
                )
                net.train()

            opt.zero_grad(set_to_none=True)
            det_logit, val_logits, p4_pred = net(xt, st, vt, et, pt, ct, tr_slices)
            bce = F.binary_cross_entropy_with_logits(det_logit, cur_y_det, reduction="none")
            loss_det = (bce * cur_det_w).sum() / torch.clamp(cur_det_w.sum(), min=1.0)
            log_vp = F.log_softmax(val_logits, dim=-1)
            ce_val = -(cur_y_val * log_vp).sum(dim=-1)
            loss_val = (ce_val * cur_val_w).sum() / torch.clamp(cur_val_w.sum(), min=1.0)
            exp_l1, dp_nll = dp_helper.forward_loss(
                p4_pred, cur_slot, cur_mask, gt_a, gt_b, gt_max, gt_min, cur_w0, under_weight=1.15
            )
            loss = loss_det + 0.85 * loss_val + 0.22 * exp_l1 + 0.16 * dp_nll
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5)
            opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            _, _, p4_m = net(xt, st, vt, et, pt, ct, tr_slices)
            tr_p4_members.append(p4_m.detach().cpu().numpy())
        models.append(net)

    # Calibrate logit alpha, beta, q_floor strictly on tr_bouts
    tr_p4_avg = np.mean(tr_p4_members, axis=0)
    tr_raw_map = {
        b["match_id"]: [tr_p4_avg[k] for k in range(tr_slices[bi][0], tr_slices[bi][1])]
        for bi, b in enumerate(tr_bouts)
    }
    alpha, beta, q_floor, _g7, ev_thr = calibrate_on_train_bouts(
        tr_bouts, tr_raw_map, decoder="joint_bayes", use_sg_potentials=True, q_floor=0.08, search_fine_grid=True
    )

    # Predict on te_bouts
    x_te_raw, s_te_np, v_te_np, c_te_raw, te_slices = _extract_raw(te_bouts)
    out_p4: dict[str, list[np.ndarray]] = {}
    if len(x_te_raw) == 0:
        for b in te_bouts:
            out_p4[b["match_id"]] = []
        return out_p4, {"alpha": alpha, "beta": beta, "q_floor": q_floor, "event_thr": ev_thr}

    x_te_np = ((x_te_raw - tab_mu) / tab_sd).astype(np.float32)
    c_te_np = ((c_te_raw - ctx_mu) / ctx_sd).astype(np.float32)
    te_eps = [ep for b in te_bouts for ep in b["episodes"]]
    embs_te_np = np.stack(
        [((ep.emb[None, :] - emb_mean) @ emb_comp)[0] if ep.has_tile else np.zeros(8, dtype=np.float32) for ep in te_eps]
    ).astype(np.float32)
    p4_te_raw = np.concatenate(
        [build_bout_p4_head_inputs(b["episodes"]) for b in te_bouts if b["episodes"]], axis=0
    ).astype(np.float32)
    p4h_te_np = (((p4_te_raw - p4h_mu) / p4h_sd) @ p4h_w).astype(np.float32)

    xt_e = torch.from_numpy(x_te_np).to(device)
    st_e = torch.from_numpy(s_te_np).to(device)
    vt_e = torch.from_numpy(v_te_np).to(device)
    et_e = torch.from_numpy(embs_te_np).to(device)
    pt_e = torch.from_numpy(p4h_te_np).to(device)
    ct_e = torch.from_numpy(c_te_np).to(device)

    with torch.no_grad():
        preds_m = [m(xt_e, st_e, vt_e, et_e, pt_e, ct_e, te_slices)[2].detach().cpu().numpy() for m in models]
    p4_te_avg = np.mean(preds_m, axis=0)

    for bi, b in enumerate(te_bouts):
        s0, s1 = te_slices[bi]
        raw_list = [p4_te_avg[k] for k in range(s0, s1)]
        out_p4[b["match_id"]] = apply_logit_calibration(raw_list, alpha, beta, q_floor=q_floor)

    return out_p4, {"alpha": round(alpha, 4), "beta": round(beta, 4), "q_floor": round(q_floor, 4), "event_thr": round(ev_thr, 4)}


def decode_bout_pure_cv(
    b: dict[str, Any],
    p4_vis: list[np.ndarray],
    p4_occ: list[np.ndarray],
    *,
    event_thr: float = 0.44,
    hijack_penalty: float = 0.0,
) -> dict[str, Any]:
    """Uniform joint_bayes IBJJF decoding for one match."""
    vis_eps = b["episodes"]
    occ_eps = b["occ_episodes"]
    exp_eps: list[CandidateRaiseEpisode] = []
    exp_p4: list[np.ndarray] = []
    extras_m = b.get("ep_meta_extras") or [{} for _ in vis_eps]

    for ei, ep in enumerate(vis_eps):
        p4 = np.asarray(p4_vis[ei], dtype=np.float64).copy()
        hij_f = float(extras_m[ei].get("hij_f", 0.0))
        if hijack_penalty > 0.0 and hij_f >= 0.70 and (1.0 - p4[0]) > 0.0:
            mult = max(0.10, 1.0 - hijack_penalty * hij_f)
            p4[1:4] *= mult
            p4[0] = max(0.0, 1.0 - float(np.sum(p4[1:4])))
            p4 /= max(1e-9, float(np.sum(p4)))
        exp_eps.append(ep)
        exp_p4.append(p4.astype(np.float32))
    for oi, oep in enumerate(occ_eps):
        exp_eps.append(oep)
        exp_p4.append(np.asarray(p4_occ[oi], dtype=np.float32))

    cfg = TemporalDecoderSettings(
        decoder="joint_bayes",
        use_state_graph_potentials=True,
        use_cross_arm_potentials=True,
        use_pillar7_guard=False,
        include_occluded_transitions=bool(occ_eps),
    )
    tally, extras = build_tally_from_episode_posteriors(
        b["bf"], exp_eps, exp_p4, b["sg"], cfg, default_event_threshold=event_thr
    )
    pt_trs = [
        {
            "t_sec": float(tr["t_sec"]),
            "pts": int(tr["pts"]),
            "arm": str(tr.get("arm") or "right"),
            "confidence": float(tr.get("confidence", 0.5)),
        }
        for tr in (tally.state_transitions or [])
        if int(tr.get("pts", 0)) > 0
    ]
    pa, pb = int(tally.pts_right), int(tally.pts_left)
    eb = err_best(pa, pb, int(b["ga"]), int(b["gb"]))
    return {
        "match_id": b["match_id"],
        "video_id": b["vid"],
        "gt_pts": [int(b["ga"]), int(b["gb"])],
        "pred_pts": [pa, pb],
        "err_best": eb,
        "mu_r": float(extras["posterior_mean_right"]),
        "mu_l": float(extras["posterior_mean_left"]),
        "pz_r": float(extras["p_zero_right"]),
        "pz_l": float(extras["p_zero_left"]),
        "events": pt_trs,
        "ref_vis_pct": float(b["ref_vis_pct"]),
        "bout_hijack_frac": float(b["bout_hijack_frac"]),
    }


def load_cached_uniform_zoom(valid_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Loads single uniform cached whole-match adaptive ref-zoom (v12a > v10a > v9c > wmrz2, ZERO legacy caches)."""
    out: dict[str, dict[str, Any]] = {}
    for src_name, src_dir in ADAPTIVE_ZOOM_SOURCES:
        if not src_dir.is_dir():
            continue
        for fp in src_dir.glob("*.json"):
            d = json.loads(fp.read_text(encoding="utf-8"))
            mid = str(d.get("match_id") or fp.stem)
            if mid not in valid_ids:
                continue
            if d.get("points_a") is None or d.get("points_b") is None:
                continue
            evs = [
                {
                    "t_sec": float(e.get("timestamp_sec", 0.0)),
                    "pts": int(e.get("points", 0)),
                    "athlete": str(e.get("athlete", "A")),
                    "conf": float(e.get("confidence", 0.8)),
                    "ref_confirmed": bool(e.get("referee_confirmed", True)),
                }
                for e in (d.get("events") or [])
                if int(e.get("points", 0)) in (2, 3, 4)
            ]
            out[mid] = {
                "source": src_name,
                "pts_a": int(d["points_a"]),
                "pts_b": int(d["points_b"]),
                "events": evs,
            }
    return out


def snap_ibjjf(val: float, zero_thr: float = 1.05) -> int:
    if val < zero_thr:
        return 0
    return max(2, round(val))


def uniform_hybrid_predict_one(
    cv_pred: dict[str, Any],
    zoom_rec: dict[str, Any] | None,
    *,
    w_cv_clean: float,
    min_disagree: float,
    max_hijack: float,
    zero_rescue_conf: float,
) -> tuple[int, int]:
    """Low-DOF uniform production fusion between 1-Model Adaptive Zoom and Pure-CV v3 (ZERO legacy caches/overrides).

    1. If adaptive zoom is absent, falls back uniformly to Pure-CV v3.
    2. If adaptive zoom reports 0-0 while Pure-CV v3 detects a strong foreground scoring event (conf >= zero_rescue_conf,
       hijack <= max_hijack), blends toward Pure-CV v3 posterior mean (rescue).
    3. Otherwise, aligns sides by minimum pairwise difference and performs a clean confidence-weighted posterior blend
       whenever disagreement >= min_disagree and foreground tracking is clean (hijack <= max_hijack).
    """
    c_r, c_l = int(cv_pred["pred_pts"][0]), int(cv_pred["pred_pts"][1])
    mu_r, mu_l = float(cv_pred["mu_r"]), float(cv_pred["mu_l"])
    hij = float(cv_pred.get("bout_hijack_frac", 0.0))

    if zoom_rec is None:
        return c_r, c_l

    za, zb = int(zoom_rec["pts_a"]), int(zoom_rec["pts_b"])

    # Side-align (c_r, c_l) / (mu_r, mu_l) to (za, zb)
    d_direct = abs(za - mu_r) + abs(zb - mu_l)
    d_swap = abs(za - mu_l) + abs(zb - mu_r)
    if d_swap < d_direct:
        mu_a, mu_b = mu_l, mu_r
        c_a, c_b = c_l, c_r
    else:
        mu_a, mu_b = mu_r, mu_l
        c_a, c_b = c_r, c_l

    max_cv_ev_conf = max((float(e["confidence"]) for e in cv_pred.get("events") or []), default=0.0)
    if za == 0 and zb == 0 and (c_a + c_b) > 0 and hij <= max_hijack and max_cv_ev_conf >= zero_rescue_conf:
        return c_a, c_b

    if w_cv_clean <= 0.0 or hij > max_hijack:
        return za, zb

    disagree = abs(za - mu_a) + abs(zb - mu_b)
    if disagree < min_disagree:
        return za, zb

    # Blend continuous expectation and snap cleanly to legal IBJJF scores {0, 2, 3, 4, ...}
    pa = snap_ibjjf((1.0 - w_cv_clean) * za + w_cv_clean * mu_a)
    pb = snap_ibjjf((1.0 - w_cv_clean) * zb + w_cv_clean * mu_b)
    return pa, pb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-prep", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tcn-epochs", type=int, default=45)
    ap.add_argument("--tcn-ens-k", type=int, default=3)
    ap.add_argument("--bigru-epochs", type=int, default=55)
    ap.add_argument("--bigru-seeds", type=int, default=3)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[step5_6] device={device}", flush=True)

    tr_rows, dv_rows, tr_streams, dv_streams = load_strict_split_rows()
    tr_ids = {str(r["match_id"]) for r in tr_rows}
    dv_ids = {str(r["match_id"]) for r in dv_rows}
    all_rows = tr_rows + dv_rows

    bouts_by_mid = prepare_all_v3_bouts(all_rows, workers=args.workers, force=args.force_prep)
    tr_bouts = [bouts_by_mid[str(r["match_id"])] for r in tr_rows]
    dv_bouts = [bouts_by_mid[str(r["match_id"])] for r in dv_rows]

    anchors_all = load_train322_only_burst_anchors(tr_ids, dv_ids, dv_streams)
    print(f"[step5_6] Train-322={len(tr_bouts)} ({len(tr_streams)} streams), Dev-Val-87={len(dv_bouts)} ({len(dv_streams)} streams), anchors={len(anchors_all)}", flush=True)

    dp_helper = FastTreeDPHelper(device)
    ref_map_train322 = load_refined_train_events(tr_ids)

    # =========================================================================
    # STEP 5: STRICT 39-FOLD STREAM-DISJOINT LOVO INSIDE TRAIN-322 ONLY
    # =========================================================================
    sorted_tr_streams = sorted(tr_streams)
    assert len(sorted_tr_streams) == 39

    tcn_oof_p4_vis: dict[str, list[np.ndarray]] = {}
    tcn_oof_p4_occ: dict[str, list[np.ndarray]] = {}
    tcn_oof_thr: dict[str, float] = {}
    bigru_oof_p4_vis: dict[str, list[np.ndarray]] = {}
    bigru_oof_thr: dict[str, float] = {}

    t_lovo = time.perf_counter()
    print("[step5] Running 39-fold stream-disjoint LOVO strictly inside Train-322 (TCN + BiGRU)...", flush=True)
    for fi, held_vid in enumerate(sorted_tr_streams):
        f_tr = [b for b in tr_bouts if b["vid"] != held_vid]
        f_te = [b for b in tr_bouts if b["vid"] == held_vid]
        f_tr_mids = {b["match_id"] for b in f_tr}
        assert held_vid not in {b["vid"] for b in f_tr}

        for b in f_tr:
            mid_b = b["match_id"]
            b["train_hud_evs"] = (
                ref_map_train322[mid_b]
                if (mid_b in ref_map_train322 and sum(x["value"] for x in ref_map_train322[mid_b]) == b["ga"] + b["gb"])
                else b["gt_evs"]
            )
        for b in f_te:
            b["train_hud_evs"] = b["gt_evs"]

        fold_anc = rv17cv.build_strict_fold_burst_anchors(anchors_all, f_tr_mids, {held_vid} | dv_streams)

        # Model A: 15fps TCN + Match-Wide BiGRU
        gru_p4, gru_meta = fit_and_predict_bigru_tcn(
            f_tr,
            f_te,
            fold_anchors=fold_anc,
            device=device,
            dp_helper=dp_helper,
            n_seeds=args.bigru_seeds,
            epochs=args.bigru_epochs,
            seed=100 + fi,
        )
        for b in f_te:
            bigru_oof_p4_vis[b["match_id"]] = gru_p4[b["match_id"]]
            bigru_oof_thr[b["match_id"]] = float(gru_meta["event_thr"])

        # Model B: Upgraded TemporalEpisodeNet v3 (TCN + Pillar 4 + sup8 + v3 features)
        clf_tcn = fit_single_model(
            f_tr,
            device=device,
            dp_helper=dp_helper,
            fold_burst_anchors=fold_anc,
            use_p6=True,
            use_sg=True,
            use_p4=True,
            use_p4_occluded=True,
            use_p7=False,
            use_tcn=True,
            emb_mode="sup8",
            use_em_align=True,
            use_bout_loss=True,
            ensemble_k=args.tcn_ens_k,
            ensemble_avg_mode="postcal_median",
            use_oof_cal=True,
            decoder_for_cal="joint_bayes",
            epochs=args.tcn_epochs,
            seed=42,
            diverse_ens_specs=True,
            under_count_weight=1.15,
            dp_l1_weight=0.18,
            em_miss_prob=0.10,
            expanded_cal_grid=True,
        )
        ev_thr = float(clf_tcn.meta.get("event_threshold", 0.44))
        for b in f_te:
            p4_all = clf_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
            nv = len(b["episodes"])
            tcn_oof_p4_vis[b["match_id"]] = p4_all[:nv]
            tcn_oof_p4_occ[b["match_id"]] = p4_all[nv:]
            tcn_oof_thr[b["match_id"]] = ev_thr

        if (fi + 1) % 5 == 0 or fi + 1 == len(sorted_tr_streams):
            print(f"[step5] 39-fold Train-322 LOVO progress: {fi+1}/39 ({time.perf_counter()-t_lovo:.1f}s)", flush=True)

    # Evaluate Pure-CV v3 candidates STRICTLY on Train-322 39-fold LOVO and pick winner BEFORE touching Dev-Val-87!
    def _eval_blend_on_bouts(
        bouts_l: list[dict[str, Any]],
        p4_tcn_v: dict[str, list[np.ndarray]],
        p4_tcn_o: dict[str, list[np.ndarray]],
        p4_gru_v: dict[str, list[np.ndarray]],
        thr_map: dict[str, float],
        *,
        w_gru: float,
        hij_pen: float,
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for b in bouts_l:
            mid = b["match_id"]
            tv = p4_tcn_v[mid]
            gv = p4_gru_v[mid]
            blended_v: list[np.ndarray] = []
            for k in range(len(tv)):
                p = (1.0 - w_gru) * np.asarray(tv[k], dtype=np.float64) + w_gru * np.asarray(gv[k], dtype=np.float64)
                p /= max(1e-9, float(np.sum(p)))
                blended_v.append(p.astype(np.float32))
            out[mid] = decode_bout_pure_cv(
                b,
                blended_v,
                p4_tcn_o[mid],
                event_thr=thr_map[mid],
                hijack_penalty=hij_pen,
            )
        return out

    tcn_only_tr = _eval_blend_on_bouts(tr_bouts, tcn_oof_p4_vis, tcn_oof_p4_occ, bigru_oof_p4_vis, tcn_oof_thr, w_gru=0.0, hij_pen=0.0)
    bigru_only_tr = _eval_blend_on_bouts(tr_bouts, tcn_oof_p4_vis, tcn_oof_p4_occ, bigru_oof_p4_vis, bigru_oof_thr, w_gru=1.0, hij_pen=0.0)
    print(
        f"[Train-322 39-Fold LOVO] TCN v3 only: {np.mean([r['err_best'] for r in tcn_only_tr.values()]):.4f} | "
        f"BiGRU-TCN v3 only: {np.mean([r['err_best'] for r in bigru_only_tr.values()]):.4f}",
        flush=True,
    )

    best_cv_cfg = (0.5, 0.0)
    best_cv_mae = float("inf")
    cv_grid_report: list[dict[str, Any]] = []
    for w_gru in (0.0, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0):
        for h_pen in (0.0, 0.50, 0.75):
            preds_c = _eval_blend_on_bouts(
                tr_bouts,
                tcn_oof_p4_vis,
                tcn_oof_p4_occ,
                bigru_oof_p4_vis,
                tcn_oof_thr if w_gru < 0.5 else bigru_oof_thr,
                w_gru=w_gru,
                hij_pen=h_pen,
            )
            mae_c = float(np.mean([r["err_best"] for r in preds_c.values()]))
            cv_grid_report.append({"w_gru": w_gru, "hij_pen": h_pen, "train322_lovo_mae": round(mae_c, 4)})
            if mae_c < best_cv_mae - 1e-6:
                best_cv_mae = mae_c
                best_cv_cfg = (w_gru, h_pen)

    best_w_gru, best_hij_pen = best_cv_cfg
    pure_cv_v3_tr = _eval_blend_on_bouts(
        tr_bouts,
        tcn_oof_p4_vis,
        tcn_oof_p4_occ,
        bigru_oof_p4_vis,
        tcn_oof_thr if best_w_gru < 0.5 else bigru_oof_thr,
        w_gru=best_w_gru,
        hij_pen=best_hij_pen,
    )
    print(
        f"[Train-322 FROZEN Pure-CV v3 Winner] w_gru={best_w_gru}, hij_pen={best_hij_pen} -> "
        f"Train-322 39-Fold LOVO MAE={best_cv_mae:.4f}",
        flush=True,
    )

    # =========================================================================
    # STEP 5B: FIT UNIFORM HYBRID FUSION STRICTLY VIA 39-FOLD LOVO ON TRAIN-322
    # =========================================================================
    zoom_map = load_cached_uniform_zoom(tr_ids | dv_ids)

    # Nested 39-fold stream-disjoint LOVO inside Train-322 for uniform hybrid parameters
    hyb_grid: list[tuple[float, float, float, float]] = [
        (w_c, md, mh, zrc)
        for w_c in (0.0, 0.15, 0.25, 0.35, 0.45)
        for md in (1.5, 2.5, 4.0)
        for mh in (0.35, 0.55)
        for zrc in (0.65, 0.78, 0.90, 1.01)
    ]

    def _eval_hyb_cfg(bouts_sub: list[dict[str, Any]], cv_map: dict[str, dict[str, Any]], cfg: tuple[float, float, float, float]) -> float:
        w_c, md, mh, zrc = cfg
        errs_l = []
        for b in bouts_sub:
            mid = b["match_id"]
            pa, pb = uniform_hybrid_predict_one(
                cv_map[mid], zoom_map.get(mid), w_cv_clean=w_c, min_disagree=md, max_hijack=mh, zero_rescue_conf=zrc
            )
            errs_l.append(err_best(pa, pb, b["ga"], b["gb"]))
        return float(np.mean(errs_l))

    hyb_tr_oof_preds: dict[str, dict[str, Any]] = {}
    chosen_cfgs: list[tuple[float, float, float, float]] = []
    for held_vid in sorted_tr_streams:
        in_tr = [b for b in tr_bouts if b["vid"] != held_vid]
        in_te = [b for b in tr_bouts if b["vid"] == held_vid]
        best_c = min(hyb_grid, key=lambda c: _eval_hyb_cfg(in_tr, pure_cv_v3_tr, c))
        chosen_cfgs.append(best_c)
        for b in in_te:
            mid = b["match_id"]
            pa, pb = uniform_hybrid_predict_one(
                pure_cv_v3_tr[mid],
                zoom_map.get(mid),
                w_cv_clean=best_c[0],
                min_disagree=best_c[1],
                max_hijack=best_c[2],
                zero_rescue_conf=best_c[3],
            )
            hyb_tr_oof_preds[mid] = {
                "match_id": mid,
                "gt_pts": [b["ga"], b["gb"]],
                "pred_pts": [pa, pb],
                "err_best": err_best(pa, pb, b["ga"], b["gb"]),
            }

    # Final frozen hybrid config selected strictly on all Train-322 OOF
    frozen_hyb_cfg = min(hyb_grid, key=lambda c: _eval_hyb_cfg(tr_bouts, pure_cv_v3_tr, c))
    print(
        f"[Train-322 39-Fold LOVO Uniform Hybrid v3] MAE={np.mean([r['err_best'] for r in hyb_tr_oof_preds.values()]):.4f} | "
        f"frozen_cfg(w_cv, min_dis, max_hij, z_conf)={frozen_hyb_cfg}",
        flush=True,
    )

    # =========================================================================
    # STEP 6: TRAIN FINAL FROZEN MODELS ON ALL 322 TRAIN MATCHES & RUN ONE COLD
    #         AGGREGATE EVALUATION ON UNTOUCHED DEV-VAL-87 (ZERO RE-TUNING!)
    # =========================================================================
    print("[step6] Training final frozen Pure-CV v3 models strictly on Train-322 (0 Dev-Val matches)...", flush=True)
    for b in tr_bouts:
        mid_b = b["match_id"]
        b["train_hud_evs"] = (
            ref_map_train322[mid_b]
            if (mid_b in ref_map_train322 and sum(x["value"] for x in ref_map_train322[mid_b]) == b["ga"] + b["gb"])
            else b["gt_evs"]
        )
    final_anchors = rv17cv.build_strict_fold_burst_anchors(anchors_all, tr_ids, dv_streams)

    # Assert zero Dev-Val contamination
    assert not ({b["match_id"] for b in tr_bouts} & dv_ids)
    assert not ({b["vid"] for b in tr_bouts} & dv_streams)
    assert all(mid not in dv_ids for (mid, _) in final_anchors)

    final_gru_dv_p4, final_gru_meta = fit_and_predict_bigru_tcn(
        tr_bouts,
        dv_bouts,
        fold_anchors=final_anchors,
        device=device,
        dp_helper=dp_helper,
        n_seeds=5,
        epochs=args.bigru_epochs,
        seed=2026,
    )
    final_tcn = fit_single_model(
        tr_bouts,
        device=device,
        dp_helper=dp_helper,
        fold_burst_anchors=final_anchors,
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
    final_tcn_dv_v: dict[str, list[np.ndarray]] = {}
    final_tcn_dv_o: dict[str, list[np.ndarray]] = {}
    for b in dv_bouts:
        p4_all = final_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
        nv = len(b["episodes"])
        final_tcn_dv_v[b["match_id"]] = p4_all[:nv]
        final_tcn_dv_o[b["match_id"]] = p4_all[nv:]

    dv_thr_map = {
        b["match_id"]: (final_tcn_thr if best_w_gru < 0.5 else float(final_gru_meta["event_thr"]))
        for b in dv_bouts
    }

    # ONE COLD PASS ON UNTOUCHED DEV-VAL-87 (AGGREGATE METRICS ONLY!)
    pure_cv_v3_dv = _eval_blend_on_bouts(
        dv_bouts,
        final_tcn_dv_v,
        final_tcn_dv_o,
        final_gru_dv_p4,
        dv_thr_map,
        w_gru=best_w_gru,
        hij_pen=best_hij_pen,
    )
    # Also compute ablation cold readouts for TCN-only and BiGRU-only (strictly aggregate)
    tcn_only_dv = _eval_blend_on_bouts(
        dv_bouts, final_tcn_dv_v, final_tcn_dv_o, final_gru_dv_p4, {b["match_id"]: final_tcn_thr for b in dv_bouts}, w_gru=0.0, hij_pen=0.0
    )
    bigru_only_dv = _eval_blend_on_bouts(
        dv_bouts, final_tcn_dv_v, final_tcn_dv_o, final_gru_dv_p4, {b["match_id"]: float(final_gru_meta["event_thr"]) for b in dv_bouts}, w_gru=1.0, hij_pen=0.0
    )

    hyb_dv_preds: dict[str, dict[str, Any]] = {}
    for b in dv_bouts:
        mid = b["match_id"]
        pa, pb = uniform_hybrid_predict_one(
            pure_cv_v3_dv[mid],
            zoom_map.get(mid),
            w_cv_clean=frozen_hyb_cfg[0],
            min_disagree=frozen_hyb_cfg[1],
            max_hijack=frozen_hyb_cfg[2],
            zero_rescue_conf=frozen_hyb_cfg[3],
        )
        hyb_dv_preds[mid] = {
            "match_id": mid,
            "gt_pts": [b["ga"], b["gb"]],
            "pred_pts": [pa, pb],
            "err_best": err_best(pa, pb, b["ga"], b["gb"]),
        }

    # Baseline anchors for paired 20,000-draw bootstrap comparisons
    comp = json.loads(COMPLETE_410_READOUT.read_text(encoding="utf-8"))
    cv7_map = {str(r["match_id"]): float(r["err_best"]) for r in comp["pure_cv_v7"]["per_match"]}
    hero7_map = {str(r["match_id"]): float(r["err_best"]) for r in comp["v7_hybrid_tier5_dual_var"]["per_match"]}

    tr_order = [b["match_id"] for b in tr_bouts]
    dv_order = [b["match_id"] for b in dv_bouts]

    def _zoom_err_with_cv3_fb(mid: str, cv_m: dict[str, dict[str, Any]]) -> float:
        z = zoom_map.get(mid)
        if z is not None:
            b = bouts_by_mid[mid]
            return err_best(z["pts_a"], z["pts_b"], b["ga"], b["gb"])
        return float(cv_m[mid]["err_best"])

    cv7_tr_e = [cv7_map[m] for m in tr_order]
    cv7_dv_e = [cv7_map[m] for m in dv_order]
    hero7_tr_e = [hero7_map[m] for m in tr_order]
    hero7_dv_e = [hero7_map[m] for m in dv_order]

    cv3_tr_e = [float(pure_cv_v3_tr[m]["err_best"]) for m in tr_order]
    cv3_dv_e = [float(pure_cv_v3_dv[m]["err_best"]) for m in dv_order]
    tcn3_tr_e = [float(tcn_only_tr[m]["err_best"]) for m in tr_order]
    tcn3_dv_e = [float(tcn_only_dv[m]["err_best"]) for m in dv_order]
    gru3_tr_e = [float(bigru_only_tr[m]["err_best"]) for m in tr_order]
    gru3_dv_e = [float(bigru_only_dv[m]["err_best"]) for m in dv_order]

    zoom_tr_e = [_zoom_err_with_cv3_fb(m, pure_cv_v3_tr) for m in tr_order]
    zoom_dv_e = [_zoom_err_with_cv3_fb(m, pure_cv_v3_dv) for m in dv_order]
    hyb3_tr_e = [float(hyb_tr_oof_preds[m]["err_best"]) for m in tr_order]
    hyb3_dv_e = [float(hyb_dv_preds[m]["err_best"]) for m in dv_order]

    def _pkg(tr_e: list[float], dv_e: list[float]) -> dict[str, Any]:
        return {
            "train_322": bootstrap_summary(tr_e),
            "dev_val_87": bootstrap_summary(dv_e),
            "generalization_gap": round(float(np.mean(dv_e) - np.mean(tr_e)), 4),
        }

    results = {
        "version": "uniform_v2_step2_results",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_train322_config": {
            "pure_cv_w_gru": best_w_gru,
            "pure_cv_hijack_penalty": best_hij_pen,
            "pure_cv_tcn_event_thr": round(final_tcn_thr, 4),
            "pure_cv_bigru_meta": final_gru_meta,
            "hybrid_w_cv_clean": frozen_hyb_cfg[0],
            "hybrid_min_disagree": frozen_hyb_cfg[1],
            "hybrid_max_hijack": frozen_hyb_cfg[2],
            "hybrid_zero_rescue_conf": frozen_hyb_cfg[3],
        },
        "train322_pure_cv_grid": cv_grid_report,
        "models": {
            "uniform_pure_cv_v7": _pkg(cv7_tr_e, cv7_dv_e),
            "uniform_pure_cv_v3_tcn_only": _pkg(tcn3_tr_e, tcn3_dv_e),
            "uniform_pure_cv_v3_bigru_only": _pkg(gru3_tr_e, gru3_dv_e),
            "uniform_pure_cv_v3": _pkg(cv3_tr_e, cv3_dv_e),
            "uniform_baseline_v7_hero_t5": _pkg(hero7_tr_e, hero7_dv_e),
            "uniform_1model_adaptive_zoom": _pkg(zoom_tr_e, zoom_dv_e),
            "uniform_hybrid_v3": _pkg(hyb3_tr_e, hyb3_dv_e),
        },
        "paired_bootstrap_20k": {
            "pure_cv_v3_vs_v7_train322": paired_bootstrap_delta(cv3_tr_e, cv7_tr_e),
            "pure_cv_v3_vs_v7_dev_val87": paired_bootstrap_delta(cv3_dv_e, cv7_dv_e),
            "hybrid_v3_vs_hero_t5_train322": paired_bootstrap_delta(hyb3_tr_e, hero7_tr_e),
            "hybrid_v3_vs_hero_t5_dev_val87": paired_bootstrap_delta(hyb3_dv_e, hero7_dv_e),
            "hybrid_v3_vs_adaptive_zoom_train322": paired_bootstrap_delta(hyb3_tr_e, zoom_tr_e),
            "hybrid_v3_vs_adaptive_zoom_dev_val87": paired_bootstrap_delta(hyb3_dv_e, zoom_dv_e),
        },
        "invariants": {
            "train_322_only_training": True,
            "zero_dev_val_in_training_or_tuning": True,
            "zero_dev_val_per_match_inspection": True,
            "heldout_103_locked_untouched": True,
            "zero_cal216_legacy_caches": True,
            "gemini_api_spend_usd": 0.0,
        },
    }

    out_json = UNIFORM_DIR / "step2_seq_and_hybrid_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Save Train-322 OOF per-match predictions ONLY (never dump per-match Dev-Val errors!)
    (UNIFORM_DIR / "train322_oof_predictions_v3.json").write_text(
        json.dumps({"pure_cv_v3": pure_cv_v3_tr, "hybrid_v3": hyb_tr_oof_preds}, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== AGGREGATE READOUT (Train-322 39-Fold LOVO vs Cold Untouched Dev-Val-87) ===", flush=True)
    for k, v in results["models"].items():
        tr, dv = v["train_322"], v["dev_val_87"]
        print(
            f"  {k:32s} | Train-322: {tr['mean_mae']:.4f} +/- {tr['se']:.4f} (Ex {tr['exact_pct']:.1f}%) "
            f"| Cold Dev-Val-87: {dv['mean_mae']:.4f} +/- {dv['se']:.4f} (Ex {dv['exact_pct']:.1f}%) | gap={v['generalization_gap']:+.4f}",
            flush=True,
        )
    print("\n=== PAIRED 20K BOOTSTRAP TESTS ===", flush=True)
    for k, v in results["paired_bootstrap_20k"].items():
        print(f"  {k:40s}: delta={v['delta_mae']:+.4f} +/- {v['delta_se']:.4f}, p_one={v['p_one_sided_improve']:.5f}, W/T/L={v['wins']}/{v['ties']}/{v['losses']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
