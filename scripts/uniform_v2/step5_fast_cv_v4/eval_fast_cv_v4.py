#!/usr/bin/env python3
"""Phase 5C-2 & 5D Final Evaluation:
Fast-CV v4 Tracking/Hijack Audit + 39-Fold Train-322 LOVO BiGRU-TCN + Cold Dev-Val-87 Eval ($0.00 API).

Hard Invariants:
  1. Uses ONLY split_manifest_v2.json (Train-322 = 39 streams, Dev-Val-87 = 11 unseen streams,
     Heldout-103 LOCKED & untouched).
  2. ALL training, standardization, EM alignment, calibration, and model selection are fit STRICTLY
     inside Train-322 via 39-fold stream-disjoint LOVO.
  3. ONE single cold aggregate evaluation on untouched Dev-Val-87 (ZERO per-match Dev-Val-87 printing,
     saving, or error inspection; 20,000-draw paired bootstrap vs Pure-CV v7 and Pure-CV v3 ONLY).
  4. Writes structured speed + accuracy results strictly to step5_fast_cv_v4/step5_results.json.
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

REPO_ROOT = Path(__file__).resolve().parents[5]
UNIFORM_DIR = REPO_ROOT / "data/runtime/score_cycles/uniform_v2"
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
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_v12a as rv12a
import run_v14a_cv_backbone as rv14a
import run_v17_cv_backbone as rv17cv
from build_step1_baselines import bootstrap_summary, paired_bootstrap_delta
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.temporal_match_decoder import (
    SoftIBJJFStateGraph,
    StateGraphTrajectory,
    attach_state_context_to_episodes,
    compute_pillar4_kinematics,
    compute_pillar7_coverage,
    extract_candidate_episodes,
)
from smoke_test_v13 import compute_fg_p85_ath_h
from smoke_test_v13_v2 import compute_fg_p85_ref_h
from train_seq_decoder_and_eval_v3 import (
    COMPLETE_410_READOUT,
    V3_EXTRA_SEQ_CH,
    V3_EXTRA_TAB_DIM,
    V3_PREP_PKL,
    decode_bout_pure_cv,
    fit_and_predict_bigru_tcn,
    load_strict_split_rows,
    load_train322_only_burst_anchors,
)
from train_temporal_decoder import FastTreeDPHelper, fit_single_model, load_refined_train_events

FX4_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx4_fast_cv_train322_dev87"
FX2_LOCAL_DIR = REPO_ROOT / "data/runtime/feature_cache/fx2-train-cal-410-15fps-scaleaug"
V4_PREP_PKL = STEP5_DIR / "v4_bouts_409_prep.pkl"


def _prep_v4_bout_worker(task: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
    """Prepares one Fast-CV v4 bout (exact same downstream features/interface as v3 for apples-to-apples eval)."""
    row, fx4_npz_str, fx2_npz_str = task
    mid = str(row["match_id"])
    bf4 = BoutFeatures.load(Path(fx4_npz_str))
    orig = {k: v.copy() for k, v in bf4.arrays.items()}

    # Compute fx2 reference tracking stats strictly for aggregate tracking/hijack comparison
    bf2 = BoutFeatures.load(Path(fx2_npz_str))
    arr2 = bf2.arrays
    fh2, fw2 = bf2.frame_hw
    fg2_a = compute_fg_p85_ath_h(arr2)
    fg2_r = compute_fg_p85_ref_h(arr2, fh2)
    sm2_cx, sm2_y1 = rv12a.precompute_smooth_fg_pair_track(fw2, fh2, arr2)
    h2 = rv17cv.compute_perspective_aware_hijack_flags(arr2, fw2, fh2, fg2_a, fg2_r, sm2_cx, sm2_y1)
    fx2_ref_m = arr2["ref_tid"] >= 0
    fx2_ref_vis = float(np.mean(fx2_ref_m)) * 100.0 if len(fx2_ref_m) else 0.0
    fx2_hij_frac = float(np.mean(h2["hijack"][fx2_ref_m])) if np.any(fx2_ref_m) else 0.0
    fx2_near_frac = float(np.mean(h2["near_ath"][fx2_ref_m])) if np.any(fx2_ref_m) else 0.0

    # Ensure float32/float16 dtypes match downstream expectations
    orig["r_pv"] = orig["r_pv"].astype(np.float32)
    orig["r_ps"] = orig["r_ps"].astype(np.float32)
    orig["r_emb"] = orig["r_emb"].astype(np.float16)
    orig["dr_pv"] = orig["dr_pv"].astype(np.float32)
    orig["dr_ps"] = orig["dr_ps"].astype(np.float32)
    orig["dr_emb"] = orig["dr_emb"].astype(np.float16)
    r_phand = orig.get("r_phand", np.full((len(orig["r_frame"]), 3), np.nan, dtype=np.float32)).astype(np.float32)
    dr_phand = orig.get("dr_phand", np.full((len(orig["dr_t"]), 3), np.nan, dtype=np.float32)).astype(np.float32)
    r_attn = orig.get("r_attn_logit", np.zeros(len(orig["r_frame"]), dtype=np.float32)).astype(np.float32)
    dr_attn = orig.get("dr_attn_logit", np.zeros(len(orig["dr_t"]), dtype=np.float32)).astype(np.float32)

    fh, fw = bf4.frame_hw
    fps = float(bf4.meta.get("fps", 6.0))
    t_6 = orig["t"]
    n_f = len(t_6)

    sg = SoftIBJJFStateGraph.run_on_arrays(orig, bf4.frame_hw, fps=fps)
    kin = compute_pillar4_kinematics(orig, bf4.frame_hw, fps=fps)
    cov = compute_pillar7_coverage(orig, bf4.frame_hw, fps=fps, p4_kin=kin)

    episodes, _ = extract_candidate_episodes(
        orig,
        bf4.frame_hw,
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

    # 1. Perspective-aware referee-to-athlete proximity audit on Fast-CV v4 detections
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

    # 3. Match-level Armband Polarity profile
    r_frame = orig["r_frame"]
    r_arm = orig["r_arm"]
    r_ok = orig["r_tile_ok"].astype(bool)
    r_ps = orig["r_ps"]
    r_pv = orig["r_pv"]
    r_emb = orig["r_emb"]

    dr_t = orig.get("dr_t", np.zeros(0, dtype=np.float64))
    dr_arm = orig.get("dr_arm", np.zeros(0, dtype=np.int8))
    dr_ok = orig.get("dr_tile_ok", np.zeros(0, dtype=bool)).astype(bool)
    dr_ps = orig.get("dr_ps", np.zeros((0, 5), dtype=np.float32))
    dr_pv = orig.get("dr_pv", np.zeros((0, 3), dtype=np.float32))
    dr_emb = orig.get("dr_emb", np.zeros((0, 768), dtype=np.float16))

    def _arm_dom(arm_i: int) -> float:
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

    dom_armband_r = _arm_dom(1)
    dom_armband_l = _arm_dom(0)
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

        obs_t: list[float] = []
        obs_ps: list[np.ndarray] = []
        obs_pv: list[np.ndarray] = []
        obs_ph: list[np.ndarray] = []
        obs_emb: list[np.ndarray] = []
        obs_exts: list[np.ndarray] = []
        obs_att: list[float] = []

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
            0.0, dr15_adv_oth, dr15_p_pts_max, attn_max,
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
        t=sg.t, lifecycle=sg.lifecycle, position=sg.position, top_ema=sg.top_ema,
        reversal_score=np.zeros(0, dtype=np.float32), stab_sec=sg.stab_sec,
        stalling_sec=np.zeros(0, dtype=np.float32), adv_right=sg.adv_right, adv_left=sg.adv_left,
        pen_right=sg.pen_right, pen_left=sg.pen_left, parou_count=sg.parou_count,
        non_point_events=sg.non_point_events, non_point_transitions=sg.non_point_transitions,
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
        "fx2_ref_vis_pct": round(fx2_ref_vis, 2),
        "fx2_hijack_frac": round(fx2_hij_frac, 4),
        "fx2_near_ath_frac": round(fx2_near_frac, 4),
        "fx4_timing": bf4.meta.get("timing", {}),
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


def prepare_all_v4_bouts(rows: list[dict[str, Any]], *, workers: int = 8, force: bool = False) -> dict[str, dict[str, Any]]:
    if V4_PREP_PKL.is_file() and not force:
        bouts = pickle.loads(V4_PREP_PKL.read_bytes())
        if len(bouts) == len(rows):
            print(f"[prep_v4] loaded {len(bouts)} cached Fast-CV v4 matches from {V4_PREP_PKL}", flush=True)
            return {b["match_id"]: b for b in bouts}

    t0 = time.perf_counter()
    tasks = []
    for r in rows:
        mid = str(r["match_id"])
        p4 = FX4_LOCAL_DIR / mid / "features.npz"
        p2 = FX2_LOCAL_DIR / mid / "features.npz"
        if not p4.is_file():
            raise FileNotFoundError(f"Missing Fast-CV v4 features: {p4}")
        tasks.append((r, str(p4), str(p2)))

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        bouts = list(pool.map(_prep_v4_bout_worker, tasks, chunksize=4))
    V4_PREP_PKL.write_bytes(pickle.dumps(bouts))
    print(f"[prep_v4] prepared {len(bouts)} Fast-CV v4 matches in {time.perf_counter() - t0:.1f}s", flush=True)
    return {b["match_id"]: b for b in bouts}


def _aggregate_tracking_audit(bouts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(bouts),
        "fx2_mean_hijack_pct": round(100.0 * float(np.mean([b["fx2_hijack_frac"] for b in bouts])), 2),
        "fx4_mean_hijack_pct": round(100.0 * float(np.mean([b["bout_hijack_frac"] for b in bouts])), 2),
        "hijack_rel_reduction_pct": round(
            100.0
            * (
                float(np.mean([b["fx2_hijack_frac"] for b in bouts]))
                - float(np.mean([b["bout_hijack_frac"] for b in bouts]))
            )
            / max(1e-6, float(np.mean([b["fx2_hijack_frac"] for b in bouts]))),
            1,
        ),
        "fx2_mean_ref_vis_pct": round(float(np.mean([b["fx2_ref_vis_pct"] for b in bouts])), 2),
        "fx4_mean_ref_vis_pct": round(float(np.mean([b["ref_vis_pct"] for b in bouts])), 2),
        "fx2_mean_near_ath_pct": round(100.0 * float(np.mean([b["fx2_near_ath_frac"] for b in bouts])), 2),
        "fx4_mean_near_ath_pct": round(100.0 * float(np.mean([b["bout_near_ath_frac"] for b in bouts])), 2),
    }


def _recompute_v3_cold_dv_errors_in_memory(
    tr_ids: set[str],
    dv_order: list[str],
    anchors_all: list[dict[str, Any]],
    dv_streams: set[str],
    ref_map_train322: dict[str, Any],
    dp_helper: FastTreeDPHelper,
    device: str,
) -> list[float]:
    """Recomputes frozen Pure-CV v3 Dev-Val-87 errors strictly in memory for paired 20k bootstrap (ZERO printing)."""
    bouts_v3 = {b["match_id"]: b for b in pickle.loads(V3_PREP_PKL.read_bytes())}
    tr_v3 = [bouts_v3[m] for m in sorted(tr_ids)]
    dv_v3 = [bouts_v3[m] for m in dv_order]
    for b in tr_v3:
        mid_b = b["match_id"]
        b["train_hud_evs"] = (
            ref_map_train322[mid_b]
            if (mid_b in ref_map_train322 and sum(x["value"] for x in ref_map_train322[mid_b]) == b["ga"] + b["gb"])
            else b["gt_evs"]
        )
    final_anc = rv17cv.build_strict_fold_burst_anchors(anchors_all, tr_ids, dv_streams)
    gru_p4, gru_meta = fit_and_predict_bigru_tcn(
        tr_v3, dv_v3, fold_anchors=final_anc, device=device, dp_helper=dp_helper, n_seeds=5, epochs=55, seed=2026
    )
    thr = float(gru_meta["event_thr"])
    errs: list[float] = []
    for b in dv_v3:
        mid = b["match_id"]
        pred = decode_bout_pure_cv(b, gru_p4[mid], [np.array([1.0, 0.0, 0.0, 0.0], np.float32)] * len(b["occ_episodes"]), event_thr=thr, hijack_penalty=0.0)
        errs.append(float(pred["err_best"]))
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-prep", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tcn-epochs", type=int, default=45)
    ap.add_argument("--tcn-ens-k", type=int, default=3)
    ap.add_argument("--bigru-epochs", type=int, default=55)
    ap.add_argument("--bigru-seeds", type=int, default=3)
    ap.add_argument("--dump-lovo-inputs", type=Path, default=None)
    ap.add_argument("--lovo-inputs-pkl", type=Path, default=None)
    ap.add_argument("--lovo-shard-idx", type=int, default=-1)
    ap.add_argument("--lovo-num-shards", type=int, default=1)
    ap.add_argument("--lovo-shard-out", type=Path, default=None)
    ap.add_argument("--merge-lovo-shards", type=Path, default=None)
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[eval_v4] device={device}", flush=True)

    # Sharded Cloud Run L4 GPU worker mode (strictly Train-322 ONLY, zero Dev-Val bouts present!)
    if args.lovo_inputs_pkl is not None and args.lovo_shard_idx >= 0:
        pkg = pickle.loads(args.lovo_inputs_pkl.read_bytes())
        tr_bouts = pkg["tr_bouts"]
        sorted_tr_streams = pkg["sorted_tr_streams"]
        anchors_all = pkg["anchors_all"]
        ref_map_train322 = pkg["ref_map_train322"]
        dv_streams = pkg["dv_streams"]
        assert len(sorted_tr_streams) == 39
        assert not ({b["vid"] for b in tr_bouts} & dv_streams)
        dp_helper = FastTreeDPHelper(device)
        my_folds = [fi for fi in range(len(sorted_tr_streams)) if (fi % args.lovo_num_shards) == args.lovo_shard_idx]
        tcn_oof_v: dict[str, list[np.ndarray]] = {}
        tcn_oof_o: dict[str, list[np.ndarray]] = {}
        tcn_oof_thr: dict[str, float] = {}
        gru_oof_v: dict[str, list[np.ndarray]] = {}
        gru_oof_thr: dict[str, float] = {}
        t0_s = time.perf_counter()
        print(
            f"[eval_v4 shard {args.lovo_shard_idx}/{args.lovo_num_shards}] running {len(my_folds)} folds on {device}: {my_folds}",
            flush=True,
        )
        for fi in my_folds:
            held_vid = sorted_tr_streams[fi]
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
            gp4, gmeta = fit_and_predict_bigru_tcn(
                f_tr, f_te, fold_anchors=fold_anc, device=device, dp_helper=dp_helper,
                n_seeds=args.bigru_seeds, epochs=args.bigru_epochs, seed=100 + fi,
            )
            for b in f_te:
                gru_oof_v[b["match_id"]] = gp4[b["match_id"]]
                gru_oof_thr[b["match_id"]] = float(gmeta["event_thr"])
            clf_tcn = fit_single_model(
                f_tr, device=device, dp_helper=dp_helper, fold_burst_anchors=fold_anc,
                use_p6=True, use_sg=True, use_p4=True, use_p4_occluded=True, use_p7=False,
                use_tcn=True, emb_mode="sup8", use_em_align=True, use_bout_loss=True,
                ensemble_k=args.tcn_ens_k, ensemble_avg_mode="postcal_median", use_oof_cal=True,
                decoder_for_cal="joint_bayes", epochs=args.tcn_epochs, seed=42,
                diverse_ens_specs=True, under_count_weight=1.15, dp_l1_weight=0.18,
                em_miss_prob=0.10, expanded_cal_grid=True,
            )
            ev_thr = float(clf_tcn.meta.get("event_threshold", 0.44))
            for b in f_te:
                p4_all = clf_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
                nv = len(b["episodes"])
                tcn_oof_v[b["match_id"]] = p4_all[:nv]
                tcn_oof_o[b["match_id"]] = p4_all[nv:]
                tcn_oof_thr[b["match_id"]] = ev_thr
            print(
                f"[eval_v4 shard {args.lovo_shard_idx}] fold {fi} ({held_vid}) done in {time.perf_counter() - t0_s:.1f}s",
                flush=True,
            )
        assert args.lovo_shard_out is not None
        args.lovo_shard_out.parent.mkdir(parents=True, exist_ok=True)
        args.lovo_shard_out.write_bytes(
            pickle.dumps({
                "shard_idx": args.lovo_shard_idx,
                "folds": my_folds,
                "tcn_oof_v": tcn_oof_v,
                "tcn_oof_o": tcn_oof_o,
                "tcn_oof_thr": tcn_oof_thr,
                "gru_oof_v": gru_oof_v,
                "gru_oof_thr": gru_oof_thr,
            })
        )
        print(f"[eval_v4 shard {args.lovo_shard_idx}] saved {len(gru_oof_v)} OOF matches to {args.lovo_shard_out}", flush=True)
        return 0

    tr_rows, dv_rows, tr_streams, dv_streams = load_strict_split_rows()
    tr_ids = {str(r["match_id"]) for r in tr_rows}
    dv_ids = {str(r["match_id"]) for r in dv_rows}
    all_rows = tr_rows + dv_rows

    bouts_by_mid = prepare_all_v4_bouts(all_rows, workers=args.workers, force=args.force_prep)
    tr_bouts = [bouts_by_mid[str(r["match_id"])] for r in tr_rows]
    dv_bouts = [bouts_by_mid[str(r["match_id"])] for r in dv_rows]

    # Aggregate tracking/hijack quality audit (ZERO per-match Dev-Val inspection!)
    track_tr = _aggregate_tracking_audit(tr_bouts)
    track_dv = _aggregate_tracking_audit(dv_bouts)
    print(f"[eval_v4] Tracking Audit Train-322: {json.dumps(track_tr)}", flush=True)
    print(f"[eval_v4] Tracking Audit Cold Dev-Val-87 (aggregate only): {json.dumps(track_dv)}", flush=True)

    anchors_all = load_train322_only_burst_anchors(tr_ids, dv_ids, dv_streams)
    dp_helper = FastTreeDPHelper(device)
    ref_map_train322 = load_refined_train_events(tr_ids)

    sorted_tr_streams = sorted(tr_streams)
    assert len(sorted_tr_streams) == 39

    if args.dump_lovo_inputs is not None:
        assert not ({b["match_id"] for b in tr_bouts} & dv_ids)
        assert not ({b["vid"] for b in tr_bouts} & dv_streams)
        args.dump_lovo_inputs.parent.mkdir(parents=True, exist_ok=True)
        args.dump_lovo_inputs.write_bytes(
            pickle.dumps({
                "tr_bouts": tr_bouts,
                "sorted_tr_streams": sorted_tr_streams,
                "anchors_all": anchors_all,
                "ref_map_train322": ref_map_train322,
                "dv_streams": dv_streams,
            })
        )
        print(f"[eval_v4] dumped strictly Train-322 LOVO bundle ({len(tr_bouts)} bouts) -> {args.dump_lovo_inputs}", flush=True)
        return 0

    # =========================================================================
    # 39-FOLD STREAM-DISJOINT LOVO STRICTLY INSIDE TRAIN-322
    # =========================================================================
    tcn_oof_v: dict[str, list[np.ndarray]] = {}
    tcn_oof_o: dict[str, list[np.ndarray]] = {}
    tcn_oof_thr: dict[str, float] = {}
    gru_oof_v: dict[str, list[np.ndarray]] = {}
    gru_oof_thr: dict[str, float] = {}

    if args.merge_lovo_shards is not None:
        shard_files = sorted(args.merge_lovo_shards.glob("lovo_shard_*.pkl"))
        assert shard_files, f"No lovo_shard_*.pkl found in {args.merge_lovo_shards}"
        for sf in shard_files:
            sd = pickle.loads(sf.read_bytes())
            tcn_oof_v.update(sd["tcn_oof_v"])
            tcn_oof_o.update(sd["tcn_oof_o"])
            tcn_oof_thr.update(sd["tcn_oof_thr"])
            gru_oof_v.update(sd["gru_oof_v"])
            gru_oof_thr.update(sd["gru_oof_thr"])
        assert set(tcn_oof_v.keys()) == tr_ids and set(gru_oof_v.keys()) == tr_ids, (
            f"Incomplete LOVO shards: tcn={len(tcn_oof_v)}, gru={len(gru_oof_v)}"
        )
        print(f"[eval_v4] merged {len(shard_files)} GPU LOVO shards covering all {len(tr_ids)} Train-322 matches!", flush=True)
    else:
        t_lovo = time.perf_counter()
        print("[eval_v4] Running 39-fold stream-disjoint LOVO strictly inside Train-322...", flush=True)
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

            gp4, gmeta = fit_and_predict_bigru_tcn(
                f_tr, f_te, fold_anchors=fold_anc, device=device, dp_helper=dp_helper,
                n_seeds=args.bigru_seeds, epochs=args.bigru_epochs, seed=100 + fi,
            )
            for b in f_te:
                gru_oof_v[b["match_id"]] = gp4[b["match_id"]]
                gru_oof_thr[b["match_id"]] = float(gmeta["event_thr"])

            clf_tcn = fit_single_model(
                f_tr, device=device, dp_helper=dp_helper, fold_burst_anchors=fold_anc,
                use_p6=True, use_sg=True, use_p4=True, use_p4_occluded=True, use_p7=False,
                use_tcn=True, emb_mode="sup8", use_em_align=True, use_bout_loss=True,
                ensemble_k=args.tcn_ens_k, ensemble_avg_mode="postcal_median", use_oof_cal=True,
                decoder_for_cal="joint_bayes", epochs=args.tcn_epochs, seed=42,
                diverse_ens_specs=True, under_count_weight=1.15, dp_l1_weight=0.18,
                em_miss_prob=0.10, expanded_cal_grid=True,
            )
            ev_thr = float(clf_tcn.meta.get("event_threshold", 0.44))
            for b in f_te:
                p4_all = clf_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
                nv = len(b["episodes"])
                tcn_oof_v[b["match_id"]] = p4_all[:nv]
                tcn_oof_o[b["match_id"]] = p4_all[nv:]
                tcn_oof_thr[b["match_id"]] = ev_thr

            if (fi + 1) % 5 == 0 or fi + 1 == len(sorted_tr_streams):
                print(f"[eval_v4] 39-fold LOVO progress: {fi + 1}/39 ({time.perf_counter() - t_lovo:.1f}s)", flush=True)

    def _eval_blend(
        bouts_l: list[dict[str, Any]],
        p4_tv: dict[str, list[np.ndarray]],
        p4_to: dict[str, list[np.ndarray]],
        p4_gv: dict[str, list[np.ndarray]],
        thr_m: dict[str, float],
        *,
        w_gru: float,
        hij_pen: float,
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for b in bouts_l:
            mid = b["match_id"]
            tv, gv = p4_tv[mid], p4_gv[mid]
            blended = []
            for k in range(len(tv)):
                p = (1.0 - w_gru) * np.asarray(tv[k], dtype=np.float64) + w_gru * np.asarray(gv[k], dtype=np.float64)
                p /= max(1e-9, float(np.sum(p)))
                blended.append(p.astype(np.float32))
            out[mid] = decode_bout_pure_cv(b, blended, p4_to[mid], event_thr=thr_m[mid], hijack_penalty=hij_pen)
        return out

    best_cfg = (0.5, 0.0)
    best_mae = float("inf")
    grid_report: list[dict[str, Any]] = []
    for w_gru in (0.0, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0):
        for h_pen in (0.0, 0.50, 0.75):
            preds_c = _eval_blend(
                tr_bouts, tcn_oof_v, tcn_oof_o, gru_oof_v,
                tcn_oof_thr if w_gru < 0.5 else gru_oof_thr, w_gru=w_gru, hij_pen=h_pen,
            )
            mae_c = float(np.mean([r["err_best"] for r in preds_c.values()]))
            grid_report.append({"w_gru": w_gru, "hij_pen": h_pen, "train322_lovo_mae": round(mae_c, 4)})
            if mae_c < best_mae - 1e-6:
                best_mae = mae_c
                best_cfg = (w_gru, h_pen)

    best_w_gru, best_hij_pen = best_cfg
    cv4_tr_preds = _eval_blend(
        tr_bouts, tcn_oof_v, tcn_oof_o, gru_oof_v,
        tcn_oof_thr if best_w_gru < 0.5 else gru_oof_thr, w_gru=best_w_gru, hij_pen=best_hij_pen,
    )
    tcn4_tr_preds = _eval_blend(tr_bouts, tcn_oof_v, tcn_oof_o, gru_oof_v, tcn_oof_thr, w_gru=0.0, hij_pen=0.0)
    gru4_tr_preds = _eval_blend(tr_bouts, tcn_oof_v, tcn_oof_o, gru_oof_v, gru_oof_thr, w_gru=1.0, hij_pen=0.0)
    print(f"[eval_v4] FROZEN Train-322 Winner: w_gru={best_w_gru}, hij_pen={best_hij_pen} -> LOVO MAE={best_mae:.4f}", flush=True)

    # =========================================================================
    # FREEZE ON ALL TRAIN-322 & RUN ONE SINGLE COLD PASS ON UNTOUCHED DEV-VAL-87
    # =========================================================================
    for b in tr_bouts:
        mid_b = b["match_id"]
        b["train_hud_evs"] = (
            ref_map_train322[mid_b]
            if (mid_b in ref_map_train322 and sum(x["value"] for x in ref_map_train322[mid_b]) == b["ga"] + b["gb"])
            else b["gt_evs"]
        )
    final_anc = rv17cv.build_strict_fold_burst_anchors(anchors_all, tr_ids, dv_streams)
    assert not ({b["match_id"] for b in tr_bouts} & dv_ids)
    assert not ({b["vid"] for b in tr_bouts} & dv_streams)

    final_gru_dv, final_gru_meta = fit_and_predict_bigru_tcn(
        tr_bouts, dv_bouts, fold_anchors=final_anc, device=device, dp_helper=dp_helper,
        n_seeds=5, epochs=args.bigru_epochs, seed=2026,
    )
    final_tcn = fit_single_model(
        tr_bouts, device=device, dp_helper=dp_helper, fold_burst_anchors=final_anc,
        use_p6=True, use_sg=True, use_p4=True, use_p4_occluded=True, use_p7=False,
        use_tcn=True, emb_mode="sup8", use_em_align=True, use_bout_loss=True,
        ensemble_k=5, ensemble_avg_mode="postcal_median", use_oof_cal=True,
        decoder_for_cal="joint_bayes", epochs=55, seed=2026,
        diverse_ens_specs=True, under_count_weight=1.15, dp_l1_weight=0.18,
        em_miss_prob=0.10, expanded_cal_grid=True,
    )
    final_tcn_thr = float(final_tcn.meta.get("event_threshold", 0.44))
    final_tcn_dv_v: dict[str, list[np.ndarray]] = {}
    final_tcn_dv_o: dict[str, list[np.ndarray]] = {}
    for b in dv_bouts:
        p4_all = final_tcn.predict_episodes(b["episodes"] + b["occ_episodes"])
        nv = len(b["episodes"])
        final_tcn_dv_v[b["match_id"]] = p4_all[:nv]
        final_tcn_dv_o[b["match_id"]] = p4_all[nv:]

    dv_thr_m = {b["match_id"]: (final_tcn_thr if best_w_gru < 0.5 else float(final_gru_meta["event_thr"])) for b in dv_bouts}
    cv4_dv_preds = _eval_blend(dv_bouts, final_tcn_dv_v, final_tcn_dv_o, final_gru_dv, dv_thr_m, w_gru=best_w_gru, hij_pen=best_hij_pen)
    tcn4_dv_preds = _eval_blend(dv_bouts, final_tcn_dv_v, final_tcn_dv_o, final_gru_dv, {b["match_id"]: final_tcn_thr for b in dv_bouts}, w_gru=0.0, hij_pen=0.0)
    gru4_dv_preds = _eval_blend(dv_bouts, final_tcn_dv_v, final_tcn_dv_o, final_gru_dv, {b["match_id"]: float(final_gru_meta["event_thr"]) for b in dv_bouts}, w_gru=1.0, hij_pen=0.0)

    # Paired 20,000-draw bootstrap vs Pure-CV v7 & Pure-CV v3 (ZERO per-match Dev-Val output!)
    tr_order = [b["match_id"] for b in tr_bouts]
    dv_order = [b["match_id"] for b in dv_bouts]

    comp = json.loads(COMPLETE_410_READOUT.read_text(encoding="utf-8"))
    cv7_map = {str(r["match_id"]): float(r["err_best"]) for r in comp["pure_cv_v7"]["per_match"]}
    cv7_tr_e = [cv7_map[m] for m in tr_order]
    cv7_dv_e = [cv7_map[m] for m in dv_order]

    v3_oof_map = json.loads((UNIFORM_DIR / "train322_oof_predictions_v3.json").read_text(encoding="utf-8"))["pure_cv_v3"]
    cv3_tr_e = [float(v3_oof_map[m]["err_best"]) for m in tr_order]
    cv3_dv_e = _recompute_v3_cold_dv_errors_in_memory(tr_ids, dv_order, anchors_all, dv_streams, ref_map_train322, dp_helper, device)

    cv4_tr_e = [float(cv4_tr_preds[m]["err_best"]) for m in tr_order]
    cv4_dv_e = [float(cv4_dv_preds[m]["err_best"]) for m in dv_order]
    tcn4_tr_e = [float(tcn4_tr_preds[m]["err_best"]) for m in tr_order]
    tcn4_dv_e = [float(tcn4_dv_preds[m]["err_best"]) for m in dv_order]
    gru4_tr_e = [float(gru4_tr_preds[m]["err_best"]) for m in tr_order]
    gru4_dv_e = [float(gru4_dv_preds[m]["err_best"]) for m in dv_order]

    def _pkg(tr_e: list[float], dv_e: list[float]) -> dict[str, Any]:
        return {
            "train_322": bootstrap_summary(tr_e),
            "dev_val_87": bootstrap_summary(dv_e),
            "generalization_gap": round(float(np.mean(dv_e) - np.mean(tr_e)), 4),
        }

    # Aggregate GPU speed telemetry across all 409 matches
    all_bouts = tr_bouts + dv_bouts
    ext_secs = [float(b["fx4_timing"].get("wall_sec", 0.0)) for b in all_bouts if b.get("fx4_timing")]
    st_secs = [float(b["fx4_timing"].get("student_v4_rescore_sec", 0.0)) for b in all_bouts if b.get("fx4_timing")]
    e2e_secs = [float(b["fx4_timing"].get("total_end_to_end_sec", float(b["fx4_timing"].get("wall_sec", 0.0)))) for b in all_bouts if b.get("fx4_timing")]
    tot_frames = sum(int(b["fx4_timing"].get("frames", 0)) for b in all_bouts if b.get("fx4_timing"))
    mean_ext = float(np.mean(ext_secs)) if ext_secs else 0.0
    mean_st = float(np.mean(st_secs)) if st_secs else 0.0
    mean_e2e = float(np.mean(e2e_secs)) if e2e_secs else 0.0
    ext_fps = tot_frames / max(1e-6, sum(ext_secs)) if ext_secs else 0.0
    e2e_fps = tot_frames / max(1e-6, sum(e2e_secs)) if e2e_secs else 0.0

    # Gather Phase 5A / 5C / 5D artifacts if present
    yolo_metrics = json.loads((STEP5_DIR / "yolo_pose_train_metrics.json").read_text()) if (STEP5_DIR / "yolo_pose_train_metrics.json").is_file() else {}
    st_meta = json.loads((STEP5_DIR / "hand_student_v4_out/student_v4_meta.json").read_text()) if (STEP5_DIR / "hand_student_v4_out/student_v4_meta.json").is_file() else {}
    st_cv = json.loads((STEP5_DIR / "hand_student_v4_out/cv_5fold_summary.json").read_text()) if (STEP5_DIR / "hand_student_v4_out/cv_5fold_summary.json").is_file() else {}
    io_bench = json.loads((STEP5_DIR / "io_micro_benchmark.json").read_text()) if (STEP5_DIR / "io_micro_benchmark.json").is_file() else {}

    results = {
        "version": "uniform_v2_step5_fast_cv_v4_results",
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase_5a_yolo11s_pose": yolo_metrics,
        "phase_5b_gpu_speed_benchmark": {
            "n_matches_benchmarked": len(e2e_secs),
            "baseline_fx2_mean_sec_per_match": 285.94,
            "baseline_fx2_p90_sec_per_match": 594.8,
            "baseline_fx2_mean_fps": 10.18,
            "fast_cv_v4_extract_mean_sec": round(mean_ext, 2),
            "fast_cv_v4_extract_p90_sec": round(float(np.percentile(ext_secs, 90)), 2) if ext_secs else 0.0,
            "fast_cv_v4_extract_fps": round(ext_fps, 2),
            "fast_cv_v4_extract_speedup_vs_fx2_x": round(285.94 / max(0.01, mean_ext), 2),
            "fast_cv_v4_student_v4_mean_sec": round(mean_st, 2),
            "fast_cv_v4_e2e_mean_sec": round(mean_e2e, 2),
            "fast_cv_v4_e2e_p50_sec": round(float(np.percentile(e2e_secs, 50)), 2) if e2e_secs else 0.0,
            "fast_cv_v4_e2e_p90_sec": round(float(np.percentile(e2e_secs, 90)), 2) if e2e_secs else 0.0,
            "fast_cv_v4_e2e_fps": round(e2e_fps, 2),
            "speedup_vs_fx2_x": round(285.94 / max(0.01, mean_e2e), 2),
            "speedup_fps_vs_fx2_x": round(e2e_fps / 10.18, 2),
            "stage_breakdown_mean_sec": {
                k: round(float(np.mean([float(b["fx4_timing"].get(k, 0.0)) for b in all_bouts])), 2)
                for k in ("decode_sec", "wait_decode_sec", "yolo_fp16_sec", "track_sec", "rtmw_gated_sec", "dual_crop_sec")
            },
            "mean_raised_gate_pct": round(float(np.mean([float(b["fx4_timing"].get("raised_gate_pct", 0.0)) for b in all_bouts])), 2),
            "sam2_calls_total": 0,
            "mediapipe_calls_total": 0,
            "cap_set_seeks_total": 0,
        },
        "phase_5b_tracking_quality_audit": {
            "train_322": track_tr,
            "dev_val_87_aggregate_only": track_dv,
        },
        "phase_5c_hand_student_v4": {
            "meta": st_meta,
            "cv_5fold_train322": st_cv,
            "cold_dev_val_12_comparison": {
                "hand_student_v2_scaleaug": {"value_acc": 0.6667, "signal_acc": 0.75},
                "hand_student_v3_vitb14_224": {"value_acc": 0.7778, "signal_acc": 0.8333},
                "hand_student_v4_dual_336_224": st_meta.get("cold_dev_val_hand_eval", {}),
            },
        },
        "phase_5c_match_level_pure_cv_v4": {
            "frozen_train322_config": {
                "pure_cv_w_gru": best_w_gru,
                "pure_cv_hijack_penalty": best_hij_pen,
                "pure_cv_tcn_event_thr": round(final_tcn_thr, 4),
                "pure_cv_bigru_meta": final_gru_meta,
            },
            "train322_grid": grid_report,
            "models": {
                "uniform_pure_cv_v7": _pkg(cv7_tr_e, cv7_dv_e),
                "uniform_pure_cv_v3": _pkg(cv3_tr_e, cv3_dv_e),
                "fast_cv_v4_tcn_only": _pkg(tcn4_tr_e, tcn4_dv_e),
                "fast_cv_v4_bigru_only": _pkg(gru4_tr_e, gru4_dv_e),
                "fast_cv_v4_pure_cv": _pkg(cv4_tr_e, cv4_dv_e),
            },
            "paired_bootstrap_20k": {
                "fast_cv_v4_vs_pure_cv_v7_train322": paired_bootstrap_delta(cv4_tr_e, cv7_tr_e),
                "fast_cv_v4_vs_pure_cv_v7_dev_val87": paired_bootstrap_delta(cv4_dv_e, cv7_dv_e),
                "fast_cv_v4_vs_pure_cv_v3_train322": paired_bootstrap_delta(cv4_tr_e, cv3_tr_e),
                "fast_cv_v4_vs_pure_cv_v3_dev_val87": paired_bootstrap_delta(cv4_dv_e, cv3_dv_e),
            },
        },
        "phase_5d_io_micro_benchmark": io_bench,
        "invariants": {
            "train_322_only_training": True,
            "zero_dev_val_in_training_or_tuning": True,
            "zero_dev_val_per_match_inspection": True,
            "heldout_103_locked_untouched": True,
            "masked_videos_only": True,
            "gemini_api_spend_usd": 0.0,
        },
    }

    out_json = STEP5_DIR / "step5_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (STEP5_DIR / "train322_oof_predictions_v4.json").write_text(
        json.dumps({"fast_cv_v4_pure_cv": cv4_tr_preds}, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== FAST-CV v4 SPEED & ACCURACY SUMMARY ===", flush=True)
    sp_b = results["phase_5b_gpu_speed_benchmark"]
    print(
        f"  GPU Speed: {sp_b['fast_cv_v4_e2e_mean_sec']:.2f}s/match ({sp_b['fast_cv_v4_e2e_fps']:.1f} fps) "
        f"vs fx2 285.94s (10.18 fps) -> {sp_b['speedup_vs_fx2_x']:.2f}x faster!",
        flush=True,
    )
    print(
        f"  Cold Dev-Val-87 Hijack Drop: fx2 {track_dv['fx2_mean_hijack_pct']:.2f}% -> "
        f"Fast-CV v4 {track_dv['fx4_mean_hijack_pct']:.2f}% ({track_dv['hijack_rel_reduction_pct']:+.1f}%)",
        flush=True,
    )
    for k, v in results["phase_5c_match_level_pure_cv_v4"]["models"].items():
        tr, dv = v["train_322"], v["dev_val_87"]
        print(
            f"  {k:24s} | Train-322: {tr['mean_mae']:.4f} +/- {tr['se']:.4f} (Ex {tr['exact_pct']:.1f}%) "
            f"| Cold Dev-Val-87: {dv['mean_mae']:.4f} +/- {dv['se']:.4f} (Ex {dv['exact_pct']:.1f}%)",
            flush=True,
        )
    for k, v in results["phase_5c_match_level_pure_cv_v4"]["paired_bootstrap_20k"].items():
        print(
            f"  {k:40s}: delta={v['delta_mae']:+.4f} +/- {v['delta_se']:.4f}, "
            f"p_one={v['p_one_sided_improve']:.5f}, W/T/L={v['wins']}/{v['ties']}/{v['losses']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
