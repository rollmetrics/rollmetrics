"""Temporal referee gesture classifier, multi-mat filter, soft IBJJF v6.1 state graph, and DP score decoder.

Pure-CV ($0.00 match-time API cost) post-vision scorer operating on `BoutFeatures` (`features.npz`) in CPU
milliseconds with zero PyTorch runtime dependency. Integrates four coupled stages:
  1. SoftIBJJFStateGraph: Causal HMM belief filter over IBJJF v6.1 lifecycle states (`PRE_MATCH`, `ACTIVE`,
     `PAUSED_PAROU`, `ENDED`), 9 canonical grappling positions (`STANDING`, `DOUBLE_GUARD_PULL`, `SCRAMBLE`,
     `GUARD`, `PASSING`, `SIDE_CONTROL`, `KNEE_ON_BELLY`, `MOUNT`, `BACK_CONTROL`), top-athlete reversal
     dynamics, continuous 3.0-second IBJJF stabilization clocks, and 20.0-second stalling clocks.
  2. Pillar 6 Multi-Mat Referee Filter & Frontal-Weighted Arm Alignment: Rejects background/adjacent-mat
     referee tracks using athlete-relative scale, ground-plane depth, track persistence, and alternative
     foreground dark-attire detections while resolving left/right signaling arm weighted by shoulder clarity.
  3. Pillar 2 1D Dilated Temporal CNN + Episode Trajectory Head: Pure-NumPy inference over 24-step causal
     frame sequences (fusing 6 fps `r_*` and dense 15 fps `dr_*` student votes, MediaPipe 21-pt hand geometry,
     RTMW-133 referee pose kinematics, and IBJJF state-graph beliefs) to emit calibrated per-episode point
     posteriors `(p_0, p_2, p_3, p_4)`.
  4. Pillar 5 Probabilistic IBJJF Score Posterior & Joint Bayes-L1 Decoder: Applies 4.5-second same-arm
     refractory clustering, soft IBJJF state-graph duplicate-pin & standing-legality transition potentials,
     exact 1D discrete convolution over legal IBJJF point awards (`P(S = 1) == 0`), and Rearrangement-Identity
     order-statistic median decoding (`decode_joint_order_bayes`) minimizing expected Points MAE.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rollmetrics.video.cv_referee_cascade import CascadedMatchTally, CascadedRefEvent, classify_hand_ibjjf
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.streaming_state_cascade import _finger_ext_ratios, extract_athlete_pose_observables

LIFECYCLE_NAMES: tuple[str, ...] = ("PRE_MATCH", "ACTIVE", "PAUSED_PAROU", "ENDED")
POSITION_NAMES: tuple[str, ...] = (
    "STANDING",
    "DOUBLE_GUARD_PULL",
    "SCRAMBLE",
    "GUARD",
    "PASSING",
    "SIDE_CONTROL",
    "KNEE_ON_BELLY",
    "MOUNT",
    "BACK_CONTROL",
)
POS_IDX: dict[str, int] = {name: idx for idx, name in enumerate(POSITION_NAMES)}

SEQ_BASE_CHANNELS = 16
SEQ_CHANNELS = 22
SEQ_LEN = 24  # 8 pre-context steps [-2.0s, t0) + 16 active raise steps [t0, t1]
CORE_FEAT_DIM = 62
P6_FEAT_DIM = 13
SG_FEAT_DIM = 12
VAL_FEAT_DIM = 26

DEFAULT_TEMPORAL_MODEL_REL = Path("data/runtime/models/temporal_decoder_v1/temporal_decoder_v1.npz")

POINT_KIND_BY_VAL: dict[int, str] = {
    2: "two_fingers_vertical",
    3: "three_fingers_vertical",
    4: "four_fingers_vertical",
}

RULE_ARTICLE_BY_EVENT: dict[str, str] = {
    "TAKEDOWN": "IBJJF v6.1 Art. 4.1 (+2 pts Takedown, 3.0s stabilization)",
    "SWEEP": "IBJJF v6.1 Art. 4.6 (+2 pts Sweep, 3.0s stabilization)",
    "KNEE_ON_BELLY": "IBJJF v6.1 Art. 4.3 (+2 pts Knee on Belly, 3.0s stabilization)",
    "GUARD_PASS": "IBJJF v6.1 Art. 4.2 (+3 pts Guard Pass, 3.0s stabilization)",
    "MOUNT": "IBJJF v6.1 Art. 4.4 (+4 pts Mount, 3.0s stabilization)",
    "BACK_CONTROL": "IBJJF v6.1 Art. 4.5 (+4 pts Back Control, 3.0s stabilization)",
    "ADVANTAGE": "IBJJF v6.1 Art. 5.2 (+1 Advantage)",
    "PENALTY_WARNING": "IBJJF v6.1 Art. 6.3 / 7.2 (Penalty Foul)",
    "PAROU": "IBJJF v6.1 Art. 1.4.1 (Parou Match Stoppage)",
}

# Markov transition kernel over the 9 canonical IBJJF positional states per 0.167s tick
_BASE_POS_TRANS = np.array(
    [
        # STD   DGP   SCR   GRD   PAS   SID   KOB   MNT   BCK
        [0.86, 0.03, 0.05, 0.04, 0.00, 0.02, 0.00, 0.00, 0.00],  # STANDING
        [0.03, 0.80, 0.06, 0.09, 0.01, 0.00, 0.00, 0.00, 0.01],  # DOUBLE_GUARD_PULL
        [0.06, 0.02, 0.68, 0.10, 0.05, 0.05, 0.01, 0.01, 0.02],  # SCRAMBLE
        [0.03, 0.02, 0.06, 0.78, 0.07, 0.02, 0.00, 0.01, 0.01],  # GUARD
        [0.02, 0.00, 0.08, 0.10, 0.62, 0.13, 0.02, 0.02, 0.01],  # PASSING
        [0.02, 0.00, 0.05, 0.05, 0.02, 0.75, 0.05, 0.04, 0.02],  # SIDE_CONTROL
        [0.02, 0.00, 0.06, 0.04, 0.02, 0.10, 0.68, 0.06, 0.02],  # KNEE_ON_BELLY
        [0.01, 0.00, 0.04, 0.04, 0.00, 0.05, 0.02, 0.79, 0.05],  # MOUNT
        [0.01, 0.00, 0.05, 0.04, 0.00, 0.03, 0.00, 0.04, 0.83],  # BACK_CONTROL
    ],
    dtype=np.float32,
)


class _Lm:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float) -> None:
        self.x, self.y, self.z = x, y, z


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -25.0, 25.0)
    return x / (1.0 + np.exp(-xc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    xc = np.clip(x, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(np.clip(shifted, -30.0, 30.0))
    return ex / np.maximum(1e-12, np.sum(ex, axis=axis, keepdims=True))


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    return float(math.degrees(math.acos(float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)))))


# -------------------------------------------------------------------------------------- 1. Soft IBJJF State Graph
@dataclass
class StateGraphTrajectory:
    """Frame-level causal IBJJF v6.1 belief trajectories and non-point signal tallies for one bout."""

    t: np.ndarray  # (F,)
    lifecycle: np.ndarray  # (F, 4) over LIFECYCLE_NAMES
    position: np.ndarray  # (F, 9) over POSITION_NAMES
    top_ema: np.ndarray  # (F,) in [-1, 1] (+1 athlete_a top, -1 athlete_b top)
    reversal_score: np.ndarray  # (F,) in [0, 1] bottom-to-top reversal intensity
    stab_sec: np.ndarray  # (F,) continuous 3.0s IBJJF stabilization timer
    stalling_sec: np.ndarray  # (F,) continuous 20.0s stalling / double-pull timer
    adv_right: int = 0
    adv_left: int = 0
    pen_right: int = 0
    pen_left: int = 0
    parou_count: int = 0
    parou_cue: np.ndarray | None = None
    horiz_cue: np.ndarray | None = None
    non_point_events: list[CascadedRefEvent] | None = None
    non_point_transitions: list[dict[str, Any]] | None = None
    _reset_cache: dict[tuple[float, float], float] = field(default_factory=dict, repr=False)

    def dominant_position_at(self, frame_idx: int) -> str:
        if len(self.position) == 0:
            return "STANDING"
        k = int(np.clip(frame_idx, 0, len(self.position) - 1))
        return POSITION_NAMES[int(np.argmax(self.position[k]))]

    def reset_evidence_between(self, t_prev: float, t_curr: float) -> float:
        """Measures [0, 1] IBJJF positional reset/escape/scramble/Parou evidence between two timestamps."""
        if t_curr <= t_prev:
            return 0.0
        key = (round(t_prev, 3), round(t_curr, 3))
        cached = self._reset_cache.get(key)
        if cached is not None:
            return cached
        if len(self.t) == 0:
            return 0.0
        i0 = int(np.searchsorted(self.t, t_prev, side="left"))
        i1 = int(np.searchsorted(self.t, t_curr, side="right"))
        if i1 - i0 < 2:
            self._reset_cache[key] = 0.0
            return 0.0
        p = self.position[i0:i1]
        l = self.lifecycle[i0:i1]
        p_escape = np.max(p[:, 0] + p[:, 1] + p[:, 2] + p[:, 3] + 0.7 * p[:, 4])
        p_parou = float(np.max(l[:, 2]))
        top_slice = self.top_ema[i0:i1]
        top_flip = 1.0 if (float(np.max(top_slice)) * float(np.min(top_slice)) < -0.04) else 0.0
        stab_drop = 1.0 if float(np.min(self.stab_sec[i0:i1])) < 0.6 else 0.0
        val = float(np.clip(max(float(p_escape), p_parou, top_flip, 0.75 * stab_drop), 0.0, 1.0))
        self._reset_cache[key] = val
        return val


class SoftIBJJFStateGraph:
    """Causal HMM belief filter implementing IBJJF Rulebook v6.1 lifecycle, positions, and clocks."""

    @staticmethod
    def run_on_arrays(arrays: dict[str, np.ndarray], frame_hw: tuple[int, int], fps: float = 6.0) -> StateGraphTrajectory:
        t = arrays["t"]
        F = len(t)
        h, w = max(1, int(frame_hw[0])), max(1, int(frame_hw[1]))
        if F == 0:
            return StateGraphTrajectory(
                t=t,
                lifecycle=np.zeros((0, 4), np.float32),
                position=np.zeros((0, 9), np.float32),
                top_ema=np.zeros(0, np.float32),
                reversal_score=np.zeros(0, np.float32),
                stab_sec=np.zeros(0, np.float32),
                stalling_sec=np.zeros(0, np.float32),
                non_point_events=[],
                non_point_transitions=[],
            )

        ath_box = arrays["ath_box"]  # (F, 2, 4)
        ath_kp = arrays["ath_kp"]  # (F, 2, 17, 2)
        ath_sc = arrays["ath_sc"]  # (F, 2, 17)
        ath_has = arrays["ath_has_pose"]  # (F, 2)
        sam_used = arrays["sam_used"]  # (F,)
        ref_kp = arrays["ref_kp"]  # (F, 133, 2)
        ref_crop = arrays["ref_crop"]  # (F, 4)
        ref_has_kp = arrays["ref_has_kp"]  # (F,)

        # Vectorized frame-level athlete box observables
        b0, b1 = ath_box[:, 0], ath_box[:, 1]
        f0 = np.all(np.isfinite(b0), axis=1)
        f1 = np.all(np.isfinite(b1), axis=1)
        both_boxes = f0 & f1

        h0 = np.where(f0, (b0[:, 3] - b0[:, 1]) / float(h), 0.0)
        w0 = np.where(f0, np.maximum(1e-4, (b0[:, 2] - b0[:, 0]) / float(w)), 1.0)
        h1 = np.where(f1, (b1[:, 3] - b1[:, 1]) / float(h), 0.0)
        w1 = np.where(f1, np.maximum(1e-4, (b1[:, 2] - b1[:, 0]) / float(w)), 1.0)
        asp0, asp1 = h0 / w0, h1 / w1
        c0x = np.where(f0, 0.5 * (b0[:, 0] + b0[:, 2]) / float(w), 0.5)
        c0y = np.where(f0, 0.5 * (b0[:, 1] + b0[:, 3]) / float(h), 0.5)
        c1x = np.where(f1, 0.5 * (b1[:, 0] + b1[:, 2]) / float(w), 0.5)
        c1y = np.where(f1, 0.5 * (b1[:, 1] + b1[:, 3]) / float(h), 0.5)

        ix0, iy0 = np.maximum(b0[:, 0], b1[:, 0]), np.maximum(b0[:, 1], b1[:, 1])
        ix1, iy1 = np.minimum(b0[:, 2], b1[:, 2]), np.minimum(b0[:, 3], b1[:, 3])
        inter_area = np.where(both_boxes, np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0) / float(w * h), 0.0)
        pair_dist = np.where(both_boxes, np.hypot(c0x - c1x, c0y - c1y), 0.5)
        pair_span = np.maximum(np.maximum(h0, w0), np.maximum(h1, w1))
        contact = sam_used | (both_boxes & ((inter_area > 0.0) | (pair_dist < 0.95 * np.maximum(0.12, pair_span))))

        pair_cx = np.where(both_boxes, 0.5 * (c0x + c1x), np.where(f0, c0x, np.where(f1, c1x, np.nan)))
        pair_cy = np.where(both_boxes, 0.5 * (c0y + c1y), np.where(f0, c0y, np.where(f1, c1y, np.nan)))
        vel = np.zeros(F, dtype=np.float32)
        if F > 1:
            dx = np.diff(pair_cx)
            dy = np.diff(pair_cy)
            step_d = np.hypot(dx, dy)
            vel[1:] = np.where(np.isfinite(step_d), step_d, 0.02)

        # Vectorized referee posture cues
        parou_cue = np.zeros(F, dtype=np.float32)
        dq_x_cue = np.zeros(F, dtype=np.float32)
        adv_arm_cue = np.zeros(F, dtype=np.int8)  # +1 right, -1 left
        winner_cue = np.zeros(F, dtype=np.float32)

        kp_idx = np.where(ref_has_kp)[0]
        if len(kp_idx) > 0:
            rk = ref_kp[kp_idx]
            sh_l, sh_r = rk[:, 5], rk[:, 6]
            wr_l, wr_r = rk[:, 9], rk[:, 10]
            hip_l, hip_r = rk[:, 11], rk[:, 12]
            nose = rk[:, 0]
            sh_w = np.linalg.norm(sh_r - sh_l, axis=1) + 1e-6
            torso_h = np.linalg.norm(0.5 * (hip_l + hip_r) - 0.5 * (sh_l + sh_r), axis=1) + 1e-6
            r_up = (sh_r[:, 1] - wr_r[:, 1]) / torso_h
            l_up = (sh_l[:, 1] - wr_l[:, 1]) / torso_h
            r_hz = np.abs(wr_r[:, 0] - sh_r[:, 0]) / sh_w
            l_hz = np.abs(wr_l[:, 0] - sh_l[:, 0]) / sh_w

            p_score = np.clip((np.minimum(r_hz, l_hz) - 0.85) / 0.65, 0.0, 1.0) * np.clip(
                1.0 - np.maximum(np.abs(r_up), np.abs(l_up)) / 0.45, 0.0, 1.0
            )
            parou_cue[kp_idx] = p_score.astype(np.float32)

            wr_dist = np.linalg.norm(wr_r - wr_l, axis=1) / sh_w
            both_high = (wr_r[:, 1] < nose[:, 1]) & (wr_l[:, 1] < nose[:, 1]) & (np.minimum(r_up, l_up) > 0.25)
            dq_x_cue[kp_idx] = (both_high.astype(np.float32) * np.clip(1.15 - wr_dist, 0.0, 1.0)).astype(np.float32)

            r_adv = (r_hz > 0.92) & (np.abs(r_up) < 0.35) & (l_hz < 0.65) & (p_score < 0.3)
            l_adv = (l_hz > 0.92) & (np.abs(l_up) < 0.35) & (r_hz < 0.65) & (p_score < 0.3)
            adv_arm_cue[kp_idx] = np.where(r_adv, 1, np.where(l_adv, -1, 0)).astype(np.int8)

            # Winner hand-raise proximity: raised wrist close to upright separated athlete
            rc = ref_crop[kp_idx]
            for j_sub, fk in enumerate(kp_idx):
                if (
                    max(r_up[j_sub], l_up[j_sub]) > 0.25
                    and both_boxes[fk]
                    and not sam_used[fk]
                    and asp0[fk] > 1.65
                    and asp1[fk] > 1.65
                    and pair_dist[fk] > 0.16
                ):
                    wi = 10 if r_up[j_sub] >= l_up[j_sub] else 9
                    wfx = (float(rk[j_sub, wi, 0]) + float(rc[j_sub, 0])) / float(w)
                    wfy = (float(rk[j_sub, wi, 1]) + float(rc[j_sub, 1])) / float(h)
                    for cx_a, cy_a, ha in (
                        (c0x[fk], b0[fk, 1] / h + 0.28 * h0[fk], h0[fk]),
                        (c1x[fk], b1[fk, 1] / h + 0.28 * h1[fk], h1[fk]),
                    ):
                        if ha > 0.28 and math.hypot(wfx - float(cx_a), wfy - float(cy_a)) < 0.18:
                            winner_cue[fk] = 1.0

        # Also check student non-point raises (penalty / advantage) for non-point tallies (supports dual-arm frames)
        r_frames_by_k: dict[int, list[int]] = defaultdict(list)
        for idx_rf, f_rf in enumerate(arrays.get("r_frame", [])):
            r_frames_by_k[int(f_rf)].append(idx_rf)
        r_tile_ok = arrays.get("r_tile_ok", np.zeros(0, dtype=bool))
        r_ps = arrays.get("r_ps", np.zeros((0, 5), dtype=np.float32))
        r_arm_arr = arrays.get("r_arm", np.zeros(0, dtype=np.int8))

        lifecycle = np.zeros((F, 4), dtype=np.float32)
        position = np.zeros((F, 9), dtype=np.float32)
        top_ema = np.zeros(F, dtype=np.float32)
        reversal = np.zeros(F, dtype=np.float32)
        stab_sec = np.zeros(F, dtype=np.float32)
        stalling_sec = np.zeros(F, dtype=np.float32)

        pi_pos = np.array([0.74, 0.03, 0.05, 0.09, 0.02, 0.03, 0.01, 0.02, 0.01], dtype=np.float32)
        cur_top = 0.0
        cur_stab = 0.0
        cur_stall = 0.0

        adv_r, adv_l, pen_r, pen_l, parou_cnt = 0, 0, 0, 0, 0
        last_adv_t, last_pen_t, last_parou_t = -10.0, -10.0, -10.0
        adv_streak_r, adv_streak_l = 0, 0
        pen_streak_r, pen_streak_l = 0, 0
        parou_streak = 0
        non_pt_events: list[CascadedRefEvent] = []
        non_pt_trans: list[dict[str, Any]] = []

        lookback_steps = max(1, round(4.0 * fps))

        # Precompute vectorized RTMPose-17 athlete pose observables across all F frames at once
        both_poses = ath_has[:, 0] & ath_has[:, 1]
        pose_both_up = np.zeros(F, dtype=bool)
        pose_both_seat = np.zeros(F, dtype=bool)
        pose_same_dir = np.zeros(F, dtype=bool)
        pose_top_obs = np.zeros(F, dtype=np.float32)
        pose_idx = np.where(both_poses)[0]
        if len(pose_idx) > 0:
            ak = ath_kp[pose_idx]  # (P, 2, 17, 2)
            asc = ath_sc[pose_idx]  # (P, 2, 17)

            def _vec_slot(slot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                kp_s, sc_s = ak[:, slot], asc[:, slot]
                w_sh = (sc_s[:, 5:7] > 0.2).astype(np.float32)
                n_sh = np.sum(w_sh, axis=1)
                sh_y = np.where(n_sh > 0, np.sum(kp_s[:, 5:7, 1] * w_sh, axis=1) / np.maximum(1.0, n_sh), np.mean(kp_s[:, :7, 1], axis=1))
                w_hp = (sc_s[:, 11:13] > 0.2).astype(np.float32)
                n_hp = np.sum(w_hp, axis=1)
                hip_y = np.where(n_hp > 0, np.sum(kp_s[:, 11:13, 1] * w_hp, axis=1) / np.maximum(1.0, n_hp), sh_y + 40.0)
                w_an = (sc_s[:, 15:17] > 0.2).astype(np.float32)
                n_an = np.sum(w_an, axis=1)
                ank_y = np.where(n_an > 0, np.sum(kp_s[:, 15:17, 1] * w_an, axis=1) / np.maximum(1.0, n_an), hip_y + 40.0)
                up_h = (ank_y - sh_y) / float(h)
                has_both_sh = (sc_s[:, 5] > 0.2) & (sc_s[:, 6] > 0.2)
                sh_vec = np.where(has_both_sh[:, None], kp_s[:, 6] - kp_s[:, 5], np.array([[1.0, 0.0]], dtype=np.float32))
                return sh_y, hip_y, up_h, sh_vec

            sh_a, hip_a, up_a, vec_a = _vec_slot(0)
            sh_b, hip_b, up_b, vec_b = _vec_slot(1)
            b_up = (up_a > 0.34) & (up_b > 0.34)
            b_seat = (~b_up) & (up_a >= 0.14) & (up_a <= 0.28) & (up_b >= 0.14) & (up_b <= 0.28) & (np.abs(sh_a - sh_b) / float(h) < 0.03)
            v_sep = (sh_b - sh_a) / float(h)
            t_obs = np.where(
                b_up | b_seat,
                0.0,
                np.where(v_sep > 0.03, 1.0, np.where(v_sep < -0.03, -1.0, np.where(hip_a < hip_b, 1.0, -1.0))),
            )
            dots = np.sum(vec_a * vec_b, axis=1) / (np.linalg.norm(vec_a, axis=1) * np.linalg.norm(vec_b, axis=1) + 1e-6)
            pose_both_up[pose_idx] = b_up
            pose_both_seat[pose_idx] = b_seat
            pose_same_dir[pose_idx] = dots > 0.35
            pose_top_obs[pose_idx] = t_obs.astype(np.float32)

        pi_l0, pi_l1, pi_l2, pi_l3 = 0.65, 0.35, 0.0, 0.0
        p0, p1, p2, p3, p4, p5, p6, p7, p8 = 0.74, 0.03, 0.05, 0.09, 0.02, 0.03, 0.01, 0.02, 0.01
        t_rows = [tuple(float(v) for v in row) for row in _BASE_POS_TRANS.T]
        inv_fps = 1.0 / max(1.0, fps)
        t_l = t.tolist()
        f0_l, f1_l, bb_l = f0.tolist(), f1.tolist(), both_boxes.tolist()
        asp0_l, asp1_l, h0_l, h1_l = asp0.tolist(), asp1.tolist(), h0.tolist(), h1.tolist()
        c0x_l, c1x_l, c0y_l, c1y_l = c0x.tolist(), c1x.tolist(), c0y.tolist(), c1y.tolist()
        sam_l, cont_l = sam_used.tolist(), contact.tolist()
        ia_l, pd_l, vel_l = inter_area.tolist(), pair_dist.tolist(), vel.tolist()
        par_l, dqx_l, win_l = parou_cue.tolist(), dq_x_cue.tolist(), winner_cue.tolist()
        bp_l, pbu_l, pbs_l, psd_l, pto_l = (
            both_poses.tolist(),
            pose_both_up.tolist(),
            pose_both_seat.tolist(),
            pose_same_dir.tolist(),
            pose_top_obs.tolist(),
        )

        for k in range(F):
            tk = float(t_l[k])
            dt = inv_fps if k == 0 else min(1.0, max(0.02, tk - float(t_l[k - 1])))

            both_up = (bb_l[k] and asp0_l[k] > 1.68 and asp1_l[k] > 1.68 and h0_l[k] > 0.28 and h1_l[k] > 0.28) or pbu_l[k]
            both_seat = False
            same_dir = False
            top_obs = 0.0
            kob_like = False

            if bp_l[k]:
                both_seat = pbs_l[k]
                same_dir = psd_l[k]
                top_obs = float(pto_l[k])
                if not both_up and not both_seat and abs(asp0_l[k] - asp1_l[k]) > 0.45 and cont_l[k]:
                    kob_like = True
            elif bb_l[k] and not both_up:
                if (0.72 <= asp0_l[k] <= 1.40) and (0.72 <= asp1_l[k] <= 1.40) and abs(c0y_l[k] - c1y_l[k]) < 0.06:
                    both_seat = True
                elif abs(c0y_l[k] - c1y_l[k]) > 0.04:
                    top_obs = 1.0 if c0y_l[k] < c1y_l[k] else -1.0

            # 1) Lifecycle belief update (pure float math avoids per-frame ndarray allocations)
            engaged = cont_l[k] or (not both_up and (f0_l[k] or f1_l[k]))
            nl0 = pi_l0 * (0.65 if engaged else 0.94)
            nl1 = pi_l1 * 0.92 + (pi_l0 - nl0) + pi_l2 * (0.45 if engaged else 0.08) + pi_l3 * (0.35 if engaged else 0.03)
            nl2 = pi_l2 * (0.55 if engaged else 0.88) + 0.04 * pi_l1
            nl3 = pi_l3 * (0.65 if engaged else 0.92) + 0.01 * pi_l1

            ll0 = -1.2 if engaged else 0.0
            ll1 = 0.9 if engaged else 0.0
            ll2 = (2.2 * par_l[k]) if par_l[k] > 0.45 else (0.45 if (both_up and not cont_l[k] and k > lookback_steps) else 0.0)
            ll3 = (1.8 * max(dqx_l[k], win_l[k])) if (dqx_l[k] > 0.50 or win_l[k] > 0.5) else 0.0
            ml = max(ll0, ll1, ll2, ll3)
            pi_l0, pi_l1 = nl0 * math.exp(ll0 - ml), nl1 * math.exp(ll1 - ml)
            pi_l2, pi_l3 = nl2 * math.exp(ll2 - ml), nl3 * math.exp(ll3 - ml)
            sl = max(1e-9, pi_l0 + pi_l1 + pi_l2 + pi_l3)
            pi_l0, pi_l1, pi_l2, pi_l3 = pi_l0 / sl, pi_l1 / sl, pi_l2 / sl, pi_l3 / sl
            lifecycle[k] = (pi_l0, pi_l1, pi_l2, pi_l3)

            # 2) Positional HMM forward update (pure float dot products)
            r0, r1, r2, r3, r4, r5, r6, r7, r8 = t_rows
            q0 = r0[0]*p0 + r0[1]*p1 + r0[2]*p2 + r0[3]*p3 + r0[4]*p4 + r0[5]*p5 + r0[6]*p6 + r0[7]*p7 + r0[8]*p8
            q1 = r1[0]*p0 + r1[1]*p1 + r1[2]*p2 + r1[3]*p3 + r1[4]*p4 + r1[5]*p5 + r1[6]*p6 + r1[7]*p7 + r1[8]*p8
            q2 = r2[0]*p0 + r2[1]*p1 + r2[2]*p2 + r2[3]*p3 + r2[4]*p4 + r2[5]*p5 + r2[6]*p6 + r2[7]*p7 + r2[8]*p8
            q3 = r3[0]*p0 + r3[1]*p1 + r3[2]*p2 + r3[3]*p3 + r3[4]*p4 + r3[5]*p5 + r3[6]*p6 + r3[7]*p7 + r3[8]*p8
            q4 = r4[0]*p0 + r4[1]*p1 + r4[2]*p2 + r4[3]*p3 + r4[4]*p4 + r4[5]*p5 + r4[6]*p6 + r4[7]*p7 + r4[8]*p8
            q5 = r5[0]*p0 + r5[1]*p1 + r5[2]*p2 + r5[3]*p3 + r5[4]*p4 + r5[5]*p5 + r5[6]*p6 + r5[7]*p7 + r5[8]*p8
            q6 = r6[0]*p0 + r6[1]*p1 + r6[2]*p2 + r6[3]*p3 + r6[4]*p4 + r6[5]*p5 + r6[6]*p6 + r6[7]*p7 + r6[8]*p8
            q7 = r7[0]*p0 + r7[1]*p1 + r7[2]*p2 + r7[3]*p3 + r7[4]*p4 + r7[5]*p5 + r7[6]*p6 + r7[7]*p7 + r7[8]*p8
            q8 = r8[0]*p0 + r8[1]*p1 + r8[2]*p2 + r8[3]*p3 + r8[4]*p4 + r8[5]*p5 + r8[6]*p6 + r8[7]*p7 + r8[8]*p8

            if f0_l[k] or f1_l[k] or sam_l[k]:
                e0 = e1 = e2 = e3 = e4 = e5 = e6 = e7 = e8 = 0.0
                if both_up:
                    e0 = 2.4
                    e3 = e4 = e5 = e6 = e7 = e8 = -1.0
                elif both_seat:
                    e0, e1, e3 = -1.5, 2.0, 0.6
                else:
                    e0 = -1.4
                    if vel_l[k] > 0.045:
                        e2 += 1.7
                        e4 += 0.9
                    if cont_l[k]:
                        min_asp = min(asp0_l[k], asp1_l[k]) if bb_l[k] else 0.85
                        tight = sam_l[k] or ia_l[k] > 0.035 or pd_l[k] < 0.14
                        if same_dir and tight:
                            e8 += 2.1
                            e7 += 0.5
                        elif tight and min_asp < 1.15 and vel_l[k] < 0.032:
                            if bb_l[k] and abs(c0x_l[k] - c1x_l[k]) < 0.065:
                                e7 += 1.7
                                e5 += 1.2
                            else:
                                e5 += 1.8
                                e7 += 0.8
                        elif kob_like:
                            e6 += 1.8
                            e4 += 0.7
                        elif vel_l[k] > 0.025:
                            e4 += 1.3
                            e3 += 0.9
                        else:
                            e3 += 1.5
                            e5 += 0.5
                    else:
                        e3 += 0.8
                        e2 += 0.6
                mp = max(e0, e1, e2, e3, e4, e5, e6, e7, e8)
                p0, p1, p2 = q0 * math.exp(e0 - mp), q1 * math.exp(e1 - mp), q2 * math.exp(e2 - mp)
                p3, p4, p5 = q3 * math.exp(e3 - mp), q4 * math.exp(e4 - mp), q5 * math.exp(e5 - mp)
                p6, p7, p8 = q6 * math.exp(e6 - mp), q7 * math.exp(e7 - mp), q8 * math.exp(e8 - mp)
            else:
                p0, p1, p2, p3, p4, p5, p6, p7, p8 = q0, q1, q2, q3, q4, q5, q6, q7, q8
            sp_s = max(1e-9, p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8)
            p0, p1, p2 = p0 / sp_s, p1 / sp_s, p2 / sp_s
            p3, p4, p5 = p3 / sp_s, p4 / sp_s, p5 / sp_s
            p6, p7, p8 = p6 / sp_s, p7 / sp_s, p8 / sp_s
            position[k] = (p0, p1, p2, p3, p4, p5, p6, p7, p8)
            pi_pos = position[k]

            # 3) Top dominance & sweep reversal score
            prev_sign = 1 if cur_top > 0.18 else (-1 if cur_top < -0.18 else 0)
            if both_up:
                cur_top *= 0.65
            elif top_obs != 0.0:
                alpha_t = 1.0 - math.exp(-dt / 1.1)
                cur_top = (1.0 - alpha_t) * cur_top + alpha_t * top_obs
            top_ema[k] = cur_top
            new_sign = 1 if cur_top > 0.18 else (-1 if cur_top < -0.18 else 0)

            if k >= lookback_steps:
                past_top = float(np.mean(top_ema[max(0, k - 3 * lookback_steps) : k - lookback_steps // 2 + 1]))
                reversal[k] = float(np.clip(-cur_top * past_top * 2.2, 0.0, 1.0))

            # 4) 3.0-second IBJJF Stabilization Clock & 20.0-second Stalling Clock
            p_settled = float(pi_pos[3] + pi_pos[5] + pi_pos[6] + pi_pos[7] + pi_pos[8])
            flipped = prev_sign != 0 and new_sign != 0 and prev_sign != new_sign
            if p_settled >= 0.52 and float(pi_pos[2]) < 0.35 and vel[k] < 0.045 and not flipped and not both_up:
                cur_stab = min(10.0, cur_stab + dt)
            else:
                cur_stab = max(0.0, cur_stab - 1.5 * dt)
            stab_sec[k] = cur_stab

            if (float(pi_pos[1]) > 0.45) or (contact[k] and vel[k] < 0.008 and not both_up):
                cur_stall = min(30.0, cur_stall + dt)
            else:
                cur_stall = max(0.0, cur_stall - 2.0 * dt)
            stalling_sec[k] = cur_stall

            # 5) Non-point referee tallies (Parou, Advantage, Penalty warning)
            if parou_cue[k] > 0.55:
                parou_streak += 1
                if parou_streak >= 2 and (tk - last_parou_t) >= 4.0:
                    parou_cnt += 1
                    last_parou_t = tk
                    cur_pos_lbl = POSITION_NAMES[int(np.argmax(pi_pos))]
                    non_pt_trans.append({
                        "t_sec": round(tk, 2),
                        "from_state": cur_pos_lbl,
                        "to_state": cur_pos_lbl,
                        "event": "PAROU",
                        "arm": "both",
                        "rule_article": RULE_ARTICLE_BY_EVENT["PAROU"],
                    })
            else:
                parou_streak = 0

            # Horizontal advantage or student-confirmed advantage/penalty
            st_adv_arm = 0
            st_pen_arm = 0
            for ri in r_frames_by_k.get(k, ()):
                if ri < len(r_tile_ok) and bool(r_tile_ok[ri]) and np.all(np.isfinite(r_ps[ri])):
                    arm_sign = 1 if int(r_arm_arr[ri]) == 1 else -1
                    if float(r_ps[ri, 1]) >= 0.62 and float(r_ps[ri, 0]) < 0.25 and st_adv_arm == 0:
                        st_adv_arm = arm_sign
                    elif float(r_ps[ri, 2]) >= 0.65 and float(r_ps[ri, 0]) < 0.25 and st_pen_arm == 0:
                        st_pen_arm = arm_sign

            eff_adv = st_adv_arm if st_adv_arm != 0 else int(adv_arm_cue[k])
            if eff_adv == 1:
                adv_streak_r, adv_streak_l = adv_streak_r + 1, 0
            elif eff_adv == -1:
                adv_streak_l, adv_streak_r = adv_streak_l + 1, 0
            else:
                adv_streak_r = adv_streak_l = 0

            if (adv_streak_r >= 3 or adv_streak_l >= 3) and (tk - last_adv_t) >= 3.5:
                arm_s = "right" if adv_streak_r >= 3 else "left"
                if arm_s == "right":
                    adv_r += 1
                else:
                    adv_l += 1
                last_adv_t = tk
                adv_streak_r = adv_streak_l = 0
                cur_pos_lbl = POSITION_NAMES[int(np.argmax(pi_pos))]
                non_pt_events.append(
                    CascadedRefEvent(
                        t_start=round(tk, 2), t_end=round(tk, 2), duration_sec=0.0,
                        kind="arm_horizontal_advantage", arm=arm_s, confidence=0.75,
                    )
                )
                non_pt_trans.append({
                    "t_sec": round(tk, 2),
                    "from_state": cur_pos_lbl,
                    "to_state": cur_pos_lbl,
                    "event": "ADVANTAGE",
                    "adv": 1,
                    "arm": arm_s,
                    "rule_article": RULE_ARTICLE_BY_EVENT["ADVANTAGE"],
                })

            if st_pen_arm == 1:
                pen_streak_r, pen_streak_l = pen_streak_r + 1, 0
            elif st_pen_arm == -1:
                pen_streak_l, pen_streak_r = pen_streak_l + 1, 0
            else:
                pen_streak_r = pen_streak_l = 0

            if (pen_streak_r >= 3 or pen_streak_l >= 3) and (tk - last_pen_t) >= 5.0:
                arm_s = "right" if pen_streak_r >= 3 else "left"
                if arm_s == "right":
                    pen_r += 1
                else:
                    pen_l += 1
                last_pen_t = tk
                pen_streak_r = pen_streak_l = 0
                cur_pos_lbl = POSITION_NAMES[int(np.argmax(pi_pos))]
                non_pt_trans.append({
                    "t_sec": round(tk, 2),
                    "from_state": cur_pos_lbl,
                    "to_state": cur_pos_lbl,
                    "event": "PENALTY_WARNING",
                    "pen": 1,
                    "arm": arm_s,
                    "rule_article": RULE_ARTICLE_BY_EVENT["PENALTY_WARNING"],
                })

        return StateGraphTrajectory(
            t=t,
            lifecycle=lifecycle,
            position=position,
            top_ema=top_ema,
            reversal_score=reversal,
            stab_sec=stab_sec,
            stalling_sec=stalling_sec,
            adv_right=adv_r,
            adv_left=adv_l,
            pen_right=pen_r,
            pen_left=pen_l,
            parou_count=parou_cnt,
            parou_cue=parou_cue,
            horiz_cue=(parou_cue > 0.35) | (adv_arm_cue != 0),
            non_point_events=non_pt_events,
            non_point_transitions=non_pt_trans,
        )


# ----------------------------------------------------------------------- 2. Episode & Feature Extraction (Pillars 2 & 6)
@dataclass
class CandidateRaiseEpisode:
    """Merged vertical-raise episode enriched with Pillar 6, Pillar 2, and SoftIBJJFStateGraph observables."""

    t0: float
    t1: float
    dur: float
    n_r: int
    arm: str
    has_tile: bool
    p6_outlier: bool
    core_feats: np.ndarray  # (CORE_FEAT_DIM,)
    p6_feats: np.ndarray  # (P6_FEAT_DIM,)
    sg_feats: np.ndarray  # (SG_FEAT_DIM,)
    val_feats: np.ndarray  # (VAL_FEAT_DIM,)
    seq: np.ndarray  # (SEQ_CHANNELS, SEQ_LEN)
    emb: np.ndarray  # (768,)
    pv_wmean: np.ndarray  # (3,)
    p_pts_mean: float
    stab_sec_peak: float
    standing_during: float
    paused_or_ended: float
    from_state: str
    inferred_events_by_pts: dict[int, tuple[str, str]]  # pts -> (event_name, to_state)
    strength: float
    t_award: float = 0.0
    p_pts_top3: float = 0.0
    strict_frac: float = 1.0
    dual_strict_frac: float = 0.0


def extract_candidate_episodes(
    arrays: dict[str, np.ndarray],
    frame_hw: tuple[int, int],
    fps: float = 6.0,
    *,
    state_graph: StateGraphTrajectory | None = None,
    merge_gap_sec: float = 1.6,
) -> tuple[list[CandidateRaiseEpisode], StateGraphTrajectory]:
    """Extracts merged raise episodes with Pillar 6 multi-mat geometry, fx2 strict/dual-arm cues, and SoftIBJJFStateGraph features."""
    sg = state_graph if state_graph is not None else SoftIBJJFStateGraph.run_on_arrays(arrays, frame_hw, fps)
    r_frame = arrays["r_frame"]
    r_arm = arrays["r_arm"]
    if len(r_frame) == 0 or len(arrays["t"]) == 0:
        return [], sg

    h, w = max(1, int(frame_hw[0])), max(1, int(frame_hw[1]))
    t = arrays["t"]
    f_len = len(t)
    has_strict = "r_strict" in arrays
    r_strict = arrays["r_strict"].astype(bool) if has_strict else np.ones(len(r_frame), dtype=bool)
    r_tile_ok = arrays["r_tile_ok"]
    r_ps = arrays["r_ps"]
    r_mp_found = arrays["r_mp_found"]
    r_mp_lms = arrays["r_mp_lms"]

    # Frame-by-arm lookup tables for simultaneous dual-arm and cross-arm IBJJF confuser observables
    frame_has_r = np.zeros((f_len, 2), dtype=bool)
    frame_strict = np.zeros((f_len, 2), dtype=bool)
    frame_p_pts = np.zeros((f_len, 2), dtype=np.float32)
    frame_p_adv = np.zeros((f_len, 2), dtype=np.float32)
    r_p0 = np.zeros(len(r_frame), dtype=np.float32)
    r_act = np.zeros(len(r_frame), dtype=np.float32)

    for ri in range(len(r_frame)):
        fk = int(r_frame[ri])
        ai = int(r_arm[ri])
        st_b = bool(r_strict[ri])
        frame_has_r[fk, ai] = True
        if st_b:
            frame_strict[fk, ai] = True
        p0_val = 0.0
        if bool(r_tile_ok[ri]) and np.all(np.isfinite(r_ps[ri])):
            p0_val = float(r_ps[ri, 0])
            padv_val = float(r_ps[ri, 1])
            frame_p_pts[fk, ai] = max(frame_p_pts[fk, ai], p0_val)
            frame_p_adv[fk, ai] = max(frame_p_adv[fk, ai], padv_val)
        r_p0[ri] = p0_val
        mp_pt = 0.0
        if bool(r_mp_found[ri]) and np.all(np.isfinite(r_mp_lms[ri])):
            lms_obj = [_Lm(float(p[0]), float(p[1]), float(p[2])) for p in r_mp_lms[ri]]
            mk, _ = classify_hand_ibjjf(lms_obj)
            if mk in ("two_fingers_vertical", "three_fingers_vertical", "four_fingers_vertical"):
                mp_pt = 1.0
        st_f = 1.0 if st_b else 0.0
        r_act[ri] = max(p0_val, 0.55 * mp_pt + 0.35 * st_f, 0.32 * st_f + 0.50 * p0_val)
    ab_all = arrays["ath_box"]
    ab_flat = ab_all.reshape(-1, 4)
    ab_fin_all = ab_flat[np.all(np.isfinite(ab_flat), axis=1)]
    if len(ab_fin_all) > 0:
        bout_ath_scale = float(
            np.percentile(
                np.maximum((ab_fin_all[:, 3] - ab_fin_all[:, 1]) / h, (ab_fin_all[:, 2] - ab_fin_all[:, 0]) / w),
                75,
            )
        )
        bout_mat_cx = float(np.median(0.5 * (ab_fin_all[:, 0] + ab_fin_all[:, 2]) / w))
        bout_mat_foot = float(np.percentile(ab_fin_all[:, 3] / h, 65))
    else:
        bout_ath_scale, bout_mat_cx, bout_mat_foot = 0.35, 0.50, 0.72

    det_xyxy = arrays["det_xyxy"]
    det_dark = arrays["det_dark"]
    det_tid = arrays["det_tid"]
    det_off = arrays["det_off"]
    det_h = (det_xyxy[:, 3] - det_xyxy[:, 1]) / float(h) if len(det_xyxy) else np.zeros(0, dtype=np.float32)
    dark_mask = det_dark >= 0.25
    bout_fg_ref_h = float(np.percentile(det_h[dark_mask], 80)) if np.any(dark_mask) else 0.40

    ref_tid = arrays["ref_tid"]
    tid_counts = Counter(ref_tid[ref_tid >= 0].tolist())
    total_ref_f = max(1, sum(tid_counts.values()))

    ref_kp = arrays["ref_kp"]
    ref_sc = arrays["ref_sc"]
    ref_crop = arrays["ref_crop"]
    ref_box = arrays["ref_box"]
    ref_has_kp = arrays["ref_has_kp"]

    # Base episodes match feature_extractor._raise_episodes (per-arm in fx2; sequential in fx1) for dr_episode alignment
    dual_frames: set[int] = set(np.where(frame_has_r[:, 0] & frame_has_r[:, 1])[0].tolist())
    per_arm_grouping = has_strict or bool(dual_frames)

    base_eps: list[dict[str, Any]] = []
    last_base_by_arm: dict[int, int] = {}
    for ri in range(len(r_frame)):
        fk = int(r_frame[ri])
        arm_i = int(r_arm[ri])
        if per_arm_grouping:
            prev_bi = last_base_by_arm.get(arm_i)
            if prev_bi is not None and (float(t[fk]) - base_eps[prev_bi]["t1"]) <= 1.0:
                base_eps[prev_bi]["r_idxs"].append(ri)
                base_eps[prev_bi]["fks"].append(fk)
                base_eps[prev_bi]["t1"] = float(t[fk])
            else:
                last_base_by_arm[arm_i] = len(base_eps)
                base_eps.append({
                    "base_eis": [len(base_eps)],
                    "arm_int": arm_i,
                    "r_idxs": [ri],
                    "fks": [fk],
                    "t0": float(t[fk]),
                    "t1": float(t[fk]),
                })
        elif base_eps and base_eps[-1]["arm_int"] == arm_i and (float(t[fk]) - base_eps[-1]["t1"]) <= 1.0:
            base_eps[-1]["r_idxs"].append(ri)
            base_eps[-1]["fks"].append(fk)
            base_eps[-1]["t1"] = float(t[fk])
        else:
            base_eps.append({
                "base_eis": [len(base_eps)],
                "arm_int": arm_i,
                "r_idxs": [ri],
                "fks": [fk],
                "t0": float(t[fk]),
                "t1": float(t[fk]),
            })

    def _is_dual_episode(fks_sub: list[int]) -> bool:
        if not dual_frames or not fks_sub:
            return False
        return sum(1 for fk_s in fks_sub if fk_s in dual_frames) >= max(1, int(0.25 * len(fks_sub)))

    def _resolve_base_arm(fks_sub: list[int], default_arm_int: int) -> int:
        if _is_dual_episode(fks_sub):
            return default_arm_int
        kps_sub = ref_kp[fks_sub]
        th_sub = np.linalg.norm(0.5 * (kps_sub[:, 11] + kps_sub[:, 12]) - 0.5 * (kps_sub[:, 5] + kps_sub[:, 6]), axis=1) + 1e-6
        fc_sub = np.clip(np.abs(kps_sub[:, 5, 0] - kps_sub[:, 6, 0]) / th_sub, 0.0, 1.2)
        r_up_sub = (kps_sub[:, 6, 1] - kps_sub[:, 10, 1]) / th_sub
        l_up_sub = (kps_sub[:, 5, 1] - kps_sub[:, 9, 1]) / th_sub
        vote_r = float(np.sum((0.25 + fc_sub) * (r_up_sub - l_up_sub)))
        if abs(vote_r) > 0.15 * len(fks_sub):
            return 1 if vote_r > 0.0 else 0
        return default_arm_int

    for be in base_eps:
        be["resolved_arm_int"] = _resolve_base_arm(be["fks"], be["arm_int"])

    raw_merged: list[dict[str, Any]] = []
    if per_arm_grouping:
        last_merged_by_arm: dict[int, int] = {}
        for be in base_eps:
            arm_res = int(be["resolved_arm_int"])
            prev_mi = last_merged_by_arm.get(arm_res)
            if (
                prev_mi is not None
                and (be["t0"] - raw_merged[prev_mi]["t1"]) <= merge_gap_sec
                and (raw_merged[prev_mi]["t0"] - be["t1"]) <= merge_gap_sec
            ):
                prev = raw_merged[prev_mi]
                prev["base_eis"].extend(be["base_eis"])
                prev["r_idxs"].extend(be["r_idxs"])
                prev["fks"].extend(be["fks"])
                prev["t0"] = min(prev["t0"], be["t0"])
                prev["t1"] = max(prev["t1"], be["t1"])
            else:
                last_merged_by_arm[arm_res] = len(raw_merged)
                raw_merged.append(dict(be))
    else:
        for be in base_eps:
            if (
                raw_merged
                and raw_merged[-1]["resolved_arm_int"] == be["resolved_arm_int"]
                and (be["t0"] - raw_merged[-1]["t1"]) <= merge_gap_sec
            ):
                prev = raw_merged[-1]
                prev["base_eis"].extend(be["base_eis"])
                prev["r_idxs"].extend(be["r_idxs"])
                prev["fks"].extend(be["fks"])
                prev["t1"] = be["t1"]
            else:
                raw_merged.append(dict(be))

    # Active-raise trimming and multi-peak valley splitting so dead bent-forearm tails never shift onset or merge combos
    merged_eps: list[dict[str, Any]] = []
    for me_raw in raw_merged:
        if len(me_raw["r_idxs"]) > 1:
            ord_r = sorted(range(len(me_raw["r_idxs"])), key=lambda idx_o: (me_raw["fks"][idx_o], me_raw["r_idxs"][idx_o]))
            r_idxs0 = [me_raw["r_idxs"][idx_o] for idx_o in ord_r]
            fks0 = [me_raw["fks"][idx_o] for idx_o in ord_r]
        else:
            r_idxs0 = list(me_raw["r_idxs"])
            fks0 = list(me_raw["fks"])

        def _trim_chunk(c_r: list[int], c_f: list[int]) -> tuple[list[int], list[int]]:
            if len(c_r) <= 3 or (float(t[c_f[-1]]) - float(t[c_f[0]])) <= 2.2:
                return c_r, c_f
            p_vals = np.array([r_p0[ri] for ri in c_r], dtype=np.float32)
            a_vals = np.array([r_act[ri] for ri in c_r], dtype=np.float32)
            p_max = float(np.max(p_vals))
            if p_max >= 0.35:
                thr_p = max(0.10, 0.18 * p_max)
                good = np.where((p_vals >= thr_p) | (a_vals >= 0.55))[0]
                if len(good) > 0:
                    i0 = max(0, int(good[0]) - 2)
                    i1 = min(len(c_r) - 1, int(good[-1]) + 2)
                    return c_r[i0 : i1 + 1], c_f[i0 : i1 + 1]
            else:
                good = np.where(a_vals >= 0.30)[0]
                if len(good) > 0:
                    i0 = max(0, int(good[0]) - 1)
                    i1 = min(len(c_r) - 1, int(good[-1]) + 1)
                    return c_r[i0 : i1 + 1], c_f[i0 : i1 + 1]
            return c_r, c_f

        def _split_chunk(c_r: list[int], c_f: list[int]) -> list[tuple[list[int], list[int]]]:
            c_r, c_f = _trim_chunk(c_r, c_f)
            n_c = len(c_r)
            if n_c < 8 or (float(t[c_f[-1]]) - float(t[c_f[0]])) < 3.8:
                return [(c_r, c_f)]
            ts_c = np.array([float(t[fk]) for fk in c_f], dtype=np.float64)
            ps_c = np.array([max(float(r_p0[ri]), 0.55 if r_act[ri] >= 0.55 else 0.0) for ri in c_r], dtype=np.float32)
            sm_c = np.convolve(ps_c, np.array([0.25, 0.50, 0.25], dtype=np.float32), mode="same")
            best_split = None
            best_score = 0.0
            for mid_i in range(3, n_c - 3):
                if (ts_c[mid_i] - ts_c[0]) < 1.3 or (ts_c[-1] - ts_c[mid_i]) < 1.3:
                    continue
                l_i = int(np.argmax(sm_c[:mid_i]))
                r_i = mid_i + int(np.argmax(sm_c[mid_i:]))
                if (ts_c[r_i] - ts_c[l_i]) < 2.8:
                    continue
                l_pk, r_pk, val_m = float(sm_c[l_i]), float(sm_c[r_i]), float(sm_c[mid_i])
                if min(l_pk, r_pk) >= 0.28 and val_m <= 0.35 * min(l_pk, r_pk) and val_m < 0.20:
                    sc_m = min(l_pk, r_pk) - val_m
                    if sc_m > best_score:
                        best_score = sc_m
                        best_split = mid_i
            if best_split is not None:
                return _split_chunk(c_r[:best_split], c_f[:best_split]) + _split_chunk(c_r[best_split:], c_f[best_split:])
            return [(c_r, c_f)]

        for ch_r, ch_f in _split_chunk(r_idxs0, fks0):
            merged_eps.append({
                "base_eis": me_raw["base_eis"],
                "resolved_arm_int": me_raw["resolved_arm_int"],
                "r_idxs": ch_r,
                "fks": ch_f,
                "t0": float(t[ch_f[0]]),
                "t1": float(t[ch_f[-1]]),
            })
    merged_eps.sort(key=lambda x: (x["t0"], x["resolved_arm_int"]))

    dr_ep = arrays.get("dr_episode", np.zeros(0, dtype=np.int32))
    dr_t = arrays.get("dr_t", np.zeros(0, dtype=np.float64))
    dr_tile_ok = arrays.get("dr_tile_ok", np.zeros(0, dtype=bool))
    dr_ps = arrays.get("dr_ps", np.zeros((0, 5), dtype=np.float32))
    dr_pv = arrays.get("dr_pv", np.zeros((0, 3), dtype=np.float32))
    dr_emb = arrays.get("dr_emb", np.zeros((0, 768), dtype=np.float16))
    dr_mp_lms = arrays.get("dr_mp_lms", np.zeros((0, 21, 3), dtype=np.float32))

    out: list[CandidateRaiseEpisode] = []
    for me in merged_eps:
        r_idxs = me["r_idxs"]
        fks = me["fks"]
        t0_ep, t1_ep = me["t0"], me["t1"]
        dur = t1_ep - t0_ep + (1.0 / max(1.0, fps))
        n_r = len(r_idxs)
        n_sub = len(me["base_eis"])

        obs_t: list[float] = []
        obs_ps: list[np.ndarray] = []
        obs_pv: list[np.ndarray] = []
        obs_emb: list[np.ndarray] = []
        obs_strict: list[float] = []
        mp_lms_list: list[np.ndarray] = []
        n_mp_checks, n_mp_found = 0, 0

        n_strict = sum(1 for ri in r_idxs if bool(r_strict[ri]))
        strict_frac = n_strict / max(1, n_r)
        strict_p_pts: list[float] = []

        for ri in r_idxs:
            fk = int(r_frame[ri])
            n_mp_checks += 1
            if bool(r_mp_found[ri]) and np.all(np.isfinite(r_mp_lms[ri])):
                n_mp_found += 1
                mp_lms_list.append(r_mp_lms[ri])
            if bool(r_tile_ok[ri]) and np.all(np.isfinite(r_ps[ri])):
                obs_t.append(float(t[fk]))
                obs_ps.append(r_ps[ri].astype(np.float32))
                obs_pv.append(arrays["r_pv"][ri].astype(np.float32))
                obs_emb.append(arrays["r_emb"][ri].astype(np.float32))
                obs_strict.append(1.0 if bool(r_strict[ri]) else 0.0)
                if bool(r_strict[ri]):
                    strict_p_pts.append(float(r_ps[ri, 0]))

        for di in np.where(np.isin(dr_ep, me["base_eis"]))[0]:
            td_val = float(dr_t[di])
            if td_val < t0_ep - 0.20 or td_val > t1_ep + 0.20:
                continue
            if np.all(np.isfinite(dr_mp_lms[di])):
                n_mp_checks += 1
                n_mp_found += 1
                mp_lms_list.append(dr_mp_lms[di])
            if bool(dr_tile_ok[di]) and np.all(np.isfinite(dr_ps[di])):
                obs_t.append(td_val)
                obs_ps.append(dr_ps[di].astype(np.float32))
                obs_pv.append(dr_pv[di].astype(np.float32))
                obs_emb.append(dr_emb[di].astype(np.float32))
                obs_strict.append(strict_frac)

        if obs_t:
            order = np.argsort(obs_t)
            t_tiles = np.asarray([obs_t[i] for i in order], dtype=np.float32)
            ps_arr = np.stack([obs_ps[i] for i in order])
            pv_arr = np.stack([obs_pv[i] for i in order])
            emb_arr = np.stack([obs_emb[i] for i in order])
            st_arr = np.asarray([obs_strict[i] for i in order], dtype=np.float32)
            has_tile = 1.0
        else:
            t_tiles = np.array([t0_ep], dtype=np.float32)
            ps_arr = np.array([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
            pv_arr = np.array([[1.0 / 3, 1.0 / 3, 1.0 / 3]], dtype=np.float32)
            emb_arr = np.zeros((1, 768), dtype=np.float32)
            st_arr = np.array([strict_frac], dtype=np.float32)
            has_tile = 0.0

        n_tiles = len(ps_arr) if has_tile > 0 else 0
        p_pts_seq = ps_arr[:, 0]

        w_time = 0.05 + np.square(p_pts_seq) + 0.15 * st_arr
        t_cent = float(np.sum(t_tiles * w_time) / np.sum(w_time))
        t_award = float(np.clip(t_cent, t0_ep, min(t1_ep, t0_ep + 2.4)))

        max_run, cur_run = 0, 0
        for val_p in p_pts_seq:
            if val_p >= 0.40:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 0

        ps_mean = np.mean(ps_arr, axis=0)
        p_pts_sorted = np.sort(p_pts_seq)
        p_pts_max = float(p_pts_sorted[-1])
        p_pts_top3 = float(np.mean(p_pts_sorted[-min(3, len(p_pts_sorted)) :]))
        p_pts_top5 = float(np.mean(p_pts_sorted[-min(5, len(p_pts_sorted)) :]))
        p_pts_q75 = float(np.percentile(p_pts_seq, 75))
        p_pts_med = float(np.median(p_pts_seq))
        if strict_p_pts:
            sp_sorted = sorted(strict_p_pts)
            p_pts_strict_top3 = float(np.mean(sp_sorted[-min(3, len(sp_sorted)) :]))
        else:
            p_pts_strict_top3 = 0.0

        n_s = len(p_pts_seq)
        b1, b2 = max(1, n_s // 3), max(1, (2 * n_s) // 3)
        mid_lo = min(n_s - 1, b1)
        mid_hi = max(mid_lo + 1, b2)
        p_pts_onset = float(np.mean(p_pts_seq[:b1]))
        p_pts_plateau = float(np.mean(p_pts_seq[mid_lo:mid_hi]))
        p_pts_release = float(np.mean(p_pts_seq[min(n_s - 1, b2) :]))

        n_pts_45 = float(np.sum(p_pts_seq >= 0.45))
        n_pts_70 = float(np.sum(p_pts_seq >= 0.70))
        p_nonpts_seq = np.sum(ps_arr[:, 1:4], axis=1)
        p_nonpts_mean = float(np.mean(p_nonpts_seq))
        p_nonpts_max = float(np.max(p_nonpts_seq))
        log_odds_pts = math.log((p_pts_top5 + 0.02) / (p_nonpts_mean + 0.02))

        w_val = (np.square(np.clip(p_pts_seq, 0.03, 1.0)) * (1.0 + 0.35 * st_arr))[:, None]
        pv_wmean = (np.sum(pv_arr * w_val, axis=0) / np.sum(w_val)).astype(np.float32)
        top_idx = np.argsort(p_pts_seq)[-min(5, len(p_pts_seq)) :]
        pv_top5 = np.mean(pv_arr[top_idx], axis=0).astype(np.float32)
        pv_max_conf = float(np.max(pv_wmean))
        top_v = int(np.argmax(pv_wmean))
        pv_consistency = float(np.mean(np.argmax(pv_arr, axis=1) == top_v))
        emb_top = emb_arr[top_idx]
        w_top = w_val[top_idx]
        emb_wmean = (np.sum(emb_top * w_top, axis=0) / np.sum(w_top)).astype(np.float32)
        emb_norm = float(np.linalg.norm(emb_wmean))
        if emb_norm > 1e-6:
            emb_wmean = emb_wmean / emb_norm

        mp_found_frac = n_mp_found / max(1, n_mp_checks)
        mp_votes = np.zeros(4, dtype=np.float32)
        mp_exts = np.zeros(6, dtype=np.float32)
        if mp_lms_list:
            ext_acc = []
            for lms_a in mp_lms_list:
                lms_obj = [_Lm(float(p[0]), float(p[1]), float(p[2])) for p in lms_a]
                mk, _ = classify_hand_ibjjf(lms_obj)
                if mk == "two_fingers_vertical":
                    mp_votes[0] += 1.0
                elif mk == "three_fingers_vertical":
                    mp_votes[1] += 1.0
                elif mk == "four_fingers_vertical":
                    mp_votes[2] += 1.0
                elif mk != "none":
                    mp_votes[3] += 1.0
                hand_px = np.asarray(lms_a[:, :2] * 200.0, dtype=np.float32)
                er = _finger_ext_ratios(hand_px)
                ext_acc.append([
                    er["thumb_ext"], er["index_ext"], er["middle_ext"],
                    er["ring_ext"], er["pinky_ext"], er["fist_compactness"],
                ])
            mp_votes /= max(1.0, float(len(mp_lms_list)))
            mp_exts = np.mean(np.asarray(ext_acc, dtype=np.float32), axis=0)

        # Pillar 6: Frontal-weighted anatomical arm resolution + referee pose kinematics
        kps = ref_kp[fks]
        scs = ref_sc[fks]
        torso_hs = np.linalg.norm(0.5 * (kps[:, 11] + kps[:, 12]) - 0.5 * (kps[:, 5] + kps[:, 6]), axis=1) + 1e-6
        sh_ws = np.linalg.norm(kps[:, 6] - kps[:, 5], axis=1) + 1e-6
        frontal_clarity = np.clip(np.abs(kps[:, 5, 0] - kps[:, 6, 0]) / torso_hs, 0.0, 1.2)

        r_wr_up = (kps[:, 6, 1] - kps[:, 10, 1]) / torso_hs
        l_wr_up = (kps[:, 5, 1] - kps[:, 9, 1]) / torso_hs
        arm_vote_r = float(np.sum((0.25 + frontal_clarity) * (r_wr_up - l_wr_up)))
        if (not _is_dual_episode(fks)) and abs(arm_vote_r) > 0.15 * len(fks):
            arm_str = "right" if arm_vote_r > 0 else "left"
        else:
            arm_str = "right" if me["resolved_arm_int"] == 1 else "left"

        is_right = arm_str == "right"
        my_ai, oth_ai = (1, 0) if is_right else (0, 1)
        sh_i, el_i, wr_i = (6, 8, 10) if is_right else (5, 7, 9)
        osh_i, owr_i = (5, 9) if is_right else (6, 10)
        hs_i, he_i = (112, 133) if is_right else (91, 112)

        wr_above = (kps[:, sh_i, 1] - kps[:, wr_i, 1]) / torso_hs
        owr_above = (kps[:, osh_i, 1] - kps[:, owr_i, 1]) / torso_hs
        wr_horiz = np.abs(kps[:, wr_i, 0] - kps[:, sh_i, 0]) / sh_ws
        owr_horiz = np.abs(kps[:, owr_i, 0] - kps[:, osh_i, 0]) / sh_ws
        forearm_len = np.linalg.norm(kps[:, wr_i] - kps[:, el_i], axis=1) + 1e-6
        forearm_vert = (kps[:, el_i, 1] - kps[:, wr_i, 1]) / forearm_len
        elbows = np.asarray(
            [_angle_deg(kps[idx, sh_i], kps[idx, el_i], kps[idx, wr_i]) for idx in range(len(fks))],
            dtype=np.float32,
        )

        # Simultaneous dual-arm and cross-arm IBJJF procedural confuser observables
        dual_win_idxs = np.where((t >= t0_ep - 0.5) & (t <= t1_ep + 0.5))[0]
        fks_arr = np.asarray(fks, dtype=np.int32)
        dual_raise_frac = float(np.mean(frame_has_r[fks_arr, oth_ai]))
        dual_strict_frac = float(np.mean(frame_strict[fks_arr, my_ai] & frame_strict[fks_arr, oth_ai]))
        if len(dual_win_idxs) > 0:
            oth_pts_vals = np.sort(frame_p_pts[dual_win_idxs, oth_ai])
            other_p_pts_top3 = float(np.mean(oth_pts_vals[-min(3, len(oth_pts_vals)) :]))
            other_p_adv_max = float(np.max(frame_p_adv[dual_win_idxs, oth_ai]))
        else:
            other_p_pts_top3, other_p_adv_max = 0.0, 0.0
        arm_pts_dominance = p_pts_top3 - other_p_pts_top3
        arm_height_dominance = float(np.mean(wr_above - owr_above))
        wrists_sym_close = float(np.mean((wr_above > 0.12) & (owr_above > 0.12) & (np.abs(wr_above - owr_above) < 0.24)))

        wr_x_rel = (kps[:, wr_i, 0] - kps[:, sh_i, 0]) / sh_ws
        wr_x_std = float(np.std(wr_x_rel)) if len(fks) >= 2 else 0.0
        wr_y_std = float(np.std(wr_above)) if len(fks) >= 2 else 0.0
        arm_kp_conf = float(np.mean(scs[:, [sh_i, el_i, wr_i]]))
        rtmw_hand_conf = float(np.mean(scs[:, hs_i:he_i]))

        sh_mid = 0.5 * (kps[:, 5] + kps[:, 6])
        hip_mid = 0.5 * (kps[:, 11] + kps[:, 12])
        torso_upright = float(
            np.clip(np.median((hip_mid[:, 1] - sh_mid[:, 1]) / (np.abs(hip_mid[:, 0] - sh_mid[:, 0]) + 2.0)), -1.0, 5.0)
        )

        ctx_idxs = np.where((t >= t0_ep - 1.5) & (t <= t1_ep + 0.01))[0]
        if len(ctx_idxs) > 0 and sg.horiz_cue is not None and sg.parou_cue is not None:
            horiz_ctx_frac = float(np.mean(sg.horiz_cue[ctx_idxs]))
            parou_ctx_frac = float(np.mean(sg.parou_cue[ctx_idxs] > 0.45))
        else:
            horiz_ctx_frac, parou_ctx_frac = 0.0, 0.0

        # Pillar 6: Multi-mat / outlier referee observables
        rbs = ref_box[fks]
        rhs = (rbs[:, 3] - rbs[:, 1]) / float(h)
        rws = (rbs[:, 2] - rbs[:, 0]) / float(w)
        med_rh = float(np.median(rhs))
        med_rw = float(np.median(rws))
        med_area = float(np.median(rhs * rws))
        box_aspect = float(np.clip(med_rh / max(1e-4, med_rw), 0.5, 8.0))
        med_rcx = float(np.median(0.5 * (rbs[:, 0] + rbs[:, 2]) / float(w)))
        med_rcy = float(np.median(0.5 * (rbs[:, 1] + rbs[:, 3]) / float(h)))
        med_rfoot = float(np.median(rbs[:, 3] / float(h)))

        loc_idxs = np.where((t >= t0_ep - 4.0) & (t <= t1_ep + 0.01))[0]
        ab_loc = ab_all[loc_idxs].reshape(-1, 4)
        ab_fin = ab_loc[np.all(np.isfinite(ab_loc), axis=1)]
        if len(ab_fin) > 0:
            acx = float(np.median(0.5 * (ab_fin[:, 0] + ab_fin[:, 2]) / float(w)))
            acy = float(np.median(0.5 * (ab_fin[:, 1] + ab_fin[:, 3]) / float(h)))
            afoot = float(np.percentile(ab_fin[:, 3] / float(h), 70))
            aspan = float(
                np.median(np.maximum((ab_fin[:, 2] - ab_fin[:, 0]) / float(w), (ab_fin[:, 3] - ab_fin[:, 1]) / float(h)))
            )
            local_ath_dx = abs(med_rcx - acx)
            local_ath_dist = float(np.hypot(med_rcx - acx, med_rcy - acy))
            bg_above_ath = afoot - med_rfoot
            fg_below_ath = max(0.0, med_rfoot - afoot)
            rh_vs_ath = med_rh / max(0.08, aspan)
        else:
            local_ath_dx = abs(med_rcx - bout_mat_cx)
            local_ath_dist = local_ath_dx
            bg_above_ath = bout_mat_foot - med_rfoot
            fg_below_ath = max(0.0, med_rfoot - bout_mat_foot)
            rh_vs_ath = med_rh / max(0.08, bout_ath_scale)

        rh_rel_fg_dark = med_rh / max(0.08, bout_fg_ref_h)
        tid_share = float(np.mean([tid_counts[int(ref_tid[fk])] / total_ref_f for fk in fks]))

        alt_dark_cnt = 0
        for idx_f, fk in enumerate(fks):
            s0, s1 = int(det_off[fk]), int(det_off[fk + 1])
            rtid = int(ref_tid[fk])
            at0, at1 = int(arrays["ath_tid"][fk, 0]), int(arrays["ath_tid"][fk, 1])
            my_h = float(rhs[idx_f])
            for di_det in range(s0, s1):
                dtid = int(det_tid[di_det])
                if dtid != rtid and dtid not in (at0, at1) and float(det_h[di_det]) > 1.18 * my_h and float(det_dark[di_det]) >= 0.20:
                    alt_dark_cnt += 1
                    break
        alt_fg_dark_frac = alt_dark_cnt / max(1, len(fks))

        tile_sides = [float(arrays["r_tile_side"][ri]) for ri in r_idxs if np.isfinite(arrays["r_tile_side"][ri])]
        tile_px = float(np.median(tile_sides)) if tile_sides else 56.0
        log_tile_px = math.log(max(16.0, min(320.0, tile_px)) / 64.0)
        tile_px_extreme = float(tile_px < 30.0 or tile_px > 195.0)

        # Causal athlete grappling & camera cut context [t0 - 6.0s, t1]
        pre_idxs = np.where((t >= t0_ep - 6.0) & (t <= t1_ep + 0.01))[0]
        early_idxs = np.where((t >= t0_ep - 8.0) & (t < t0_ep - 2.5))[0]
        recent_idxs = np.where((t >= t0_ep - 3.5) & (t <= t1_ep + 0.01))[0]
        during_idxs = np.where((t >= t0_ep - 0.8) & (t <= t1_ep + 0.01))[0]

        ath_contact_cnt, valid_pair_cnt, both_upright_cnt, ground_cnt, same_dir_cnt = 0, 0, 0, 0, 0
        for pk in pre_idxs:
            b0, b1 = ab_all[pk, 0], ab_all[pk, 1]
            if np.all(np.isfinite(b0)) and np.all(np.isfinite(b1)):
                valid_pair_cnt += 1
                ix0, iy0 = max(b0[0], b1[0]), max(b0[1], b1[1])
                ix1, iy1 = min(b0[2], b1[2]), min(b0[3], b1[3])
                c0x_p, c0y_p = 0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3])
                c1x_p, c1y_p = 0.5 * (b1[0] + b1[2]), 0.5 * (b1[1] + b1[3])
                sp = max(b0[2] - b0[0], b0[3] - b0[1], b1[2] - b1[0], b1[3] - b1[1], 1.0)
                if (ix1 > ix0 and iy1 > iy0) or (math.hypot(c0x_p - c1x_p, c0y_p - c1y_p) < 0.95 * sp):
                    ath_contact_cnt += 1
                h0_p, w0_p = (b0[3] - b0[1]) / h, (b0[2] - b0[0]) / w
                h1_p, w1_p = (b1[3] - b1[1]) / h, (b1[2] - b1[0]) / w
                if (h0_p / max(1e-4, w0_p) > 1.65) and (h1_p / max(1e-4, w1_p) > 1.65) and h0_p > 0.28 and h1_p > 0.28:
                    both_upright_cnt += 1
                if min(h0_p / max(1e-4, w0_p), h1_p / max(1e-4, w1_p)) < 1.25:
                    ground_cnt += 1
            elif bool(arrays["sam_used"][pk]):
                valid_pair_cnt += 1
                ath_contact_cnt += 1
                ground_cnt += 1
            if bool(arrays["ath_has_pose"][pk, 0]) and bool(arrays["ath_has_pose"][pk, 1]):
                obs_p = extract_athlete_pose_observables(
                    {"athlete_a": (arrays["ath_kp"][pk, 0], arrays["ath_sc"][pk, 0]),
                     "athlete_b": (arrays["ath_kp"][pk, 1], arrays["ath_sc"][pk, 1])},
                    h,
                )
                if obs_p.facing_same_dir:
                    same_dir_cnt += 1

        early_up = 0
        for pk in early_idxs:
            b0, b1 = ab_all[pk, 0], ab_all[pk, 1]
            if np.all(np.isfinite(b0)) and np.all(np.isfinite(b1)):
                h0_p, w0_p = (b0[3] - b0[1]) / h, (b0[2] - b0[0]) / w
                h1_p, w1_p = (b1[3] - b1[1]) / h, (b1[2] - b1[0]) / w
                if (h0_p / max(1e-4, w0_p) > 1.55) and (h1_p / max(1e-4, w1_p) > 1.55):
                    early_up += 1
        early_up_frac = early_up / max(1, len(early_idxs)) if len(early_idxs) else 0.0
        ath_contact_frac = ath_contact_cnt / max(1, valid_pair_cnt) if valid_pair_cnt else 0.5
        both_upright_frac = both_upright_cnt / max(1, len(pre_idxs)) if len(pre_idxs) else 0.0
        ground_frac = ground_cnt / max(1, len(pre_idxs)) if len(pre_idxs) else 0.5
        same_dir_frac = same_dir_cnt / max(1, len(pre_idxs)) if len(pre_idxs) else 0.0
        takedown_trans = max(0.0, early_up_frac - both_upright_frac)
        sam_frac = float(np.mean(arrays["sam_used"][pre_idxs])) if len(pre_idxs) else 0.0

        winner_prox = 0.0
        for idx_f, fk in enumerate(fks):
            wr_fx = (float(kps[idx_f, wr_i, 0]) + float(ref_crop[fk, 0])) / float(w)
            wr_fy = (float(kps[idx_f, wr_i, 1]) + float(ref_crop[fk, 1])) / float(h)
            for slot in (0, 1):
                ab = ab_all[fk, slot]
                if np.all(np.isfinite(ab)):
                    ah_p, aw_p = (ab[3] - ab[1]) / h, (ab[2] - ab[0]) / w
                    if ah_p / max(1e-4, aw_p) > 1.65 and ah_p > 0.30:
                        ax = 0.5 * (ab[0] + ab[2]) / w
                        ay = (ab[1] + 0.3 * (ab[3] - ab[1])) / h
                        winner_prox = max(winner_prox, float(np.clip(1.0 - math.hypot(wr_fx - ax, wr_fy - ay) / 0.20, 0.0, 1.0)))

        cut_max = float(np.max(arrays["cut_score"][ctx_idxs])) if len(ctx_idxs) else 0.0

        # SoftIBJJFStateGraph causal transition features over [-8s, t1]
        rec_sl = recent_idxs if len(recent_idxs) else np.asarray(fks)
        ear_sl = early_idxs if len(early_idxs) else rec_sl
        dur_sl = during_idxs if len(during_idxs) else np.asarray(fks)
        pre_sl = pre_idxs if len(pre_idxs) else rec_sl

        sg_active_mean = float(np.mean(sg.lifecycle[rec_sl, 1]))
        sg_paused_or_ended = float(np.max(sg.lifecycle[dur_sl, 2] + sg.lifecycle[dur_sl, 3]))
        sg_prematch = float(np.mean(sg.lifecycle[dur_sl, 0]))
        stab_peak = float(np.max(sg.stab_sec[pre_sl]))
        sg_stab_ratio = min(stab_peak, 6.0) / 3.0
        sg_unstab_adv = (1.0 if stab_peak < 2.2 else 0.0) * float(horiz_ctx_frac + ps_mean[1])

        ear_pos = np.mean(sg.position[ear_sl], axis=0)
        rec_pos = np.mean(sg.position[rec_sl], axis=0)
        dur_pos = np.mean(sg.position[dur_sl], axis=0)

        sg_takedown_prior = float(ear_pos[0] * (1.0 - rec_pos[0]))
        sg_sweep_reversal = float(np.max(sg.reversal_score[pre_sl]) * max(0.25, float(ear_pos[1] + ear_pos[3])))
        sg_kob_prior = float(np.max(sg.position[rec_sl, 6]))
        sg_pass_prior = float((ear_pos[3] + ear_pos[4]) * (rec_pos[5] + rec_pos[6] + rec_pos[7]))
        sg_mount_back_prior = float(rec_pos[7] + rec_pos[8])
        sg_standing_during = float(dur_pos[0])
        sg_stalling_20s = min(float(np.max(sg.stalling_sec[pre_sl])), 25.0) / 20.0

        sg_feats = np.array([
            sg_active_mean,
            sg_paused_or_ended,
            sg_prematch,
            sg_stab_ratio,
            sg_unstab_adv,
            sg_takedown_prior,
            sg_sweep_reversal,
            sg_kob_prior,
            sg_pass_prior,
            sg_mount_back_prior,
            sg_standing_during,
            sg_stalling_20s,
        ], dtype=np.float32)

        # Infer canonical IBJJF from_state and (event_name, to_state) per point value from SoftIBJJFStateGraph
        from_state = POSITION_NAMES[int(np.argmax(ear_pos))]
        if sg_takedown_prior >= max(sg_sweep_reversal, sg_kob_prior) and ear_pos[0] >= 0.30:
            ev2 = ("TAKEDOWN", "SIDE_CONTROL" if rec_pos[5] >= rec_pos[3] else "GUARD")
        elif sg_kob_prior > max(0.32, sg_sweep_reversal):
            ev2 = ("KNEE_ON_BELLY", "KNEE_ON_BELLY")
        else:
            ev2 = ("SWEEP", "SIDE_CONTROL" if rec_pos[5] > rec_pos[3] else "GUARD")
        ev3 = ("GUARD_PASS", "SIDE_CONTROL")
        ev4 = ("BACK_CONTROL", "BACK_CONTROL") if (rec_pos[8] > rec_pos[7] or same_dir_frac > 0.35) else ("MOUNT", "MOUNT")
        inferred_by_pts = {2: ev2, 3: ev3, 4: ev4}

        # 24-step multi-frame sequence tensor (SEQ_CHANNELS=20, SEQ_LEN=24) including 6 SoftIBJJFStateGraph channels
        seq = np.zeros((SEQ_CHANNELS, SEQ_LEN), dtype=np.float32)
        grid = np.concatenate([
            np.linspace(t0_ep - 2.0, t0_ep - 0.15, 8),
            np.linspace(t0_ep, max(t0_ep + 0.05, t1_ep), 16),
        ])
        half_bin = max(0.10, 0.55 * dur / 16.0)
        for step_i, ts in enumerate(grid):
            fk_near = int(np.argmin(np.abs(t - ts)))
            in_frame = abs(float(t[fk_near]) - ts) <= 0.35
            if in_frame and bool(ref_has_kp[fk_near]):
                kp_s = ref_kp[fk_near]
                th_s = float(np.linalg.norm(0.5 * (kp_s[11] + kp_s[12]) - 0.5 * (kp_s[5] + kp_s[6]))) + 1e-6
                sw_s = float(np.linalg.norm(kp_s[6] - kp_s[5])) + 1e-6
                seq[0, step_i] = float(np.clip((kp_s[sh_i, 1] - kp_s[wr_i, 1]) / th_s, -1.5, 2.0))
                seq[1, step_i] = float(np.clip((kp_s[osh_i, 1] - kp_s[owr_i, 1]) / th_s, -1.5, 2.0))
                seq[2, step_i] = float(np.clip(abs(kp_s[wr_i, 0] - kp_s[sh_i, 0]) / sw_s, 0.0, 2.5))
                seq[3, step_i] = _angle_deg(kp_s[sh_i], kp_s[el_i], kp_s[wr_i]) / 180.0
                seq[4, step_i] = float(np.mean(ref_sc[fk_near, [sh_i, el_i, wr_i]]))
            if in_frame:
                seq[5, step_i] = float(arrays["cut_score"][fk_near])
                seq[6, step_i] = float(sg.position[fk_near, 0])  # P(STANDING)
                seq[14, step_i] = 1.0 if frame_strict[fk_near, my_ai] else 0.0
                seq[15, step_i] = max(float(frame_p_pts[fk_near, oth_ai]), 0.5 if frame_has_r[fk_near, oth_ai] else 0.0)
                # 6 SoftIBJJFStateGraph belief channels (16..21)
                seq[16, step_i] = float(sg.lifecycle[fk_near, 1])  # P(ACTIVE)
                seq[17, step_i] = float(sg.lifecycle[fk_near, 2] + sg.lifecycle[fk_near, 3])  # P(PAUSED|ENDED)
                seq[18, step_i] = float(sg.position[fk_near, 3] + sg.position[fk_near, 4])  # P(GUARD|PASSING)
                seq[19, step_i] = float(sg.position[fk_near, 5] + sg.position[fk_near, 6])  # P(SIDE|KOB)
                seq[20, step_i] = float(sg.position[fk_near, 7] + sg.position[fk_near, 8])  # P(MOUNT|BACK)
                seq[21, step_i] = min(float(sg.stab_sec[fk_near]), 6.0) / 3.0  # 3.0s stabilization clock
            if step_i >= 8 and has_tile > 0:
                t_mask = np.abs(t_tiles - ts) <= half_bin
                if not np.any(t_mask):
                    near_ti = int(np.argmin(np.abs(t_tiles - ts)))
                    if abs(float(t_tiles[near_ti]) - ts) <= 0.45:
                        t_mask[near_ti] = True
                if np.any(t_mask):
                    seq[7:12, step_i] = np.mean(ps_arr[t_mask], axis=0)
                    seq[12, step_i] = 1.0
            seq[13, step_i] = math.log1p(dur) if step_i >= 8 else 0.0

        duty_cycle = n_r / max(1.0, round(dur * fps))
        core_feats = np.array([
            math.log1p(n_r), math.log1p(n_tiles), math.log1p(dur), duty_cycle, float(n_sub), max(0.0, dur - 4.5),
            has_tile, float(ps_mean[0]), float(ps_mean[1]), float(ps_mean[2]), float(ps_mean[3]), float(ps_mean[4]),
            p_pts_max, p_pts_top3, p_pts_top5, p_pts_q75, p_pts_med,
            p_pts_onset, p_pts_plateau, p_pts_release,
            math.log1p(n_pts_45), math.log1p(n_pts_70), math.log1p(max_run), p_nonpts_max, log_odds_pts,
            pv_max_conf, pv_consistency,
            mp_found_frac, float(mp_votes[0] + mp_votes[1] + mp_votes[2]), float(mp_votes[3]), float(mp_exts[5]), rtmw_hand_conf,
            float(np.mean(wr_above)), float(np.max(wr_above)), float(np.mean(elbows)) / 180.0, float(np.mean(forearm_vert)),
            float(np.mean(wr_horiz)), wr_x_std, wr_y_std, float(np.max(owr_above)), float(np.max(owr_horiz)),
            horiz_ctx_frac, parou_ctx_frac, arm_kp_conf,
            ath_contact_frac, both_upright_frac, ground_frac, takedown_trans, same_dir_frac, sam_frac, winner_prox, cut_max,
            strict_frac, math.log1p(n_strict), p_pts_strict_top3,
            dual_raise_frac, dual_strict_frac, other_p_pts_top3, other_p_adv_max,
            arm_pts_dominance, arm_height_dominance, wrists_sym_close,
        ], dtype=np.float32)

        p6_feats = np.array([
            math.log(max(0.002, med_area) / 0.03), float(np.clip(rh_vs_ath, 0.3, 3.0)), float(np.clip(rh_rel_fg_dark, 0.3, 2.0)),
            local_ath_dx, local_ath_dist, bg_above_ath, fg_below_ath, tid_share,
            log_tile_px, tile_px_extreme, alt_fg_dark_frac, torso_upright / 5.0, box_aspect / 5.0,
        ], dtype=np.float32)

        val_feats = np.array([
            math.log(max(1e-3, float(pv_wmean[0]))), math.log(max(1e-3, float(pv_wmean[1]))), math.log(max(1e-3, float(pv_wmean[2]))),
            float(pv_top5[0]), float(pv_top5[1]), float(pv_top5[2]), has_tile, mp_found_frac,
            float(mp_votes[0]), float(mp_votes[1]), float(mp_votes[2]),
            float(mp_exts[0]), float(mp_exts[1]), float(mp_exts[2]), float(mp_exts[3]), float(mp_exts[4]),
            float(np.mean(elbows)) / 180.0, float(np.mean(wr_above)), takedown_trans, same_dir_frac, ground_frac,
            sg_takedown_prior, sg_sweep_reversal, sg_pass_prior, sg_mount_back_prior, sg_standing_during,
        ], dtype=np.float32)

        core_feats = np.nan_to_num(core_feats, nan=0.0, posinf=0.0, neginf=0.0)
        p6_feats = np.nan_to_num(p6_feats, nan=0.0, posinf=0.0, neginf=0.0)
        sg_feats = np.nan_to_num(sg_feats, nan=0.0, posinf=0.0, neginf=0.0)
        val_feats = np.nan_to_num(val_feats, nan=0.0, posinf=0.0, neginf=0.0)
        seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)

        p6_outlier = bool(
            med_area < 0.0025 or (med_area < 0.0085 and rh_vs_ath < 0.75) or torso_upright < 0.8 or box_aspect < 1.35
            or (rh_vs_ath < 0.72 and local_ath_dist > 0.26)
            or bg_above_ath > 0.24 or fg_below_ath > 0.22 or alt_fg_dark_frac > 0.5
        )

        strength = (
            (0.55 * p_pts_top3 + 0.45 * float(ps_mean[0]) + 0.15 * float(mp_votes[:3].sum()))
            * (0.65 + 0.35 * strict_frac)
            * math.log1p(n_r)
            * (0.3 if p6_outlier else 1.0)
        )
        out.append(
            CandidateRaiseEpisode(
                t0=t0_ep,
                t1=t1_ep,
                dur=dur,
                n_r=n_r,
                arm=arm_str,
                has_tile=has_tile > 0,
                p6_outlier=p6_outlier,
                core_feats=core_feats,
                p6_feats=p6_feats,
                sg_feats=sg_feats,
                val_feats=val_feats,
                seq=seq,
                emb=emb_wmean,
                pv_wmean=pv_wmean,
                p_pts_mean=float(ps_mean[0]),
                stab_sec_peak=stab_peak,
                standing_during=sg_standing_during,
                paused_or_ended=sg_paused_or_ended,
                from_state=from_state,
                inferred_events_by_pts=inferred_by_pts,
                strength=strength,
                t_award=t_award,
                p_pts_top3=p_pts_top3,
                strict_frac=strict_frac,
                dual_strict_frac=dual_strict_frac,
            )
        )
    return out, sg


# ----------------------------------------------------------------- 3. Pure-NumPy 1D Dilated TCN + Trajectory Classifier
def conv1d_dilated_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int) -> np.ndarray:
    """Bit-exact pure-NumPy match for `torch.nn.Conv1d(..., kernel_size=3, dilation=d, padding=d)` (zero-padded)."""
    # x: (B, C_in, L), weight: (C_out, C_in, 3), bias: (C_out,)
    d = int(dilation)
    xp = np.pad(x, ((0, 0), (0, 0), (d, d)), mode="constant", constant_values=0.0)
    out = (
        np.einsum("oi,bil->bol", weight[:, :, 0], xp[:, :, : -2 * d], optimize=True)
        + np.einsum("oi,bil->bol", weight[:, :, 1], xp[:, :, d:-d], optimize=True)
        + np.einsum("oi,bil->bol", weight[:, :, 2], xp[:, :, 2 * d :], optimize=True)
        + bias[None, :, None]
    )
    return out.astype(np.float32)


@dataclass
class NumpyTemporalEpisodeClassifier:
    """Pure-NumPy runtime inference for `TemporalEpisodeNet` exported `.npz` checkpoints."""

    weights: dict[str, np.ndarray]
    meta: dict[str, Any]

    @classmethod
    def load(cls, path: Path | str) -> NumpyTemporalEpisodeClassifier:
        with np.load(str(path), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "meta_json"}
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8")) if "meta_json" in z.files else {}
        return cls(weights=arrays, meta=meta)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self.weights)
        payload["meta_json"] = np.frombuffer(json.dumps(self.meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(str(p), **payload)

    def predict_episodes(self, episodes: list[CandidateRaiseEpisode]) -> list[np.ndarray]:
        """Returns calibrated 4-way point posteriors `[p_0, p_2, p_3, p_4]` for each episode."""
        if not episodes:
            return []
        use_p6 = bool(self.meta.get("use_p6", True))
        use_sg = bool(self.meta.get("use_sg", True))
        use_tcn = bool(self.meta.get("use_tcn", True))
        emb_dim = int(self.meta.get("emb_dim", 0))

        seq_base_ch = int(self.meta.get("seq_base_channels", SEQ_BASE_CHANNELS))
        val_res_scale = float(self.meta.get("val_residual_scale", 0.55))

        tab_list = []
        seq_list = []
        val_list = []
        for ep in episodes:
            parts_ep = [ep.core_feats]
            if use_p6:
                parts_ep.append(ep.p6_feats)
            if use_sg:
                parts_ep.append(ep.sg_feats)
            tab_list.append(np.concatenate(parts_ep))
            sq = ep.seq if use_sg else ep.seq[:seq_base_ch]
            seq_list.append(sq)
            vf = ep.val_feats if use_sg else ep.val_feats[:21]
            val_list.append(vf)

        x_tab_raw = np.stack(tab_list).astype(np.float32)
        mu = self.weights["tab_mu"].astype(np.float32)
        sd = self.weights["tab_sd"].astype(np.float32)
        x_tab = (x_tab_raw - mu) / sd
        x_seq = np.stack(seq_list).astype(np.float32)
        x_val = np.stack(val_list).astype(np.float32)

        feat_parts = [x_tab]
        if use_tcn:
            h1 = _silu(conv1d_dilated_np(x_seq, self.weights["conv1_w"], self.weights["conv1_b"], dilation=1))
            h2 = _silu(conv1d_dilated_np(h1, self.weights["conv2_w"], self.weights["conv2_b"], dilation=2) + h1)
            h3 = _silu(conv1d_dilated_np(h2, self.weights["conv3_w"], self.weights["conv3_b"], dilation=4))
            h_act = h3[:, :, 8:]
            feat_parts.append(np.mean(h_act, axis=2))
            feat_parts.append(np.max(h_act, axis=2))

        x_emb_proj = None
        if emb_dim > 0:
            pca_mean = self.weights["pca_mean"].astype(np.float32)
            pca_comp = self.weights["pca_comp"].astype(np.float32)
            embs = []
            for ep in episodes:
                if ep.has_tile:
                    embs.append(((ep.emb[None, :] - pca_mean) @ pca_comp)[0])
                else:
                    embs.append(np.zeros(emb_dim, dtype=np.float32))
            x_emb_proj = np.stack(embs).astype(np.float32)
            feat_parts.append(x_emb_proj)

        z = np.concatenate(feat_parts, axis=1)
        h_det = _silu(z @ self.weights["fc1_w"].T + self.weights["fc1_b"])
        det_logits = (h_det @ self.weights["fc_det_w"].T + self.weights["fc_det_b"]).reshape(-1)
        q_raw = np.asarray(_sigmoid(det_logits), dtype=np.float32)

        v_in = np.concatenate([x_val, x_emb_proj], axis=1) if x_emb_proj is not None else x_val
        prior_logits = x_val[:, :3] * x_val[:, 6:7]
        val_logits = prior_logits + val_res_scale * (v_in @ self.weights["fc_val_w"].T + self.weights["fc_val_b"])
        v_probs = _softmax(val_logits, axis=-1).astype(np.float32)

        alpha = float(self.meta.get("cal_alpha", 1.0))
        beta = float(self.meta.get("cal_beta", 0.0))
        q_floor = float(self.meta.get("q_floor", 0.10))

        raw_p4 = [
            np.array([1.0 - float(q_raw[i]), float(q_raw[i] * v_probs[i, 0]), float(q_raw[i] * v_probs[i, 1]), float(q_raw[i] * v_probs[i, 2])], dtype=np.float32)
            for i in range(len(episodes))
        ]
        return apply_logit_calibration(raw_p4, alpha=alpha, beta=beta, q_floor=q_floor)


# ------------------------------------------------------- 4. Pillar 5 Soft State-Graph Potentials & Exact DP Decoder
def apply_logit_calibration(
    p4_list: list[np.ndarray],
    alpha: float = 1.0,
    beta: float = 0.0,
    q_floor: float = 0.10,
) -> list[np.ndarray]:
    """Applies temperature/bias calibration `sigmoid(alpha * logit(q) + beta)` and suppresses sub-floor micro-noise."""
    out: list[np.ndarray] = []
    for p4 in p4_list:
        raw_p0 = float(p4[0]) if np.isfinite(p4[0]) else 1.0
        q = float(np.clip(1.0 - raw_p0, 1e-5, 1.0 - 1e-5))
        logit = math.log(q / (1.0 - q))
        z_cal = float(np.clip(alpha * logit + beta, -20.0, 20.0))
        q_cal = 1.0 / (1.0 + math.exp(-z_cal))
        if q_cal < q_floor:
            q_cal = 0.0
        v_sum = float(np.sum(p4[1:4]))
        v_dist = (np.asarray(p4[1:4], dtype=np.float32) / v_sum) if v_sum > 1e-8 else np.full(3, 1.0 / 3, dtype=np.float32)
        out.append(
            np.array(
                [1.0 - q_cal, q_cal * float(v_dist[0]), q_cal * float(v_dist[1]), q_cal * float(v_dist[2])],
                dtype=np.float32,
            )
        )
    return out


def apply_soft_state_graph_potentials(
    clusters: list[dict[str, Any]],
    episodes: list[CandidateRaiseEpisode],
    state_graph: StateGraphTrajectory | None,
    *,
    dup_pin_discount: float = 0.45,
    standing_high_pts_discount: float = 0.35,
) -> list[dict[str, Any]]:
    """Soft IBJJF v6.1 rulebook transition potentials over ordered arm clusters (never hard-zeros clear raises).

    1. Standing legality prior (IBJJF Art. 4): While both athletes remain continuously standing upright
       (`standing_during > 0.78`), `+3` pass and `+4` mount/back are biomechanically implausible; their
       relative value mass softly shifts toward `+2` / `0` without hard-zeroing missing-pose frames.
    2. Consecutive duplicate dominant-pin rescore prior (IBJJF Art. 4.2/4.4/4.5): If the same arm just
       scored `+3` (`SIDE_CONTROL`) or `+4` (`MOUNT`/`BACK_CONTROL`) with probability >= 0.55 and a second
       cluster follows within 16s with low intervening `reset_evidence` (< 0.35: no guard recovery, no
       scramble, no standing reset, no Parou, no top swap), duplicate pin odds are softly discounted.
    """
    if not clusters:
        return []
    adjusted: list[dict[str, Any]] = []
    prev_t0: float | None = None
    prev_pin_val: int | None = None
    prev_q: float = 0.0

    for cl in clusters:
        p4 = np.asarray(cl["p4"], dtype=np.float64).copy()
        q = 1.0 - float(p4[0])
        ei = int(cl["best_ei"])
        ep = episodes[ei] if 0 <= ei < len(episodes) else None

        if ep is not None and q > 0.0:
            # 1) Soft standing legality potential
            if ep.standing_during > 0.78:
                p4[2] *= standing_high_pts_discount  # +3
                p4[3] *= standing_high_pts_discount  # +4
                p4[0] = max(0.0, 1.0 - float(np.sum(p4[1:4])))

            # 2) Soft duplicate dominant-pin rescore potential when zero intervening escape/reset occurred
            top_val = int(np.argmax(p4[1:4])) + 2
            if (
                state_graph is not None
                and prev_t0 is not None
                and prev_pin_val in (3, 4)
                and prev_q >= 0.50
                and top_val == prev_pin_val
                and (ep.t0 - prev_t0) < 16.0
            ):
                reset_ev = state_graph.reset_evidence_between(prev_t0, ep.t0)
                if reset_ev < 0.38:
                    # Smoothly interpolate discount by reset_ev; high visual confidence (>0.88) resists over-suppression
                    scale = dup_pin_discount + (1.0 - dup_pin_discount) * (reset_ev / 0.38)
                    if q > 0.88:
                        scale = max(scale, 0.75)
                    p4[1:4] *= scale
                    p4[0] = 1.0 - float(np.sum(p4[1:4]))

        s = float(np.sum(p4))
        if s > 1e-9:
            p4 /= s
        new_cl = {**cl, "p4": p4}
        adjusted.append(new_cl)

        cur_q = 1.0 - float(p4[0])
        if cur_q >= 0.40:
            prev_t0 = float(cl["t0"])
            prev_pin_val = int(np.argmax(p4[1:4])) + 2
            prev_q = cur_q

    return adjusted


def apply_cross_arm_cooccurrence_potentials(
    r_clusters: list[dict[str, Any]],
    l_clusters: list[dict[str, Any]],
    *,
    cooccur_sec: float = 2.0,
    suppress_strength: float = 0.72,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Discounts simultaneous dual-arm point co-occurrence within `cooccur_sec` (IBJJF single-scorer rule)."""
    if not r_clusters or not l_clusters:
        return r_clusters, l_clusters
    r_out = [{**c, "p4": np.asarray(c["p4"], dtype=np.float64).copy()} for c in r_clusters]
    l_out = [{**c, "p4": np.asarray(c["p4"], dtype=np.float64).copy()} for c in l_clusters]
    for rc in r_out:
        qr = 1.0 - float(rc["p4"][0])
        if qr <= 0.05:
            continue
        for lc in l_out:
            ql = 1.0 - float(lc["p4"][0])
            if ql <= 0.05:
                continue
            dt = abs(float(rc["t0"]) - float(lc["t0"]))
            if dt <= cooccur_sec:
                prox = 1.0 - 0.5 * (dt / max(1e-4, cooccur_sec))
                if qr >= ql:
                    scale = max(0.10, 1.0 - suppress_strength * qr * prox)
                    lc["p4"][1:4] *= scale
                    lc["p4"][0] = 1.0 - float(np.sum(lc["p4"][1:4]))
                else:
                    scale = max(0.10, 1.0 - suppress_strength * ql * prox)
                    rc["p4"][1:4] *= scale
                    rc["p4"][0] = 1.0 - float(np.sum(rc["p4"][1:4]))
    return r_out, l_out


def cluster_arm_episodes(
    arm_eps: list[tuple[int, float, np.ndarray]],
    refractory_sec: float = 3.6,
    diff_val_refractory_sec: float | None = 2.6,
) -> list[dict[str, Any]]:
    """Value-aware 1D Peak-Anchored NMS clustering respecting IBJJF 3.0s positional progression combos.

    Anchors clusters on detection-probability peaks rather than single-linkage chaining so intervening
    low-probability flickers never chain separate raises together, while allowing rapid IBJJF positional
    progressions (such as +2 Sweep/Takedown or +3 Guard Pass into +4 Mount/Back) once >= 2.6s apart.
    """
    if not arm_eps:
        return []
    diff_sec = (
        min(refractory_sec, float(diff_val_refractory_sec))
        if diff_val_refractory_sec is not None
        else refractory_sec
    )
    ranked = sorted(arm_eps, key=lambda x: (-(1.0 - float(x[2][0])), x[1]))
    kept: list[dict[str, Any]] = []
    for ei, t0, p4 in ranked:
        p4_arr = np.asarray(p4, dtype=np.float64)
        v_cur = int(np.argmax(p4_arr[1:4]))
        conflict = False
        for c in kept:
            v_c = int(np.argmax(c["p4"][1:4]))
            win_sec = refractory_sec if v_cur == v_c else diff_sec
            if abs(t0 - float(c["t0"])) < win_sec:
                conflict = True
                break
        if not conflict:
            kept.append({"best_ei": ei, "t0": t0, "p4": p4_arr})
    kept.sort(key=lambda c: float(c["t0"]))
    return kept


def exact_dp_arm_posterior(clusters: list[dict[str, Any]], max_pts: int = 36) -> np.ndarray:
    """Exact 1D discrete convolution of `{0, 2, 3, 4}` episode point distributions (`P(1) == 0` always)."""
    dp = np.zeros(max_pts + 1, dtype=np.float64)
    dp[0] = 1.0
    for cl in clusters:
        p0, p2, p3, p4 = (float(x) for x in cl["p4"])
        if p0 >= 0.999999:
            continue
        nxt = p0 * dp
        nxt[2:] += p2 * dp[:-2]
        nxt[3:] += p3 * dp[:-3]
        nxt[4:] += p4 * dp[:-4]
        rem = 1.0 - float(np.sum(nxt))
        if rem > 0.0:
            nxt[-1] += rem
        dp = nxt
    s = float(np.sum(dp))
    if s > 0:
        dp /= s
    dp[1] = 0.0
    return dp


def legal_median(dist: np.ndarray) -> int:
    """Exact Bayes-optimal L1 point estimator restricted to legal IBJJF point totals `{0, 2, 3, 4, 5, ...}`."""
    cdf = np.cumsum(dist)
    m = int(np.searchsorted(cdf, 0.5 * float(cdf[-1])))
    m = min(m, len(dist) - 1)
    if m != 1:
        return m
    vals = np.arange(len(dist), dtype=np.float64)
    r0 = float(np.sum(dist * vals))
    r2 = float(np.sum(dist * np.abs(vals - 2.0))) if len(dist) > 2 else float("inf")
    return 0 if r0 <= r2 else 2


_PRECOMP_VALS = np.arange(256, dtype=np.float64)


def decode_joint_order_bayes(p_r: np.ndarray, p_l: np.ndarray) -> tuple[int, int]:
    """Exact Bayes-optimal integer pair `(pts_right, pts_left)` minimizing `E[pts_mae_best_side]`.

    By the Rearrangement Inequality, for any `a >= b` and `(R, L)`:
      `min(|a - R| + |b - L|, |a - L| + |b - R|) == |a - max(R, L)| + |b - min(R, L)|`.
    For independent `R ~ p_r` and `L ~ p_l`, the exact order-statistic CDFs in `O(N)` are
      `F_max(k) = F_R(k) * F_L(k)` and `F_min(k) = 1 - (1 - F_R(k)) * (1 - F_L(k))`.
    """
    n = len(p_r)
    cdf_r = np.cumsum(p_r)
    cdf_l = np.cumsum(p_l)
    cdf_u = cdf_r * cdf_l
    cdf_v = 1.0 - (1.0 - cdf_r) * (1.0 - cdf_l)
    a_star = min(n - 1, int(np.searchsorted(cdf_u, 0.5)))
    if a_star == 1:
        p_u = np.diff(np.concatenate([[0.0], cdf_u]))
        a_star = legal_median(p_u)
    b_raw = min(n - 1, int(np.searchsorted(cdf_v, 0.5)))
    if b_raw == 1:
        p_v = np.diff(np.concatenate([[0.0], cdf_v]))
        b_raw = legal_median(p_v)
    b_star = min(a_star, b_raw)
    if b_star == 1:
        b_star = 0
    vals = _PRECOMP_VALS[:n] if n <= len(_PRECOMP_VALS) else np.arange(n, dtype=np.float64)
    mean_r = float(np.dot(p_r, vals))
    mean_l = float(np.dot(p_l, vals))
    return (a_star, b_star) if mean_r >= mean_l else (b_star, a_star)


# --------------------------------------------------------------------------- End-to-End Bout Scoring Entrypoint
@dataclass
class TemporalDecoderSettings:
    """Configuration for `score_bout_with_temporal_decoder`."""

    decoder: str = "joint_bayes"  # "joint_bayes" | "marginal_median" | "hard_sum"
    event_threshold: float | None = None
    refractory_sec: float = 3.6
    diff_val_refractory_sec: float = 2.6
    merge_gap_sec: float = 1.6
    use_state_graph_potentials: bool = True
    use_cross_arm_potentials: bool = True
    dup_pin_discount: float = 0.45
    standing_high_pts_discount: float = 0.35


def _episode_award_time(ep: CandidateRaiseEpisode) -> float:
    return float(ep.t_award) if ep.t_award > 0.0 else float(ep.t0)


def build_tally_from_episode_posteriors(
    bf: BoutFeatures,
    episodes: list[CandidateRaiseEpisode],
    p4_list: list[np.ndarray],
    state_graph: StateGraphTrajectory,
    settings: TemporalDecoderSettings | None = None,
    *,
    default_event_threshold: float = 0.42,
) -> tuple[CascadedMatchTally, dict[str, Any]]:
    """Decodes final IBJJF tally, timestamped `CascadedRefEvent`s, and IBJJF v6.1 `state_transitions`."""
    cfg = settings or TemporalDecoderSettings()
    thr = float(cfg.event_threshold) if cfg.event_threshold is not None else float(default_event_threshold)

    r_raw = [(i, _episode_award_time(episodes[i]), p4_list[i]) for i in range(len(episodes)) if episodes[i].arm == "right"]
    l_raw = [(i, _episode_award_time(episodes[i]), p4_list[i]) for i in range(len(episodes)) if episodes[i].arm == "left"]
    r_cl = cluster_arm_episodes(r_raw, refractory_sec=cfg.refractory_sec, diff_val_refractory_sec=cfg.diff_val_refractory_sec)
    l_cl = cluster_arm_episodes(l_raw, refractory_sec=cfg.refractory_sec, diff_val_refractory_sec=cfg.diff_val_refractory_sec)

    if cfg.use_cross_arm_potentials:
        r_cl, l_cl = apply_cross_arm_cooccurrence_potentials(r_cl, l_cl)

    if cfg.use_state_graph_potentials:
        r_cl = apply_soft_state_graph_potentials(
            r_cl, episodes, state_graph,
            dup_pin_discount=cfg.dup_pin_discount,
            standing_high_pts_discount=cfg.standing_high_pts_discount,
        )
        l_cl = apply_soft_state_graph_potentials(
            l_cl, episodes, state_graph,
            dup_pin_discount=cfg.dup_pin_discount,
            standing_high_pts_discount=cfg.standing_high_pts_discount,
        )

    point_events: list[CascadedRefEvent] = []
    point_transitions: list[dict[str, Any]] = []

    for arm_name, cls in (("right", r_cl), ("left", l_cl)):
        for cl in cls:
            q = 1.0 - float(cl["p4"][0])
            if q >= thr:
                pts_val = int(np.argmax(cl["p4"][1:4])) + 2
                ei = int(cl["best_ei"])
                ep = episodes[ei]
                t_ev = _episode_award_time(ep)
                ev_name, to_state = ep.inferred_events_by_pts.get(pts_val, ("SWEEP", "GUARD"))
                point_events.append(
                    CascadedRefEvent(
                        t_start=round(t_ev, 2),
                        t_end=round(max(t_ev, ep.t1), 2),
                        duration_sec=round(ep.dur, 2),
                        kind=POINT_KIND_BY_VAL[pts_val],
                        arm=arm_name,
                        confidence=round(q, 3),
                    )
                )
                point_transitions.append({
                    "t_sec": round(t_ev, 2),
                    "from_state": ep.from_state,
                    "to_state": to_state,
                    "event": ev_name,
                    "pts": pts_val,
                    "arm": arm_name,
                    "confidence": round(q, 3),
                    "stabilization_sec": round(ep.stab_sec_peak, 2),
                    "rule_article": RULE_ARTICLE_BY_EVENT[ev_name],
                })

    point_events.sort(key=lambda e: e.t_start)
    all_events = sorted([*point_events, *(state_graph.non_point_events or [])], key=lambda e: e.t_start)
    all_transitions = sorted([*point_transitions, *(state_graph.non_point_transitions or [])], key=lambda tr: float(tr["t_sec"]))

    p_r = exact_dp_arm_posterior(r_cl)
    p_l = exact_dp_arm_posterior(l_cl)
    if cfg.decoder == "hard_sum":
        pts_r = sum(int(tr["pts"]) for tr in point_transitions if tr["arm"] == "right")
        pts_l = sum(int(tr["pts"]) for tr in point_transitions if tr["arm"] == "left")
    elif cfg.decoder == "marginal_median":
        pts_r, pts_l = legal_median(p_r), legal_median(p_l)
    else:
        pts_r, pts_l = decode_joint_order_bayes(p_r, p_l)

    F = bf.n_frames
    ref_tid = bf.arrays["ref_tid"]
    ref_vis = int(np.sum(ref_tid >= 0))
    tally = CascadedMatchTally(
        pts_right=int(pts_r),
        pts_left=int(pts_l),
        adv_right=int(state_graph.adv_right),
        adv_left=int(state_graph.adv_left),
        pen_right=int(state_graph.pen_right),
        pen_left=int(state_graph.pen_left),
        dq=False,
        parou_count=int(state_graph.parou_count),
        deduction_count=0,
        ref_visible_pct=round(100.0 * ref_vis / max(1, F), 1),
        frames_processed=F,
        rtmw_calls=ref_vis,
        events=all_events,
        state_transitions=all_transitions,
    )
    extras = {
        "n_episodes": len(episodes),
        "n_clusters_right": len(r_cl),
        "n_clusters_left": len(l_cl),
        "posterior_mean_right": round(float(np.sum(p_r * np.arange(len(p_r)))), 3),
        "posterior_mean_left": round(float(np.sum(p_l * np.arange(len(p_l)))), 3),
        "p_zero_right": round(float(p_r[0]), 4),
        "p_zero_left": round(float(p_l[0]), 4),
        "event_threshold": round(thr, 3),
        "decoder": cfg.decoder,
    }
    return tally, extras


def score_bout_with_temporal_decoder(
    bf: BoutFeatures,
    classifier: NumpyTemporalEpisodeClassifier,
    settings: TemporalDecoderSettings | None = None,
) -> tuple[CascadedMatchTally, dict[str, Any]]:
    """Scores one `BoutFeatures` instance end-to-end on CPU using `SoftIBJJFStateGraph` + TCN + Exact DP."""
    cfg = settings or TemporalDecoderSettings()
    fps = float(bf.meta.get("fps", 6.0))
    sg = SoftIBJJFStateGraph.run_on_arrays(bf.arrays, bf.frame_hw, fps=fps)
    episodes, _ = extract_candidate_episodes(
        bf.arrays, bf.frame_hw, fps=fps, state_graph=sg, merge_gap_sec=cfg.merge_gap_sec
    )
    p4_list = classifier.predict_episodes(episodes)
    default_thr = float(classifier.meta.get("event_threshold", 0.42))
    return build_tally_from_episode_posteriors(
        bf, episodes, p4_list, sg, cfg, default_event_threshold=default_thr
    )
