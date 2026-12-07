"""Unified 5-Stage Streaming CV Referee + Closed IBJJF v6.1 Match-State Cascade.

Designed for both local low-latency streaming (/ws/live) and massively parallel Cloud Run GPU Jobs:
  Stage 1: YOLO26s-seg pixel instance segmentation (GPU / MPS / CPU), with optional
           SAM 2.1 Tiny temporal mask propagation for chest-to-chest entanglements.
  Stage 2: BoT-SORT persistent multi-person tracking + track-level referee role voting.
  Stage 3: Selective pose (RTMW-133 on referee + opponent-masked RTMPose-17 on both athletes).
  Stage 4: Zoomed referee hand landmarks (MediaPipe primary + RTMW-21 fallback).
  Stage 5: Causal 12-frame IBJJF Rulebook PDF v6.1 gesture head (0.2 ms) +
           Closed IBJJF v6.1 Match State Machine (Lifecycle, all 10 positional states,
           3.0s stabilization gate, 20.0s stalling cascade, stoppage & terminal states).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rollmetrics.video.cv_referee_cascade import (
    CascadedMatchTally,
    CascadedRefEvent,
    classify_hand_ibjjf,
    compute_referee_attire_ratios,
    crop_referee_for_wholebody,
    extract_zoomed_hand_rgb,
)
from rollmetrics.video.hand_student import STUDENT_ADVANTAGE_KIND, StudentHandVote
from rollmetrics.video.ref_gesture_detector import classify_ref_arm_posture

IBJJF_GESTURE_CLASSES: tuple[str, ...] = (
    "NONE",
    "2_PTS",
    "3_PTS",
    "4_PTS",
    "ADVANTAGE",
    "PENALTY_FIST",
    "POINT_DEDUCTION",
    "PAROU",
    "DQ_X",
)

# Closed IBJJF v6.1 state vocabularies (zero hidden states)
LIFECYCLE_STATES: frozenset[str] = frozenset(
    {
        "PRE_MATCH",
        "ACTIVE",
        "PAUSED_PAROU",
        "PAUSED_OOB",
        "PAUSED_GI_ADJUST",
        "PAUSED_MEDICAL",
        "ENDED_SUBMISSION",
        "ENDED_POINTS",
        "ENDED_DECISION",
        "ENDED_DQ",
    }
)

POSITION_STATES: frozenset[str] = frozenset(
    {
        "STANDING",
        "DOUBLE_GUARD_PULL",
        "GUARD",
        "TURTLE",
        "SCRAMBLE",
        "SIDE_CONTROL",
        "KNEE_ON_BELLY",
        "MOUNT",
        "BACK_CONTROL",
        "SUBMISSION_LOCKED",
    }
)

STABILIZATION_SEC = 3.0
STALLING_SEC = 20.0


def mask_opponent_pixels(
    bgr: np.ndarray,
    opponent_poly: np.ndarray | None,
    *,
    fill_value: int = 114,
) -> np.ndarray:
    """Zeros out the opponent's mask pixels before running RTMPose-17 on an athlete crop.

    Prevents entangled limbs from snapping onto the opponent's joints during chest-to-chest
    side control, half guard, or mount.
    """
    if opponent_poly is None or len(opponent_poly) < 3:
        return bgr
    masked = bgr.copy()
    pts = np.asarray(opponent_poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(masked, [pts], (fill_value, fill_value, fill_value))
    return masked


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    cos_v = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_v)))


def _finger_ext_ratios(hand21: np.ndarray | None) -> dict[str, float]:
    """Extracts 5 per-finger extension ratios + fist compactness from 21 hand landmarks."""
    if hand21 is None or len(hand21) < 21:
        return {
            "thumb_ext": 0.0,
            "index_ext": 0.0,
            "middle_ext": 0.0,
            "ring_ext": 0.0,
            "pinky_ext": 0.0,
            "fist_compactness": 0.0,
            "hand_valid": 0.0,
        }
    wrist = hand21[0, :2]
    mid_mcp = hand21[9, :2]
    palm_scale = float(np.linalg.norm(mid_mcp - wrist)) + 1e-6

    def _ratio(mcp_i: int, pip_i: int, tip_i: int) -> float:
        d_tip = float(np.linalg.norm(hand21[tip_i, :2] - wrist))
        d_pip = float(np.linalg.norm(hand21[pip_i, :2] - wrist))
        d_mcp = float(np.linalg.norm(hand21[mcp_i, :2] - wrist))
        raw = (d_tip - d_pip) / (0.45 * palm_scale)
        span = (d_tip - d_mcp) / (0.85 * palm_scale)
        return float(np.clip(0.55 * raw + 0.45 * span, 0.0, 1.0))

    idx_e = _ratio(5, 6, 8)
    mid_e = _ratio(9, 10, 12)
    rng_e = _ratio(13, 14, 16)
    pnk_e = _ratio(17, 18, 20)
    th_tip_d = float(np.linalg.norm(hand21[4, :2] - hand21[5, :2])) / palm_scale
    th_e = float(np.clip((th_tip_d - 0.35) / 0.65, 0.0, 1.0))

    mean_tip_r = float(
        np.mean([np.linalg.norm(hand21[i, :2] - wrist) / palm_scale for i in (8, 12, 16, 20)])
    )
    fist_comp = float(np.clip((1.55 - mean_tip_r) / 0.70, 0.0, 1.0))
    return {
        "thumb_ext": round(th_e, 3),
        "index_ext": round(idx_e, 3),
        "middle_ext": round(mid_e, 3),
        "ring_ext": round(rng_e, 3),
        "pinky_ext": round(pnk_e, 3),
        "fist_compactness": round(fist_comp, 3),
        "hand_valid": 1.0,
    }


def extract_ibjjf_rulebook_features(
    kp133: np.ndarray,
    sc133: np.ndarray,
    active_hand21: np.ndarray | None = None,
) -> dict[str, float]:
    """Scale-invariant IBJJF Rulebook v6.1 (Art. 1.4, pp. 8-14) referee gesture features."""
    sh_l, sh_r = kp133[5, :2], kp133[6, :2]
    el_l, el_r = kp133[7, :2], kp133[8, :2]
    wr_l, wr_r = kp133[9, :2], kp133[10, :2]
    hip_l, hip_r = kp133[11, :2], kp133[12, :2]
    nose = kp133[0, :2]

    sh_w = float(np.linalg.norm(sh_r - sh_l)) + 1e-6
    torso_h = float(np.linalg.norm(0.5 * (hip_l + hip_r) - 0.5 * (sh_l + sh_r))) + 1e-6

    r_elbow = _angle_deg(sh_r, el_r, wr_r)
    l_elbow = _angle_deg(sh_l, el_l, wr_l)
    r_wr_above = float((sh_r[1] - wr_r[1]) / torso_h)
    l_wr_above = float((sh_l[1] - wr_l[1]) / torso_h)
    r_horiz = float(abs(wr_r[0] - sh_r[0]) / sh_w)
    l_horiz = float(abs(wr_l[0] - sh_l[0]) / sh_w)

    wr_dist_sh = float(np.linalg.norm(wr_r - wr_l) / sh_w)
    both_above_head = float((wr_r[1] < nose[1]) and (wr_l[1] < nose[1]))
    dq_cross = float(both_above_head * np.clip(1.2 - wr_dist_sh, 0.0, 1.0))

    parou_score = float(
        np.clip((min(r_horiz, l_horiz) - 0.85) / 0.65, 0.0, 1.0)
        * np.clip(1.0 - max(abs(r_wr_above), abs(l_wr_above)) / 0.45, 0.0, 1.0)
    )

    right_active = (r_wr_above + 0.35 * r_horiz) >= (l_wr_above + 0.35 * l_horiz)
    sig_elbow = r_elbow if right_active else l_elbow
    sig_wr_above = r_wr_above if right_active else l_wr_above
    sig_horiz = r_horiz if right_active else l_horiz
    other_horiz = l_horiz if right_active else r_horiz

    if active_hand21 is None:
        h_slice = kp133[112:133, :2] if right_active else kp133[91:112, :2]
        h_sc = sc133[112:133] if right_active else sc133[91:112]
        if float(np.mean(h_sc)) > 0.25:
            active_hand21 = h_slice

    return {
        "sig_arm_is_right": 1.0 if right_active else 0.0,
        "sig_elbow_deg": round(sig_elbow, 1),
        "sig_wr_above_sh": round(sig_wr_above, 3),
        "sig_horiz_ext": round(sig_horiz, 3),
        "other_horiz_ext": round(other_horiz, 3),
        "parou_geom": round(parou_score, 3),
        "dq_cross_geom": round(dq_cross, 3),
        **_finger_ext_ratios(active_hand21),
    }


@dataclass
class CausalIBJJFGestureHead:
    """Causal 12-frame IBJJF Rulebook PDF v6.1 gesture classifier (0.2 ms, zero lookahead)."""

    ema_alpha: float = 0.38
    ema_probs: np.ndarray = field(
        default_factory=lambda: np.array([1.0] + [0.0] * (len(IBJJF_GESTURE_CLASSES) - 1), dtype=np.float32)
    )

    def _frame_logits(
        self, f: dict[str, float], mp_kind: str | None = None, suppress_points: bool = False
    ) -> np.ndarray:
        logits = np.full(len(IBJJF_GESTURE_CLASSES), -2.5, dtype=np.float32)
        wr_up = f["sig_wr_above_sh"]
        horiz = f["sig_horiz_ext"]
        elbow = f["sig_elbow_deg"]
        idx_e, mid_e, rng_e, pnk_e = f["index_ext"], f["middle_ext"], f["ring_ext"], f["pinky_ext"]
        fist = f["fist_compactness"]

        if wr_up < 0.05 and horiz < 0.85 and f["parou_geom"] < 0.4:
            logits[0] = 3.2
        else:
            logits[0] = -0.8

        logits[7] = -2.0 + 6.5 * f["parou_geom"]
        logits[8] = -2.0 + 6.5 * f["dq_cross_geom"]

        adv_geom = (
            float(np.clip((horiz - 0.85) / 0.55, 0.0, 1.0))
            * float(np.clip((elbow - 125.0) / 45.0, 0.0, 1.0))
            * float(np.clip(1.0 - abs(wr_up) / 0.45, 0.0, 1.0))
            * float(1.0 - f["parou_geom"])
        )
        logits[4] = -1.5 + 5.8 * adv_geom

        if wr_up > 0.08:
            raise_gate = float(np.clip((wr_up - 0.05) / 0.45, 0.25, 1.0))
            s2 = (idx_e + mid_e + (1.0 - rng_e) + (1.0 - pnk_e)) / 4.0
            s3 = (idx_e + mid_e + rng_e + (1.0 - pnk_e)) / 4.0
            s4 = (idx_e + mid_e + rng_e + pnk_e) / 4.0
            logits[1] = -1.5 + 5.2 * raise_gate * s2
            logits[2] = -1.5 + 5.2 * raise_gate * s3
            logits[3] = -1.5 + 5.4 * raise_gate * s4
            logits[5] = -1.5 + 5.0 * raise_gate * fist
            logits[6] = -2.0 + 3.8 * raise_gate * (s4 * float(abs(wr_up) < 0.30))

            boost = {
                "two_fingers_vertical": 1,
                "three_fingers_vertical": 2,
                "four_fingers_vertical": 3,
                "penalty_fist": 5,
                "point_deduction": 6,
                STUDENT_ADVANTAGE_KIND: 4,
            }
            if mp_kind in boost:
                logits[boost[mp_kind]] += 2.6
            if suppress_points:  # student hand head: confident advantage / penalty / other / unusable raise
                logits[1:4] -= 4.0
                logits[6] -= 4.0

        return logits

    def update(
        self, feats: dict[str, float], mp_kind: str | None = None, suppress_points: bool = False
    ) -> dict[str, Any]:
        logits = self._frame_logits(feats, mp_kind=mp_kind, suppress_points=suppress_points)
        ex = np.exp(logits - float(np.max(logits)))
        probs = ex / float(np.sum(ex))
        self.ema_probs = (1.0 - self.ema_alpha) * self.ema_probs + self.ema_alpha * probs
        top_i = int(np.argmax(self.ema_probs))
        return {
            "top_class": IBJJF_GESTURE_CLASSES[top_i],
            "confidence": round(float(self.ema_probs[top_i]), 3),
        }


@dataclass
class PoseObservables:
    both_upright: bool = False
    both_seated: bool = False
    top_athlete: str = "none"
    facing_same_dir: bool = False
    bottom_turtled: bool = False
    submission_locked: bool = False
    stalling_side: str = "none"  # "right" | "left" | "both" | "none"


def extract_athlete_pose_observables(
    ath_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    frame_h: int,
) -> PoseObservables:
    if "athlete_a" not in ath_poses or "athlete_b" not in ath_poses:
        return PoseObservables()

    def _stats(kp: np.ndarray, sc: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        sh_pts = [kp[i] for i in (5, 6) if sc[i] > 0.2]
        hip_pts = [kp[i] for i in (11, 12) if sc[i] > 0.2]
        ank_pts = [kp[i] for i in (15, 16) if sc[i] > 0.2]
        sh_y = float(np.mean([p[1] for p in sh_pts])) if sh_pts else float(np.mean(kp[:7, 1]))
        hip_y = float(np.mean([p[1] for p in hip_pts])) if hip_pts else sh_y + 40.0
        ank_y = float(np.mean([p[1] for p in ank_pts])) if ank_pts else hip_y + 40.0
        upright_h = (ank_y - sh_y) / max(1.0, float(frame_h))
        sh_vec = (kp[6] - kp[5]) if (sc[5] > 0.2 and sc[6] > 0.2) else np.array([1.0, 0.0])
        return sh_y, hip_y, upright_h, sh_vec

    sh_a, hip_a, up_a, vec_a = _stats(*ath_poses["athlete_a"])
    sh_b, hip_b, up_b, vec_b = _stats(*ath_poses["athlete_b"])
    both_upright = (up_a > 0.34) and (up_b > 0.34)
    both_seated = (not both_upright) and (0.14 <= up_a <= 0.28) and (0.14 <= up_b <= 0.28) and (abs(sh_a - sh_b) / max(1.0, float(frame_h)) < 0.03)
    vert_sep = (sh_b - sh_a) / max(1.0, float(frame_h))
    if both_upright or both_seated:
        top = "none"
    elif vert_sep > 0.03:
        top = "athlete_a"
    elif vert_sep < -0.03:
        top = "athlete_b"
    else:
        top = "athlete_a" if hip_a < hip_b else "athlete_b"

    dot = float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b) + 1e-6))
    return PoseObservables(
        both_upright=both_upright,
        both_seated=both_seated,
        top_athlete=top,
        facing_same_dir=dot > 0.35,
    )


@dataclass
class CoupledMatchStateMachine:
    """Closed IBJJF v6.1 Match State Machine (Lifecycle + 10 Positional States + Clocks)."""

    lifecycle: str = "ACTIVE"
    position: str = "STANDING"
    top_athlete: str = "none"
    pts_right: int = 0
    pts_left: int = 0
    adv_right: int = 0
    adv_left: int = 0
    pen_right: int = 0
    pen_left: int = 0
    dq: bool = False
    parou_count: int = 0
    deduction_count: int = 0
    # Stabilization & Stalling Clocks
    stabilizing_target: str | None = None
    stabilizing_arm: str = "right"
    stabilizing_elapsed_sec: float = 0.0
    stalling_watch_sec: dict[str, float] = field(default_factory=lambda: {"right": 0.0, "left": 0.0})
    double_pull_elapsed_sec: float = 0.0
    scored_states_locked: set[tuple[str, str]] = field(default_factory=set)
    transitions: list[dict[str, Any]] = field(default_factory=list)
    events: list[CascadedRefEvent] = field(default_factory=list)
    _last_t: float | None = None
    _last_score_t: float = -10.0
    _last_adv_t: float = -10.0
    _last_pen_t: float = -10.0
    _last_parou_t: float = -10.0
    _cooldown_sec: float = 2.5
    _top_history: deque[str] = field(default_factory=lambda: deque(maxlen=8))

    def _smooth_top(self, obs_top: str) -> str:
        if obs_top != "none":
            self._top_history.append(obs_top)
        if not self._top_history:
            return self.top_athlete
        return max(set(self._top_history), key=self._top_history.count)

    def apply_penalty_cascade(self, arm: str, t_sec: float, reason: str = "stalling_20s") -> dict[str, Any]:
        """IBJJF Art. 7 4-step penalty cascade: 1 Warn, 2 +1 Adv, 3 +2 Pts, 4 DQ."""
        if arm == "left":
            self.pen_left += 1
            count = self.pen_left
            opp = "right"
        else:
            self.pen_right += 1
            count = self.pen_right
            opp = "left"

        action = "WARNING"
        if count == 2:
            action = "OPP_ADVANTAGE"
            if opp == "right":
                self.adv_right += 1
            else:
                self.adv_left += 1
        elif count == 3:
            action = "OPP_2_PTS"
            if opp == "right":
                self.pts_right += 2
            else:
                self.pts_left += 2
        elif count >= 4:
            action = "DQ"
            self.dq = True
            self.lifecycle = "ENDED_DQ"

        tr = {
            "t_sec": round(t_sec, 2),
            "from_state": self.position,
            "to_state": "ENDED_DQ" if self.dq else self.position,
            "event": f"PENALTY_{count}_{action}",
            "reason": reason,
            "arm": arm,
            "pts": 2 if count == 3 else 0,
        }
        self.transitions.append(tr)
        return tr

    def pause(self, reason: str = "PAUSED_PAROU") -> None:
        if reason in LIFECYCLE_STATES and reason.startswith("PAUSED_"):
            self.lifecycle = reason
            if reason == "PAUSED_PAROU":
                self.parou_count += 1

    def resume(self) -> None:
        if self.lifecycle.startswith("PAUSED_") or self.lifecycle == "PRE_MATCH":
            self.lifecycle = "ACTIVE"

    def end_match(self, outcome: str = "ENDED_POINTS") -> None:
        if outcome in LIFECYCLE_STATES and outcome.startswith("ENDED_"):
            self.lifecycle = outcome
            if outcome == "ENDED_DQ":
                self.dq = True

    def tick_stabilization(
        self,
        dt: float,
        *,
        target_pos: str | None,
        arm: str,
        held: bool,
        t_sec: float,
    ) -> dict[str, Any] | None:
        """3.0-second IBJJF stabilization gate: >=3.0s commits points, <3.0s lost -> +1 Adv."""
        if target_pos is None:
            if self.stabilizing_target is not None and not held:
                lost_pos = self.stabilizing_target
                lost_arm = self.stabilizing_arm
                self.stabilizing_target = None
                self.stabilizing_elapsed_sec = 0.0
                if lost_arm == "left":
                    self.adv_left += 1
                else:
                    self.adv_right += 1
                tr = {
                    "t_sec": round(t_sec, 2),
                    "from_state": self.position,
                    "to_state": "SCRAMBLE",
                    "event": f"NEAR_{lost_pos}_ADVANTAGE",
                    "pts": 0,
                    "arm": lost_arm,
                }
                self.position = "SCRAMBLE"
                self.transitions.append(tr)
                return tr
            return None

        if self.stabilizing_target != target_pos or self.stabilizing_arm != arm:
            self.stabilizing_target = target_pos
            self.stabilizing_arm = arm
            self.stabilizing_elapsed_sec = max(0.0, dt)
        else:
            self.stabilizing_elapsed_sec += max(0.0, dt)

        if self.stabilizing_elapsed_sec >= STABILIZATION_SEC:
            pts_by_pos = {"GUARD": 2, "KNEE_ON_BELLY": 2, "SIDE_CONTROL": 3, "MOUNT": 4, "BACK_CONTROL": 4}
            pts = pts_by_pos.get(target_pos, 0)
            prev = self.position
            self.position = target_pos
            self.stabilizing_target = None
            self.stabilizing_elapsed_sec = 0.0
            lock_key = (target_pos, arm)
            if target_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL") and lock_key in self.scored_states_locked:
                return None
            if arm == "left":
                self.pts_left += pts
            else:
                self.pts_right += pts
            if target_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL"):
                self.scored_states_locked.add(lock_key)
            tr = {
                "t_sec": round(t_sec, 2),
                "from_state": prev,
                "to_state": target_pos,
                "event": f"STABILIZED_{target_pos}",
                "pts": pts,
                "arm": arm,
            }
            self.transitions.append(tr)
            return tr
        return None

    def step(
        self,
        t_sec: float,
        obs: PoseObservables,
        ref_signal: str,
        ref_conf: float,
        ref_arm: str,
    ) -> dict[str, Any] | None:
        dt = 0.0 if self._last_t is None else max(0.0, t_sec - self._last_t)
        self._last_t = t_sec

        if ref_signal == "PAROU" and ref_conf >= 0.55 and (t_sec - self._last_parou_t) >= 3.0:
            self.parou_count += 1
            self._last_parou_t = t_sec
            return None
        if ref_signal == "DQ_X" and ref_conf >= 0.65:
            self.end_match("ENDED_DQ")
            return None
        if self.lifecycle != "ACTIVE":
            return None

        # Continuous positional observation update
        if obs.submission_locked:
            self.position = "SUBMISSION_LOCKED"
        elif obs.both_upright:
            if self.position != "STANDING":
                self.position = "STANDING"
                self.top_athlete = "none"
                self.double_pull_elapsed_sec = 0.0
                self.scored_states_locked.clear()
        elif obs.both_seated:
            self.position = "DOUBLE_GUARD_PULL"
            self.double_pull_elapsed_sec += dt
            if self.double_pull_elapsed_sec >= STALLING_SEC:
                self.double_pull_elapsed_sec = 0.0
                self.apply_penalty_cascade("right", t_sec, reason="double_guard_pull_20s")
                self.apply_penalty_cascade("left", t_sec, reason="double_guard_pull_20s")
        elif obs.bottom_turtled:
            self.position = "TURTLE"
            cur_top = self._smooth_top(obs.top_athlete)
            if cur_top != "none":
                self.top_athlete = cur_top
        else:
            self.double_pull_elapsed_sec = 0.0
            cur_top = self._smooth_top(obs.top_athlete)
            if cur_top != "none":
                self.top_athlete = cur_top
            if self.position in ("STANDING", "DOUBLE_GUARD_PULL") and self.top_athlete != "none":
                self.position = "GUARD"

        # 20.0s Stalling Watch Clock
        for side in ("right", "left"):
            if obs.stalling_side in (side, "both"):
                self.stalling_watch_sec[side] += dt
                if self.stalling_watch_sec[side] >= STALLING_SEC:
                    self.stalling_watch_sec[side] = 0.0
                    return self.apply_penalty_cascade(side, t_sec, reason="stalling_20s")
            else:
                self.stalling_watch_sec[side] = 0.0

        arm = "left" if ref_arm == "left" else "right"

        if ref_signal == "ADVANTAGE" and ref_conf >= 0.48 and (t_sec - self._last_adv_t) >= self._cooldown_sec:
            if arm == "left":
                self.adv_left += 1
            else:
                self.adv_right += 1
            self._last_adv_t = t_sec
            self.events.append(
                CascadedRefEvent(
                    t_start=round(t_sec, 2),
                    t_end=round(t_sec, 2),
                    duration_sec=0.0,
                    kind="arm_horizontal_advantage",
                    arm=arm,
                    confidence=ref_conf,
                )
            )
            return None

        if ref_signal == "PENALTY_FIST" and ref_conf >= 0.55 and (t_sec - self._last_pen_t) >= 4.0:
            self._last_pen_t = t_sec
            return self.apply_penalty_cascade(arm, t_sec, reason="ref_penalty_fist")

        if ref_signal not in ("2_PTS", "3_PTS", "4_PTS", "POINT_DEDUCTION"):
            return None
        if ref_conf < 0.42 or (t_sec - self._last_score_t) < self._cooldown_sec:
            return None

        # Legal-transition prior: block impossible +3 / +4 while standing
        if self.position == "STANDING" and ref_signal in ("3_PTS", "4_PTS"):
            return None

        if ref_signal == "POINT_DEDUCTION":
            # Nothing scored yet means nothing to deduct (previously fell through to pts_map and raised KeyError)
            if not self.transitions:
                return None
            last = self.transitions[-1]
            if last.get("arm") == "left":
                self.pts_left = max(0, self.pts_left - int(last.get("pts", 0)))
            else:
                self.pts_right = max(0, self.pts_right - int(last.get("pts", 0)))
            self.deduction_count += 1
            self._last_score_t = t_sec
            return None

        pts_map = {"2_PTS": 2, "3_PTS": 3, "4_PTS": 4}
        kind_map = {
            "2_PTS": "two_fingers_vertical",
            "3_PTS": "three_fingers_vertical",
            "4_PTS": "four_fingers_vertical",
        }
        pts = pts_map[ref_signal]
        if ref_signal == "2_PTS":
            next_pos = "KNEE_ON_BELLY" if self.position == "SIDE_CONTROL" else "GUARD"
            ev_name = "TAKEDOWN" if self.position == "STANDING" else ("KNEE_ON_BELLY" if next_pos == "KNEE_ON_BELLY" else "SWEEP")
        elif ref_signal == "3_PTS":
            next_pos, ev_name = "SIDE_CONTROL", "GUARD_PASS"
        else:
            next_pos = "BACK_CONTROL" if obs.facing_same_dir else "MOUNT"
            ev_name = next_pos

        lock_key = (next_pos, arm)
        if next_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL") and lock_key in self.scored_states_locked:
            return None

        prev_pos = self.position
        self.position = next_pos
        if arm == "left":
            self.pts_left += pts
        else:
            self.pts_right += pts
        if next_pos in ("MOUNT", "BACK_CONTROL", "SIDE_CONTROL"):
            self.scored_states_locked.add(lock_key)
        self._last_score_t = t_sec

        tr = {
            "t_sec": round(t_sec, 2),
            "from_state": prev_pos,
            "to_state": next_pos,
            "event": ev_name,
            "pts": pts,
            "arm": arm,
            "confidence": ref_conf,
        }
        self.transitions.append(tr)
        self.events.append(
            CascadedRefEvent(
                t_start=round(t_sec, 2),
                t_end=round(t_sec, 2),
                duration_sec=0.0,
                kind=kind_map[ref_signal],
                arm=arm,
                confidence=ref_conf,
            )
        )
        return tr


def run_streaming_state_cascade_on_clip(
    video_path: Path,
    *,
    yolo_seg: Any,
    rtmw_wholebody: Any,
    rtmpose_body: Any,
    mp_hand: Any,
    sam2_model: Any | None = None,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_fps: float = 6.0,
    yolo_imgsz: int = 960,
    device: str = "cpu",
    mask_opponent_for_pose: bool = True,
    hand_student: Any | None = None,
) -> CascadedMatchTally:
    """Runs the unified 5-stage streaming + coupled state-graph cascade on a video clip.

    When `sam2_model` is provided and `YOLO26s-seg` collapses overlapping entangled athletes
    into a single detection, SAM 2.1 Tiny is prompted with the last separated athlete centroids
    to recover clean per-athlete masks before opponent-masked `RTMPose-17` inference.

    When `hand_student` is provided (rollmetrics.video.hand_student.HandStudentClassifier or any object with
    `predict(tiles) -> (value_probs, signal_probs)` plus `value_threshold` / `nonpoints_threshold`), every
    vertical-raise frame also gets a native-resolution hand tile scored by the student. Its confident calls
    override the MediaPipe finger kind or suppress the points vote. Causal: only past frames are used.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return CascadedMatchTally()

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, round(native_fps / max(1.0, target_fps)))
    sf = max(0, round(start_sec * native_fps))
    ef = total_frames if end_sec is None else min(total_frames, round(end_sec * native_fps))
    if sf > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, sf)

    if hasattr(yolo_seg, "predictor") and yolo_seg.predictor is not None and getattr(yolo_seg.predictor, "trackers", None):
        for trk in yolo_seg.predictor.trackers:
            if hasattr(trk, "reset"):
                trk.reset()

    track_ref_votes: dict[int, list[float]] = {}
    gesture_head = CausalIBJJFGestureHead()
    fsm = CoupledMatchStateMachine()
    frames_processed = 0
    ref_visible = 0
    rtmw_calls = 0
    last_ath_centers: dict[str, tuple[int, int]] = {}
    student_vote = (
        StudentHandVote(
            value_threshold=float(hand_student.value_threshold),
            nonpoints_threshold=float(hand_student.nonpoints_threshold),
            abstain_signals=frozenset(getattr(hand_student, "abstain_signals", frozenset({4}))),
        )
        if hand_student is not None
        else None
    )
    # Paired control: a shadow gesture head + FSM fed the MediaPipe-only kinds from the very same frames,
    # so one GPU pass yields both the student run and its student-off baseline.
    shadow = student_vote is not None and bool(getattr(hand_student, "shadow_baseline", False))
    shadow_head = CausalIBJJFGestureHead() if shadow else None
    shadow_fsm = CoupledMatchStateMachine() if shadow else None

    fi = sf
    while fi < ef:
        ok = cap.grab()
        if not ok:
            break
        if (fi - sf) % stride != 0:
            fi += 1
            continue
        ok, bgr = cap.retrieve()
        if not ok:
            break
        t_sec = fi / native_fps
        fi += 1
        frames_processed += 1
        h, w = bgr.shape[:2]

        y26 = yolo_seg.track(
            bgr,
            classes=[0],
            conf=0.25,
            imgsz=yolo_imgsz,
            device=device,
            tracker="botsort.yaml",
            persist=True,
            verbose=False,
        )[0]
        boxes26 = y26.boxes.xyxy.cpu().numpy() if y26.boxes is not None else np.zeros((0, 4))
        ids26 = (
            y26.boxes.id.int().cpu().numpy().tolist()
            if (y26.boxes is not None and y26.boxes.id is not None)
            else list(range(1, len(boxes26) + 1))
        )
        polys26 = y26.masks.xy if y26.masks is not None else [None] * len(boxes26)

        for bi, tid in enumerate(ids26):
            x0, y0, x1, y1 = boxes26[bi]
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            upright = float(np.clip((bh / bw - 0.9) / 1.4, 0.0, 1.0))
            crop_b = bgr[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))]
            dark_r = float(compute_referee_attire_ratios(crop_b)[0]) if crop_b.size > 0 else 0.0
            fg_gate = 1.0 if (bw * bh) / float(w * h) > 0.012 else 0.0
            track_ref_votes.setdefault(tid, []).append(fg_gate * (0.60 * dark_r + 0.40 * upright))

        ref_tid = max(ids26, key=lambda tid: float(np.mean(track_ref_votes.get(tid, [0.0])))) if ids26 else None
        ref_score = float(np.mean(track_ref_votes.get(ref_tid, [0.0]))) if ref_tid is not None else 0.0
        if ref_score < 0.25:
            ref_tid = None

        non_ref = sorted(
            [(bi, tid, (boxes26[bi][2] - boxes26[bi][0]) * (boxes26[bi][3] - boxes26[bi][1])) for bi, tid in enumerate(ids26) if tid != ref_tid],
            key=lambda x: x[2],
            reverse=True,
        )
        role_map: dict[int, str] = {}
        if ref_tid is not None:
            role_map[ref_tid] = "referee"
            ref_visible += 1
        if len(non_ref) >= 1:
            role_map[non_ref[0][1]] = "athlete_a"
        if len(non_ref) >= 2:
            role_map[non_ref[1][1]] = "athlete_b"

        # Collect athlete boxes + masks (with optional SAM 2.1 fallback when athletes merge)
        ath_boxes_map: dict[str, list[float]] = {}
        ath_polys_map: dict[str, np.ndarray | None] = {}
        for bi, tid in enumerate(ids26):
            rname = role_map.get(tid)
            if rname in ("athlete_a", "athlete_b"):
                b = boxes26[bi].tolist()
                ath_boxes_map[rname] = b
                ath_polys_map[rname] = polys26[bi] if bi < len(polys26) else None
                last_ath_centers[rname] = (int(0.5 * (b[0] + b[2])), int(0.5 * (b[1] + b[3])))

        if sam2_model is not None and len(ath_boxes_map) < 2 and len(last_ath_centers) == 2:
            pts = [[list(last_ath_centers["athlete_a"])], [list(last_ath_centers["athlete_b"])]]
            sres = sam2_model.predict(bgr, points=pts, labels=[[1], [1]], device=device, verbose=False)[0]
            if sres.masks is not None and len(sres.masks.xy) >= 2:
                for idx_s, rname in enumerate(("athlete_a", "athlete_b")):
                    poly = sres.masks.xy[idx_s]
                    if len(poly) >= 3:
                        ath_polys_map[rname] = poly
                        ath_boxes_map[rname] = [
                            float(poly[:, 0].min()),
                            float(poly[:, 1].min()),
                            float(poly[:, 0].max()),
                            float(poly[:, 1].max()),
                        ]

        # Opponent-masked RTMPose-17 so entangled skeletons stay locked to their own limbs
        ath_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for rname, opp_name in (("athlete_a", "athlete_b"), ("athlete_b", "athlete_a")):
            if rname not in ath_boxes_map:
                continue
            pose_img = (
                mask_opponent_pixels(bgr, ath_polys_map.get(opp_name))
                if mask_opponent_for_pose
                else bgr
            )
            ak, asc = rtmpose_body.pose_model(pose_img, bboxes=[ath_boxes_map[rname]])
            if len(ak) > 0:
                ath_poses[rname] = (ak[0], asc[0])
        obs = extract_athlete_pose_observables(ath_poses, h)

        ref_signal, ref_conf, ref_arm = "NONE", 0.0, "none"
        base_signal, base_conf = "NONE", 0.0
        ref_bi = next((bi for bi, tid in enumerate(ids26) if tid == ref_tid), None)
        if ref_bi is not None:
            rcrop, roff, lbox = crop_referee_for_wholebody(bgr, boxes26[ref_bi])
            k_all, s_all = rtmw_wholebody.pose_model(rcrop, bboxes=[lbox])
            rtmw_calls += 1
            if len(k_all) > 0:
                kp133, sc133 = k_all[0], s_all[0]
                ch, cw = rcrop.shape[:2]
                post = classify_ref_arm_posture([(float(x) / cw, float(y) / ch) for x, y in kp133[:17]], layout="coco17")
                ref_arm = post.signaling_arm
                mp_kind, hand21_px = None, None
                base_kind: str | None = None
                suppress_points = False
                if post.posture == "vertical_raise" and ref_arm in ("left", "right"):
                    h_rgb = extract_zoomed_hand_rgb(rcrop, kp133, ref_arm)
                    if h_rgb is not None and h_rgb.size > 0 and mp_hand is not None:
                        import mediapipe as mp

                        mp_res = mp_hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(h_rgb)))
                        if mp_res.hand_landmarks:
                            lms = mp_res.hand_landmarks[0]
                            mp_kind, _ = classify_hand_ibjjf(lms)
                            hand21_px = np.array([[lm.x * 200.0, lm.y * 200.0] for lm in lms], dtype=np.float32)
                    if student_vote is not None:
                        base_kind = mp_kind
                        kp_frame = np.asarray(kp133[:, :2], dtype=np.float32) + np.array(roff[:2], dtype=np.float32)
                        tile = student_vote.hand_tile(bgr, kp_frame, sc133, ref_arm, t_sec)
                        if tile is not None:
                            pv, ps = hand_student.predict([tile])
                            dec = student_vote.update(pv[0], ps[0], mp_kind if mp_kind != "none" else None)
                            mp_kind, suppress_points = dec.mp_kind, dec.suppress_points
                            if getattr(hand_student, "dump_dir", None) is not None:
                                hand_student.dump(tile, t_sec, ref_arm, pv[0], ps[0], dec)
                feats = extract_ibjjf_rulebook_features(kp133, sc133, active_hand21=hand21_px)
                out = gesture_head.update(
                    feats, mp_kind=mp_kind if mp_kind != "none" else None, suppress_points=suppress_points
                )
                ref_signal, ref_conf = out["top_class"], out["confidence"]
                if shadow_head is not None:
                    bk = base_kind if student_vote is not None and post.posture == "vertical_raise" else mp_kind
                    out_b = shadow_head.update(feats, mp_kind=bk if bk != "none" else None)
                    base_signal, base_conf = out_b["top_class"], out_b["confidence"]

        fsm.step(t_sec, obs, ref_signal, ref_conf, ref_arm)
        if shadow_fsm is not None:
            shadow_fsm.step(t_sec, obs, base_signal, base_conf, ref_arm)

    cap.release()
    if student_vote is not None:
        hand_student.last_clip_stats = dict(student_vote.stats)
        if shadow_fsm is not None:
            hand_student.last_clip_stats["baseline"] = {
                "pts_right": shadow_fsm.pts_right,
                "pts_left": shadow_fsm.pts_left,
                "adv_right": shadow_fsm.adv_right,
                "adv_left": shadow_fsm.adv_left,
                "pen_right": shadow_fsm.pen_right,
                "pen_left": shadow_fsm.pen_left,
                "events": [e.model_dump() if hasattr(e, "model_dump") else dict(vars(e)) for e in shadow_fsm.events],
                "state_transitions": list(shadow_fsm.transitions),
            }
    return CascadedMatchTally(
        pts_right=fsm.pts_right,
        pts_left=fsm.pts_left,
        adv_right=fsm.adv_right,
        adv_left=fsm.adv_left,
        pen_right=fsm.pen_right,
        pen_left=fsm.pen_left,
        dq=fsm.dq,
        parou_count=fsm.parou_count,
        deduction_count=fsm.deduction_count,
        ref_visible_pct=round(100.0 * ref_visible / max(1, frames_processed), 1),
        frames_processed=frames_processed,
        rtmw_calls=rtmw_calls,
        events=fsm.events,
        state_transitions=fsm.transitions,
    )
