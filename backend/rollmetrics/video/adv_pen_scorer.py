"""IBJJF Advantage & Penalty scorer, Poisson-Binomial Bayes-L1 decoder, and gemini-decision-1 verifier.

Standalone module for Track B (Complete IBJJF PTS / ADV / PEN + Tie-Break Winner):
  1. Pure-CV candidate episode extraction from `BoutFeatures` (`fx2-student-v2-6fps`):
     fuses 6 fps `r_ps` and dense 15 fps `dr_ps` hand-student signal probabilities
     (`col 0=points, 1=advantage, 2=penalty, 3=other, 4=unusable`), MediaPipe 21-pt
     open-palm and fist-compactness geometry, RTMW-133 arm kinematics (horizontal
     extension, elbow straightness, vertical height), `SoftIBJJFStateGraph` lifecycle /
     Parou / stalling / double-guard-pull clocks, Pillar 6 referee scale outlier checks,
     and Pillar 7 cutaway / replay / winner-raise guards.
  2. Calibrated Pure-CV ($0.00/match) exact Poisson-Binomial NLL episode scorer with
     exact Bayes-L1 median count decoding (`decode_bayes_l1_count`).
  3. Targeted `gemini-decision-1` (`v1beta`, `client.decisions.create`, 0 output tokens)
     verifier over verified masked GCS MP4s (`leakage_check_passed == True`, audio
     stripped `-an`), sending both a 5-frame zoomed referee hand/forearm contact strip
     and a 6-second masked clip in one call, with strict `BudgetGuard` enforcement and
     atomic verdict caching.
  4. Deterministic IBJJF tie-break winner evaluation (`Points -> Advantages -> Fewer Penalties`).
"""

from __future__ import annotations

import base64
import contextlib
import io
import itertools
import json
import logging
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

from rollmetrics.video.cv_neon_hybrid import (
    BROADCAST_FAMILIES,
    BudgetGuard,
    compute_match_score_metrics,
)
from rollmetrics.video.feature_cache import BoutFeatures
from rollmetrics.video.streaming_state_cascade import _finger_ext_ratios
from rollmetrics.video.temporal_match_decoder import (
    SoftIBJJFStateGraph,
    compute_pillar7_coverage,
)

logger = logging.getLogger(__name__)

# Hand-student signal column order (rollmetrics.video.hand_student.SIGNAL_CLASSES)
SIGNAL_COL_POINTS = 0
SIGNAL_COL_ADVANTAGE = 1
SIGNAL_COL_PENALTY = 2
SIGNAL_COL_OTHER = 3
SIGNAL_COL_UNUSABLE = 4

DECISION1_MODEL = "gemini-decision-1"
DECISION1_USD_PER_1M_INPUT_TOKENS = 0.10

ADV_PEN_FEATURE_NAMES: tuple[str, ...] = (
    "is_student",
    "max_p",
    "mean_p",
    "top3_p",
    "dr_max_p",
    "p_integral",
    "n_ge_05",
    "n_ge_07",
    "logit_margin",
    "mean_pts",
    "max_pts",
    "mean_alt",
    "mean_other",
    "mean_unusable",
    "log_n_r",
    "log_n_dr",
    "dur_norm",
    "up_mean",
    "hz_mean",
    "hz_max",
    "hz_frac",
    "elbow_straight",
    "p7_bad",
    "p6_small",
    "near_pts",
    "parou_max",
    "stall_max",
    "dgp_max",
    "life_act",
    "end_frac",
    "near_end",
    "mp_open",
    "mp_fist",
    "mp_has",
    "opp_arm_same",
    "r_strict_frac",
)

ADV_PEN_V2_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "consec_p05",
    "consec_p065",
    "dr_top3_p",
    "opp_arm_max_p",
    "bout_dur_norm",
    "bout_n_cands_norm",
    "rel_p_to_bout_max",
    "ref_vis_frac",
)

ADV_PEN_EMB_FEATURE_NAMES: tuple[str, ...] = (
    "emb_adv_score",
    "emb_pen_score",
    "emb_pts_score",
    "emb_valid",
)

DECISION1_BLOCK_FEATURE_NAMES: tuple[str, ...] = (
    "d1_has_verdict",
    "d1_target_choice_logit",
    "d1_target_noul_logit",
    "d1_choice_margin",
    "d1_is_top1",
    "d1_pts_prob",
    "d1_other_unusable_prob",
    "d1_double_pen_noul",
)

ADV_PEN_V7_STATE_CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "state_n_escapes_norm",
    "state_n_resets_norm",
    "state_n_guard_pulls_norm",
    "state_n_pos_shifts_norm",
    "ctx_is_720p",
    "ctx_is_kids",
    "ctx_is_elevated_wide",
    "near_blind_escape",
    "near_blind_reset",
    "near_blind_guard_pull",
    "near_blind_pos_shift",
    "near_blind_scoring_trans",
)

# Strictly blind keyframe reasons from cv_decision1_states.jsonl (excludes GT-sampled pre_score/at_score)
BLIND_STATE_KEYFRAME_REASONS: frozenset[str] = frozenset(
    {"match_start", "fx2_change_point", "quiet_interval_fill", "periodic", "uniform"}
)

# Locked Dec10_Data_Pin heldout streams (must never enter training, tuning, or calibration)
DEC10_LOCKED_HELDOUT_STREAMS: frozenset[str] = frozenset(
    {
        "9HbgUSGukyQ",
        "LJaD3OXjecM",
        "htAqXZc6p_E",
        "rUXoseEaeuk",
        "sbbnwGeUhfI",
        "yKYIlLbQMvk",
    }
)

_PIN_STATES: frozenset[str] = frozenset({"side_control", "mount", "back_control", "knee_on_belly"})
_GUARD_STATES: frozenset[str] = frozenset({"open_guard", "closed_guard", "half_guard"})
_GROUND_STATES: frozenset[str] = _PIN_STATES | _GUARD_STATES | frozenset({"turtle"})

DECISION1_ADV_PEN_QUESTIONS: dict[str, Any] = {
    "signal_class": {
        "type": "choice",
        "instructions": (
            "Classify the active foreground IBJJF referee hand/arm gesture shown across the zoomed "
            "referee hand contact strip and the 6-second masked competition clip."
        ),
        "criteria": {
            "advantage": (
                "Referee extends one arm sideways/horizontally with an open flat palm (fingers together "
                "or flat hand) to award an IBJJF Advantage to one athlete."
            ),
            "penalty": (
                "Referee raises or holds up a closed clenched fist (or gestures a stalling/foul penalty "
                "with a fist) to issue an IBJJF Penalty."
            ),
            "points": (
                "Referee raises one arm vertically upward holding up 2, 3, or 4 clearly separated "
                "extended fingers to award IBJJF Points."
            ),
            "other": (
                "Non-scoring gesture: Parou stoppage (both arms extended), resetting athletes, "
                "winner hand raise at end of match, casual/resting hand, or background adjacent-mat referee."
            ),
            "unusable": (
                "Referee hand is missing, out of frame, heavily occluded, or too blurry to read."
            ),
        },
    },
    "is_advantage_noul": {
        "type": "noul",
        "instructions": (
            "Does the foreground center referee clearly signal an IBJJF Advantage (arm extended out "
            "with open flat palm) on the specified arm during this clip? Answer No for points (2/3/4 "
            "vertical fingers), penalties (clenched fist), Parou stoppages, winner raises, or neutral movement."
        ),
    },
    "is_penalty_noul": {
        "type": "noul",
        "instructions": (
            "Does the foreground center referee clearly signal an IBJJF Penalty (closed clenched fist "
            "or stalling/illegal-action penalty gesture) during this clip? Answer No for points, "
            "advantages (open flat palm), Parou stoppages, or neutral movement."
        ),
    },
    "is_double_penalty_noul": {
        "type": "noul",
        "instructions": (
            "Is the referee issuing a simultaneous double penalty (double stalling or double guard pull "
            "inactivity) to BOTH athletes at the same time?"
        ),
    },
}


@dataclass
class AdvPenCandidate:
    """One candidate Advantage or Penalty gesture episode extracted from Pure-CV features."""

    match_id: str
    kind: str  # "advantage" or "penalty"
    arm_id: int  # 0=left (Athlete B), 1=right (Athlete A)
    arm: str  # "left" or "right"
    athlete: str  # "A" or "B"
    t_start: float
    t_end: float
    t_mid: float
    duration_sec: float
    is_student: bool
    max_p: float
    top3_p: float
    n_frames: int
    features: np.ndarray
    hand_anchors: list[tuple[float, float, float, float]] = field(default_factory=list)
    burst_key: str = ""
    extra_features: np.ndarray | None = None
    emb: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.burst_key:
            t_tag = round(self.t_mid * 10.0)
            self.burst_key = f"{self.match_id}__{self.arm}__{t_tag:05d}"


@dataclass
class VerificationBurst:
    """Deduplicated physical referee burst (may link both an Advantage and a Penalty candidate)."""

    burst_key: str
    match_id: str
    arm_id: int
    arm: str
    athlete: str
    t_start: float
    t_end: float
    t_mid: float
    frame_hw: tuple[int, int]
    hand_anchors: list[tuple[float, float, float, float]]
    adv_cand_idx: int | None = None
    pen_cand_idx: int | None = None
    priority_score: float = 0.0
    reason: str = ""


@dataclass
class BlindStateContext:
    """Zero-leakage positional state transition & match-context summary for one bout (v7)."""

    n_escapes: int = 0
    n_resets: int = 0
    n_guard_pulls: int = 0
    n_position_shifts: int = 0
    is_720p: float = 0.0
    is_kids: float = 0.0
    is_elevated_wide: float = 0.0
    escape_times: list[float] = field(default_factory=list)
    reset_times: list[float] = field(default_factory=list)
    guard_pull_times: list[float] = field(default_factory=list)
    position_shift_times: list[float] = field(default_factory=list)
    scoring_trans_times: list[float] = field(default_factory=list)


def assert_no_dec10_heldout_leakage(records: list[dict[str, Any]]) -> None:
    """Raises ValueError if any record belongs to Dec10_Data_Pin locked heldout split or streams."""
    for rec in records:
        if str(rec.get("split") or "") == "heldout":
            raise ValueError(f"Heldout leakage detected: match {rec.get('match_id')} has split=heldout")
        vid = str(rec.get("video_id") or "")
        if vid in DEC10_LOCKED_HELDOUT_STREAMS:
            raise ValueError(f"Heldout stream leakage detected: video_id={vid} is locked")


def _classify_blind_transition(prev_state: str, curr_state: str, prev_top: str, curr_top: str) -> str | None:
    """Classifies a state transition between two consecutive blind CV keyframes."""
    if not prev_state or not curr_state or prev_state == curr_state:
        return None
    if curr_state == "standing" and prev_state in _GROUND_STATES:
        return "reset"
    if prev_state == "standing" and curr_state in _GUARD_STATES:
        return "guard_pull"
    if prev_state == "standing" and curr_state in (_PIN_STATES | {"turtle"}):
        return "takedown"
    if prev_state in _PIN_STATES and curr_state in (_GUARD_STATES | {"turtle"}):
        return "escape"
    if prev_state in _GUARD_STATES and curr_state in _PIN_STATES:
        return "guard_pass"
    if curr_state == "mount" and prev_state != "mount":
        return "mount_entry"
    if curr_state == "back_control" and prev_state != "back_control":
        return "back_take"
    if (
        prev_state in _GUARD_STATES
        and curr_state in _GUARD_STATES
        and prev_top in ("left_athlete", "right_athlete")
        and curr_top in ("left_athlete", "right_athlete")
        and prev_top != curr_top
    ):
        return "sweep"
    return "position_shift"


def extract_blind_state_context(
    state_rec: dict[str, Any] | None,
    match_rec: dict[str, Any] | None = None,
) -> BlindStateContext:
    """Extracts zero-leakage v7 state-transition & match-context features.

    Strictly filters `decoded_frames` to blind CV keyframe reasons (`match_start`,
    `fx2_change_point`, `quiet_interval_fill`, `periodic`, `uniform`) and ignores
    GT-sampled `pre_score`/`at_score` keyframes so inference matches blind deployment.
    """
    m = match_rec or {}
    s = state_rec or {}

    res_h = m.get("resolution_height") or s.get("video_height") or 1080
    res_tier = str(m.get("resolution_tier") or "").lower()
    is_720p = 1.0 if (res_tier == "720p" or int(res_h) <= 720) else 0.0

    age_grp = str(m.get("age_group") or "").lower()
    is_kids = 1.0 if ("kid" in age_grp or bool(m.get("is_kids", False))) else 0.0

    cam_bucket = str(s.get("camera_angle_bucket") or m.get("camera_angle_bucket") or "").lower()
    is_elevated_wide = 1.0 if cam_bucket in ("elevated_wide", "overhead") else 0.0

    esc_t: list[float] = []
    rst_t: list[float] = []
    gp_t: list[float] = []
    ps_t: list[float] = []
    sc_t: list[float] = []

    decoded = s.get("decoded_frames") or []
    if decoded:
        blind_frames = [
            f for f in decoded if str(f.get("reason") or "") in BLIND_STATE_KEYFRAME_REASONS
        ]
        blind_frames.sort(key=lambda f: float(f.get("t_sec", 0.0)))
        for prev_f, curr_f in itertools.pairwise(blind_frames):
            tr_kind = _classify_blind_transition(
                str(prev_f.get("state") or "").lower(),
                str(curr_f.get("state") or "").lower(),
                str(prev_f.get("top_side") or "").lower(),
                str(curr_f.get("top_side") or "").lower(),
            )
            if tr_kind is None:
                continue
            ts = float(curr_f.get("t_sec", 0.0))
            if tr_kind == "escape":
                esc_t.append(ts)
            elif tr_kind == "reset":
                rst_t.append(ts)
            elif tr_kind == "guard_pull":
                gp_t.append(ts)
            elif tr_kind == "position_shift":
                ps_t.append(ts)
            else:
                sc_t.append(ts)
    elif s.get("state_changes"):
        # Fallback when a blind state_changes list is passed directly without decoded_frames
        for sc in s.get("state_changes") or []:
            tr_kind = str(sc.get("transition_type") or "").lower()
            ts = float(sc.get("t_sec", 0.0))
            if tr_kind == "escape":
                esc_t.append(ts)
            elif tr_kind == "reset":
                rst_t.append(ts)
            elif tr_kind == "guard_pull":
                gp_t.append(ts)
            elif tr_kind == "position_shift":
                ps_t.append(ts)
            elif tr_kind in ("takedown", "sweep", "guard_pass", "mount_entry", "back_take"):
                sc_t.append(ts)

    return BlindStateContext(
        n_escapes=len(esc_t),
        n_resets=len(rst_t),
        n_guard_pulls=len(gp_t),
        n_position_shifts=len(ps_t),
        is_720p=is_720p,
        is_kids=is_kids,
        is_elevated_wide=is_elevated_wide,
        escape_times=sorted(esc_t),
        reset_times=sorted(rst_t),
        guard_pull_times=sorted(gp_t),
        position_shift_times=sorted(ps_t),
        scoring_trans_times=sorted(sc_t),
    )


def _mp_hand_stats(lms: np.ndarray) -> tuple[float, float]:
    """Returns `(open_palm_ext, fist_compactness)` from 21x3 MediaPipe hand landmarks."""
    stats = _finger_ext_ratios(lms)
    if float(stats.get("hand_valid", 0.0)) < 0.5:
        return -1.0, -1.0
    open_s = float(
        np.mean(
            [
                float(stats["index_ext"]),
                float(stats["middle_ext"]),
                float(stats["ring_ext"]),
                float(stats["pinky_ext"]),
            ]
        )
    )
    fist_s = float(stats["fist_compactness"])
    return open_s, fist_s


def _safe_logit(p: float, eps: float = 1e-3) -> float:
    pc = float(np.clip(p, eps, 1.0 - eps))
    return float(math.log(pc / (1.0 - pc)))


def _anchor_from_ref_kp(
    arrays: dict[str, np.ndarray],
    frame_idx: int,
    arm_id: int,
    frame_hw: tuple[int, int],
) -> tuple[float, float, float] | None:
    """Computes native-pixel `(cx, cy, side_px)` hand/forearm crop box from `ref_kp` + `ref_crop`."""
    ref_has = arrays.get("ref_has_kp")
    if ref_has is None or frame_idx < 0 or frame_idx >= len(ref_has) or not bool(ref_has[frame_idx]):
        return None
    kp = arrays["ref_kp"][frame_idx]
    sc = arrays["ref_sc"][frame_idx]
    rc = arrays["ref_crop"][frame_idx]
    x_off, y_off = float(rc[0]), float(rc[1])
    wi, el = (9, 7) if arm_id == 0 else (10, 8)
    hs, he = (91, 112) if arm_id == 0 else (112, 133)

    h_pts = kp[hs:he, :2]
    h_sc = sc[hs:he]
    good = h_pts[h_sc > 0.25]
    has_w = float(sc[wi]) > 0.20
    has_e = float(sc[el]) > 0.20
    forearm = float(np.linalg.norm(kp[wi, :2] - kp[el, :2])) if (has_w and has_e) else 0.0

    if len(good) >= 4:
        cx = float(good[:, 0].mean()) + x_off
        cy = float(good[:, 1].mean()) + y_off
        span = float(max(np.ptp(good[:, 0]), np.ptp(good[:, 1])))
        side = max(112.0, 3.2 * span, 1.8 * forearm)
    elif has_w and has_e:
        pt = kp[wi, :2] + 0.35 * (kp[wi, :2] - kp[el, :2])
        cx = float(pt[0]) + x_off
        cy = float(pt[1]) + y_off
        side = max(120.0, 2.2 * forearm)
    elif has_w:
        cx = float(kp[wi, 0]) + x_off
        cy = float(kp[wi, 1]) + y_off
        side = 150.0
    else:
        return None

    h_img, w_img = max(1, int(frame_hw[0])), max(1, int(frame_hw[1]))
    side = float(np.clip(side, 96.0, min(w_img, h_img) * 0.55))
    return cx, cy, side


def extract_adv_pen_candidates(
    bf: BoutFeatures,
    match_id: str,
    *,
    min_student_p: float = 0.18,
    merge_gap_sec: float = 3.5,
    include_horiz_adv: bool = True,
) -> tuple[list[AdvPenCandidate], list[AdvPenCandidate]]:
    """Extracts candidate Advantage and Penalty gesture episodes from cached `BoutFeatures`."""
    arr = bf.arrays
    t = arr["t"]
    f_len = len(t)
    if f_len == 0:
        return [], []

    hw_raw = bf.meta.get("frame_hw", (720, 1280))
    frame_hw = (max(1, int(hw_raw[0])), max(1, int(hw_raw[1])))
    fps = float(bf.meta.get("fps", 6.0))
    dur_total = max(1.0, float(t[-1]))

    sg = SoftIBJJFStateGraph.run_on_arrays(arr, frame_hw, fps=fps)
    p7 = compute_pillar7_coverage(arr, frame_hw, fps=fps)

    ref_has = arr["ref_has_kp"]
    ref_kp = arr["ref_kp"]
    ref_box = arr["ref_box"]
    h_img, w_img = frame_hw
    ref_area = np.where(
        np.all(np.isfinite(ref_box), axis=1),
        np.maximum(0.0, ref_box[:, 2] - ref_box[:, 0])
        * np.maximum(0.0, ref_box[:, 3] - ref_box[:, 1])
        / float(w_img * h_img),
        0.0,
    )
    valid_areas = ref_area[ref_area > 1e-4]
    med_ref_area = float(np.median(valid_areas)) if len(valid_areas) > 0 else 0.01

    arm_up = np.zeros((f_len, 2), dtype=np.float32)
    arm_hz = np.zeros((f_len, 2), dtype=np.float32)
    arm_straight = np.zeros((f_len, 2), dtype=np.float32)
    kp_idx = np.where(ref_has)[0]
    if len(kp_idx) > 0:
        rk = ref_kp[kp_idx]
        sh_l, sh_r = rk[:, 5], rk[:, 6]
        el_l, el_r = rk[:, 7], rk[:, 8]
        wr_l, wr_r = rk[:, 9], rk[:, 10]
        hip_l, hip_r = rk[:, 11], rk[:, 12]
        sh_w = np.linalg.norm(sh_r - sh_l, axis=1) + 1e-6
        torso_h = np.linalg.norm(0.5 * (hip_l + hip_r) - 0.5 * (sh_l + sh_r), axis=1) + 1e-6
        arm_up[kp_idx, 0] = (sh_l[:, 1] - wr_l[:, 1]) / torso_h
        arm_up[kp_idx, 1] = (sh_r[:, 1] - wr_r[:, 1]) / torso_h
        arm_hz[kp_idx, 0] = np.abs(wr_l[:, 0] - sh_l[:, 0]) / sh_w
        arm_hz[kp_idx, 1] = np.abs(wr_r[:, 0] - sh_r[:, 0]) / sh_w
        for a_i, (sh, el, wr) in ((0, (sh_l, el_l, wr_l)), (1, (sh_r, el_r, wr_r))):
            v1 = sh - el
            v2 = wr - el
            cos_a = np.sum(v1 * v2, axis=1) / (
                np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6
            )
            arm_straight[kp_idx, a_i] = np.clip(-cos_a, 0.0, 1.0)

    rf = arr["r_frame"]
    r_arm = arr["r_arm"]
    r_ok = arr["r_tile_ok"]
    r_ps = arr["r_ps"]
    r_mp_found = arr.get("r_mp_found", np.zeros(len(rf), dtype=bool))
    r_mp_lms = arr.get("r_mp_lms", np.zeros((len(rf), 21, 3), dtype=np.float32))
    r_strict = arr.get("r_strict", np.zeros(len(rf), dtype=bool))
    r_tile_center = arr.get("r_tile_center", np.zeros((len(rf), 2), dtype=np.float32))
    r_tile_side = arr.get("r_tile_side", np.zeros(len(rf), dtype=np.float32))

    dr_t = arr.get("dr_t", np.zeros(0, dtype=np.float64))
    dr_arm = arr.get("dr_arm", np.zeros(0, dtype=np.int8))
    dr_ok = arr.get("dr_tile_ok", np.zeros(0, dtype=bool))
    dr_ps = arr.get("dr_ps", np.zeros((0, 5), dtype=np.float32))

    # High-confidence points raise timestamps per arm (for separation)
    pts_times: dict[int, list[float]] = {0: [], 1: []}
    if len(rf) > 0:
        m_pts = r_ok & np.all(np.isfinite(r_ps), axis=1) & (r_ps[:, SIGNAL_COL_POINTS] >= 0.65)
        for idx in np.where(m_pts)[0]:
            pts_times[int(r_arm[idx])].append(float(t[int(rf[idx])]))
    pts_times_arr = {k: np.array(sorted(v), dtype=np.float64) for k, v in pts_times.items()}

    def _build_for_signal(col: int, kind: str, with_horiz: bool) -> list[AdvPenCandidate]:
        # Cross-arm signal timestamps for detecting simultaneous two-arm gestures
        sig_times: dict[int, list[float]] = {0: [], 1: []}
        if len(rf) > 0:
            ms = (
                r_ok
                & np.all(np.isfinite(r_ps), axis=1)
                & (r_ps[:, col] >= 0.35)
                & (r_ps[:, SIGNAL_COL_POINTS] < 0.60)
            )
            for idx in np.where(ms)[0]:
                sig_times[int(r_arm[idx])].append(float(t[int(rf[idx])]))
        sig_times_arr = {k: np.array(sorted(v), dtype=np.float64) for k, v in sig_times.items()}

        cands: list[AdvPenCandidate] = []
        for arm_id in (0, 1):
            arm_name = "right" if arm_id == 1 else "left"
            athlete = "A" if arm_id == 1 else "B"
            pts: list[tuple[float, np.ndarray, bool, int, bool, float, float, tuple[float, float, float] | None]] = []

            if len(rf) > 0:
                m = (
                    (r_arm == arm_id)
                    & r_ok
                    & np.all(np.isfinite(r_ps), axis=1)
                    & (r_ps[:, col] >= min_student_p)
                    & (r_ps[:, SIGNAL_COL_POINTS] < 0.70)
                )
                for idx in np.where(m)[0]:
                    fi_k = int(rf[idx])
                    open_s, fist_s = (
                        _mp_hand_stats(r_mp_lms[idx]) if bool(r_mp_found[idx]) else (-1.0, -1.0)
                    )
                    anchor: tuple[float, float, float] | None = None
                    if (
                        idx < len(r_tile_center)
                        and np.all(np.isfinite(r_tile_center[idx]))
                        and float(r_tile_side[idx]) > 8.0
                    ):
                        # Slightly wider crop (1.8x student tile) so hand + forearm context is visible
                        side_px = float(np.clip(float(r_tile_side[idx]) * 1.85, 112.0, min(w_img, h_img) * 0.50))
                        anchor = (float(r_tile_center[idx, 0]), float(r_tile_center[idx, 1]), side_px)
                    else:
                        anchor = _anchor_from_ref_kp(arr, fi_k, arm_id, frame_hw)
                    pts.append((float(t[fi_k]), r_ps[idx], False, fi_k, bool(r_strict[idx]), open_s, fist_s, anchor))

            if len(dr_t) > 0:
                m = (
                    (dr_arm == arm_id)
                    & dr_ok
                    & np.all(np.isfinite(dr_ps), axis=1)
                    & (dr_ps[:, col] >= min_student_p)
                    & (dr_ps[:, SIGNAL_COL_POINTS] < 0.70)
                )
                for idx in np.where(m)[0]:
                    pts.append((float(dr_t[idx]), dr_ps[idx], True, -1, False, -1.0, -1.0, None))

            pts.sort(key=lambda x: x[0])

            clusters: list[tuple[bool, list[Any]]] = []
            if pts:
                cur = [pts[0]]
                for item in pts[1:]:
                    if item[0] - cur[-1][0] <= merge_gap_sec:
                        cur.append(item)
                    else:
                        clusters.append((True, cur))
                        cur = [item]
                clusters.append((True, cur))

            if with_horiz:
                other = 1 - arm_id
                hz_mask = (
                    ref_has
                    & (arm_hz[:, arm_id] >= 0.95)
                    & (np.abs(arm_up[:, arm_id]) <= 0.40)
                    & (arm_hz[:, other] < 0.70)
                    & (sg.parou_cue < 0.30)
                )
                hz_idx = np.where(hz_mask)[0]
                if len(hz_idx) > 0:
                    h_cur = [int(hz_idx[0])]
                    h_runs: list[list[int]] = []
                    for k in hz_idx[1:]:
                        if float(t[int(k)]) - float(t[h_cur[-1]]) <= 1.5:
                            h_cur.append(int(k))
                        else:
                            h_runs.append(h_cur)
                            h_cur = [int(k)]
                    h_runs.append(h_cur)
                    for run in h_runs:
                        if len(run) < 3:
                            continue
                        rt0, rt1 = float(t[run[0]]), float(t[run[-1]])
                        ov = any(
                            (c_pts[-1][0] >= rt0 - 2.5 and c_pts[0][0] <= rt1 + 2.5)
                            for _, c_pts in clusters
                        )
                        if not ov:
                            fake_pts = [
                                (
                                    float(t[k]),
                                    np.array([0.0, 0.0, 0.0, 0.5, 0.5], dtype=np.float32),
                                    False,
                                    k,
                                    False,
                                    -1.0,
                                    -1.0,
                                    _anchor_from_ref_kp(arr, k, arm_id, frame_hw),
                                )
                                for k in run
                            ]
                            clusters.append((False, fake_pts))

            for is_student, c_pts in clusters:
                t0, t1 = float(c_pts[0][0]), float(c_pts[-1][0])
                dur = max(0.0, t1 - t0)
                t_mid = 0.5 * (t0 + t1)
                i0 = int(np.searchsorted(t, max(0.0, t0 - 0.5)))
                i1 = min(f_len, max(i0 + 1, int(np.searchsorted(t, t1 + 0.5, side="right"))))

                ps_mat = np.stack([x[1] for x in c_pts])
                r_only = [x for x in c_pts if not x[2]]
                dr_only = [x for x in c_pts if x[2]]
                n_r = len(r_only)
                n_dr = len(dr_only)
                n_tot = len(c_pts)

                p_col = ps_mat[:, col]
                max_p = float(np.max(p_col))
                mean_p = float(np.mean(p_col))
                top3_p = float(np.mean(np.sort(p_col)[-min(3, len(p_col)) :]))
                dr_max_p = float(np.max([x[1][col] for x in dr_only])) if dr_only else max_p
                p_int = sum((1.0 / 6.0) * float(x[1][col]) for x in r_only) + sum(
                    (1.0 / 15.0) * float(x[1][col]) for x in dr_only
                )
                p_int = min(p_int, 4.0) / 4.0
                n_ge_05 = math.log1p(int(np.sum(p_col >= 0.50)))
                n_ge_07 = math.log1p(int(np.sum(p_col >= 0.70)))

                mean_pts = float(np.mean(ps_mat[:, SIGNAL_COL_POINTS]))
                max_pts = float(np.max(ps_mat[:, SIGNAL_COL_POINTS]))
                mean_other = float(np.mean(ps_mat[:, SIGNAL_COL_OTHER]))
                mean_un = float(np.mean(ps_mat[:, SIGNAL_COL_UNUSABLE]))
                other_col = SIGNAL_COL_PENALTY if col == SIGNAL_COL_ADVANTAGE else SIGNAL_COL_ADVANTAGE
                mean_alt = float(np.mean(ps_mat[:, other_col]))
                best_non = max(mean_pts, mean_alt, mean_other, mean_un, 1e-4)
                logit_margin = math.log(max(1e-4, top3_p) / best_non) / 5.0

                up_m = float(np.mean(arm_up[i0:i1, arm_id]))
                hz_m = float(np.mean(arm_hz[i0:i1, arm_id]))
                hz_max = float(np.max(arm_hz[i0:i1, arm_id]))
                hz_frac = float(
                    np.mean((arm_hz[i0:i1, arm_id] >= 0.85) & (np.abs(arm_up[i0:i1, arm_id]) <= 0.45))
                )
                elb_str = float(np.mean(arm_straight[i0:i1, arm_id]))

                cut_m = float(np.mean(p7.cutaway_score[i0:i1]))
                rep_m = float(np.mean(p7.replay_score[i0:i1]))
                win_m = float(np.max(p7.winner_raise_cue[i0:i1]))
                slate_m = float(np.mean(p7.static_slate[i0:i1]))
                p7_bad = max(cut_m, rep_m, win_m, slate_m)

                ra = ref_area[i0:i1]
                ra_pos = ra[ra > 1e-4]
                area_ratio = (
                    float(np.median(ra_pos) / max(1e-4, med_ref_area)) if len(ra_pos) > 0 else 0.0
                )
                p6_small = 1.0 if area_ratio < 0.45 else 0.0

                pt_arr = pts_times_arr[arm_id]
                near_pts = (
                    1.0 if (len(pt_arr) > 0 and np.any((pt_arr >= t0 - 3.0) & (pt_arr <= t1 + 3.0))) else 0.0
                )

                opp_arr = sig_times_arr[1 - arm_id]
                opp_same = (
                    1.0 if (len(opp_arr) > 0 and np.any((opp_arr >= t0 - 2.5) & (opp_arr <= t1 + 2.5))) else 0.0
                )

                parou_m = float(np.max(sg.parou_cue[max(0, i0 - 6) : min(f_len, i1 + 6)]))
                stall_m = float(np.max(sg.stalling_sec[max(0, i0 - 18) : min(f_len, i1 + 6)])) / 20.0
                dgp_m = float(np.max(sg.position[max(0, i0 - 18) : min(f_len, i1 + 6), 1]))
                life_act = float(np.mean(sg.lifecycle[i0:i1, 1]))
                end_frac = float(t_mid / dur_total)
                near_end = 1.0 if (dur_total - t1) < 12.0 else 0.0

                mp_open_vals = [x[5] for x in c_pts if x[5] >= 0.0]
                mp_fist_vals = [x[6] for x in c_pts if x[6] >= 0.0]
                mp_open = float(np.mean(mp_open_vals)) if mp_open_vals else 0.5
                mp_fist = float(np.mean(mp_fist_vals)) if mp_fist_vals else 0.5
                mp_has = 1.0 if mp_open_vals else 0.0
                r_strict_f = float(np.mean([1.0 if x[4] else 0.0 for x in r_only])) if r_only else 0.0

                # Pillar 7 hard replay / cutaway / winner-raise guard
                if p7_bad > 0.60:
                    continue
                if is_student and n_tot < 2 and max_p < 0.45:
                    continue

                anchors: list[tuple[float, float, float, float]] = []
                for x in c_pts:
                    if x[7] is not None:
                        anchors.append((float(x[0]), float(x[7][0]), float(x[7][1]), float(x[7][2])))
                if not anchors:
                    # Fallback anchor from nearest ref_kp frame around t_mid
                    mid_k = int(np.clip(np.searchsorted(t, t_mid), 0, f_len - 1))
                    fb = _anchor_from_ref_kp(arr, mid_k, arm_id, frame_hw)
                    if fb is not None:
                        anchors.append((t_mid, fb[0], fb[1], fb[2]))

                feat = np.array(
                    [
                        1.0 if is_student else 0.0,
                        max_p,
                        mean_p,
                        top3_p,
                        dr_max_p,
                        p_int,
                        n_ge_05,
                        n_ge_07,
                        float(np.clip(logit_margin, -2.0, 2.0)),
                        mean_pts,
                        max_pts,
                        mean_alt,
                        mean_other,
                        mean_un,
                        math.log1p(n_r),
                        math.log1p(n_dr),
                        min(dur, 6.0) / 6.0,
                        float(np.clip(up_m, -1.0, 1.5)),
                        min(hz_m, 2.5) / 2.5,
                        min(hz_max, 2.5) / 2.5,
                        hz_frac,
                        elb_str,
                        p7_bad,
                        p6_small,
                        near_pts,
                        parou_m,
                        min(stall_m, 1.5),
                        dgp_m,
                        life_act,
                        end_frac,
                        near_end,
                        mp_open,
                        mp_fist,
                        mp_has,
                        opp_same,
                        r_strict_f,
                    ],
                    dtype=np.float64,
                )
                cands.append(
                    AdvPenCandidate(
                        match_id=match_id,
                        kind=kind,
                        arm_id=arm_id,
                        arm=arm_name,
                        athlete=athlete,
                        t_start=round(t0, 2),
                        t_end=round(t1, 2),
                        t_mid=round(t_mid, 2),
                        duration_sec=round(dur, 2),
                        is_student=is_student,
                        max_p=round(max_p, 4),
                        top3_p=round(top3_p, 4),
                        n_frames=n_tot,
                        features=feat,
                        hand_anchors=anchors,
                    )
                )
        cands.sort(key=lambda c: (c.t_mid, c.arm_id))
        return cands

    adv_cands = _build_for_signal(SIGNAL_COL_ADVANTAGE, "advantage", with_horiz=include_horiz_adv)
    pen_cands = _build_for_signal(SIGNAL_COL_PENALTY, "penalty", with_horiz=False)
    return adv_cands, pen_cands


def _max_consecutive_true(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for val in mask:
        if bool(val):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def enrich_candidates_v2(
    bf: BoutFeatures,
    adv_cands: list[AdvPenCandidate],
    pen_cands: list[AdvPenCandidate],
) -> None:
    """Attaches v2 temporal/streak/bout-context features and 768-d DINOv2 hand embeddings in-place."""
    arr = bf.arrays
    t = arr["t"]
    t_max = float(t[-1]) if len(t) > 0 else 1.0
    rf = arr["r_frame"]
    rt = t[rf] if len(rf) > 0 else np.zeros(0, dtype=np.float64)
    r_arm = arr["r_arm"]
    r_ok = arr["r_tile_ok"]
    r_ps = arr["r_ps"]
    r_emb = arr.get("r_emb")

    dr_t = arr.get("dr_t", np.zeros(0, dtype=np.float64))
    dr_arm = arr.get("dr_arm", np.zeros(0, dtype=np.int8))
    dr_ok = arr.get("dr_tile_ok", np.zeros(0, dtype=bool))
    dr_ps = arr.get("dr_ps", np.zeros((0, 5), dtype=np.float32))
    dr_emb = arr.get("dr_emb")

    ref_has = arr.get("ref_has_kp", np.zeros(0, dtype=bool))
    ref_vis = float(np.mean(ref_has)) if len(ref_has) > 0 else 0.0

    for col, clist in ((SIGNAL_COL_ADVANTAGE, adv_cands), (SIGNAL_COL_PENALTY, pen_cands)):
        bout_max_p = max((c.max_p for c in clist), default=1e-4)
        bout_n = len(clist)
        for c in clist:
            consec05 = 0.0
            consec065 = 0.0
            dr_top3 = 0.0
            opp_max_p = 0.0
            emb_vec: np.ndarray | None = None

            if len(rf) > 0:
                m = (r_arm == c.arm_id) & r_ok & (rt >= c.t_start - 0.2) & (rt <= c.t_end + 0.2)
                if np.any(m):
                    ps_sub = r_ps[m, col]
                    consec05 = math.log1p(_max_consecutive_true(ps_sub >= 0.50))
                    consec065 = math.log1p(_max_consecutive_true(ps_sub >= 0.65))
                    if r_emb is not None:
                        w_e = np.maximum(0.05, ps_sub).astype(np.float32)[:, None]
                        em = (r_emb[m].astype(np.float32) * w_e).sum(axis=0)
                        nrm = float(np.linalg.norm(em))
                        if nrm > 1e-6:
                            emb_vec = (em / nrm).astype(np.float32)
                mo = (r_arm == (1 - c.arm_id)) & r_ok & (rt >= c.t_start - 2.0) & (rt <= c.t_end + 2.0)
                if np.any(mo):
                    opp_max_p = float(np.max(r_ps[mo, col]))

            if len(dr_t) > 0:
                md = (dr_arm == c.arm_id) & dr_ok & (dr_t >= c.t_start - 0.2) & (dr_t <= c.t_end + 0.2)
                if np.any(md):
                    dp = dr_ps[md, col]
                    dr_top3 = float(np.mean(np.sort(dp)[-min(3, len(dp)) :]))
                    if emb_vec is None and dr_emb is not None:
                        w_e = np.maximum(0.05, dp).astype(np.float32)[:, None]
                        em = (dr_emb[md].astype(np.float32) * w_e).sum(axis=0)
                        nrm = float(np.linalg.norm(em))
                        if nrm > 1e-6:
                            emb_vec = (em / nrm).astype(np.float32)

            c.extra_features = np.array(
                [
                    consec05,
                    consec065,
                    dr_top3,
                    opp_max_p,
                    min(t_max, 600.0) / 360.0,
                    math.log1p(bout_n) / 3.0,
                    float(c.max_p / max(0.05, bout_max_p)),
                    ref_vis,
                ],
                dtype=np.float64,
            )
            c.emb = emb_vec


def fit_multiclass_embedding_probes(
    adv_pos_embs: list[np.ndarray],
    adv_neg_embs: list[np.ndarray],
    pen_pos_embs: list[np.ndarray],
    pen_neg_embs: list[np.ndarray],
    pts_embs: list[np.ndarray],
    *,
    ridge: float = 20.0,
) -> dict[str, np.ndarray | None]:
    """Fits class-balanced unit-norm 768-d Ridge probes (`adv`, `pen`, `pts`) on training-fold embeddings."""

    def _solve_probe(pos_list: list[np.ndarray], neg_list: list[np.ndarray]) -> np.ndarray | None:
        if len(pos_list) < 3 or len(neg_list) < 5:
            return None
        x_mat = np.stack(pos_list + neg_list).astype(np.float64)
        n_pos = len(pos_list)
        n_neg = len(neg_list)
        n_tot = n_pos + n_neg
        y = np.array([1.0] * n_pos + [0.0] * n_neg, dtype=np.float64)
        w_bal = np.array([0.5 / n_pos] * n_pos + [0.5 / n_neg] * n_neg, dtype=np.float64) * n_tot
        sw = np.sqrt(w_bal)
        xw = x_mat * sw[:, None]
        yw = (y - 0.5) * sw
        gram = xw @ xw.T + float(ridge) * np.eye(n_tot, dtype=np.float64)
        alpha = np.linalg.solve(gram, yw)
        w = xw.T @ alpha
        nrm = float(np.linalg.norm(w))
        return (w / nrm) if nrm > 1e-6 else None

    return {
        "adv": _solve_probe(adv_pos_embs, adv_neg_embs),
        "pen": _solve_probe(pen_pos_embs, pen_neg_embs),
        "pts": _solve_probe(pts_embs, adv_pos_embs + pen_pos_embs + adv_neg_embs[:200]),
    }


def build_v2_cv_features(
    cand: AdvPenCandidate,
    probes: dict[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Builds the 48-dim v2 Pure-CV episode feature vector (base 36 + extra 8 + multi-emb probes 4)."""
    extra = (
        cand.extra_features
        if cand.extra_features is not None
        else np.zeros(len(ADV_PEN_V2_EXTRA_FEATURE_NAMES), dtype=np.float64)
    )
    if probes is None or cand.emb is None:
        emb_feats = np.array([0.0, 0.0, 0.0, 1.0 if cand.emb is not None else 0.0], dtype=np.float64)
    else:
        e = cand.emb.astype(np.float64)
        sa = float(np.dot(e, probes["adv"])) if probes.get("adv") is not None else 0.0
        sp = float(np.dot(e, probes["pen"])) if probes.get("pen") is not None else 0.0
        st = float(np.dot(e, probes["pts"])) if probes.get("pts") is not None else 0.0
        emb_feats = np.array([sa, sp, st, 1.0], dtype=np.float64)
    return np.concatenate([cand.features, extra, emb_feats])


def build_v7_state_context_features(
    cand: AdvPenCandidate,
    state_context: BlindStateContext | None = None,
) -> np.ndarray:
    """Builds the 12-dim v7 blind positional-state & match-context feature block for one episode."""
    if state_context is None:
        return np.zeros(len(ADV_PEN_V7_STATE_CONTEXT_FEATURE_NAMES), dtype=np.float64)

    t0, t1 = float(cand.t_start), float(cand.t_end)

    def _near(times: list[float], before: float, after: float) -> float:
        return 1.0 if any((t0 - before) <= ts <= (t1 + after) for ts in times) else 0.0

    return np.array(
        [
            math.log1p(state_context.n_escapes) / 2.5,
            math.log1p(state_context.n_resets) / 2.5,
            math.log1p(state_context.n_guard_pulls) / 2.5,
            math.log1p(state_context.n_position_shifts) / 2.5,
            float(state_context.is_720p),
            float(state_context.is_kids),
            float(state_context.is_elevated_wide),
            _near(state_context.escape_times, 10.0, 3.0),
            _near(state_context.reset_times, 8.0, 4.0),
            _near(state_context.guard_pull_times, 12.0, 3.0),
            _near(state_context.position_shift_times, 10.0, 3.0),
            _near(state_context.scoring_trans_times, 10.0, 3.0),
        ],
        dtype=np.float64,
    )


def build_v7_cv_features(
    cand: AdvPenCandidate,
    probes: dict[str, np.ndarray | None] | None = None,
    state_context: BlindStateContext | None = None,
) -> np.ndarray:
    """Builds the 60-dim v7 Pure-CV episode feature vector (48 v2 dims + 12 blind state/context dims)."""
    return np.concatenate(
        [
            build_v2_cv_features(cand, probes=probes),
            build_v7_state_context_features(cand, state_context=state_context),
        ]
    )


def build_decision1_feature_block(
    verdict: dict[str, Any] | None,
    *,
    kind: str,
) -> np.ndarray:
    """Builds the 8-dim calibrated `gemini-decision-1` feature block for single-stage joint fusion."""
    if verdict is None:
        return np.zeros(len(DECISION1_BLOCK_FEATURE_NAMES), dtype=np.float64)
    sp = verdict.get("sig_probs") or {}
    p_adv = float(sp.get("advantage", 0.0))
    p_pen = float(sp.get("penalty", 0.0))
    p_pts = float(sp.get("points", 0.0))
    p_other = float(sp.get("other", 0.0))
    p_un = float(sp.get("unusable", 0.0))
    p_oth_tot = p_other + p_un
    if kind == "advantage":
        p_t = p_adv
        p_nl = float(verdict.get("p_adv_noul", 0.0))
        best_non = max(p_pts, p_pen, p_other, p_un, 0.01)
    else:
        p_t = p_pen
        p_nl = float(verdict.get("p_pen_noul", 0.0))
        best_non = max(p_pts, p_adv, p_other, p_un, 0.01)
    return np.array(
        [
            1.0,
            _safe_logit(p_t, eps=0.02),
            _safe_logit(p_nl, eps=0.02),
            math.log(max(0.01, p_t) / best_non),
            1.0 if str(verdict.get("sig_choice") or "") == kind else 0.0,
            p_pts,
            p_oth_tot,
            float(verdict.get("p_double_pen_noul", 0.0)),
        ],
        dtype=np.float64,
    )


def blend_pmfs(pmf_a: np.ndarray, pmf_b: np.ndarray, weight_a: float = 0.60) -> np.ndarray:
    """Blends two discrete count PMFs with convex weights `(weight_a, 1 - weight_a)`."""
    wa = float(np.clip(weight_a, 0.0, 1.0))
    n_len = max(len(pmf_a), len(pmf_b), 1)
    out = np.zeros(n_len, dtype=np.float64)
    out[: len(pmf_a)] += wa * np.asarray(pmf_a, dtype=np.float64)
    out[: len(pmf_b)] += (1.0 - wa) * np.asarray(pmf_b, dtype=np.float64)
    tot = float(out.sum())
    if tot > 0.0:
        out /= tot
    return out


def decode_bayes_l1_from_pmf(pmf: np.ndarray, quantile: float = 0.50) -> int:
    """Returns exact Bayes-L1 integer median directly from a discrete count PMF."""
    if len(pmf) == 0:
        return 0
    return int(np.searchsorted(np.cumsum(pmf), float(np.clip(quantile, 0.01, 0.99))))


def pmf_pair_win_probs(pmf_a: np.ndarray, pmf_b: np.ndarray) -> tuple[float, float]:
    """Returns exact `(P(C_a > C_b), P(C_b > C_a))` directly from two discrete count PMFs."""
    joint = np.outer(np.asarray(pmf_a, dtype=np.float64), np.asarray(pmf_b, dtype=np.float64))
    ia, ib = np.indices(joint.shape)
    return float(joint[ia > ib].sum()), float(joint[ib > ia].sum())


def ibjjf_pmf_tiebreak_winner(
    pts_a: int,
    pts_b: int,
    pmf_adv_a: np.ndarray,
    pmf_adv_b: np.ndarray,
    pmf_pen_a: np.ndarray,
    pmf_pen_b: np.ndarray,
    *,
    margin: float = 0.01,
) -> str:
    """Bayesian IBJJF tie-break winner directly from discrete Advantage & Penalty count PMFs."""
    if int(pts_a) != int(pts_b):
        return "A" if int(pts_a) > int(pts_b) else "B"

    da = decode_bayes_l1_from_pmf(pmf_adv_a)
    db = decode_bayes_l1_from_pmf(pmf_adv_b)
    if da != db:
        return "A" if da > db else "B"

    pa_gt_b, pb_gt_a = pmf_pair_win_probs(pmf_adv_a, pmf_adv_b)
    if abs(pa_gt_b - pb_gt_a) > margin:
        return "A" if pa_gt_b > pb_gt_a else "B"

    qa = decode_bayes_l1_from_pmf(pmf_pen_a)
    qb = decode_bayes_l1_from_pmf(pmf_pen_b)
    if qa != qb:
        return "A" if qa < qb else "B"

    pb_more_pen, pa_more_pen = pmf_pair_win_probs(pmf_pen_b, pmf_pen_a)
    if abs(pb_more_pen - pa_more_pen) > margin:
        return "A" if pb_more_pen > pa_more_pen else "B"

    return "tie"


# ---------------------------------------------------------------------------
# Exact Poisson-Binomial NLL Episode Model + Bayes-L1 Median Count Decoder
# ---------------------------------------------------------------------------


def poisson_binomial_pmf(probs: np.ndarray | list[float]) -> np.ndarray:
    """Computes the exact discrete PMF of `C = sum_i Bernoulli(p_i)`."""
    pmf = np.array([1.0], dtype=np.float64)
    for raw_p in probs:
        p = float(np.clip(raw_p, 0.0, 1.0))
        nxt = np.zeros(len(pmf) + 1, dtype=np.float64)
        nxt[:-1] += pmf * (1.0 - p)
        nxt[1:] += pmf * p
        pmf = nxt
    total = float(pmf.sum())
    if total > 0.0:
        pmf /= total
    return pmf


def decode_bayes_l1_count(probs: np.ndarray | list[float], quantile: float = 0.50) -> int:
    """Returns the exact integer count minimizing expected L1 error (`quantile=0.50` median)."""
    if len(probs) == 0:
        return 0
    pmf = poisson_binomial_pmf(probs)
    cdf = np.cumsum(pmf)
    return int(np.searchsorted(cdf, float(np.clip(quantile, 0.01, 0.99))))


@dataclass
class PoissonBinomialCountModel:
    """L2-regularized logistic episode model trained with exact Poisson-Binomial NLL."""

    weights: np.ndarray
    bias: float
    feat_mean: np.ndarray
    feat_std: np.ndarray
    l2: float = 15.0
    quantile: float = 0.50

    def predict_probs(self, x_mat: np.ndarray) -> np.ndarray:
        if len(x_mat) == 0:
            return np.zeros(0, dtype=np.float64)
        xn = (x_mat - self.feat_mean) / self.feat_std
        z = np.clip(xn @ self.weights + self.bias, -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_logits(self, x_mat: np.ndarray) -> np.ndarray:
        if len(x_mat) == 0:
            return np.zeros(0, dtype=np.float64)
        xn = (x_mat - self.feat_mean) / self.feat_std
        return np.clip(xn @ self.weights + self.bias, -12.0, 12.0)

    def predict_count(self, x_mat: np.ndarray, quantile: float | None = None) -> tuple[int, np.ndarray]:
        probs = self.predict_probs(x_mat)
        q = self.quantile if quantile is None else quantile
        return decode_bayes_l1_count(probs, quantile=q), probs

    @classmethod
    def fit(
        cls,
        bags: list[tuple[np.ndarray, int]],
        *,
        l2: float = 15.0,
        quantile: float = 0.50,
        maxiter: int = 250,
    ) -> PoissonBinomialCountModel:
        non_empty = [(np.asarray(x, dtype=np.float64), int(y)) for x, y in bags if len(x) > 0]
        if not non_empty:
            raise ValueError("Cannot fit PoissonBinomialCountModel on empty bags.")
        x_cat = np.concatenate([x for x, _ in non_empty], axis=0)
        mu = x_cat.mean(axis=0)
        sd = np.maximum(1e-3, x_cat.std(axis=0))
        bags_norm = [((x - mu) / sd, y) for x, y in non_empty]
        dim = x_cat.shape[1]

        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:dim]
            b = float(theta[dim])
            nll = 0.5 * l2 * float(np.dot(w, w))
            gw = l2 * w.copy()
            gb = 0.0
            for x_bag, y in bags_norm:
                z = np.clip(x_bag @ w + b, -20.0, 20.0)
                p = 1.0 / (1.0 + np.exp(-z))
                k_len = len(p)
                pmf = poisson_binomial_pmf(p)
                if y <= k_len:
                    py = max(1e-12, float(pmf[y]))
                    nll -= math.log(py)
                    pref = [np.array([1.0], dtype=np.float64)]
                    for i in range(k_len - 1):
                        prev = pref[-1]
                        nxt = np.zeros(len(prev) + 1, dtype=np.float64)
                        nxt[:-1] += prev * (1.0 - p[i])
                        nxt[1:] += prev * p[i]
                        pref.append(nxt)
                    suff: list[np.ndarray] = [np.array([1.0], dtype=np.float64)] * k_len
                    for i in range(k_len - 2, -1, -1):
                        prev = suff[i + 1]
                        nxt = np.zeros(len(prev) + 1, dtype=np.float64)
                        nxt[:-1] += prev * (1.0 - p[i + 1])
                        nxt[1:] += prev * p[i + 1]
                        suff[i] = nxt
                    for i in range(k_len):
                        a_arr, c_arr = pref[i], suff[i]
                        max_idx = len(a_arr) + len(c_arr) - 2

                        def _conv_at(
                            idx: int,
                            _a: np.ndarray = a_arr,
                            _c: np.ndarray = c_arr,
                            _max: int = max_idx,
                        ) -> float:
                            if idx < 0 or idx > _max:
                                return 0.0
                            lo = max(0, idx - len(_c) + 1)
                            hi = min(len(_a) - 1, idx)
                            stop = idx - hi - 1 if idx - hi > 0 else None
                            return float(np.dot(_a[lo : hi + 1], _c[idx - lo : stop : -1]))

                        p_ym1 = _conv_at(y - 1)
                        p_y = _conv_at(y)
                        dz = -(p_ym1 - p_y) / py * p[i] * (1.0 - p[i])
                        gw += dz * x_bag[i]
                        gb += dz
                else:
                    nll -= float(np.sum(np.log(np.maximum(1e-12, p))))
                    dz = -(1.0 - p)
                    gw += x_bag.T @ dz
                    gb += float(np.sum(dz))
            return nll, np.append(gw, gb)

        theta0 = np.zeros(dim + 1, dtype=np.float64)
        theta0[dim] = -2.0
        res = minimize(_loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        return cls(
            weights=res.x[:dim].copy(),
            bias=float(res.x[dim]),
            feat_mean=mu,
            feat_std=sd,
            l2=l2,
            quantile=quantile,
        )

    @classmethod
    def fit_multi_domain(
        cls,
        cal_bags: list[tuple[np.ndarray, int]],
        train_bags: list[tuple[np.ndarray, int]],
        *,
        d_cv: int,
        l2_cv: float = 16.0,
        l2_d1: float = 6.0,
        tr_weight: float = 1.0,
        delta_l2: float = 2.0,
        quantile: float = 0.50,
        maxiter: int = 160,
    ) -> PoissonBinomialCountModel:
        """Single-stage joint Poisson-Binomial fit across `cal` + `train_v1` with domain intercept `delta_train`.

        Shares CV feature weights `w[:d_cv]` across both corpora, learns Decision-1 weights
        `w[d_cv:]` cleanly on `cal` (zero-padded on `train_v1`), and absorbs base-rate differences
        between `train_v1` and `cal` via a single regularized scalar shift `delta_train` so
        inference on `cal` stays calibrated to `b_cal`.
        """
        cal_ne = [(np.asarray(x, dtype=np.float64), int(y)) for x, y in cal_bags if len(x) > 0]
        tr_ne = [(np.asarray(x, dtype=np.float64), int(y)) for x, y in train_bags if len(x) > 0]
        if not cal_ne:
            raise ValueError("Cannot fit multi-domain model with empty cal_bags.")

        x_all_cv = np.concatenate([x[:, :d_cv] for x, _ in (cal_ne + tr_ne)], axis=0)
        mu_cv = x_all_cv.mean(axis=0)
        sd_cv = np.maximum(1e-3, x_all_cv.std(axis=0))
        dim = cal_ne[0][0].shape[1]
        d_d1 = dim - d_cv
        if d_d1 > 0:
            x_cal_d1 = np.concatenate([x[:, d_cv:] for x, _ in cal_ne], axis=0)
            mu = np.concatenate([mu_cv, np.zeros(d_d1, dtype=np.float64)])
            sd = np.concatenate([sd_cv, np.maximum(1e-3, x_cal_d1.std(axis=0))])
            l2_vec = np.concatenate([np.full(d_cv, float(l2_cv)), np.full(d_d1, float(l2_d1))])
        else:
            mu, sd = mu_cv, sd_cv
            l2_vec = np.full(dim, float(l2_cv))

        cal_n = [((x - mu) / sd, y) for x, y in cal_ne]
        tr_n = [((x - mu) / sd, y) for x, y in tr_ne]
        has_tr = len(tr_n) > 0 and tr_weight > 0.0

        def _bag_nll_grad(
            x_bag: np.ndarray, y: int, w: np.ndarray, b_eff: float
        ) -> tuple[float, np.ndarray, float]:
            z = np.clip(x_bag @ w + b_eff, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            k_len = len(p)
            pmf = poisson_binomial_pmf(p)
            if y <= k_len:
                py = max(1e-12, float(pmf[y]))
                loss = -math.log(py)
                pref = [np.array([1.0], dtype=np.float64)]
                for i in range(k_len - 1):
                    prev = pref[-1]
                    nxt = np.zeros(len(prev) + 1, dtype=np.float64)
                    nxt[:-1] += prev * (1.0 - p[i])
                    nxt[1:] += prev * p[i]
                    pref.append(nxt)
                suff: list[np.ndarray] = [np.array([1.0], dtype=np.float64)] * k_len
                for i in range(k_len - 2, -1, -1):
                    prev = suff[i + 1]
                    nxt = np.zeros(len(prev) + 1, dtype=np.float64)
                    nxt[:-1] += prev * (1.0 - p[i + 1])
                    nxt[1:] += prev * p[i + 1]
                    suff[i] = nxt
                dz = np.zeros(k_len, dtype=np.float64)
                for i in range(k_len):
                    a_arr, c_arr = pref[i], suff[i]
                    max_idx = len(a_arr) + len(c_arr) - 2

                    def _conv_at(
                        idx: int,
                        _a: np.ndarray = a_arr,
                        _c: np.ndarray = c_arr,
                        _max: int = max_idx,
                    ) -> float:
                        if idx < 0 or idx > _max:
                            return 0.0
                        lo = max(0, idx - len(_c) + 1)
                        hi = min(len(_a) - 1, idx)
                        stop = idx - hi - 1 if idx - hi > 0 else None
                        return float(np.dot(_a[lo : hi + 1], _c[idx - lo : stop : -1]))

                    dz[i] = -(_conv_at(y - 1) - _conv_at(y)) / py * p[i] * (1.0 - p[i])
                return loss, x_bag.T @ dz, float(np.sum(dz))
            loss = -float(np.sum(np.log(np.maximum(1e-12, p))))
            dz = -(1.0 - p)
            return loss, x_bag.T @ dz, float(np.sum(dz))

        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:dim]
            b_cal = float(theta[dim])
            d_tr = float(theta[dim + 1]) if has_tr else 0.0
            nll = 0.5 * float(np.sum(l2_vec * w * w)) + (0.5 * delta_l2 * d_tr * d_tr if has_tr else 0.0)
            gw = l2_vec * w
            gb = 0.0
            gd = delta_l2 * d_tr if has_tr else 0.0
            for xb, y in cal_n:
                ls, g_w, g_b = _bag_nll_grad(xb, y, w, b_cal)
                nll += ls
                gw += g_w
                gb += g_b
            if has_tr:
                for xb, y in tr_n:
                    ls, g_w, g_b = _bag_nll_grad(xb, y, w, b_cal + d_tr)
                    nll += tr_weight * ls
                    gw += tr_weight * g_w
                    gb += tr_weight * g_b
                    gd += tr_weight * g_b
                return nll, np.concatenate([gw, [gb, gd]])
            return nll, np.append(gw, gb)

        theta0 = np.zeros(dim + (2 if has_tr else 1), dtype=np.float64)
        theta0[dim] = -2.0
        res = minimize(_loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        return cls(
            weights=res.x[:dim].copy(),
            bias=float(res.x[dim]),
            feat_mean=mu,
            feat_std=sd,
            l2=l2_cv,
            quantile=quantile,
        )


def select_verification_bursts(
    match_id: str,
    frame_hw: tuple[int, int],
    adv_cands: list[AdvPenCandidate],
    pen_cands: list[AdvPenCandidate],
    *,
    adv_min_p: float = 0.25,
    adv_max_p: float = 0.96,
    pen_min_p: float = 0.22,
    include_horiz_adv: bool = True,
    horiz_min_hz: float = 1.15,
    horiz_min_straight: float = 0.65,
    horiz_min_dur: float = 0.50,
    merge_overlap_sec: float = 2.5,
) -> list[VerificationBurst]:
    """Selects and deduplicates uncertain Advantage/Penalty bursts for `gemini-decision-1`."""
    idx_hz_max = ADV_PEN_FEATURE_NAMES.index("hz_max")
    idx_elb = ADV_PEN_FEATURE_NAMES.index("elbow_straight")
    idx_parou = ADV_PEN_FEATURE_NAMES.index("parou_max")
    idx_near_pts = ADV_PEN_FEATURE_NAMES.index("near_pts")

    bursts: list[VerificationBurst] = []

    for ai, c in enumerate(adv_cands):
        qualifies = False
        reason = ""
        prio = 0.0
        if c.is_student and adv_min_p <= c.max_p <= adv_max_p:
            qualifies = True
            reason = "adv_student"
            prio = float(c.max_p)
        elif (
            include_horiz_adv
            and (not c.is_student)
            and float(c.features[idx_hz_max]) * 2.5 >= horiz_min_hz
            and float(c.features[idx_elb]) >= horiz_min_straight
            and c.duration_sec >= horiz_min_dur
            and float(c.features[idx_parou]) < 0.25
            and float(c.features[idx_near_pts]) < 0.5
        ):
            qualifies = True
            reason = "adv_horiz_pose"
            prio = 0.35 + 0.15 * float(c.features[idx_elb])
        if qualifies:
            bursts.append(
                VerificationBurst(
                    burst_key=c.burst_key,
                    match_id=match_id,
                    arm_id=c.arm_id,
                    arm=c.arm,
                    athlete=c.athlete,
                    t_start=c.t_start,
                    t_end=c.t_end,
                    t_mid=c.t_mid,
                    frame_hw=frame_hw,
                    hand_anchors=list(c.hand_anchors),
                    adv_cand_idx=ai,
                    pen_cand_idx=None,
                    priority_score=round(prio, 4),
                    reason=reason,
                )
            )

    for pi, c in enumerate(pen_cands):
        if c.max_p < pen_min_p:
            continue
        # Check if an existing Advantage burst on the same arm overlaps within merge_overlap_sec
        matched_b: VerificationBurst | None = None
        for b in bursts:
            if (
                b.arm_id == c.arm_id
                and b.pen_cand_idx is None
                and b.t_end >= c.t_start - merge_overlap_sec
                and b.t_start <= c.t_end + merge_overlap_sec
            ):
                matched_b = b
                break
        if matched_b is not None:
            matched_b.pen_cand_idx = pi
            matched_b.t_start = min(matched_b.t_start, c.t_start)
            matched_b.t_end = max(matched_b.t_end, c.t_end)
            matched_b.t_mid = round(0.5 * (matched_b.t_start + matched_b.t_end), 2)
            matched_b.hand_anchors = sorted(matched_b.hand_anchors + list(c.hand_anchors), key=lambda x: x[0])
            matched_b.priority_score = max(matched_b.priority_score, float(c.max_p))
            matched_b.reason = f"{matched_b.reason}+pen_student"
        else:
            bursts.append(
                VerificationBurst(
                    burst_key=c.burst_key,
                    match_id=match_id,
                    arm_id=c.arm_id,
                    arm=c.arm,
                    athlete=c.athlete,
                    t_start=c.t_start,
                    t_end=c.t_end,
                    t_mid=c.t_mid,
                    frame_hw=frame_hw,
                    hand_anchors=list(c.hand_anchors),
                    adv_cand_idx=None,
                    pen_cand_idx=pi,
                    priority_score=round(float(c.max_p), 4),
                    reason="pen_student",
                )
            )

    bursts.sort(key=lambda b: (b.t_mid, b.arm_id))
    return bursts


# ---------------------------------------------------------------------------
# Masked Media Extraction & gemini-decision-1 Verification
# ---------------------------------------------------------------------------


def _crop_pad_bgr(frame_bgr: np.ndarray, cx: float, cy: float, side: float) -> np.ndarray:
    s = max(32, round(side))
    h, w = frame_bgr.shape[:2]
    x0 = round(cx - s / 2.0)
    y0 = round(cy - s / 2.0)
    out = np.zeros((s, s, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + s), min(h, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = frame_bgr[sy0:sy1, sx0:sx1]
    return out


def extract_ref_hand_strip_jpeg(
    local_masked_mp4: Path,
    burst: VerificationBurst,
    *,
    max_frames: int = 5,
    tile_size: int = 192,
) -> tuple[bytes | None, int]:
    """Extracts a crisp 5-frame zoomed referee hand/forearm strip strictly from the masked MP4."""
    anchors = burst.hand_anchors
    if not anchors:
        return None, 0

    if len(anchors) > max_frames:
        picks = np.linspace(0, len(anchors) - 1, max_frames).round().astype(int)
        chosen = [anchors[int(j)] for j in picks]
    else:
        chosen = list(anchors)

    cap = cv2.VideoCapture(str(local_masked_mp4))
    if not cap.isOpened():
        return None, 0

    tiles_rgb: list[Image.Image] = []
    try:
        for t_sec, cx, cy, side_px in chosen:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t_sec)) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            crop = _crop_pad_bgr(frame, cx, cy, side_px)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tiles_rgb.append(Image.fromarray(rgb).resize((tile_size, tile_size), Image.Resampling.BICUBIC))
    finally:
        cap.release()

    if not tiles_rgb:
        return None, 0

    n_img = len(tiles_rgb)
    sheet = Image.new("RGB", (n_img * tile_size, tile_size), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(tiles_rgb):
        x = i * tile_size
        sheet.paste(im, (x, 0))
        draw.rectangle([x, 0, x + 26, 18], fill=(0, 0, 0))
        draw.text((x + 4, 2), f"#{i + 1}", fill=(255, 255, 255))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), n_img


def cut_masked_adv_pen_clip_mp4(
    local_masked_mp4: Path,
    t_mid: float,
    *,
    half_window_sec: float = 3.0,
    width: int = 768,
    fps: int = 3,
) -> tuple[bytes, float, float]:
    """Cuts a masked, audio-stripped (`-an`) 6-second H.264 clip around `t_mid`, deleting temp file."""
    t0 = max(0.0, float(t_mid) - float(half_window_sec))
    dur = float(half_window_sec) * 2.0
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_p = Path(tmp.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{t0:.2f}",
                "-i",
                str(local_masked_mp4),
                "-t",
                f"{dur:.2f}",
                "-an",
                "-vf",
                f"fps={int(fps)},scale={int(width)}:-2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "28",
                "-movflags",
                "+faststart",
                str(out_p),
            ],
            check=True,
        )
        return out_p.read_bytes(), round(t0, 2), round(dur, 2)
    finally:
        with contextlib.suppress(OSError):
            out_p.unlink(missing_ok=True)


def call_decision1_adv_pen_burst(
    client: Any,
    burst: VerificationBurst,
    *,
    clip_mp4_bytes: bytes,
    t0: float,
    clip_dur: float,
    hand_strip_jpeg: bytes | None = None,
    n_strip_frames: int = 0,
    budget_guard: BudgetGuard | None = None,
) -> dict[str, Any]:
    """Calls `gemini-decision-1` (`v1beta`, `client.decisions.create`) on one masked Adv/Pen burst."""
    if budget_guard is not None:
        budget_guard.check_can_spend(reserve_usd=0.002)

    inputs: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"IBJJF BJJ match burst ({t0:.1f}s to {t0 + clip_dur:.1f}s, center {burst.t_mid:.1f}s). "
                f"Target referee arm: {burst.arm.upper()} arm (Athlete {burst.athlete}). "
                "Broadcast scoreboard regions are masked black.\n"
            ),
        },
        {
            "type": "video",
            "data": base64.b64encode(clip_mp4_bytes).decode("ascii"),
            "mime_type": "video/mp4",
        },
    ]
    if hand_strip_jpeg and n_strip_frames > 0:
        inputs.append(
            {
                "type": "text",
                "text": (
                    f"Zoomed referee {burst.arm.upper()}-hand/forearm contact strip "
                    f"({n_strip_frames} chronological frames #1..#{n_strip_frames} around {burst.t_mid:.1f}s):\n"
                ),
            }
        )
        inputs.append(
            {
                "type": "image",
                "data": base64.b64encode(hand_strip_jpeg).decode("ascii"),
                "mime_type": "image/jpeg",
                "resolution": "high",
            }
        )

    ts0 = time.perf_counter()
    res = None
    blocked = False
    last_err = ""
    for attempt in range(3):
        try:
            res = client.decisions.create(
                model=DECISION1_MODEL,
                input=inputs,
                questions=DECISION1_ADV_PEN_QUESTIONS,
            )
            break
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            low = last_err.lower()
            if "prohibited_content" in low or "input blocked" in low or "safety" in low:
                blocked = True
                break
            time.sleep(0.5 * (attempt + 1))

    dt_ms = round((time.perf_counter() - ts0) * 1000.0, 1)
    if res is None:
        return {
            "burst_key": burst.burst_key,
            "match_id": burst.match_id,
            "arm": burst.arm,
            "athlete": burst.athlete,
            "t_start": burst.t_start,
            "t_end": burst.t_end,
            "t_mid": burst.t_mid,
            "reason": burst.reason,
            "n_strip_frames": int(n_strip_frames),
            "t0": t0,
            "clip_dur": clip_dur,
            "blocked": True,
            "error": last_err[:200],
            "latency_ms": dt_ms,
            "input_tokens": 0,
            "cost_usd": 0.0,
            "sig_choice": "unusable",
            "sig_probs": {
                "advantage": 0.0,
                "penalty": 0.0,
                "points": 0.0,
                "other": 0.0,
                "unusable": 1.0,
            },
            "p_adv_noul": 0.0,
            "p_pen_noul": 0.0,
            "p_double_pen_noul": 0.0,
        }

    usage = getattr(res, "usage", None)
    in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
    cost_usd = round((in_tok / 1_000_000.0) * DECISION1_USD_PER_1M_INPUT_TOKENS, 6)
    if budget_guard is not None:
        budget_guard.spent_conservative_usd = round(budget_guard.spent_conservative_usd + cost_usd, 6)
        budget_guard.spent_pricing_table_usd = round(budget_guard.spent_pricing_table_usd + cost_usd, 6)
        budget_guard.total_input_tokens += in_tok
        budget_guard.call_count += 1

    answers = res.answers
    sc = answers["signal_class"]
    sig_probs = {k: round(float(v), 5) for k, v in (sc.probabilities or {}).items()}
    return {
        "burst_key": burst.burst_key,
        "match_id": burst.match_id,
        "arm": burst.arm,
        "athlete": burst.athlete,
        "t_start": burst.t_start,
        "t_end": burst.t_end,
        "t_mid": burst.t_mid,
        "reason": burst.reason,
        "n_strip_frames": int(n_strip_frames),
        "t0": t0,
        "clip_dur": clip_dur,
        "blocked": blocked,
        "latency_ms": dt_ms,
        "input_tokens": in_tok,
        "cost_usd": cost_usd,
        "sig_choice": str(sc.choice),
        "sig_probs": sig_probs,
        "p_adv_noul": round(float(answers["is_advantage_noul"].noul), 5),
        "p_pen_noul": round(float(answers["is_penalty_noul"].noul), 5),
        "p_double_pen_noul": round(float(answers["is_double_penalty_noul"].noul), 5),
    }


def match_verdict_to_candidate(
    cand: AdvPenCandidate,
    verdicts_for_match: list[dict[str, Any]],
    *,
    tol_sec: float = 2.6,
) -> dict[str, Any] | None:
    """Finds the cached `gemini-decision-1` verdict matching a candidate episode on the same arm."""
    best: dict[str, Any] | None = None
    best_dt = 1e9
    for v in verdicts_for_match:
        if str(v.get("arm") or "") != cand.arm:
            continue
        if bool(v.get("blocked", False)):
            continue
        vt0 = float(v.get("t_start", v.get("t_mid", 0.0)))
        vt1 = float(v.get("t_end", v.get("t_mid", 0.0)))
        v_mid = float(v.get("t_mid", 0.5 * (vt0 + vt1)))
        if vt1 >= cand.t_start - tol_sec and vt0 <= cand.t_end + tol_sec:
            dt = abs(v_mid - cand.t_mid)
            if dt < best_dt:
                best_dt = dt
                best = v
    return best


def build_hybrid_episode_features(
    cv_logit: float,
    cand: AdvPenCandidate,
    verdict: dict[str, Any] | None,
    *,
    kind: str,
) -> np.ndarray:
    """Builds compact low-variance hybrid feature vector fusing Pure-CV logit + Decision-1 verdict."""
    has_d1 = 1.0 if verdict is not None else 0.0
    if verdict is None:
        return np.array(
            [
                cv_logit,
                1.0 if cand.is_student else 0.0,
                0.0,  # has_d1
                0.0,  # d1 target choice logit
                0.0,  # d1 target noul logit
                0.0,  # d1 points choice prob
                0.0,  # d1 other+unusable prob
                0.0,  # d1 double-pen noul
                0.0,  # interaction cv_logit * has_d1
            ],
            dtype=np.float64,
        )

    sp = verdict.get("sig_probs") or {}
    p_adv = float(sp.get("advantage", 0.0))
    p_pen = float(sp.get("penalty", 0.0))
    p_pts = float(sp.get("points", 0.0))
    p_oth = float(sp.get("other", 0.0)) + float(sp.get("unusable", 0.0))
    p_adv_n = float(verdict.get("p_adv_noul", 0.0))
    p_pen_n = float(verdict.get("p_pen_noul", 0.0))
    p_dbl_n = float(verdict.get("p_double_pen_noul", 0.0))

    if kind == "advantage":
        target_ch = _safe_logit(p_adv, eps=0.02)
        target_nl = _safe_logit(p_adv_n, eps=0.02)
    else:
        target_ch = _safe_logit(p_pen, eps=0.02)
        target_nl = _safe_logit(p_pen_n, eps=0.02)

    return np.array(
        [
            cv_logit,
            1.0 if cand.is_student else 0.0,
            has_d1,
            target_ch,
            target_nl,
            p_pts,
            p_oth,
            p_dbl_n,
            cv_logit * has_d1,
        ],
        dtype=np.float64,
    )


def apply_ibjjf_penalty_cascade(
    adv_a: int,
    adv_b: int,
    pen_a: int,
    pen_b: int,
) -> tuple[int, int]:
    """Enforces IBJJF Art. 7.2 invariant: 2nd penalty on an athlete awards >= 1 Advantage to opponent."""
    out_a = max(int(adv_a), 1) if int(pen_b) >= 2 else int(adv_a)
    out_b = max(int(adv_b), 1) if int(pen_a) >= 2 else int(adv_b)
    return out_a, out_b


# ---------------------------------------------------------------------------
# Deterministic IBJJF Tie-Break Winner & Unified Scorecard Metrics
# ---------------------------------------------------------------------------


def ibjjf_scoreboard_winner(
    pts_a: int,
    pts_b: int,
    adv_a: int,
    adv_b: int,
    pen_a: int,
    pen_b: int,
) -> str:
    """Deterministic IBJJF tie-break winner: Points -> Advantages -> Fewer Penalties."""
    if int(pts_a) != int(pts_b):
        return "A" if int(pts_a) > int(pts_b) else "B"
    if int(adv_a) != int(adv_b):
        return "A" if int(adv_a) > int(adv_b) else "B"
    if int(pen_a) != int(pen_b):
        return "A" if int(pen_a) < int(pen_b) else "B"
    return "tie"


def poisson_binomial_win_probs(
    probs_a: np.ndarray | list[float],
    probs_b: np.ndarray | list[float],
) -> tuple[float, float]:
    """Returns exact `(P(C_a > C_b), P(C_b > C_a))` for two independent Poisson-Binomial counts."""
    pmf_a = poisson_binomial_pmf(probs_a)
    pmf_b = poisson_binomial_pmf(probs_b)
    joint = np.outer(pmf_a, pmf_b)
    ia, ib = np.indices(joint.shape)
    return float(joint[ia > ib].sum()), float(joint[ib > ia].sum())


def ibjjf_probabilistic_tiebreak_winner(
    pts_a: int,
    pts_b: int,
    adv_probs_a: np.ndarray | list[float],
    adv_probs_b: np.ndarray | list[float],
    pen_probs_a: np.ndarray | list[float],
    pen_probs_b: np.ndarray | list[float],
    *,
    margin: float = 0.01,
) -> str:
    """Bayesian IBJJF tie-break winner using exact Poisson-Binomial posteriors when counts tie.

    Follows IBJJF hierarchy:
      1. Higher Points wins.
      2. Higher Bayes-L1 integer Advantages wins; if integer Advantages tie, higher exact
         posterior win probability `P(Adv_A > Adv_B)` vs `P(Adv_B > Adv_A)` breaks the tie.
      3. Fewer Bayes-L1 integer Penalties wins; if integer Penalties tie, higher exact
         posterior `P(Pen_B > Pen_A)` vs `P(Pen_A > Pen_B)` breaks the tie.
    """
    if int(pts_a) != int(pts_b):
        return "A" if int(pts_a) > int(pts_b) else "B"

    da = decode_bayes_l1_count(adv_probs_a)
    db = decode_bayes_l1_count(adv_probs_b)
    if da != db:
        return "A" if da > db else "B"

    pa_gt_b, pb_gt_a = poisson_binomial_win_probs(adv_probs_a, adv_probs_b)
    if abs(pa_gt_b - pb_gt_a) > margin:
        return "A" if pa_gt_b > pb_gt_a else "B"

    qa = decode_bayes_l1_count(pen_probs_a)
    qb = decode_bayes_l1_count(pen_probs_b)
    if qa != qb:
        return "A" if qa < qb else "B"

    pb_more_pen, pa_more_pen = poisson_binomial_win_probs(pen_probs_b, pen_probs_a)
    if abs(pb_more_pen - pa_more_pen) > margin:
        return "A" if pb_more_pen > pa_more_pen else "B"

    return "tie"


def evaluate_score_dimension(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Computes MAE (best & exact-side), median, p90, exact %, <=1 %, and per-family breakdown."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    best_errs = sorted(float(r["err_best"]) for r in rows)
    exact_errs = sorted(float(r["err_exact"]) for r in rows)

    def _pct(vals: list[float], p: float) -> float:
        if len(vals) == 1:
            return float(vals[0])
        k = (len(vals) - 1) * (p / 100.0)
        lo = math.floor(k)
        hi = min(len(vals) - 1, lo + 1)
        return float(vals[lo] * (1.0 - (k - lo)) + vals[hi] * (k - lo))

    non_tied = [r for r in rows if float(r["err_exact"]) != float(r["err_swapped"])]
    side_cons = (
        round(100.0 * sum(1 for r in non_tied if r["side_consistent"]) / len(non_tied), 2)
        if non_tied
        else 100.0
    )

    pred_tot = sum(int(r["pred_pair"][0]) + int(r["pred_pair"][1]) for r in rows)
    gt_tot = sum(int(r["gt_pair"][0]) + int(r["gt_pair"][1]) for r in rows)

    by_fam: dict[str, Any] = {}
    for fam in BROADCAST_FAMILIES:
        sub = [r for r in rows if r.get("hud_template") == fam]
        if sub:
            sb = sorted(float(r["err_best"]) for r in sub)
            se = sorted(float(r["err_exact"]) for r in sub)
            by_fam[fam] = {
                "n": len(sub),
                "mean_mae_best": round(sum(sb) / len(sub), 4),
                "mean_mae_exact_side": round(sum(se) / len(sub), 4),
                "exact_match_pct": round(100.0 * sum(1 for e in sb if e == 0.0) / len(sub), 2),
                "le_1_pct": round(100.0 * sum(1 for e in sb if e <= 1.0) / len(sub), 2),
            }

    return {
        "n": n,
        "mean_mae_best": round(sum(best_errs) / n, 4),
        "mean_mae_exact_side": round(sum(exact_errs) / n, 4),
        "median_err": round(_pct(best_errs, 50.0), 3),
        "p75_err": round(_pct(best_errs, 75.0), 3),
        "p90_err": round(_pct(best_errs, 90.0), 3),
        "exact_match_pct": round(100.0 * sum(1 for e in best_errs if e == 0.0) / n, 2),
        "exact_match_exact_side_pct": round(100.0 * sum(1 for e in exact_errs if e == 0.0) / n, 2),
        "le_1_pct": round(100.0 * sum(1 for e in best_errs if e <= 1.0) / n, 2),
        "side_consistency_pct": side_cons,
        "pred_total_events": pred_tot,
        "gt_total_events": gt_tot,
        "by_family": by_fam,
    }


def make_pair_row(
    rec: dict[str, Any],
    gt_a: int,
    gt_b: int,
    pred_a: int,
    pred_b: int,
) -> dict[str, Any]:
    m = compute_match_score_metrics(gt_a, gt_b, pred_a, pred_b)
    return {
        "match_id": str(rec["match_id"]),
        "video_id": str(rec["video_id"]),
        "hud_template": str(rec["hud_template"]),
        "gt_pair": [int(gt_a), int(gt_b)],
        "pred_pair": [int(pred_a), int(pred_b)],
        **m,
    }


def evaluate_ibjjf_tiebreak_winners(
    records: list[dict[str, Any]],
    pred_pts_by_id: dict[str, tuple[int, int]],
    pred_adv_by_id: dict[str, tuple[int, int]],
    pred_pen_by_id: dict[str, tuple[int, int]],
    *,
    adv_probs_by_id: dict[str, tuple[list[float], list[float]]] | None = None,
    pen_probs_by_id: dict[str, tuple[list[float], list[float]]] | None = None,
    adv_pmfs_by_id: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    pen_pmfs_by_id: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Evaluates deterministic IBJJF tie-break winner accuracy across clean calibration cohorts.

    When `adv_pmfs_by_id`/`pen_pmfs_by_id` or `adv_probs_by_id`/`pen_probs_by_id` are provided,
    computes Bayesian Poisson-Binomial posterior tie-breaking on integer-tied scorecards without
    altering integer MAE.

    Cohorts:
      - `non_sub_score_decided`: All non-submission matches decided by points, advantages, or penalties (84).
      - `points_tied_decided_all`: All points-tied matches where GT ADV/PEN selects a strict leader (36).
      - `points_tied_decided_non_sub`: Non-submission matches decided by ADV/PEN tie-breakers (18).
      - `all_scoreboard_leader`: Every match across all 216 where GT PTS/ADV/PEN selects a strict leader (182).
    """
    cohorts: dict[str, list[dict[str, Any]]] = {
        "non_sub_score_decided": [],
        "points_tied_decided_all": [],
        "points_tied_decided_non_sub": [],
        "all_scoreboard_leader": [],
    }
    use_pmfs = adv_pmfs_by_id is not None and pen_pmfs_by_id is not None
    use_probs = adv_probs_by_id is not None and pen_probs_by_id is not None

    for rec in records:
        mid = str(rec["match_id"])
        gt = rec.get("ground_truth")
        if isinstance(gt, dict):
            g_pa, g_pb = int(gt.get("points_a") or 0), int(gt.get("points_b") or 0)
            g_aa, g_ab = int(gt.get("adv_a") or 0), int(gt.get("adv_b") or 0)
            g_na, g_nb = int(gt.get("pen_a") or 0), int(gt.get("pen_b") or 0)
            meth = str(gt.get("method") or "")
            gt_w = str(gt.get("winner") or "")
        else:
            g_pa, g_pb = int(rec.get("final_points_a") or 0), int(rec.get("final_points_b") or 0)
            g_aa, g_ab = int(rec.get("final_adv_a") or 0), int(rec.get("final_adv_b") or 0)
            g_na, g_nb = int(rec.get("final_pen_a") or 0), int(rec.get("final_pen_b") or 0)
            meth = str(rec.get("end_method") or "")
            gt_w = str(rec.get("winner_side") or "")
        gt_leader = ibjjf_scoreboard_winner(g_pa, g_pb, g_aa, g_ab, g_na, g_nb)
        if gt_leader not in ("A", "B"):
            continue

        p_pa, p_pb = pred_pts_by_id.get(mid, (0, 0))
        p_aa, p_ab = pred_adv_by_id.get(mid, (0, 0))
        p_na, p_nb = pred_pen_by_id.get(mid, (0, 0))

        if use_pmfs:
            z1 = np.array([1.0], dtype=np.float64)
            am_a, am_b = adv_pmfs_by_id.get(mid, (z1, z1))
            pm_a, pm_b = pen_pmfs_by_id.get(mid, (z1, z1))
            pred_exact = ibjjf_pmf_tiebreak_winner(p_pa, p_pb, am_a, am_b, pm_a, pm_b)
        elif use_probs:
            ap_a, ap_b = adv_probs_by_id.get(mid, ([], []))
            pp_a, pp_b = pen_probs_by_id.get(mid, ([], []))
            pred_exact = ibjjf_probabilistic_tiebreak_winner(p_pa, p_pb, ap_a, ap_b, pp_a, pp_b)
        else:
            pred_exact = ibjjf_scoreboard_winner(p_pa, p_pb, p_aa, p_ab, p_na, p_nb)

        # Best-side alignment: check whether exact orientation or swapped orientation minimizes total score L1
        l1_same = abs(g_pa - p_pa) + abs(g_pb - p_pb) + abs(g_aa - p_aa) + abs(g_ab - p_ab) + abs(g_na - p_na) + abs(g_nb - p_nb)
        l1_swap = abs(g_pa - p_pb) + abs(g_pb - p_pa) + abs(g_aa - p_ab) + abs(g_ab - p_aa) + abs(g_na - p_nb) + abs(g_nb - p_na)
        if l1_swap < l1_same:
            if use_pmfs:
                z1 = np.array([1.0], dtype=np.float64)
                am_a, am_b = adv_pmfs_by_id.get(mid, (z1, z1))
                pm_a, pm_b = pen_pmfs_by_id.get(mid, (z1, z1))
                pred_best = ibjjf_pmf_tiebreak_winner(p_pb, p_pa, am_b, am_a, pm_b, pm_a)
            elif use_probs:
                ap_a, ap_b = adv_probs_by_id.get(mid, ([], []))
                pp_a, pp_b = pen_probs_by_id.get(mid, ([], []))
                pred_best = ibjjf_probabilistic_tiebreak_winner(p_pb, p_pa, ap_b, ap_a, pp_b, pp_a)
            else:
                pred_best = ibjjf_scoreboard_winner(p_pb, p_pa, p_ab, p_aa, p_nb, p_na)
        else:
            pred_best = pred_exact

        item = {
            "match_id": mid,
            "gt_leader": gt_leader,
            "pred_exact": pred_exact,
            "pred_best": pred_best,
            "exact_hit": pred_exact == gt_leader,
            "best_hit": pred_best == gt_leader,
            "pred_tie": pred_exact == "tie",
        }
        cohorts["all_scoreboard_leader"].append(item)

        if meth != "submission" and gt_w in ("A", "B") and gt_w == gt_leader:
            cohorts["non_sub_score_decided"].append(item)
        if g_pa == g_pb:
            cohorts["points_tied_decided_all"].append(item)
            if meth != "submission" and gt_w in ("A", "B") and gt_w == gt_leader:
                cohorts["points_tied_decided_non_sub"].append(item)

    out: dict[str, Any] = {}
    for name, items in cohorts.items():
        n = len(items)
        if n == 0:
            out[name] = {"n": 0}
            continue
        exact_hits = sum(1 for x in items if x["exact_hit"])
        best_hits = sum(1 for x in items if x["best_hit"])
        ties = sum(1 for x in items if x["pred_tie"])
        decisive = [x for x in items if not x["pred_tie"]]
        decisive_hits = sum(1 for x in decisive if x["exact_hit"])
        out[name] = {
            "n": n,
            "exact_side_hits": exact_hits,
            "exact_side_acc_pct": round(100.0 * exact_hits / n, 2),
            "best_side_hits": best_hits,
            "best_side_acc_pct": round(100.0 * best_hits / n, 2),
            "predicted_ties": ties,
            "decisive_n": len(decisive),
            "decisive_exact_side_acc_pct": (
                round(100.0 * decisive_hits / len(decisive), 2) if decisive else 0.0
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Frozen v7 Model Artifact Serialization (.npz + companion .json metadata)
# ---------------------------------------------------------------------------


@dataclass
class V7AdvPenModelArtifact:
    """Frozen pure-NumPy v7 Adv/Pen Poisson-Binomial artifact with 768-d DINOv2 linear probes."""

    adv_model: PoissonBinomialCountModel
    pen_model: PoissonBinomialCountModel
    probes: dict[str, np.ndarray | None]
    use_state_context: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


def save_v7_model_artifact(
    npz_path: Path,
    artifact: V7AdvPenModelArtifact,
) -> tuple[Path, Path]:
    """Saves a frozen `V7AdvPenModelArtifact` atomically as `.npz` + companion `.json` metadata."""
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = npz_path.with_suffix(".json")

    arrays: dict[str, np.ndarray] = {
        "adv_weights": np.asarray(artifact.adv_model.weights, dtype=np.float64),
        "adv_bias": np.array([float(artifact.adv_model.bias)], dtype=np.float64),
        "adv_feat_mean": np.asarray(artifact.adv_model.feat_mean, dtype=np.float64),
        "adv_feat_std": np.asarray(artifact.adv_model.feat_std, dtype=np.float64),
        "adv_l2": np.array([float(artifact.adv_model.l2)], dtype=np.float64),
        "pen_weights": np.asarray(artifact.pen_model.weights, dtype=np.float64),
        "pen_bias": np.array([float(artifact.pen_model.bias)], dtype=np.float64),
        "pen_feat_mean": np.asarray(artifact.pen_model.feat_mean, dtype=np.float64),
        "pen_feat_std": np.asarray(artifact.pen_model.feat_std, dtype=np.float64),
        "pen_l2": np.array([float(artifact.pen_model.l2)], dtype=np.float64),
        "use_state_context": np.array([1 if artifact.use_state_context else 0], dtype=np.int8),
    }
    for key in ("adv", "pen", "pts"):
        vec = artifact.probes.get(key)
        if vec is not None:
            arrays[f"probe_{key}"] = np.asarray(vec, dtype=np.float64)

    tmp_npz = npz_path.with_name(f"{npz_path.stem}.tmp.npz")
    np.savez_compressed(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    full_meta = {
        "schema_version": "rollmetrics-adv-pen-v7",
        "use_state_context": bool(artifact.use_state_context),
        "adv_feature_dim": len(artifact.adv_model.weights),
        "pen_feature_dim": len(artifact.pen_model.weights),
        "probe_keys": sorted(k for k in ("adv", "pen", "pts") if artifact.probes.get(k) is not None),
        **artifact.metadata,
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    return npz_path, meta_path


def load_v7_model_artifact(npz_path: Path) -> V7AdvPenModelArtifact:
    """Loads a frozen `V7AdvPenModelArtifact` from `.npz` + optional companion `.json`."""
    npz_path = Path(npz_path)
    meta_path = npz_path.with_suffix(".json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    with np.load(npz_path, allow_pickle=False) as d:
        adv_model = PoissonBinomialCountModel(
            weights=d["adv_weights"].astype(np.float64),
            bias=float(d["adv_bias"][0]),
            feat_mean=d["adv_feat_mean"].astype(np.float64),
            feat_std=d["adv_feat_std"].astype(np.float64),
            l2=float(d["adv_l2"][0]),
        )
        pen_model = PoissonBinomialCountModel(
            weights=d["pen_weights"].astype(np.float64),
            bias=float(d["pen_bias"][0]),
            feat_mean=d["pen_feat_mean"].astype(np.float64),
            feat_std=d["pen_feat_std"].astype(np.float64),
            l2=float(d["pen_l2"][0]),
        )
        probes: dict[str, np.ndarray | None] = {
            k: (d[f"probe_{k}"].astype(np.float64) if f"probe_{k}" in d.files else None)
            for k in ("adv", "pen", "pts")
        }
        use_sc = bool(int(d["use_state_context"][0])) if "use_state_context" in d.files else True
    return V7AdvPenModelArtifact(
        adv_model=adv_model,
        pen_model=pen_model,
        probes=probes,
        use_state_context=use_sc,
        metadata=metadata,
    )


def predict_match_v7(
    artifact: V7AdvPenModelArtifact,
    adv_cands: list[AdvPenCandidate],
    pen_cands: list[AdvPenCandidate],
    *,
    state_context: BlindStateContext | None = None,
) -> tuple[
    tuple[int, int],
    tuple[int, int],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Scores one bout's enriched Adv & Pen candidates with a frozen `V7AdvPenModelArtifact`."""

    def _feat(c: AdvPenCandidate) -> np.ndarray:
        if artifact.use_state_context:
            return build_v7_cv_features(c, probes=artifact.probes, state_context=state_context)
        return build_v2_cv_features(c, probes=artifact.probes)

    def _score(model: PoissonBinomialCountModel, cands: list[AdvPenCandidate]) -> tuple[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
        pmfs: list[np.ndarray] = []
        preds: list[int] = []
        for side_lbl in ("A", "B"):
            rows = [_feat(c) for c in cands if c.athlete == side_lbl]
            probs = model.predict_probs(np.stack(rows)) if rows else np.zeros(0, dtype=np.float64)
            pmf = poisson_binomial_pmf(probs)
            pmfs.append(pmf)
            preds.append(decode_bayes_l1_from_pmf(pmf))
        return (preds[0], preds[1]), (pmfs[0], pmfs[1])

    adv_pred, adv_pmf = _score(artifact.adv_model, adv_cands)
    pen_pred, pen_pmf = _score(artifact.pen_model, pen_cands)
    return adv_pred, pen_pred, adv_pmf, pen_pmf
