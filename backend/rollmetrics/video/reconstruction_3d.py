"""Pure-NumPy 3D BJJ reconstruction gating, B-spline utilities, and evaluation metrics.

This module intentionally imports only the Python standard library and NumPy at module
import time so it executes cleanly inside lightweight CI environments without
``torch``, ``mujoco``, ``cv2``, ``scipy``, or ``anny``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ANAT35_NAMES: tuple[str, ...] = (
    "nose",
    "eye_L",
    "eye_R",
    "ear_L",
    "ear_R",
    "chin",
    "neck_c7",
    "acromion_L",
    "acromion_R",
    "shoulder_L",
    "shoulder_R",
    "elbow_L",
    "elbow_R",
    "olecranon_L",
    "olecranon_R",
    "cubital_L",
    "cubital_R",
    "wrist_L",
    "wrist_R",
    "thumb_L",
    "pinky_L",
    "thumb_R",
    "pinky_R",
    "hip_L",
    "hip_R",
    "knee_L",
    "knee_R",
    "ankle_L",
    "ankle_R",
    "heel_L",
    "heel_R",
    "big_toe_L",
    "small_toe_L",
    "big_toe_R",
    "small_toe_R",
)
NUM_ANAT35 = len(ANAT35_NAMES)

CORE_LANDMARK_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 23, 24)
MID_LANDMARK_INDICES: tuple[int, ...] = (11, 12, 13, 14, 15, 16, 25, 26)
DISTAL_LANDMARK_INDICES: tuple[int, ...] = (17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 33, 34)

BODY_SEGMENTS_21: tuple[str, ...] = (
    "pelvis",
    "abdomen",
    "thorax",
    "neck",
    "head",
    "clavicle_L",
    "clavicle_R",
    "upperarm_L",
    "upperarm_R",
    "forearm_L",
    "forearm_R",
    "hand_L",
    "hand_R",
    "thigh_L",
    "thigh_R",
    "shin_L",
    "shin_R",
    "foot_L",
    "foot_R",
    "toes_L",
    "toes_R",
)
NUM_BODIES_21 = len(BODY_SEGMENTS_21)

BODY_PARENTS_21: tuple[int, ...] = (
    -1,  # 0 pelvis
    0,   # 1 abdomen
    1,   # 2 thorax
    2,   # 3 neck
    3,   # 4 head
    2,   # 5 clavicle_L
    2,   # 6 clavicle_R
    5,   # 7 upperarm_L
    6,   # 8 upperarm_R
    7,   # 9 forearm_L
    8,   # 10 forearm_R
    9,   # 11 hand_L
    10,  # 12 hand_R
    0,   # 13 thigh_L
    0,   # 14 thigh_R
    13,  # 15 shin_L
    14,  # 16 shin_R
    15,  # 17 foot_L
    16,  # 18 foot_R
    17,  # 19 toes_L
    18,  # 20 toes_R
)

# Default canonical 21-body collision capsules (from_loc, to_loc, radius in meters)
DEFAULT_CAP_FROM_LOC_21 = np.array(
    [
        [-0.068, -0.1351, 0.0],
        [-0.048, -0.0809, 0.0735],
        [-0.055, -0.1036, 0.191],
        [0.0, -0.045, 0.01],
        [0.0, -0.0709, 0.02],
        [0.019, 0.0024, -0.0048],
        [-0.019, 0.0024, -0.0048],
        [0.0, 0.0, -0.02],
        [0.0, 0.0, -0.02],
        [0.0, 0.0, -0.015],
        [0.0, 0.0, -0.015],
        [0.0, -0.01, -0.02],
        [0.0, -0.01, -0.02],
        [0.0, -0.01, -0.03],
        [0.0, -0.01, -0.03],
        [0.0, -0.006, -0.02],
        [0.0, -0.006, -0.02],
        [0.0, 0.012, -0.0335],
        [0.0, 0.012, -0.0335],
        [-0.018, -0.01, 0.0003],
        [0.018, -0.01, 0.0003],
    ],
    dtype=np.float64,
)

DEFAULT_CAP_TO_LOC_21 = np.array(
    [
        [0.068, -0.1351, 0.0],
        [0.048, -0.0809, 0.0735],
        [0.055, -0.1036, 0.191],
        [0.0, -0.055, 0.0898],
        [0.0, -0.0709, 0.085],
        [0.1079, 0.0137, -0.027],
        [-0.1079, 0.0137, -0.027],
        [0.0, 0.0, -0.2245],
        [0.0, 0.0, -0.2245],
        [0.0, 0.0, -0.2183],
        [0.0, 0.0, -0.2183],
        [0.0, -0.022, -0.062],
        [0.0, -0.022, -0.062],
        [0.0, -0.01, -0.3572],
        [0.0, -0.01, -0.3572],
        [0.0, -0.006, -0.3688],
        [0.0, -0.006, -0.3688],
        [0.0, -0.1015, -0.0335],
        [0.0, -0.1015, -0.0335],
        [0.014, -0.088, 0.0003],
        [-0.014, -0.088, 0.0003],
    ],
    dtype=np.float64,
)

DEFAULT_CAP_RADIUS_21 = np.array(
    [
        0.1033, 0.098, 0.1059, 0.054, 0.082,
        0.036, 0.036, 0.044, 0.044, 0.036,
        0.036, 0.030, 0.030, 0.060, 0.060,
        0.045, 0.045, 0.023, 0.023, 0.0155,
        0.0155,
    ],
    dtype=np.float64,
)

# Default and v7 intra-fighter self-collision exclusion sets (beyond direct parent-child pairs)
DEFAULT_SELF_COLLISION_EXCLUDE_PAIRS: set[tuple[int, int]] = set()

V7_CLOSE_EXCLUDED_PAIR_NAMES: tuple[tuple[str, str], ...] = (
    ("upperarm_L", "thorax"),
    ("upperarm_R", "thorax"),
    ("thigh_L", "abdomen"),
    ("thigh_R", "abdomen"),
    ("upperarm_L", "neck"),
    ("upperarm_R", "neck"),
    ("clavicle_L", "head"),
    ("clavicle_R", "head"),
    ("pelvis", "thorax"),
    ("thorax", "head"),
    ("clavicle_L", "neck"),
    ("clavicle_R", "neck"),
    ("clavicle_L", "clavicle_R"),
    ("shin_L", "toes_L"),
    ("shin_R", "toes_R"),
)

_BODY_SEG_IDX: dict[str, int] = {nm: i for i, nm in enumerate(BODY_SEGMENTS_21)}
V7_SELF_COLLISION_EXCLUDE_PAIRS: set[tuple[int, int]] = {
    (min(_BODY_SEG_IDX[a], _BODY_SEG_IDX[b]), max(_BODY_SEG_IDX[a], _BODY_SEG_IDX[b]))
    for a, b in V7_CLOSE_EXCLUDED_PAIR_NAMES
}

# Bilateral pairs: (idx_L, idx_R, coupled_sub_pairs, parent_L, parent_R)
_BILATERAL_VITERBI_GROUPS: tuple[
    tuple[int, int, tuple[tuple[int, int], ...], int | None, int | None], ...
] = (
    (9, 10, ((7, 8),), 6, 6),
    (23, 24, (), None, None),
    (11, 12, ((13, 14), (15, 16)), 9, 10),
    (17, 18, ((19, 21), (20, 22)), 11, 12),
    (25, 26, (), 23, 24),
    (27, 28, (), 25, 26),
    (29, 30, (), 27, 28),
    (31, 33, (), 27, 28),
    (32, 34, (), 27, 28),
)

# Bilateral bone chains for [0.25, 1.35] * nominal_limb_px bounds
_BILATERAL_BONE_CHAINS: tuple[tuple[str, tuple[int, int], tuple[int, int]], ...] = (
    ("upperarm", (9, 11), (10, 12)),
    ("forearm", (11, 17), (12, 18)),
    ("thigh", (23, 25), (24, 26)),
    ("shin", (25, 27), (26, 28)),
)

# Active-75 and Active-85 Anny bone indices for direct ROM inspection
_R75_IDX = {
    "lumbar": (13, 14),
    "thoracic": (15, 16, 17),
    "hip_L": 2,
    "hip_R": 8,
    "knee_L": 4,
    "knee_R": 10,
    "shoulder_L": 20,
    "shoulder_R": 46,
    "elbow_L": 22,
    "elbow_R": 48,
}
_R85_IDX = {
    "lumbar": (23, 24),
    "thoracic": (25, 26, 27),
    "hip_L": 2,
    "hip_R": 13,
    "knee_L": 4,
    "knee_R": 15,
    "shoulder_L": 30,
    "shoulder_R": 56,
    "elbow_L": 32,
    "elbow_R": 58,
}


@dataclass(frozen=True)
class KinematicGateConfig:
    """Configuration for Stage 1.5 kinematic outlier and L/R swap gating."""

    core_max_speed_px: float = 24.0
    core_max_accel_px: float = 35.0
    mid_max_speed_px: float = 36.0
    mid_max_accel_px: float = 50.0
    distal_max_speed_px: float = 52.0
    distal_max_accel_px: float = 70.0
    mad_window: int = 9
    mad_z_thresh: float = 4.5
    mad_min_dev_px: float = 18.0
    bone_min_ratio: float = 0.25
    bone_max_ratio: float = 1.35
    shoulder_chirality_min_conf: float = 0.45
    high_conf_threshold: float = 0.35
    high_conf_jump_px: float = 25.0
    viterbi_swap_margin_px: float = 10.0
    infill_bspline_intervals: int = 56
    infill_reg: float = 0.05
    smooth_blend_max_alpha: float = 0.72


@dataclass(frozen=True)
class EvaluationThresholds:
    """Acceptance thresholds for 3D BJJ reconstruction quality and physical grounding."""

    max_resets_after_t0: int = 0
    max_state_teleport_mm: float = 0.0
    max_abs_pelvis_root_force_n: float = 0.0
    max_abs_pelvis_root_torque_nm: float = 0.0
    max_external_grip_momentum_leak: float = 1e-10
    tatami_force_min_n: float = 1420.0
    tatami_force_max_n: float = 1630.0
    max_hip_backward_ext_deg: float = 25.0
    max_shoulder_backward_ext_deg: float = 55.0
    max_lumbar_backward_ext_deg: float = 25.0
    max_thoracic_backward_ext_deg: float = 20.0
    min_knee_flex_deg: float = 0.0
    min_elbow_flex_deg: float = 0.0
    max_hinge_oop_deg: float = 0.01
    max_self_pen_gt_1p5cm_events: int = 0
    max_upside_down_flip_frames: int = 0
    min_supine_prone_acc_pct: float = 96.0
    max_core_mid_high_conf_jump_gt25px: int = 0
    target_mean_3d_jerk_m_s3: float = 180.0
    max_mean_reproj_px: float = 14.0


def _cubic_bspline_kernel(s: np.ndarray) -> np.ndarray:
    a = np.abs(s)
    out = np.zeros_like(a, dtype=np.float64)
    m1 = a < 1.0
    m2 = (a >= 1.0) & (a < 2.0)
    out[m1] = (2.0 / 3.0) - (a[m1] ** 2) + 0.5 * (a[m1] ** 3)
    out[m2] = ((2.0 - a[m2]) ** 3) / 6.0
    return out


def _cubic_bspline_deriv_kernel(s: np.ndarray, order: int) -> np.ndarray:
    a = np.abs(s)
    sgn = np.sign(s)
    out = np.zeros_like(a, dtype=np.float64)
    m1 = a < 1.0
    m2 = (a >= 1.0) & (a < 2.0)
    if order == 1:
        out[m1] = sgn[m1] * (-2.0 * a[m1] + 1.5 * (a[m1] ** 2))
        out[m2] = sgn[m2] * (-0.5 * ((2.0 - a[m2]) ** 2))
        return out
    if order == 2:
        out[m1] = -2.0 + 3.0 * a[m1]
        out[m2] = 2.0 - a[m2]
        return out
    raise ValueError(f"Unsupported cubic B-spline derivative order: {order}")


def bspline_cubic_basis(
    n_samples: int,
    n_intervals: int = 56,
    u_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Build a C^2 uniform cubic B-spline basis matrix with partition of unity.

    Args:
        n_samples: Number of evaluation samples when ``u_coords`` is omitted.
        n_intervals: Number of uniform spline intervals (>= 1). Yields ``n_intervals + 3`` knots.
        u_coords: Optional custom sample coordinates inside ``[0, n_intervals]``.

    Returns:
        Basis matrix of shape ``(len(u), n_intervals + 3)`` with rows summing to ``1.0``.
    """
    if n_intervals < 1:
        raise ValueError(f"n_intervals must be >= 1, got {n_intervals}")
    if u_coords is None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        u = np.linspace(0.0, float(n_intervals), n_samples, dtype=np.float64)
    else:
        u = np.asarray(u_coords, dtype=np.float64).reshape(-1)
        if u.size == 0:
            raise ValueError("u_coords must be non-empty")
    centers = np.arange(-1, int(n_intervals) + 2, dtype=np.float64)
    basis = _cubic_bspline_kernel(u[:, None] - centers[None, :])
    row_sum = np.maximum(1e-12, basis.sum(axis=1, keepdims=True))
    return (basis / row_sum).astype(np.float64)


def bspline_cubic_deriv_basis(
    n_samples: int,
    n_intervals: int = 56,
    order: int = 1,
    u_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Build analytical 1st or 2nd derivative matrix for a uniform cubic B-spline."""
    if n_intervals < 1:
        raise ValueError(f"n_intervals must be >= 1, got {n_intervals}")
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    if u_coords is None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        u = np.linspace(0.0, float(n_intervals), n_samples, dtype=np.float64)
    else:
        u = np.asarray(u_coords, dtype=np.float64).reshape(-1)
    centers = np.arange(-1, int(n_intervals) + 2, dtype=np.float64)
    raw = _cubic_bspline_kernel(u[:, None] - centers[None, :])
    s0 = np.maximum(1e-12, raw.sum(axis=1))
    d1 = _cubic_bspline_deriv_kernel(u[:, None] - centers[None, :], order=1)
    s1 = d1.sum(axis=1)
    if order == 1:
        return (d1 * s0[:, None] - raw * s1[:, None]) / (s0[:, None] ** 2)
    d2 = _cubic_bspline_deriv_kernel(u[:, None] - centers[None, :], order=2)
    s2 = d2.sum(axis=1)
    b_norm = raw / s0[:, None]
    b1_norm = (d1 - b_norm * s1[:, None]) / s0[:, None]
    return (d2 - 2.0 * b1_norm * s1[:, None] - b_norm * s2[:, None]) / s0[:, None]


def eval_uniform_cubic_bspline(
    knots: np.ndarray,
    n_samples: int,
    n_intervals: int | None = None,
    u_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate uniform cubic B-spline control points ``(K, ...)`` at ``n_samples``."""
    k_arr = np.asarray(knots, dtype=np.float64)
    if k_arr.ndim < 1 or k_arr.shape[0] < 4:
        raise ValueError(f"knots must have shape (K >= 4, ...), got {k_arr.shape}")
    n_int = (k_arr.shape[0] - 3) if n_intervals is None else int(n_intervals)
    if n_int + 3 != k_arr.shape[0]:
        raise ValueError(f"Expected {n_int + 3} knots for {n_int} intervals, got {k_arr.shape[0]}")
    basis = bspline_cubic_basis(n_samples=n_samples, n_intervals=n_int, u_coords=u_coords)
    flat_k = k_arr.reshape(k_arr.shape[0], -1)
    out = basis @ flat_k
    return out.reshape((basis.shape[0], *k_arr.shape[1:]))


def fit_uniform_cubic_bspline(
    values: np.ndarray,
    n_intervals: int = 56,
    weights: np.ndarray | None = None,
    reg_second_diff: float = 0.05,
) -> np.ndarray:
    """Fit ridge-regularized uniform cubic B-spline control points to ``(T, ...)`` data."""
    y_arr = np.asarray(values, dtype=np.float64)
    n_t = y_arr.shape[0]
    basis = bspline_cubic_basis(n_samples=n_t, n_intervals=n_intervals)
    n_k = basis.shape[1]
    w = np.ones(n_t, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = np.clip(w.reshape(n_t), 0.0, None)
    d2 = np.diff(np.eye(n_k, dtype=np.float64), n=2, axis=0)
    bt_w = basis.T * w[None, :]
    a_mat = bt_w @ basis + float(reg_second_diff) * (d2.T @ d2) + 1e-6 * np.eye(n_k, dtype=np.float64)
    rhs = bt_w @ y_arr.reshape(n_t, -1)
    knots = np.linalg.solve(a_mat, rhs)
    return knots.reshape((n_k, *y_arr.shape[1:]))


def _tier_limits(joint_idx: int, config: KinematicGateConfig) -> tuple[str, float, float]:
    if joint_idx in CORE_LANDMARK_INDICES:
        return "core", config.core_max_speed_px, config.core_max_accel_px
    if joint_idx in MID_LANDMARK_INDICES:
        return "mid", config.mid_max_speed_px, config.mid_max_accel_px
    return "distal", config.distal_max_speed_px, config.distal_max_accel_px


def _count_high_conf_jumps(
    uv_tfk2: np.ndarray,
    conf_tfk: np.ndarray,
    conf_thr: float,
    jump_px: float,
) -> dict[str, Any]:
    if uv_tfk2.shape[0] < 2:
        return {"total": 0, "core": 0, "mid": 0, "distal": 0, "max_px": 0.0}
    finite_uv = np.all(np.isfinite(uv_tfk2), axis=-1)
    finite_cf = np.isfinite(conf_tfk)
    duv = np.linalg.norm(np.diff(np.nan_to_num(uv_tfk2, nan=0.0, posinf=0.0, neginf=0.0), axis=0), axis=-1)
    cf_pair = np.minimum(
        np.nan_to_num(conf_tfk[:-1], nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(conf_tfk[1:], nan=0.0, posinf=0.0, neginf=0.0),
    )
    hi = (cf_pair >= conf_thr) & finite_uv[:-1] & finite_uv[1:] & finite_cf[:-1] & finite_cf[1:]
    jumps = hi & (duv > jump_px)
    core_cnt = int(jumps[:, :, CORE_LANDMARK_INDICES].sum())
    mid_cnt = int(jumps[:, :, MID_LANDMARK_INDICES].sum())
    dist_cnt = int(jumps[:, :, DISTAL_LANDMARK_INDICES].sum())
    max_px = float(duv[hi].max()) if bool(np.any(hi)) else 0.0
    return {
        "total": core_cnt + mid_cnt + dist_cnt,
        "core": core_cnt,
        "mid": mid_cnt,
        "distal": dist_cnt,
        "max_px": round(max_px, 2),
    }


def _viterbi_swap_pair(
    uv_f: np.ndarray,
    conf_f: np.ndarray,
    il: int,
    ir: int,
    par_l: int | None,
    par_r: int | None,
    margin_px: float,
) -> np.ndarray:
    """Run 2-state Viterbi DP over (keep=0, swap=1) for bilateral pair (il, ir)."""
    n_t = uv_f.shape[0]
    if n_t < 2:
        return np.zeros(n_t, dtype=bool)

    emit = np.zeros((n_t, 2), dtype=np.float64)
    emit[:, 1] = margin_px

    if par_l is not None and par_r is not None:
        for t in range(n_t):
            c_min = min(float(conf_f[t, il]), float(conf_f[t, ir]), float(conf_f[t, par_l]), float(conf_f[t, par_r]))
            if c_min < 0.25:
                continue
            d_keep = float(
                np.linalg.norm(uv_f[t, il] - uv_f[t, par_l])
                + np.linalg.norm(uv_f[t, ir] - uv_f[t, par_r])
            )
            d_swap = float(
                np.linalg.norm(uv_f[t, ir] - uv_f[t, par_l])
                + np.linalg.norm(uv_f[t, il] - uv_f[t, par_r])
            )
            w_b = 0.35 * c_min
            emit[t, 0] += w_b * d_keep
            emit[t, 1] += w_b * d_swap

    dp = np.zeros((n_t, 2), dtype=np.float64)
    back = np.zeros((n_t, 2), dtype=np.int64)
    dp[0] = emit[0]

    last_t = 0
    for t in range(1, n_t):
        c_pair = min(float(conf_f[t, il]), float(conf_f[t, ir]))
        c_prev = min(float(conf_f[last_t, il]), float(conf_f[last_t, ir]))
        if max(float(conf_f[t, il]), float(conf_f[t, ir])) < 0.12:
            dp[t] = dp[t - 1] + emit[t]
            back[t, 0] = 0
            back[t, 1] = 1
            continue

        dt = max(1, t - last_t)
        gap_decay = math.exp(-max(0, dt - 6) / 15.0)
        w_v = min(1.0, 0.4 + 0.6 * min(c_pair, c_prev)) * gap_decay / max(1.0, 0.5 * dt)

        p_prev = ((uv_f[last_t, il], uv_f[last_t, ir]), (uv_f[last_t, ir], uv_f[last_t, il]))
        p_curr = ((uv_f[t, il], uv_f[t, ir]), (uv_f[t, ir], uv_f[t, il]))

        for s_curr in (0, 1):
            lc, rc = p_curr[s_curr]
            c0 = dp[last_t, 0] + w_v * float(np.linalg.norm(lc - p_prev[0][0]) + np.linalg.norm(rc - p_prev[0][1]))
            c1 = dp[last_t, 1] + w_v * float(np.linalg.norm(lc - p_prev[1][0]) + np.linalg.norm(rc - p_prev[1][1]))
            if c0 <= c1:
                dp[t, s_curr] = c0 + emit[t, s_curr]
                back[t, s_curr] = 0
            else:
                dp[t, s_curr] = c1 + emit[t, s_curr]
                back[t, s_curr] = 1
        last_t = t

    path = np.zeros(n_t, dtype=np.int64)
    path[-1] = 0 if dp[-1, 0] <= dp[-1, 1] else 1
    for t in range(n_t - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path == 1


def _suppress_noisy_shoulder_flips(
    uv_f: np.ndarray,
    conf_f: np.ndarray,
    outlier_mask_f: np.ndarray,
    min_conf: float,
) -> int:
    """Suppress noisy shoulder chirality inversions when min(conf_L, conf_R) < min_conf."""
    n_t = uv_f.shape[0]
    hi = (conf_f[:, 9] >= min_conf) & (conf_f[:, 10] >= min_conf)
    if int(hi.sum()) >= 2:
        ref_vecs = uv_f[hi, 9] - uv_f[hi, 10]
        ref_med = np.median(ref_vecs, axis=0)
    else:
        hi_hip = (conf_f[:, 23] >= 0.35) & (conf_f[:, 24] >= 0.35)
        if not bool(np.any(hi_hip)):
            return 0
        ref_med = np.median(uv_f[hi_hip, 23] - uv_f[hi_hip, 24], axis=0)

    ref_norm2 = float(np.dot(ref_med, ref_med))
    if ref_norm2 < 100.0:
        return 0

    suppressed = 0
    for t in range(n_t):
        cl, cr = float(conf_f[t, 9]), float(conf_f[t, 10])
        if min(cl, cr) >= min_conf or max(cl, cr) <= 0.0:
            continue
        if bool(np.any(hi)):
            hi_idx = np.where(hi)[0]
            nearest = int(hi_idx[int(np.argmin(np.abs(hi_idx - t)))])
            if abs(nearest - t) <= 30:
                ref_v = uv_f[nearest, 9] - uv_f[nearest, 10]
            else:
                ref_v = ref_med
        else:
            ref_v = ref_med
        rn2 = float(np.dot(ref_v, ref_v))
        if rn2 < 100.0:
            continue
        cur_v = uv_f[t, 9] - uv_f[t, 10]
        if float(np.dot(cur_v, ref_v)) < -0.25 * rn2:
            bad_k = 9 if cl <= cr else 10
            conf_f[t, bad_k] = 0.0
            outlier_mask_f[t, bad_k] = True
            suppressed += 1
    return suppressed


def _local_point_deviation(
    uv_col: np.ndarray,
    conf_col: np.ndarray,
    t: int,
    half_win: int = 4,
) -> tuple[float, float]:
    """Return (deviation_from_neighbors_px, scaled_mad_px) for frame t."""
    n_t = uv_col.shape[0]
    lo = max(0, t - half_win)
    hi = min(n_t, t + half_win + 1)
    nbr_idx = [i for i in range(lo, hi) if i != t and conf_col[i] >= 0.15]
    if len(nbr_idx) < 2:
        return 0.0, 12.0
    nbr_pts = uv_col[nbr_idx]
    med_pt = np.median(nbr_pts, axis=0)
    d_med = float(np.linalg.norm(uv_col[t] - med_pt))
    d_nbr = np.linalg.norm(nbr_pts - med_pt[None, :], axis=-1)
    mad = max(4.0, 1.4826 * float(np.median(d_nbr)))

    left_idx = [i for i in nbr_idx if i < t]
    right_idx = [i for i in nbr_idx if i > t]
    if left_idx and right_idx:
        tl, tr = left_idx[-1], right_idx[0]
        alpha = float(t - tl) / float(tr - tl)
        uv_lin = (1.0 - alpha) * uv_col[tl] + alpha * uv_col[tr]
        d_lin = float(np.linalg.norm(uv_col[t] - uv_lin))
        return min(d_med, d_lin), mad
    return d_med, mad


def gate_2d_landmarks_kinematic(
    uv_anat35: np.ndarray,
    conf_anat35: np.ndarray,
    config: KinematicGateConfig | None = None,
    *,
    athlete_boxes_30: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply Stage 1.5 L/R chirality Viterbi gating, outlier rejection, and C^2 B-spline infill.

    Args:
        uv_anat35: 2D landmark coordinates of shape ``(T, F, 35, 2)`` or ``(T, 35, 2)``.
        conf_anat35: Landmark confidences of shape ``(T, F, 35)`` or ``(T, 35)``.
        config: Optional ``KinematicGateConfig`` override.
        athlete_boxes_30: Optional ``(T, F, 4)`` or ``(T, 4)`` athlete crop boxes in pixels.

    Returns:
        Dictionary containing gated/smoothed ``uv_anat35``, ``conf_anat35``,
        pre-gate ``uv_anat35_raw`` and ``conf_anat35_raw``, boolean masks
        ``swap_gated_mask`` and ``outlier_gated_mask``, and ``diagnostics``.
    """
    cfg = config or KinematicGateConfig()
    uv_in = np.asarray(uv_anat35, dtype=np.float32)
    cf_in = np.asarray(conf_anat35, dtype=np.float32)

    squeezed = uv_in.ndim == 3
    if squeezed:
        uv_in = uv_in[:, None, :, :]
        cf_in = cf_in[:, None, :]

    if uv_in.ndim != 4 or uv_in.shape[2:] != (NUM_ANAT35, 2):
        raise ValueError(f"Expected uv_anat35 shape (T, F, 35, 2), got {uv_in.shape}")
    if cf_in.shape != uv_in.shape[:3]:
        raise ValueError(f"conf_anat35 shape {cf_in.shape} does not match uv shape {uv_in.shape[:3]}")
    if uv_in.shape[0] < 1:
        raise ValueError("Input landmarks must contain at least 1 frame (T >= 1)")

    n_t, n_f = uv_in.shape[:2]
    uv_raw = uv_in.copy()
    cf_raw = cf_in.copy()
    uv_work = uv_in.astype(np.float64).copy()
    cf_work = cf_in.astype(np.float64).copy()
    swap_mask = np.zeros((n_t, n_f, NUM_ANAT35), dtype=bool)
    outlier_mask = np.zeros((n_t, n_f, NUM_ANAT35), dtype=bool)

    non_finite_mask = (~np.all(np.isfinite(uv_work), axis=-1)) | (~np.isfinite(cf_work))
    if bool(np.any(non_finite_mask)):
        cf_work[non_finite_mask] = 0.0
        outlier_mask[non_finite_mask] = True
        for fi in range(n_f):
            for k in range(NUM_ANAT35):
                bad_k = ~np.all(np.isfinite(uv_work[:, fi, k]), axis=-1)
                if bool(np.any(bad_k)):
                    good_idx = np.where(~bad_k)[0]
                    if good_idx.size > 0:
                        t_all = np.arange(n_t, dtype=np.float64)
                        for xy in range(2):
                            uv_work[:, fi, k, xy] = np.interp(
                                t_all,
                                t_all[good_idx],
                                uv_work[good_idx, fi, k, xy],
                            )
                    else:
                        uv_work[:, fi, k, :] = 0.0
    cf_work = np.clip(cf_work, 0.0, 1.0)
    _ = athlete_boxes_30

    pre_jumps = _count_high_conf_jumps(uv_raw, cf_raw, cfg.high_conf_threshold, cfg.high_conf_jump_px)

    swap_events = 0
    shoulder_flips_suppressed = 0
    bone_violations = 0
    mad_outliers = 0
    kin_outliers = 0
    nominal_limb_px: dict[str, dict[str, float]] = {}

    half_win = max(1, cfg.mad_window // 2)

    for fi in range(n_f):
        # 1. Left/Right chirality Viterbi gating
        for il, ir, sub_pairs, par_l, par_r in _BILATERAL_VITERBI_GROUPS:
            do_swap = _viterbi_swap_pair(
                uv_work[:, fi],
                cf_work[:, fi],
                il,
                ir,
                par_l,
                par_r,
                cfg.viterbi_swap_margin_px,
            )
            if bool(np.any(do_swap)):
                swap_events += int(do_swap.sum())
                uv_l = uv_work[do_swap, fi, il].copy()
                uv_r = uv_work[do_swap, fi, ir].copy()
                uv_work[do_swap, fi, il] = uv_r
                uv_work[do_swap, fi, ir] = uv_l

                cf_l = cf_work[do_swap, fi, il].copy()
                cf_r = cf_work[do_swap, fi, ir].copy()
                cf_work[do_swap, fi, il] = cf_r
                cf_work[do_swap, fi, ir] = cf_l

                swap_mask[do_swap, fi, il] = True
                swap_mask[do_swap, fi, ir] = True
                for sl, sr in sub_pairs:
                    s_uv_l = uv_work[do_swap, fi, sl].copy()
                    uv_work[do_swap, fi, sl] = uv_work[do_swap, fi, sr]
                    uv_work[do_swap, fi, sr] = s_uv_l
                    s_cf_l = cf_work[do_swap, fi, sl].copy()
                    cf_work[do_swap, fi, sl] = cf_work[do_swap, fi, sr]
                    cf_work[do_swap, fi, sr] = s_cf_l
                    swap_mask[do_swap, fi, sl] = True
                    swap_mask[do_swap, fi, sr] = True

        # 2. Noisy shoulder chirality flip suppression when conf < 0.45
        shoulder_flips_suppressed += _suppress_noisy_shoulder_flips(
            uv_work[:, fi],
            cf_work[:, fi],
            outlier_mask[:, fi],
            cfg.shoulder_chirality_min_conf,
        )

        # 3. 2D bone-length bounds ([0.25, 1.35] * nominal_limb_px)
        f_nom: dict[str, float] = {}
        for bnm, (la, lb), (ra, rb) in _BILATERAL_BONE_CHAINS:
            ll = np.linalg.norm(uv_work[:, fi, lb] - uv_work[:, fi, la], axis=-1)
            lr = np.linalg.norm(uv_work[:, fi, rb] - uv_work[:, fi, ra], axis=-1)
            ok_l = (cf_work[:, fi, la] >= 0.35) & (cf_work[:, fi, lb] >= 0.35)
            ok_r = (cf_work[:, fi, ra] >= 0.35) & (cf_work[:, fi, rb] >= 0.35)
            pool = np.concatenate([ll[ok_l], lr[ok_r]])
            if pool.size >= 5:
                nom = float(np.percentile(pool, 90))
            else:
                nom = float(np.percentile(np.concatenate([ll, lr]), 90))
            nom = max(20.0, nom)
            f_nom[bnm] = round(nom, 2)
            lo_len = cfg.bone_min_ratio * nom
            hi_len = cfg.bone_max_ratio * nom

            for ia, ib, lens in ((la, lb, ll), (ra, rb, lr)):
                for t in range(n_t):
                    ca, cb = float(cf_work[t, fi, ia]), float(cf_work[t, fi, ib])
                    if ca < 0.15 or cb < 0.15:
                        continue
                    if lens[t] < lo_len or lens[t] > hi_len:
                        da, _ = _local_point_deviation(uv_work[:, fi, ia], cf_work[:, fi, ia], t, half_win)
                        db, _ = _local_point_deviation(uv_work[:, fi, ib], cf_work[:, fi, ib], t, half_win)
                        bad_k = ib if (db - 12.0 * cb + 2.0) >= (da - 12.0 * ca) else ia
                        cf_work[t, fi, bad_k] = 0.0
                        outlier_mask[t, fi, bad_k] = True
                        bone_violations += 1
        nominal_limb_px[f"fighter_{fi}"] = f_nom

        # 4. 9-frame temporal MAD + tiered speed/acceleration outlier gating
        for k in range(NUM_ANAT35):
            _tier, max_spd, max_acc = _tier_limits(k, cfg)
            for _pass in range(2):
                for t in range(n_t):
                    if cf_work[t, fi, k] < 0.15:
                        continue
                    dev, mad = _local_point_deviation(uv_work[:, fi, k], cf_work[:, fi, k], t, half_win)
                    if dev > max(cfg.mad_min_dev_px, max_spd, cfg.mad_z_thresh * mad):
                        cf_work[t, fi, k] = 0.0
                        outlier_mask[t, fi, k] = True
                        mad_outliers += 1

                valid_ts = np.where(cf_work[:, fi, k] >= 0.15)[0]
                for i in range(1, len(valid_ts) - 1):
                    tp, tc, tn = int(valid_ts[i - 1]), int(valid_ts[i]), int(valid_ts[i + 1])
                    if tc - tp <= 2 and tn - tc <= 2:
                        v1 = (uv_work[tc, fi, k] - uv_work[tp, fi, k]) / float(tc - tp)
                        v2 = (uv_work[tn, fi, k] - uv_work[tc, fi, k]) / float(tn - tc)
                        acc = float(np.linalg.norm(v2 - v1)) / (0.5 * float(tn - tp))
                        if acc > max_acc:
                            cf_work[tc, fi, k] = 0.0
                            outlier_mask[tc, fi, k] = True
                            kin_outliers += 1

                valid_ts = np.where(cf_work[:, fi, k] >= 0.15)[0]
                for i in range(len(valid_ts) - 1):
                    ta, tb = int(valid_ts[i]), int(valid_ts[i + 1])
                    if cf_work[ta, fi, k] < 0.15 or cf_work[tb, fi, k] < 0.15:
                        continue
                    dt = float(tb - ta)
                    spd = float(np.linalg.norm(uv_work[tb, fi, k] - uv_work[ta, fi, k])) / dt
                    if spd > max_spd:
                        da, _ = _local_point_deviation(uv_work[:, fi, k], cf_work[:, fi, k], ta, half_win)
                        db, _ = _local_point_deviation(uv_work[:, fi, k], cf_work[:, fi, k], tb, half_win)
                        ca, cb = float(cf_work[ta, fi, k]), float(cf_work[tb, fi, k])
                        bad_t = ta if (da - 15.0 * ca) > (db - 15.0 * cb) else tb
                        cf_work[bad_t, fi, k] = 0.0
                        outlier_mask[bad_t, fi, k] = True
                        kin_outliers += 1

    # 5. C^2 uniform cubic B-spline infill & smoothing strictly AFTER outlier gating
    uv_out = uv_work.copy()
    if n_t >= 4:
        n_int = min(cfg.infill_bspline_intervals, max(1, n_t // 4))
        basis = bspline_cubic_basis(n_samples=n_t, n_intervals=n_int)
        for fi in range(n_f):
            for k in range(NUM_ANAT35):
                w = np.where(cf_work[:, fi, k] >= 0.15, cf_work[:, fi, k], 0.0)
                if int((w > 0.0).sum()) < 2:
                    continue
                knots = fit_uniform_cubic_bspline(
                    uv_work[:, fi, k],
                    n_intervals=n_int,
                    weights=w,
                    reg_second_diff=cfg.infill_reg,
                )
                uv_sp = basis @ knots
                gated = outlier_mask[:, fi, k] | (cf_work[:, fi, k] < 0.15)
                alpha = np.clip((cf_work[:, fi, k] - 0.35) / 0.55, 0.0, cfg.smooth_blend_max_alpha)
                alpha[gated] = 0.0
                uv_out[:, fi, k] = alpha[:, None] * uv_work[:, fi, k] + (1.0 - alpha[:, None]) * uv_sp

                # Ensure 0 un-gated high-conf Core/Mid jumps > high_conf_jump_px remain
                if k in CORE_LANDMARK_INDICES or k in MID_LANDMARK_INDICES:
                    for t in range(n_t - 1):
                        if min(cf_work[t, fi, k], cf_work[t + 1, fi, k]) >= cfg.high_conf_threshold:
                            step = float(np.linalg.norm(uv_out[t + 1, fi, k] - uv_out[t, fi, k]))
                            if step > cfg.high_conf_jump_px:
                                uv_out[t, fi, k] = uv_sp[t]
                                uv_out[t + 1, fi, k] = uv_sp[t + 1]
                                step_sp = float(np.linalg.norm(uv_out[t + 1, fi, k] - uv_out[t, fi, k]))
                                if step_sp > cfg.high_conf_jump_px:
                                    da, _ = _local_point_deviation(uv_out[:, fi, k], cf_work[:, fi, k], t, half_win)
                                    db, _ = _local_point_deviation(uv_out[:, fi, k], cf_work[:, fi, k], t + 1, half_win)
                                    bad_t = t if da >= db else (t + 1)
                                    cf_work[bad_t, fi, k] = 0.0
                                    outlier_mask[bad_t, fi, k] = True
                                    kin_outliers += 1

    post_jumps = _count_high_conf_jumps(
        uv_out.astype(np.float32),
        cf_work.astype(np.float32),
        cfg.high_conf_threshold,
        cfg.high_conf_jump_px,
    )

    uv_res = uv_out.astype(np.float32)
    cf_res = cf_work.astype(np.float32)
    if squeezed:
        uv_res = uv_res[:, 0]
        cf_res = cf_res[:, 0]
        uv_raw = uv_raw[:, 0]
        cf_raw = cf_raw[:, 0]
        swap_mask = swap_mask[:, 0]
        outlier_mask = outlier_mask[:, 0]

    return {
        "uv_anat35": uv_res,
        "conf_anat35": cf_res,
        "uv_anat35_raw": uv_raw,
        "conf_anat35_raw": cf_raw,
        "swap_gated_mask": swap_mask,
        "outlier_gated_mask": outlier_mask,
        "diagnostics": {
            "pre_gate_high_conf_jumps_gt25px": pre_jumps,
            "post_gate_high_conf_jumps_gt25px": post_jumps,
            "swap_gated_events": int(swap_events),
            "shoulder_chirality_flips_suppressed": int(shoulder_flips_suppressed),
            "bone_bound_violations_gated": int(bone_violations),
            "mad_outliers_gated": int(mad_outliers),
            "kinematic_speed_accel_outliers_gated": int(kin_outliers),
            "total_outlier_gated_points": int(outlier_mask.sum()),
            "nominal_limb_px": nominal_limb_px,
        },
    }


def compute_segment_capsule_distances(
    pa0: np.ndarray,
    pb0: np.ndarray,
    pa1: np.ndarray,
    pb1: np.ndarray,
) -> np.ndarray:
    """Compute exact 3D segment-to-segment centerline distance in pure NumPy."""
    d1 = pb0 - pa0
    d2 = pb1 - pa1
    r = pa0 - pa1

    a = np.sum(d1 * d1, axis=-1) + 1e-8
    e = np.sum(d2 * d2, axis=-1) + 1e-8
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    denom = a * e - b * b

    s = np.where(denom > 1e-7, (b * f - c * e) / np.maximum(denom, 1e-7), 0.0)
    s = np.clip(s, 0.0, 1.0)
    t = np.clip((b * s + f) / e, 0.0, 1.0)
    s = np.clip((b * t - c) / a, 0.0, 1.0)
    t = np.clip((b * s + f) / e, 0.0, 1.0)

    c1 = pa0 + s[..., None] * d1
    c2 = pa1 + t[..., None] * d2
    return np.linalg.norm(c1 - c2, axis=-1)


def _rotation_c2w_from_calib(calib: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    pitch_rad = float(calib["pitch_rad"])
    roll_rad = float(calib.get("roll_rad", 0.0))
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    r_pitch = np.array(
        [[1.0, 0.0, 0.0], [0.0, -sp, cp], [0.0, -cp, -sp]],
        dtype=np.float64,
    )
    r_roll = np.array(
        [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    orig = np.array([0.0, -float(calib["ref_depth_y_m"]), float(calib["cam_height_m"])], dtype=np.float64)
    return r_pitch @ r_roll, orig


def project_world_to_cam_and_px(
    pts_world: np.ndarray,
    calib: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Project world coordinates ``(..., 3)`` into camera coordinates and ``(u, v)`` pixels."""
    rot, orig = _rotation_c2w_from_calib(calib)
    pts_cam = (np.asarray(pts_world, dtype=np.float64) - orig) @ rot
    zc = np.maximum(pts_cam[..., 2:3], 0.35)
    focal = float(calib["focal_px"])
    u = focal * (pts_cam[..., 0:1] / zc) + float(calib["cx_px"])
    v = focal * (pts_cam[..., 1:2] / zc) + float(calib["cy_px"])
    return pts_cam, np.concatenate([u, v], axis=-1)


def _rotmat_to_rotvec_np(rmat: np.ndarray) -> np.ndarray:
    tr = np.clip(rmat[..., 0, 0] + rmat[..., 1, 1] + rmat[..., 2, 2], -1.0, 3.0)
    ang = np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    skew = np.stack(
        [
            rmat[..., 2, 1] - rmat[..., 1, 2],
            rmat[..., 0, 2] - rmat[..., 2, 0],
            rmat[..., 1, 0] - rmat[..., 0, 1],
        ],
        axis=-1,
    )
    sin_a = np.sin(ang)
    scale = np.where(sin_a > 1e-6, ang / (2.0 * np.maximum(sin_a, 1e-8)), 0.5)
    return skew * scale[..., None]


def _compute_chest_normal_j19_np(j19: np.ndarray) -> np.ndarray:
    neck = 0.5 * (j19[..., 5, :] + j19[..., 6, :])
    pelv = 0.5 * (j19[..., 11, :] + j19[..., 12, :])
    nc = np.cross(neck - pelv, j19[..., 6, :] - j19[..., 5, :])
    norm = np.maximum(1e-6, np.linalg.norm(nc, axis=-1, keepdims=True))
    return nc / norm


def _evaluate_anatomical_rom(
    body_xmat_21: np.ndarray | None,
    rotmat_75: np.ndarray | None,
    rotmat_85: np.ndarray | None,
    thresholds: EvaluationThresholds,
) -> dict[str, Any]:
    """Compute exact backward hyperextension angles, knee/elbow limits, and hinge OOP."""
    if body_xmat_21 is not None:
        xm = np.asarray(body_xmat_21, dtype=np.float64)

        r_lumb = np.einsum("tfji,tfjk->tfik", xm[:, :, 0], xm[:, :, 1])
        r_thor = np.einsum("tfji,tfjk->tfik", xm[:, :, 1], xm[:, :, 2])
        lumbar_back = np.degrees(np.arctan2(r_lumb[..., 1, 2], r_lumb[..., 2, 2]))
        thoracic_back = np.degrees(np.arctan2(r_thor[..., 1, 2], r_thor[..., 2, 2]))

        hip_back = np.stack(
            [
                np.degrees(
                    np.arcsin(np.clip(np.sum(-xm[:, :, bi, :, 2] * xm[:, :, 0, :, 1], axis=-1), -1.0, 1.0))
                )
                for bi in (13, 14)
            ],
            axis=-1,
        )
        sh_back = np.stack(
            [
                np.degrees(
                    np.arcsin(np.clip(np.sum(-xm[:, :, bi, :, 2] * xm[:, :, 2, :, 1], axis=-1), -1.0, 1.0))
                )
                for bi in (7, 8)
            ],
            axis=-1,
        )

        knee_flex = np.stack(
            [
                np.degrees(
                    np.arctan2(
                        np.sum(-xm[:, :, lo_b, :, 2] * xm[:, :, up_b, :, 1], axis=-1),
                        np.sum(-xm[:, :, lo_b, :, 2] * (-xm[:, :, up_b, :, 2]), axis=-1),
                    )
                )
                for up_b, lo_b in ((13, 15), (14, 16))
            ],
            axis=-1,
        )
        elbow_flex = np.stack(
            [
                np.degrees(
                    np.arctan2(
                        np.sum(-xm[:, :, lo_b, :, 2] * (-xm[:, :, up_b, :, 1]), axis=-1),
                        np.sum(-xm[:, :, lo_b, :, 2] * (-xm[:, :, up_b, :, 2]), axis=-1),
                    )
                )
                for up_b, lo_b in ((7, 9), (8, 10))
            ],
            axis=-1,
        )

        oop_vals = [
            np.degrees(
                np.arcsin(np.clip(np.abs(np.sum(-xm[:, :, lo_b, :, 2] * xm[:, :, up_b, :, 0], axis=-1)), 0.0, 1.0))
            )
            for up_b, lo_b in ((13, 15), (14, 16), (7, 9), (8, 10))
        ]
        hinge_oop_deg = float(np.max(np.stack(oop_vals, axis=-1)))
    elif rotmat_75 is not None or rotmat_85 is not None:
        rm = np.asarray(rotmat_85 if rotmat_85 is not None else rotmat_75, dtype=np.float64)
        idx_map = _R85_IDX if rm.shape[2] == 85 else _R75_IDX

        r_lumb = rm[:, :, idx_map["lumbar"][0]] @ rm[:, :, idx_map["lumbar"][1]]
        r_thor = (
            rm[:, :, idx_map["thoracic"][0]]
            @ rm[:, :, idx_map["thoracic"][1]]
            @ rm[:, :, idx_map["thoracic"][2]]
        )
        rv_l = np.degrees(_rotmat_to_rotvec_np(r_lumb))
        rv_t = np.degrees(_rotmat_to_rotvec_np(r_thor))
        lumbar_back = np.abs(np.minimum(0.0, rv_l[..., 0]))
        thoracic_back = np.abs(np.minimum(0.0, rv_t[..., 0]))

        hip_back = np.stack(
            [np.degrees(_rotmat_to_rotvec_np(rm[:, :, idx_map[nm]])[..., 0]) for nm in ("hip_L", "hip_R")],
            axis=-1,
        )
        sh_back = np.stack(
            [
                np.degrees(_rotmat_to_rotvec_np(rm[:, :, idx_map[nm]])[..., 0])
                for nm in ("shoulder_L", "shoulder_R")
            ],
            axis=-1,
        )
        knee_flex = np.stack(
            [
                np.maximum(0.0, np.degrees(_rotmat_to_rotvec_np(rm[:, :, idx_map[nm]])[..., 0]))
                for nm in ("knee_L", "knee_R")
            ],
            axis=-1,
        )
        elbow_flex = np.stack(
            [
                np.maximum(0.0, -np.degrees(_rotmat_to_rotvec_np(rm[:, :, idx_map[nm]])[..., 0]))
                for nm in ("elbow_L", "elbow_R")
            ],
            axis=-1,
        )
        hinge_oop_deg = 0.0
    else:
        return {
            "max_hip_backward_ext_deg": 0.0,
            "hip_backward_ext_violation_frames": 0,
            "max_shoulder_backward_ext_deg": 0.0,
            "shoulder_backward_ext_violation_frames": 0,
            "max_lumbar_backward_ext_deg": 0.0,
            "lumbar_backward_ext_violation_frames": 0,
            "max_thoracic_backward_ext_deg": 0.0,
            "thoracic_backward_ext_violation_frames": 0,
            "min_knee_flex_deg": 0.0,
            "knee_hyperextension_frames": 0,
            "min_elbow_flex_deg": 0.0,
            "elbow_hyperextension_frames": 0,
            "rom_violation_frames": 0,
            "knee_elbow_hinge_oop_deg": 0.0,
        }

    hip_v = np.any(hip_back > thresholds.max_hip_backward_ext_deg, axis=-1)
    sh_v = np.any(sh_back > thresholds.max_shoulder_backward_ext_deg, axis=-1)
    lumb_v = lumbar_back > thresholds.max_lumbar_backward_ext_deg
    thor_v = thoracic_back > thresholds.max_thoracic_backward_ext_deg
    knee_v = np.any(knee_flex < thresholds.min_knee_flex_deg, axis=-1)
    elbow_v = np.any(elbow_flex < thresholds.min_elbow_flex_deg, axis=-1)

    any_v_frame = np.any(hip_v | sh_v | lumb_v | thor_v | knee_v | elbow_v, axis=-1)
    return {
        "max_hip_backward_ext_deg": round(float(np.max(hip_back)), 2),
        "hip_backward_ext_violation_frames": int(np.sum(hip_v)),
        "max_shoulder_backward_ext_deg": round(float(np.max(sh_back)), 2),
        "shoulder_backward_ext_violation_frames": int(np.sum(sh_v)),
        "max_lumbar_backward_ext_deg": round(float(np.max(lumbar_back)), 2),
        "lumbar_backward_ext_violation_frames": int(np.sum(lumb_v)),
        "max_thoracic_backward_ext_deg": round(float(np.max(thoracic_back)), 2),
        "thoracic_backward_ext_violation_frames": int(np.sum(thor_v)),
        "min_knee_flex_deg": round(float(np.min(knee_flex)), 2),
        "knee_hyperextension_frames": int(np.sum(knee_v)),
        "min_elbow_flex_deg": round(float(np.min(elbow_flex)), 2),
        "elbow_hyperextension_frames": int(np.sum(elbow_v)),
        "rom_violation_frames": int(np.sum(any_v_frame)),
        "knee_elbow_hinge_oop_deg": round(hinge_oop_deg, 4),
    }


def _evaluate_self_collision(
    body_xpos_21: np.ndarray | None,
    body_xmat_21: np.ndarray | None,
    capsule_specs: tuple[dict[str, np.ndarray], ...] | None,
    excluded_pairs: set[tuple[int, int]] | None,
) -> dict[str, Any]:
    if body_xpos_21 is None or body_xmat_21 is None:
        return {
            "intra_fighter_self_pen_gt_0p0cm_events": 0,
            "intra_fighter_self_pen_gt_0p5cm_events": 0,
            "intra_fighter_self_pen_gt_1p5cm_events": 0,
            "max_intra_fighter_self_pen_cm": 0.0,
            "per_fighter_self_pen": {},
        }

    xp = np.asarray(body_xpos_21, dtype=np.float64)
    xm = np.asarray(body_xmat_21, dtype=np.float64)
    n_f = xp.shape[1]

    extra_excl: set[tuple[int, int]] = set()
    if excluded_pairs:
        for a, b in excluded_pairs:
            extra_excl.add((min(a, b), max(a, b)))

    pairs: list[tuple[int, int]] = []
    for i in range(NUM_BODIES_21):
        for j in range(i + 1, NUM_BODIES_21):
            if BODY_PARENTS_21[i] == j or BODY_PARENTS_21[j] == i:
                continue
            if (i, j) in extra_excl:
                continue
            pairs.append((i, j))

    tot_0 = 0
    tot_05 = 0
    tot_15 = 0
    max_pen_cm = 0.0
    per_f: dict[str, dict[str, Any]] = {}

    for fi in range(n_f):
        if capsule_specs is not None and fi < len(capsule_specs):
            cf = np.asarray(capsule_specs[fi]["cap_from_loc_21"], dtype=np.float64)
            ct = np.asarray(capsule_specs[fi]["cap_to_loc_21"], dtype=np.float64)
            cr = np.asarray(capsule_specs[fi]["cap_radius_21"], dtype=np.float64)
        else:
            cf = DEFAULT_CAP_FROM_LOC_21
            ct = DEFAULT_CAP_TO_LOC_21
            cr = DEFAULT_CAP_RADIUS_21

        pa = xp[:, fi] + np.einsum("tbij,bj->tbi", xm[:, fi], cf)
        pb = xp[:, fi] + np.einsum("tbij,bj->tbi", xm[:, fi], ct)

        f_0 = 0
        f_05 = 0
        f_15 = 0
        f_max = 0.0
        for i, j in pairs:
            dist = compute_segment_capsule_distances(pa[:, i], pb[:, i], pa[:, j], pb[:, j])
            pen = (cr[i] + cr[j]) - dist
            f_0 += int(np.sum(pen > 0.0))
            f_05 += int(np.sum(pen > 0.005))
            f_15 += int(np.sum(pen > 0.015))
            f_max = max(f_max, float(np.max(pen)) * 100.0)

        tot_0 += f_0
        tot_05 += f_05
        tot_15 += f_15
        max_pen_cm = max(max_pen_cm, f_max)
        per_f[f"fighter_{fi}"] = {
            "gt_0p0cm": f_0,
            "gt_0p5cm": f_05,
            "gt_1p5cm": f_15,
            "max_cm": round(f_max, 2),
        }

    return {
        "intra_fighter_self_pen_gt_0p0cm_events": tot_0,
        "intra_fighter_self_pen_gt_0p5cm_events": tot_05,
        "intra_fighter_self_pen_gt_1p5cm_events": tot_15,
        "max_intra_fighter_self_pen_cm": round(max_pen_cm, 2),
        "per_fighter_self_pen": per_f,
    }


def _evaluate_zbuffer_and_iou(
    body_xpos_21: np.ndarray | None,
    body_xmat_21: np.ndarray | None,
    masks_ab_256: np.ndarray | None,
    crop_boxes_30: np.ndarray | None,
    calib: dict[str, Any] | None,
    capsule_specs: tuple[dict[str, np.ndarray], ...] | None,
    projected_depths_256: np.ndarray | None,
) -> dict[str, float | None]:
    if masks_ab_256 is None:
        return {"z_buffer_occlusion_order_acc_pct": None, "sam2_silhouette_iou_pct": None}

    masks = np.asarray(masks_ab_256) > 0
    n_t = masks.shape[0]

    if projected_depths_256 is not None:
        depths = np.asarray(projected_depths_256, dtype=np.float64)
        pred_a = np.isfinite(depths[:, 0]) & (depths[:, 0] > 0.0)
        pred_b = np.isfinite(depths[:, 1]) & (depths[:, 1] > 0.0)
        vis_a = pred_a & ((~pred_b) | (depths[:, 0] <= depths[:, 1]))
        vis_b = pred_b & ((~pred_a) | (depths[:, 1] < depths[:, 0]))
        gt_a, gt_b = masks[:, 0], masks[:, 1]
        inter_a = float(np.sum(vis_a & gt_a))
        union_a = float(np.sum(vis_a | gt_a))
        inter_b = float(np.sum(vis_b & gt_b))
        union_b = float(np.sum(vis_b | gt_b))
        iou = 50.0 * ((inter_a / max(1.0, union_a)) + (inter_b / max(1.0, union_b)))

        both_pred = pred_a & pred_b
        seam_a = both_pred & gt_a
        seam_b = both_pred & gt_b
        correct = int(np.sum(depths[:, 0][seam_a] < depths[:, 1][seam_a])) + int(
            np.sum(depths[:, 1][seam_b] < depths[:, 0][seam_b])
        )
        total_seam = int(np.sum(seam_a) + np.sum(seam_b))
        z_acc = (100.0 * correct / total_seam) if total_seam > 0 else 100.0
        return {
            "z_buffer_occlusion_order_acc_pct": round(z_acc, 2),
            "sam2_silhouette_iou_pct": round(iou, 2),
        }

    if body_xpos_21 is None or body_xmat_21 is None or crop_boxes_30 is None or calib is None:
        return {"z_buffer_occlusion_order_acc_pct": None, "sam2_silhouette_iou_pct": None}

    xp = np.asarray(body_xpos_21, dtype=np.float64)
    xm = np.asarray(body_xmat_21, dtype=np.float64)
    cboxes = np.asarray(crop_boxes_30, dtype=np.float64)

    # Downsample 256x256 SAM 2 masks 4x to 64x64 for fast pure-NumPy capsule Z-buffer evaluation
    grid = 64
    masks_64 = masks[:, :, ::4, ::4]
    gy, gx = np.mgrid[0:grid, 0:grid]
    gx_flat = gx.reshape(1, -1).astype(np.float64) + 0.5
    gy_flat = gy.reshape(1, -1).astype(np.float64) + 0.5
    focal = float(calib["focal_px"])

    alphas = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    iou_sum = 0.0
    iou_cnt = 0
    z_correct = 0
    z_total = 0

    for t in range(n_t):
        x1, y1, x2, _ = [float(v) for v in cboxes[t]]
        side = max(1.0, x2 - x1)
        px_per_cell = side / float(grid)
        z_maps = np.full((2, grid * grid), np.inf, dtype=np.float64)

        for fi in range(2):
            if capsule_specs is not None and fi < len(capsule_specs):
                cf = np.asarray(capsule_specs[fi]["cap_from_loc_21"], dtype=np.float64)
                ct = np.asarray(capsule_specs[fi]["cap_to_loc_21"], dtype=np.float64)
                cr = np.asarray(capsule_specs[fi]["cap_radius_21"], dtype=np.float64)
            else:
                cf = DEFAULT_CAP_FROM_LOC_21
                ct = DEFAULT_CAP_TO_LOC_21
                cr = DEFAULT_CAP_RADIUS_21

            pa = xp[t, fi] + np.einsum("bij,bj->bi", xm[t, fi], cf)
            pb = xp[t, fi] + np.einsum("bij,bj->bi", xm[t, fi], ct)
            pts_3d = pa[:, None, :] * (1.0 - alphas[None, :, None]) + pb[:, None, :] * alphas[None, :, None]
            rads = np.broadcast_to(cr[:, None], (NUM_BODIES_21, len(alphas))).reshape(-1)
            pts_cam, pts_uv = project_world_to_cam_and_px(pts_3d.reshape(-1, 3), calib)

            u_g = (pts_uv[:, 0] - x1) / px_per_cell
            v_g = (pts_uv[:, 1] - y1) / px_per_cell
            r_g = (focal * rads / np.maximum(pts_cam[:, 2], 0.5)) / px_per_cell
            d2 = (gx_flat - u_g[:, None]) ** 2 + (gy_flat - v_g[:, None]) ** 2
            inside = d2 <= (r_g[:, None] ** 2)
            z_cand = np.where(inside, pts_cam[:, 2:3] - rads[:, None], np.inf)
            z_maps[fi] = np.min(z_cand, axis=0)

        for fi in range(2):
            pred = np.isfinite(z_maps[fi])
            gt = masks_64[t, fi].reshape(-1)
            union = int(np.sum(pred | gt))
            if union > 0:
                iou_sum += float(np.sum(pred & gt)) / float(union)
                iou_cnt += 1

        both = np.isfinite(z_maps[0]) & np.isfinite(z_maps[1])
        gt_a = masks_64[t, 0].reshape(-1) & both
        gt_b = masks_64[t, 1].reshape(-1) & both
        if bool(np.any(gt_a)):
            z_correct += int(np.sum(z_maps[0, gt_a] < z_maps[1, gt_a]))
            z_total += int(np.sum(gt_a))
        if bool(np.any(gt_b)):
            z_correct += int(np.sum(z_maps[1, gt_b] < z_maps[0, gt_b]))
            z_total += int(np.sum(gt_b))

    return {
        "z_buffer_occlusion_order_acc_pct": round(100.0 * z_correct / z_total, 2) if z_total > 0 else None,
        "sam2_silhouette_iou_pct": round(100.0 * iou_sum / iou_cnt, 2) if iou_cnt > 0 else None,
    }


def _evaluate_smoothness(
    joints19_world: np.ndarray | None,
    rotmat_75: np.ndarray | None,
    landmarks35_world: np.ndarray | None,
    uv_anat35: np.ndarray | None,
    conf_anat35: np.ndarray | None,
    calib: dict[str, Any] | None,
    precomputed_reproj_px: np.ndarray | None,
    fps: float,
) -> dict[str, float]:
    if joints19_world is not None and len(joints19_world) >= 4:
        j64 = np.asarray(joints19_world, dtype=np.float64)
        dt = 1.0 / float(fps)
        vel = np.diff(j64, axis=0) / dt
        acc = np.diff(vel, axis=0) / dt
        jerk = np.diff(acc, axis=0) / dt

        vel_mean = float(np.linalg.norm(vel, axis=-1).mean())
        acc_mean = float(np.linalg.norm(acc, axis=-1).mean())
        jerk_norms = np.linalg.norm(jerk, axis=-1)
        jerk_mean = float(jerk_norms.mean())
        jerk_p95 = float(np.percentile(jerk_norms, 95))

        n_f = len(j64)
        trend = np.linspace(j64[0], j64[-1], n_f)
        j_det = j64 - trend
        freqs = np.fft.rfftfreq(n_f, d=dt)
        power = np.abs(np.fft.rfft(j_det, axis=0)) ** 2
        ac_mask = freqs > 0.05
        hi_mask = freqs > 4.5
        hi_energy_pct = 100.0 * float(power[hi_mask].sum()) / max(1e-12, float(power[ac_mask].sum()))

        z_mid = 0.5 * (j64[:-1, :, :, 2] + j64[1:, :, :, 2])
        v_xy_cms = np.linalg.norm(vel[:, :, :, :2], axis=-1) * 100.0
        sup_idx = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
        z_sup = z_mid[:, :, sup_idx]
        v_sup = v_xy_cms[:, :, sup_idx]
        gnd_mask = z_sup < 0.045
        if not np.any(gnd_mask):
            gnd_mask = z_sup < 0.075
        slip_cms = float(v_sup[gnd_mask].mean()) if np.any(gnd_mask) else 0.0
    else:
        vel_mean = acc_mean = jerk_mean = jerk_p95 = hi_energy_pct = slip_cms = 0.0

    if precomputed_reproj_px is not None:
        mean_reproj_px = float(np.mean(precomputed_reproj_px))
    elif landmarks35_world is not None and uv_anat35 is not None and conf_anat35 is not None and calib is not None:
        _, px35 = project_world_to_cam_and_px(landmarks35_world, calib)
        errs = np.linalg.norm(px35 - uv_anat35, axis=-1)
        val = np.asarray(conf_anat35) > 0.35
        mean_reproj_px = float(errs[val].mean()) if bool(np.any(val)) else 0.0
    else:
        mean_reproj_px = 0.0

    _ = rotmat_75
    return {
        "mean_3d_joint_vel_m_s": round(vel_mean, 4),
        "mean_3d_joint_accel_m_s2": round(acc_mean, 3),
        "mean_3d_joint_jerk_m_s3": round(jerk_mean, 2),
        "p95_3d_joint_jerk_m_s3": round(jerk_p95, 2),
        "high_freq_energy_gt_4p5hz_pct": round(hi_energy_pct, 3),
        "grounded_mat_slip_cm_s": round(slip_cms, 2),
        "mean_camera_ray_reproj_px": round(mean_reproj_px, 2),
    }


def evaluate_3d_reconstruction_metrics(
    trajectory: dict[str, Any],
    *,
    thresholds: EvaluationThresholds | None = None,
    posture_ab: list[tuple[str, str]] | list[list[str]] | None = None,
    masks_ab_256: np.ndarray | None = None,
    calib: dict[str, Any] | None = None,
    capsule_specs: tuple[dict[str, np.ndarray], ...] | None = None,
    excluded_self_collision_pairs: set[tuple[int, int]] | None = None,
    fps: float = 30.0,
    engaged_windows: dict[str, tuple[int, int]] | None = None,
    physics_stats: dict[str, Any] | None = None,
    projected_depths_256: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate all 3D reconstruction quality, physics grounding, and failure-mode metrics."""
    thr = thresholds or EvaluationThresholds()
    body_xpos = trajectory.get("body_xpos_21")
    body_xmat = trajectory.get("body_xmat_21")
    rot75 = trajectory.get("rotmat_75")
    rot85 = trajectory.get("rotmat_85")
    j19_w = trajectory.get("joints19_world")
    lm35_w = trajectory.get("landmarks35_world")
    uv_35 = trajectory.get("uv_anat35")
    conf_35 = trajectory.get("conf_anat35")
    masks = masks_ab_256 if masks_ab_256 is not None else trajectory.get("masks_ab_256")
    cboxes = trajectory.get("orig_crop_boxes_30")
    cal = calib if calib is not None else trajectory.get("calib_v3")
    pst_ab = posture_ab if posture_ab is not None else trajectory.get("postures_ab")
    tatami_fn_30 = trajectory.get("tatami_normal_force_30")

    # 1. Physics grounding metrics
    p_in = physics_stats or {}
    num_resets = int(p_in.get("num_resets_after_t0", trajectory.get("num_resets_after_t0", 0)))
    max_teleport_mm = float(p_in.get("max_state_teleport_mm", trajectory.get("max_state_teleport_mm", 0.0)))
    max_root_f = float(
        p_in.get("max_abs_pelvis_root_force_n", trajectory.get("max_abs_pelvis_root_force_n", 0.0))
    )
    max_root_t = float(
        p_in.get("max_abs_pelvis_root_torque_nm", trajectory.get("max_abs_pelvis_root_torque_nm", 0.0))
    )
    grip_leak = float(
        p_in.get(
            "max_abs_external_grip_momentum_leak",
            trajectory.get("max_abs_external_grip_momentum_leak", 0.0),
        )
    )
    two_mg_n = float(p_in.get("two_mg_newtons", trajectory.get("two_mg_newtons", 1526.44)))
    if tatami_fn_30 is not None:
        mean_tatami_fn = float(np.mean(tatami_fn_30))
    else:
        mean_tatami_fn = float(p_in.get("mean_tatami_normal_force_n", two_mg_n))
    mat_load_pct = 100.0 * mean_tatami_fn / max(1e-6, two_mg_n)

    physics_metrics = {
        "num_resets_after_t0": num_resets,
        "max_state_teleport_mm": round(max_teleport_mm, 4),
        "max_abs_pelvis_root_force_n": round(max_root_f, 4),
        "max_abs_pelvis_root_torque_nm": round(max_root_t, 4),
        "max_abs_external_grip_momentum_leak": grip_leak,
        "mean_tatami_normal_force_n": round(mean_tatami_fn, 2),
        "mat_load_pct_of_2mg": round(mat_load_pct, 2),
    }

    # 2. Anatomical ROM and Self-Collision
    if excluded_self_collision_pairs is None:
        is_v7 = trajectory.get("pipeline_version") == "v7" or trajectory.get("prefix") == "v7"
        eff_excluded_pairs = (
            V7_SELF_COLLISION_EXCLUDE_PAIRS if is_v7 else DEFAULT_SELF_COLLISION_EXCLUDE_PAIRS
        )
    else:
        eff_excluded_pairs = excluded_self_collision_pairs

    anatomy_metrics = _evaluate_anatomical_rom(body_xmat, rot75, rot85, thr)
    self_col = _evaluate_self_collision(body_xpos, body_xmat, capsule_specs, eff_excluded_pairs)
    anatomy_metrics.update(self_col)

    # 3. Depth proximity & Z-ordering
    if body_xpos is not None:
        xp = np.asarray(body_xpos, dtype=np.float64)
        n_t = xp.shape[0]
        core_a = xp[:, 0, 0:3, :].mean(axis=1)
        core_b = xp[:, 1, 0:3, :].mean(axis=1)
        dy_core = np.abs(core_a[:, 1] - core_b[:, 1])
        dy_pelvis = np.abs(xp[:, 0, 0, 1] - xp[:, 1, 0, 1])
        dy_thorax = np.abs(xp[:, 0, 2, 1] - xp[:, 1, 2, 1])
        dxy_core = np.linalg.norm(core_a[:, :2] - core_b[:, :2], axis=-1)

        if engaged_windows:
            eng_mask = np.zeros(n_t, dtype=bool)
            for s_idx, e_idx in engaged_windows.values():
                eng_mask[max(0, s_idx) : min(n_t, e_idx)] = True
        else:
            eng_mask = dxy_core < 1.35
        if not bool(np.any(eng_mask)):
            eng_mask = np.ones(n_t, dtype=bool)

        dy_e = dy_core[eng_mask]
        window_metrics: dict[str, dict[str, float]] = {}
        if engaged_windows:
            for w_nm, (s_idx, e_idx) in engaged_windows.items():
                sl = slice(max(0, s_idx), min(n_t, e_idx))
                if int(dy_core[sl].shape[0]) > 0:
                    window_metrics[w_nm] = {
                        "mean_torso_dy_m": round(float(np.mean(dy_core[sl])), 3),
                        "max_torso_dy_m": round(float(np.max(dy_core[sl])), 3),
                        "max_pelvis_dy_m": round(float(np.max(dy_pelvis[sl])), 3),
                        "max_thorax_dy_m": round(float(np.max(dy_thorax[sl])), 3),
                    }
        depth_metrics: dict[str, Any] = {
            "mean_engaged_torso_dy_m": round(float(np.mean(dy_e)), 3),
            "p90_engaged_torso_dy_m": round(float(np.percentile(dy_e, 90)), 3),
            "max_engaged_torso_dy_m": round(float(np.max(dy_e)), 3),
            "mean_engaged_pelvis_dy_m": round(float(np.mean(dy_pelvis[eng_mask])), 3),
            "max_engaged_pelvis_dy_m": round(float(np.max(dy_pelvis[eng_mask])), 3),
            "mean_engaged_thorax_dy_m": round(float(np.mean(dy_thorax[eng_mask])), 3),
            "max_engaged_thorax_dy_m": round(float(np.max(dy_thorax[eng_mask])), 3),
            "max_engaged_torso_dxy_m": round(float(np.max(dxy_core[eng_mask])), 3),
            "window_metrics": window_metrics,
        }
    else:
        depth_metrics = {
            "mean_engaged_torso_dy_m": 0.0,
            "p90_engaged_torso_dy_m": 0.0,
            "max_engaged_torso_dy_m": 0.0,
            "mean_engaged_pelvis_dy_m": 0.0,
            "max_engaged_pelvis_dy_m": 0.0,
            "mean_engaged_thorax_dy_m": 0.0,
            "max_engaged_thorax_dy_m": 0.0,
            "max_engaged_torso_dxy_m": 0.0,
            "window_metrics": {},
        }

    zb_metrics = _evaluate_zbuffer_and_iou(
        body_xpos, body_xmat, masks, cboxes, cal, capsule_specs, projected_depths_256
    )
    depth_metrics.update(zb_metrics)

    # 4. Orientation & Swap stability
    if body_xmat is not None:
        xm = np.asarray(body_xmat, dtype=np.float64)
        pelvis_up_z = xm[:, :, 0, 2, 2]
        thorax_up_z = xm[:, :, 2, 2, 2]
        n_t = xm.shape[0]
        intent_inv = np.zeros((n_t, 2), dtype=bool)
        if pst_ab is not None:
            for t in range(min(n_t, len(pst_ab))):
                for fi in range(2):
                    if "inverted" in str(pst_ab[t][fi]).lower():
                        intent_inv[t, fi] = True
        flip_mask = ((thorax_up_z < 0.0) | (pelvis_up_z < -0.25)) & (~intent_inv)
        upside_down_flips = int(np.sum(flip_mask))
        min_thorax_up_z = round(float(np.min(thorax_up_z)), 3)
        min_pelvis_up_z = round(float(np.min(pelvis_up_z)), 3)
    else:
        upside_down_flips = 0
        min_thorax_up_z = 1.0
        min_pelvis_up_z = 1.0

    # Supine/prone torso accuracy against 1 Hz posture schedule
    posture_hits = 0
    posture_checked = 0
    chest_normals = trajectory.get("chest_normals_world")
    if pst_ab is not None and (chest_normals is not None or body_xmat is not None):
        if chest_normals is not None:
            c_norm = np.asarray(chest_normals, dtype=np.float64)
        else:
            c_norm = -np.asarray(body_xmat, dtype=np.float64)[:, :, 2, :, 1]
        n_t = min(len(c_norm), len(pst_ab))
        c_j19 = _compute_chest_normal_j19_np(np.asarray(j19_w, dtype=np.float64)) if j19_w is not None else c_norm
        for t in range(n_t):
            for fi in range(2):
                pst = str(pst_ab[t][fi])
                ncz = float(c_norm[t, fi, 2])
                ncz_eff = 0.5 * (ncz + float(c_j19[t, fi, 2]))
                if pst in ("supine_on_back_legs_up", "supine_flat_pinned"):
                    posture_checked += 1
                    if ncz_eff >= 0.22 or ncz >= 0.22:
                        posture_hits += 1
                elif pst == "turtle_all_fours_prone":
                    posture_checked += 1
                    if ncz_eff <= 0.18 or ncz <= 0.18:
                        posture_hits += 1
                elif pst in ("kneeling_upright", "standing"):
                    posture_checked += 1
                    if j19_w is not None and uv_35 is not None:
                        sh_z = float(j19_w[t, fi, 5:7, 2].mean())
                        hp_z = float(j19_w[t, fi, 11:13, 2].mean())
                        v_sh_y = 0.5 * float(uv_35[t, fi, 9, 1] + uv_35[t, fi, 10, 1])
                        v_ft_y = float(np.max(uv_35[t, fi, 27:35, 1]))
                        is_tall = (pst == "standing") and ((v_ft_y - v_sh_y) >= 145.0)
                        min_dz = -0.06 if is_tall else -0.24
                        if (ncz <= 0.38 or ncz_eff <= 0.38) and sh_z >= 0.14 and sh_z >= hp_z + min_dz:
                            posture_hits += 1
                    elif ncz <= 0.38 or ncz_eff <= 0.38:
                        posture_hits += 1

    supine_prone_acc = round(100.0 * posture_hits / posture_checked, 2) if posture_checked > 0 else 100.0

    if uv_35 is not None and conf_35 is not None:
        s1_jumps = _count_high_conf_jumps(
            np.asarray(uv_35, dtype=np.float32),
            np.asarray(conf_35, dtype=np.float32),
            0.35,
            25.0,
        )
    else:
        s1_jumps = {"total": 0, "core": 0, "mid": 0, "distal": 0, "max_px": 0.0}

    orientation_metrics = {
        "upside_down_flip_frames": upside_down_flips,
        "min_thorax_up_z": min_thorax_up_z,
        "min_pelvis_up_z": min_pelvis_up_z,
        "supine_prone_torso_accuracy_pct": supine_prone_acc,
        "stage1_high_conf_jump_gt25px_count": s1_jumps["total"],
        "stage1_high_conf_jump_gt25px_core_mid_count": s1_jumps["core"] + s1_jumps["mid"],
        "stage1_high_conf_jump_gt25px_core_count": s1_jumps["core"],
        "stage1_high_conf_jump_gt25px_mid_count": s1_jumps["mid"],
        "stage1_high_conf_jump_gt25px_distal_count": s1_jumps["distal"],
        "stage1_high_conf_max_jump_px": s1_jumps["max_px"],
    }

    # 5. Smoothness & ray fit
    smoothness_metrics = _evaluate_smoothness(
        j19_w,
        rot75,
        lm35_w,
        uv_35,
        conf_35,
        cal,
        trajectory.get("reproj35_px"),
        fps,
    )

    # 6. Gate checks
    physics_pass = (
        num_resets <= thr.max_resets_after_t0
        and max_teleport_mm <= thr.max_state_teleport_mm
        and max_root_f <= thr.max_abs_pelvis_root_force_n
        and max_root_t <= thr.max_abs_pelvis_root_torque_nm
        and grip_leak < thr.max_external_grip_momentum_leak
        and thr.tatami_force_min_n <= mean_tatami_fn <= thr.tatami_force_max_n
    )
    rom_pass = (
        anatomy_metrics["rom_violation_frames"] == 0
        and anatomy_metrics["knee_elbow_hinge_oop_deg"] <= thr.max_hinge_oop_deg
    )
    self_col_pass = anatomy_metrics["intra_fighter_self_pen_gt_1p5cm_events"] <= thr.max_self_pen_gt_1p5cm_events
    orient_pass = (
        upside_down_flips <= thr.max_upside_down_flip_frames
        and supine_prone_acc >= thr.min_supine_prone_acc_pct
    )
    s1_pass = orientation_metrics["stage1_high_conf_jump_gt25px_core_mid_count"] <= thr.max_core_mid_high_conf_jump_gt25px
    smoothness_pass = smoothness_metrics["mean_3d_joint_jerk_m_s3"] <= thr.target_mean_3d_jerk_m_s3
    has_reproj_inputs = trajectory.get("reproj35_px") is not None or (
        lm35_w is not None and uv_35 is not None and conf_35 is not None and cal is not None
    )
    ray_reproj_pass = (
        smoothness_metrics["mean_camera_ray_reproj_px"] <= thr.max_mean_reproj_px
        if has_reproj_inputs
        else True
    )

    gates = {
        "physics_grounded_pass": bool(physics_pass),
        "rom_pass": bool(rom_pass),
        "self_collision_pass": bool(self_col_pass),
        "orientation_pass": bool(orient_pass),
        "stage1_core_mid_jump_pass": bool(s1_pass),
        "smoothness_pass": bool(smoothness_pass),
        "ray_reproj_pass": bool(ray_reproj_pass),
        "all_gates_pass": bool(
            physics_pass
            and rom_pass
            and self_col_pass
            and orient_pass
            and s1_pass
            and smoothness_pass
            and ray_reproj_pass
        ),
    }

    return {
        "physics": physics_metrics,
        "anatomy": anatomy_metrics,
        "depth": depth_metrics,
        "orientation": orientation_metrics,
        "smoothness": smoothness_metrics,
        "gates": gates,
    }


def _decode_bytes_field(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    if isinstance(val, np.ndarray) and val.shape == () and val.dtype.kind in ("S", "U"):
        raw = val.item()
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    return str(val)


def load_solved_3d_trajectory(npz_path: Path | str) -> dict[str, Any]:
    """Load a solved v6 or v7 ``.npz`` trajectory into canonical dictionary keys."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"Solved trajectory .npz not found: {p}")

    out: dict[str, Any] = {}
    with np.load(p, allow_pickle=False) as z:
        files = set(z.files)

        def _pick(*names: str) -> Any:
            for nm in names:
                if nm in files:
                    return z[nm]
            return None

        canonical_map = {
            "t_30fps": ("t_30fps",),
            "locked_shape_11": ("locked_shape_11",),
            "active_bone_indices": ("active_bone_indices",),
            "active_bone_indices_85": ("active_bone_indices_85",),
            "rotmat_75": ("v7_rotmat_75", "v6_rotmat_75", "rotmat_75"),
            "rotmat_85": ("v7_rotmat_85", "v6_rotmat_85", "rotmat_85"),
            "transl_pelvis_world": ("v7_transl_pelvis_world", "v6_transl_pelvis_world", "transl_pelvis_world"),
            "joints19_world": ("v7_joints19_world", "v6_joints19_world", "joints19_world"),
            "landmarks35_world": ("v7_landmarks35_world", "v6_landmarks35_world", "landmarks35_world"),
            "body_xpos_21": ("v7_body_xpos_21", "v6_body_xpos_21", "body_xpos_21"),
            "body_xmat_21": ("v7_body_xmat_21", "v6_body_xmat_21", "body_xmat_21"),
            "chest_normals_world": ("v7_chest_normals_world", "v6_chest_normals_world", "chest_normals_world"),
            "states_24": ("v7_states_24", "v6_states_24", "states_24"),
            "dominant_idx": ("v7_dominant_idx", "v6_dominant_idx", "dominant_idx"),
            "gauss_lk": ("v7_gauss_lk", "v6_gauss_lk", "gauss_lk"),
            "tatami_normal_force_30": (
                "v7_tatami_normal_force_30",
                "v6_tatami_normal_force_30",
                "tatami_normal_force_30",
            ),
            "reproj35_px": ("v7_reproj35_px", "v6_reproj35_px", "reproj35_px"),
            "uv_anat35": ("uv_anat35",),
            "conf_anat35": ("conf_anat35",),
            "stationary_crop_xyxy": ("stationary_crop_xyxy",),
            "orig_crop_boxes_30": ("orig_crop_boxes_30", "crop_boxes_30"),
            "masks_ab_256": ("masks_ab_256",),
        }
        for dst, candidates in canonical_map.items():
            val = _pick(*candidates)
            if val is not None:
                out[dst] = np.array(val)

        for str_key in ("clip_id", "match_id"):
            val = _pick(str_key)
            if val is not None:
                out[str_key] = _decode_bytes_field(val)

        calib_raw = _pick("calib_v3_json")
        if calib_raw is not None:
            out["calib_v3"] = json.loads(_decode_bytes_field(calib_raw))

        postures_raw = _pick("v7_postures_ab_json", "v6_postures_ab_json", "postures_ab_json")
        if postures_raw is not None:
            out["postures_ab"] = json.loads(_decode_bytes_field(postures_raw))

        if any(k.startswith("v7_") for k in files):
            out["prefix"] = "v7"
            out["pipeline_version"] = "v7"
        elif any(k.startswith("v6_") for k in files):
            out["prefix"] = "v6"
            out["pipeline_version"] = "v6"

    required_traj_keys = (
        "body_xpos_21",
        "body_xmat_21",
        "joints19_world",
        "landmarks35_world",
        "rotmat_75",
        "rotmat_85",
    )
    if not any(k in out for k in required_traj_keys):
        raise ValueError(f"Empty or invalid solved trajectory .npz: {p}")

    for tk in (*required_traj_keys, "t_30fps"):
        arr = out.get(tk)
        if arr is not None and (arr.ndim < 1 or arr.shape[0] < 1):
            raise ValueError(f"Empty or invalid solved trajectory .npz ({tk} has shape {arr.shape}): {p}")

    return out


def _mean_numeric(items: Iterable[float | None]) -> float | None:
    vals = [float(x) for x in items if x is not None]
    if not vals:
        return None
    return round(float(np.mean(vals)), 3)


def export_3d_summary_payload(
    metrics_by_clip: dict[str, dict[str, Any]],
    *,
    pipeline: str = "v7_kinematic_prior",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable multi-clip summary from per-clip evaluation dictionaries."""
    clips = list(metrics_by_clip.values())
    if not clips:
        raise ValueError("metrics_by_clip must contain at least one clip")

    aggregate = {
        "num_clips": len(clips),
        "all_gates_pass": all(bool(c["gates"]["all_gates_pass"]) for c in clips),
        "total_resets_after_t0": sum(int(c["physics"]["num_resets_after_t0"]) for c in clips),
        "max_state_teleport_mm": max(float(c["physics"]["max_state_teleport_mm"]) for c in clips),
        "max_abs_pelvis_root_force_n": max(float(c["physics"]["max_abs_pelvis_root_force_n"]) for c in clips),
        "max_abs_pelvis_root_torque_nm": max(float(c["physics"]["max_abs_pelvis_root_torque_nm"]) for c in clips),
        "max_abs_external_grip_momentum_leak": max(
            float(c["physics"]["max_abs_external_grip_momentum_leak"]) for c in clips
        ),
        "mean_tatami_normal_force_n": _mean_numeric(c["physics"]["mean_tatami_normal_force_n"] for c in clips),
        "total_rom_violation_frames": sum(int(c["anatomy"]["rom_violation_frames"]) for c in clips),
        "max_hip_backward_ext_deg": max(float(c["anatomy"]["max_hip_backward_ext_deg"]) for c in clips),
        "max_shoulder_backward_ext_deg": max(float(c["anatomy"]["max_shoulder_backward_ext_deg"]) for c in clips),
        "max_lumbar_backward_ext_deg": max(float(c["anatomy"]["max_lumbar_backward_ext_deg"]) for c in clips),
        "max_thoracic_backward_ext_deg": max(float(c["anatomy"]["max_thoracic_backward_ext_deg"]) for c in clips),
        "min_knee_flex_deg": min(float(c["anatomy"]["min_knee_flex_deg"]) for c in clips),
        "min_elbow_flex_deg": min(float(c["anatomy"]["min_elbow_flex_deg"]) for c in clips),
        "total_intra_fighter_self_pen_gt_0p0cm": sum(
            int(c["anatomy"]["intra_fighter_self_pen_gt_0p0cm_events"]) for c in clips
        ),
        "total_intra_fighter_self_pen_gt_0p5cm": sum(
            int(c["anatomy"]["intra_fighter_self_pen_gt_0p5cm_events"]) for c in clips
        ),
        "total_intra_fighter_self_pen_gt_1p5cm": sum(
            int(c["anatomy"]["intra_fighter_self_pen_gt_1p5cm_events"]) for c in clips
        ),
        "max_intra_fighter_self_pen_cm": max(
            float(c["anatomy"]["max_intra_fighter_self_pen_cm"]) for c in clips
        ),
        "mean_engaged_torso_dy_m": _mean_numeric(c["depth"]["mean_engaged_torso_dy_m"] for c in clips),
        "max_engaged_torso_dy_m": max(float(c["depth"]["max_engaged_torso_dy_m"]) for c in clips),
        "z_buffer_occlusion_order_acc_pct": _mean_numeric(
            c["depth"].get("z_buffer_occlusion_order_acc_pct") for c in clips
        ),
        "sam2_silhouette_iou_pct": _mean_numeric(c["depth"].get("sam2_silhouette_iou_pct") for c in clips),
        "total_upside_down_flip_frames": sum(int(c["orientation"]["upside_down_flip_frames"]) for c in clips),
        "mean_supine_prone_torso_accuracy_pct": _mean_numeric(
            c["orientation"]["supine_prone_torso_accuracy_pct"] for c in clips
        ),
        "total_stage1_high_conf_jump_gt25px": sum(
            int(c["orientation"]["stage1_high_conf_jump_gt25px_count"]) for c in clips
        ),
        "total_stage1_core_mid_jump_gt25px": sum(
            int(c["orientation"]["stage1_high_conf_jump_gt25px_core_mid_count"]) for c in clips
        ),
        "mean_3d_joint_jerk_m_s3": _mean_numeric(c["smoothness"]["mean_3d_joint_jerk_m_s3"] for c in clips),
        "mean_camera_ray_reproj_px": _mean_numeric(c["smoothness"]["mean_camera_ray_reproj_px"] for c in clips),
    }

    payload: dict[str, Any] = {
        "pipeline": pipeline,
        "new_gemini_api_spend_usd": 0.0,
        "aggregate": aggregate,
        "per_clip": metrics_by_clip,
    }
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)
    return payload
