"""Black-box acceptance and unit tests for RollMetrics 3D BJJ reconstruction core."""

from __future__ import annotations

import json
import math
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rollmetrics.cli as cli_mod
from rollmetrics.video import reconstruction_3d as r3d
from rollmetrics.video import reconstruction_3d_rig as r3d_rig
from rollmetrics.video.reconstruction_3d import (
    ANAT35_NAMES,
    BODY_PARENTS_21,
    BODY_SEGMENTS_21,
    CORE_LANDMARK_INDICES,
    DEFAULT_CAP_FROM_LOC_21,
    DEFAULT_CAP_RADIUS_21,
    DEFAULT_CAP_TO_LOC_21,
    DISTAL_LANDMARK_INDICES,
    MID_LANDMARK_INDICES,
    NUM_ANAT35,
    NUM_BODIES_21,
    EvaluationThresholds,
    KinematicGateConfig,
    bspline_cubic_basis,
    bspline_cubic_deriv_basis,
    compute_segment_capsule_distances,
    eval_uniform_cubic_bspline,
    evaluate_3d_reconstruction_metrics,
    export_3d_summary_payload,
    fit_uniform_cubic_bspline,
    gate_2d_landmarks_kinematic,
    load_solved_3d_trajectory,
    project_world_to_cam_and_px,
)
from rollmetrics.video.reconstruction_3d_rig import (
    ANAT_DIM_PER_FIGHTER,
    AUX_HINGE_SPECS_10,
    HINGE3_JOINT_SPECS_10,
    MUJOCO_SUBSTEPS_PER_FRAME,
    N_BSPLINE_KNOTS_V7,
    NUM_INTERNAL_ACTUATORS_V7,
    NUM_INTERNAL_DOFS_PER_FIGHTER,
    PHENOTYPE_ACTIVE_KEYS,
    PRIMARY_HINGE_SPECS_6,
    SEGMENT_MASS_KG_21,
    V7_ALL_MJCF_EXCLUDE_NAMES,
    V7_CENTRAL_GRIP_CANDIDATE_PAIRS,
    V7_CLOSE_EXCLUDED_PAIR_NAMES,
    V7_JOINT_LIMITS,
    V7_SELF_COLLISION_EXCLUDE_PAIRS,
    AnnyMuJoCoRigV7,
    AnnySkinnedSilhouetteRig,
    BSplineControlState,
    ClinicalJointSpec,
    FighterRigSpecV7,
    MatLineCameraCalibration,
    PoseMotorPriorV7,
    Underactuated480HzSpacetimeSimulatorV7,
    build_30fps_posture_schedules,
    build_shoulder_neutral_offset_np,
    build_state_conditioned_pose_priors_np,
    build_sub1_actuation_basis_np,
    build_train322_pose_motor_prior_v7,
    build_uniform_cubic_bspline_basis_v7,
    build_v7_mjcf_xml,
    build_v7_mujoco_model,
    build_v7_rig,
    chamfer_edt_2d_np,
    compute_contact_qp_feedforward_with_passive,
    compute_gauss_linking_number,
    compute_z_buffer_occlusion_loss_np,
    decode_hybrid_24state_30fps,
    decompose_3axis_euler_safe_np,
    euler_3axis_to_rotmat_np,
    eval_batch_fighter_costs_np,
    extract_fighter_spec_np,
    fit_bspline_knots_v7,
    init_gravity_grounded_21body_from_rays_v7,
    median_filter_1d_np,
    posture_prototype_46_np,
    project_lorentz_friction_cones_vec,
    robust_capped_huber_px_np,
    rot_x_np,
    rot_y_np,
    rot_z_np,
    rotmat_to_wxyz_pure_np,
    run_v7_3d_reconstruction,
    solve_floating_base_contact_qp_admm,
    solve_v7_spacetime_ray_prior,
    unwrap_angles_np,
    wxyz_to_rotmat_np,
    zero_phase_lowpass_np,
)


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _default_calib() -> dict[str, Any]:
    return {
        "pitch_rad": math.radians(14.86),
        "roll_rad": 0.0,
        "ref_depth_y_m": 10.33,
        "cam_height_m": 2.74,
        "focal_px": 1150.0,
        "cx_px": 960.0,
        "cy_px": 540.0,
    }


def _make_clean_uv_conf(n_t: int = 36, n_f: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth synthetic (T, F, 35, 2) landmarks with anatomically coherent L/R layout."""
    uv = np.zeros((n_t, n_f, NUM_ANAT35, 2), dtype=np.float32)
    conf = np.full((n_t, n_f, NUM_ANAT35), 0.9, dtype=np.float32)
    t_arr = np.linspace(0.0, 1.0, n_t, dtype=np.float64)

    base_offsets = {
        0: (0.0, -90.0),    # nose
        1: (8.0, -95.0),    # eye_L
        2: (-8.0, -95.0),   # eye_R
        3: (15.0, -90.0),   # ear_L
        4: (-15.0, -90.0),  # ear_R
        5: (0.0, -80.0),    # chin
        6: (0.0, -65.0),    # neck_c7
        7: (26.0, -62.0),   # acromion_L
        8: (-26.0, -62.0),  # acromion_R
        9: (30.0, -58.0),   # shoulder_L
        10: (-30.0, -58.0), # shoulder_R
        11: (44.0, -18.0),  # elbow_L
        12: (-44.0, -18.0), # elbow_R
        13: (46.0, -16.0),  # olecranon_L
        14: (-46.0, -16.0), # olecranon_R
        15: (42.0, -20.0),  # cubital_L
        16: (-42.0, -20.0), # cubital_R
        17: (52.0, 22.0),   # wrist_L
        18: (-52.0, 22.0),  # wrist_R
        19: (56.0, 30.0),   # thumb_L
        20: (58.0, 32.0),   # pinky_L
        21: (-56.0, 30.0),  # thumb_R
        22: (-58.0, 32.0),  # pinky_R
        23: (22.0, 20.0),   # hip_L
        24: (-22.0, 20.0),  # hip_R
        25: (24.0, 75.0),   # knee_L
        26: (-24.0, 75.0),  # knee_R
        27: (26.0, 130.0),  # ankle_L
        28: (-26.0, 130.0), # ankle_R
        29: (26.0, 138.0),  # heel_L
        30: (-26.0, 138.0), # heel_R
        31: (30.0, 142.0),  # big_toe_L
        32: (33.0, 142.0),  # small_toe_L
        33: (-30.0, 142.0), # big_toe_R
        34: (-33.0, 142.0), # small_toe_R
    }

    for fi in range(n_f):
        cx0 = 860.0 + fi * 180.0
        cy0 = 520.0
        cx = cx0 + 18.0 * np.sin(2.0 * math.pi * t_arr)
        cy = cy0 + 8.0 * np.cos(2.0 * math.pi * t_arr)
        for k, (dx, dy) in base_offsets.items():
            uv[:, fi, k, 0] = (cx + dx).astype(np.float32)
            uv[:, fi, k, 1] = (cy + dy).astype(np.float32)
    return uv, conf


def _build_well_separated_body_poses(n_t: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Construct collision-free 21-body world positions and identity/neutral orientations."""
    xpos = np.zeros((n_t, 2, NUM_BODIES_21, 3), dtype=np.float64)
    xmat = np.broadcast_to(np.eye(3, dtype=np.float64), (n_t, 2, NUM_BODIES_21, 3, 3)).copy()

    # Place each segment along an open, non-overlapping spatial grid per fighter
    base_offsets = np.array(
        [
            [0.00, 0.00, 0.65],   # 0 pelvis
            [0.00, 0.00, 0.88],   # 1 abdomen
            [0.00, 0.00, 1.15],   # 2 thorax
            [0.00, 0.00, 1.44],   # 3 neck
            [0.00, 0.00, 1.66],   # 4 head
            [0.22, 0.00, 1.38],   # 5 clavicle_L
            [-0.22, 0.00, 1.38],  # 6 clavicle_R
            [0.42, 0.00, 1.35],   # 7 upperarm_L
            [-0.42, 0.00, 1.35],  # 8 upperarm_R
            [0.52, 0.00, 1.02],   # 9 forearm_L
            [-0.52, 0.00, 1.02],  # 10 forearm_R
            [0.62, 0.00, 0.72],   # 11 hand_L
            [-0.62, 0.00, 0.72],  # 12 hand_R
            [0.24, 0.00, 0.56],   # 13 thigh_L
            [-0.24, 0.00, 0.56],  # 14 thigh_R
            [0.28, 0.00, 0.42],   # 15 shin_L
            [-0.28, 0.00, 0.42],  # 16 shin_R
            [0.32, 0.14, 0.12],   # 17 foot_L
            [-0.32, 0.14, 0.12],  # 18 foot_R
            [0.36, 0.30, 0.08],   # 19 toes_L
            [-0.36, 0.30, 0.08],  # 20 toes_R
        ],
        dtype=np.float64,
    )
    t_arr = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
    for fi in range(2):
        shift_x = -0.15 + 0.30 * fi
        shift_y = 0.0 + 0.12 * fi
        for t in range(n_t):
            motion = np.array([0.05 * math.sin(2.0 * math.pi * t_arr[t]), 0.0, 0.0])
            xpos[t, fi] = base_offsets + np.array([shift_x, shift_y, 0.0]) + motion

    # Slight anatomical flexion on knees (+20 deg) and elbows (+25 deg) so min flex >= 15 deg
    xmat[:, :, 15] = _rot_x(20.0)
    xmat[:, :, 16] = _rot_x(20.0)
    xmat[:, :, 9] = _rot_x(-25.0)
    xmat[:, :, 10] = _rot_x(-25.0)
    return xpos, xmat


def _build_clean_trajectory(n_t: int = 24) -> dict[str, Any]:
    """Build a synthetic clean solved trajectory passing all evaluation gates."""
    calib = _default_calib()
    xpos, xmat = _build_well_separated_body_poses(n_t=n_t)

    t_arr = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
    j19 = np.zeros((n_t, 2, 19, 3), dtype=np.float64)
    for fi in range(2):
        x0 = -0.15 + 0.30 * fi
        y0 = 0.0 + 0.12 * fi
        for t in range(n_t):
            dx = 0.012 * math.sin(2.0 * math.pi * t_arr[t])
            j19[t, fi, :, 0] = x0 + dx
            j19[t, fi, :, 1] = y0
            j19[t, fi, :, 2] = 0.55
            # Shoulders (5, 6) and hips (11, 12) for chest normal and standing height
            j19[t, fi, 5] = [x0 + dx + 0.18, y0, 1.25]
            j19[t, fi, 6] = [x0 + dx - 0.18, y0, 1.25]
            j19[t, fi, 11] = [x0 + dx + 0.12, y0, 0.72]
            j19[t, fi, 12] = [x0 + dx - 0.12, y0, 0.72]
            # Grounded feet indices (15..18) near tatami z=0.02
            j19[t, fi, 15:19, 2] = 0.02

    lm35 = np.zeros((n_t, 2, NUM_ANAT35, 3), dtype=np.float64)
    for fi in range(2):
        x0 = -0.15 + 0.30 * fi
        y0 = 0.0 + 0.12 * fi
        for k in range(NUM_ANAT35):
            lm35[:, fi, k, 0] = x0 + 0.03 * ((k % 5) - 2)
            lm35[:, fi, k, 1] = y0
            lm35[:, fi, k, 2] = 1.4 - 0.03 * k

    _, uv_proj = project_world_to_cam_and_px(lm35, calib)
    uv_35 = uv_proj.astype(np.float32)
    conf_35 = np.full((n_t, 2, NUM_ANAT35), 0.92, dtype=np.float32)

    # Render synthetic crop boxes and SAM 2 masks from projected body centers so Z-buffer & IoU align
    cboxes = np.zeros((n_t, 4), dtype=np.float64)
    masks = np.zeros((n_t, 2, 256, 256), dtype=bool)
    _, box_uv = project_world_to_cam_and_px(xpos, calib)
    for t in range(n_t):
        x1, y1, x2, y2 = 760.0, 320.0, 1160.0, 720.0
        cboxes[t] = [x1, y1, x2, y2]
        side = x2 - x1
        for fi in range(2):
            for bi in range(NUM_BODIES_21):
                gx = int(np.clip((box_uv[t, fi, bi, 0] - x1) * 256.0 / side, 8, 247))
                gy = int(np.clip((box_uv[t, fi, bi, 1] - y1) * 256.0 / side, 8, 247))
                masks[t, fi, gy - 6 : gy + 7, gx - 6 : gx + 7] = True
    # Exclusive SAM 2 masks where Fighter 0 (smaller y_world, closer to camera) owns overlap
    masks[:, 1] = masks[:, 1] & (~masks[:, 0])

    # Chest normals aligned with "standing" (ncz <= 0.38) for both fighters
    chest_normals = np.zeros((n_t, 2, 3), dtype=np.float64)
    chest_normals[:, :, 1] = -1.0
    postures = [["standing", "standing"] for _ in range(n_t)]

    return {
        "body_xpos_21": xpos,
        "body_xmat_21": xmat,
        "joints19_world": j19,
        "landmarks35_world": lm35,
        "uv_anat35": uv_35,
        "conf_anat35": conf_35,
        "masks_ab_256": masks,
        "orig_crop_boxes_30": cboxes,
        "calib_v3": calib,
        "chest_normals_world": chest_normals,
        "postures_ab": postures,
        "tatami_normal_force_30": np.full(n_t, 1525.0, dtype=np.float64),
    }


def test_constants_and_dataclasses_integrity() -> None:
    assert NUM_ANAT35 == 35 and len(ANAT35_NAMES) == 35
    assert NUM_BODIES_21 == 21 and len(BODY_SEGMENTS_21) == 21 and len(BODY_PARENTS_21) == 21
    assert len(set(CORE_LANDMARK_INDICES) | set(MID_LANDMARK_INDICES) | set(DISTAL_LANDMARK_INDICES)) == 35
    assert DEFAULT_CAP_FROM_LOC_21.shape == (21, 3)
    assert DEFAULT_CAP_TO_LOC_21.shape == (21, 3)
    assert DEFAULT_CAP_RADIUS_21.shape == (21,)

    cfg = KinematicGateConfig()
    assert cfg.core_max_speed_px == 24.0
    assert cfg.mid_max_speed_px == 36.0
    assert cfg.distal_max_speed_px == 52.0
    assert cfg.shoulder_chirality_min_conf == 0.45

    thr = EvaluationThresholds()
    assert thr.max_resets_after_t0 == 0
    assert thr.tatami_force_min_n == 1420.0
    assert thr.tatami_force_max_n == 1630.0


def test_bspline_basis_unity_c2_continuity_and_derivatives() -> None:
    n_int = 8
    basis = bspline_cubic_basis(n_samples=81, n_intervals=n_int)
    assert basis.shape == (81, n_int + 3)
    np.testing.assert_allclose(basis.sum(axis=1), np.ones(81), atol=1e-12)
    assert np.all(basis >= -1e-15)

    # C^2 continuity across interior knot boundaries u = 1.0, 2.0, ..., 7.0
    knots = np.sin(np.linspace(0.0, 3.0, n_int + 3))[:, None]
    eps = 1e-5
    for knot_u in (1.0, 2.0, 4.0, 7.0):
        u_pair = np.array([knot_u - eps, knot_u + eps], dtype=np.float64)
        val = eval_uniform_cubic_bspline(knots, n_samples=2, n_intervals=n_int, u_coords=u_pair)
        d1 = bspline_cubic_deriv_basis(2, n_intervals=n_int, order=1, u_coords=u_pair) @ knots
        d2 = bspline_cubic_deriv_basis(2, n_intervals=n_int, order=2, u_coords=u_pair) @ knots
        np.testing.assert_allclose(val[0], val[1], atol=1e-4)
        np.testing.assert_allclose(d1[0], d1[1], atol=1e-4)
        np.testing.assert_allclose(d2[0], d2[1], atol=1e-4)

    # Verify analytical 1st and 2nd derivatives against central finite differences on uniform samples
    u_int = np.linspace(0.2, n_int - 0.2, 25, dtype=np.float64)
    h = 1e-5
    b_p = bspline_cubic_basis(len(u_int), n_intervals=n_int, u_coords=u_int + h)
    b_0 = bspline_cubic_basis(len(u_int), n_intervals=n_int, u_coords=u_int)
    b_m = bspline_cubic_basis(len(u_int), n_intervals=n_int, u_coords=u_int - h)
    fd1 = (b_p - b_m) / (2.0 * h)
    fd2 = (b_p - 2.0 * b_0 + b_m) / (h * h)
    np.testing.assert_allclose(bspline_cubic_deriv_basis(len(u_int), n_int, 1, u_int), fd1, atol=1e-6)
    np.testing.assert_allclose(bspline_cubic_deriv_basis(len(u_int), n_int, 2, u_int), fd2, atol=1e-4)

    # Uniform u_coords=None path for deriv basis
    d1_unif = bspline_cubic_deriv_basis(n_samples=21, n_intervals=4, order=1)
    d2_unif = bspline_cubic_deriv_basis(n_samples=21, n_intervals=4, order=2)
    assert d1_unif.shape == (21, 7) and d2_unif.shape == (21, 7)

    # Fit and evaluate multi-channel curve with infill weights
    t = np.linspace(0.0, 2.0 * math.pi, 60)
    y = np.stack([np.sin(t), np.cos(t)], axis=-1)
    w = np.ones(60, dtype=np.float64)
    w[28:32] = 0.0
    fitted_k = fit_uniform_cubic_bspline(y, n_intervals=12, weights=w, reg_second_diff=0.01)
    y_hat = eval_uniform_cubic_bspline(fitted_k, n_samples=60)
    assert y_hat.shape == (60, 2)
    np.testing.assert_allclose(y_hat, y, atol=0.05)


def test_bspline_invalid_input_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported cubic B-spline derivative order"):
        r3d._cubic_bspline_deriv_kernel(np.array([0.5]), order=3)
    with pytest.raises(ValueError, match="n_intervals must be >= 1"):
        bspline_cubic_basis(10, n_intervals=0)
    with pytest.raises(ValueError, match="n_samples must be >= 1"):
        bspline_cubic_basis(0, n_intervals=4)
    with pytest.raises(ValueError, match="u_coords must be non-empty"):
        bspline_cubic_basis(10, n_intervals=4, u_coords=np.array([]))
    with pytest.raises(ValueError, match="n_intervals must be >= 1"):
        bspline_cubic_deriv_basis(10, n_intervals=0)
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        bspline_cubic_deriv_basis(10, n_intervals=4, order=3)
    with pytest.raises(ValueError, match="n_samples must be >= 1"):
        bspline_cubic_deriv_basis(0, n_intervals=4, order=1)
    with pytest.raises(ValueError, match="knots must have shape"):
        eval_uniform_cubic_bspline(np.zeros((3, 2)), n_samples=10)
    with pytest.raises(ValueError, match="Expected 8 knots"):
        eval_uniform_cubic_bspline(np.zeros((7, 2)), n_samples=10, n_intervals=5)


def test_gate_viterbi_chirality_swap_recovery() -> None:
    uv, conf = _make_clean_uv_conf(n_t=40, n_f=1)
    uv_gt = uv.copy()

    # Inject simultaneous L/R swaps across shoulders+acromions, wrists+thumbs+pinkies, hips, and ankles
    swap_slice = slice(12, 26)
    swap_pairs = [
        (9, 10),
        (7, 8),
        (17, 18),
        (19, 21),
        (20, 22),
        (23, 24),
        (27, 28),
    ]
    for il, ir in swap_pairs:
        tmp = uv[swap_slice, 0, il].copy()
        uv[swap_slice, 0, il] = uv[swap_slice, 0, ir]
        uv[swap_slice, 0, ir] = tmp
        conf[swap_slice, 0, il] = 0.85
        conf[swap_slice, 0, ir] = 0.75

    # Include a brief low-confidence dropout inside the swap window to hit Viterbi gap decay
    conf[18, 0, 17] = 0.05
    conf[18, 0, 18] = 0.05

    res = gate_2d_landmarks_kinematic(uv[:, 0], conf[:, 0])
    assert res["uv_anat35"].shape == (40, 35, 2)
    assert res["conf_anat35"].shape == (40, 35)
    assert res["diagnostics"]["swap_gated_events"] > 0
    assert bool(np.any(res["swap_gated_mask"][swap_slice, 9]))
    assert bool(np.any(res["swap_gated_mask"][swap_slice, 17]))
    assert bool(np.any(res["swap_gated_mask"][swap_slice, 23]))
    assert bool(np.any(res["swap_gated_mask"][swap_slice, 27]))

    # Recovered coordinates match ground truth closely on the swapped window
    err_sh = np.linalg.norm(res["uv_anat35"][swap_slice, 9] - uv_gt[swap_slice, 0, 9], axis=-1)
    err_wr = np.linalg.norm(res["uv_anat35"][swap_slice, 17] - uv_gt[swap_slice, 0, 17], axis=-1)
    assert float(np.max(err_sh)) < 6.0
    assert float(np.max(err_wr)) < 10.0

    # Direct Viterbi unit checks: short T<2 and swap ending at final frame (dp[-1, 1] < dp[-1, 0])
    assert r3d._viterbi_swap_pair(uv_gt[:1, 0], conf[:1, 0], 23, 24, None, None, 10.0).tolist() == [False]
    uv_end_swap = uv_gt[:32, 0].copy()
    cf_end_swap = conf[:32, 0].copy()
    uv_end_swap[25:, 23] = uv_gt[25:32, 0, 24]
    uv_end_swap[25:, 24] = uv_gt[25:32, 0, 23]
    swapped_end = r3d._viterbi_swap_pair(uv_end_swap, cf_end_swap, 23, 24, None, None, 1.0)
    assert bool(swapped_end[-1]) is True


def test_gate_shoulder_chirality_suppression_and_fallbacks() -> None:
    uv, conf = _make_clean_uv_conf(n_t=40, n_f=1)
    # Frame 5 has inverted shoulders with low confidence on shoulder_L (0.30 < 0.45)
    uv[5, 0, 9], uv[5, 0, 10] = uv[5, 0, 10].copy(), uv[5, 0, 9].copy()
    conf[5, 0, 9] = 0.30
    conf[5, 0, 10] = 0.85

    # Frame 38 also has inverted shoulders with low confidence on shoulder_R (0.20 < 0.45)
    uv[38, 0, 9], uv[38, 0, 10] = uv[38, 0, 10].copy(), uv[38, 0, 9].copy()
    conf[38, 0, 9] = 0.80
    conf[38, 0, 10] = 0.20

    # Use large viterbi_swap_margin_px so Viterbi keeps them and Stage 2 shoulder flip suppression handles them
    cfg = KinematicGateConfig(viterbi_swap_margin_px=500.0)
    res = gate_2d_landmarks_kinematic(uv, conf, config=cfg)
    assert res["diagnostics"]["shoulder_chirality_flips_suppressed"] >= 2
    assert res["conf_anat35"][5, 0, 9] == 0.0
    assert bool(res["outlier_gated_mask"][5, 0, 9]) is True
    assert res["conf_anat35"][38, 0, 10] == 0.0
    assert bool(res["outlier_gated_mask"][38, 0, 10]) is True

    # Fallback branches in _suppress_noisy_shoulder_flips
    uv_f = uv[:, 0].astype(np.float64).copy()
    cf_f = np.full((40, NUM_ANAT35), 0.2, dtype=np.float64)
    out_m = np.zeros((40, NUM_ANAT35), dtype=bool)
    # Zero hips -> returns 0
    assert r3d._suppress_noisy_shoulder_flips(uv_f, cf_f, out_m, 0.45) == 0

    # Hips valid (< 2 high-conf shoulders), far shoulder frame (>30 frames from nearest)
    cf_f[:, 23] = 0.8
    cf_f[:, 24] = 0.8
    uv_f[2, 9], uv_f[2, 10] = uv_f[2, 10].copy(), uv_f[2, 9].copy()
    assert r3d._suppress_noisy_shoulder_flips(uv_f, cf_f, out_m, 0.45) >= 1

    # Degenerate zero-length shoulder/hip baseline (ref_norm2 < 100.0) -> returns 0
    uv_deg = uv_f.copy()
    uv_deg[:, 9] = uv_deg[:, 10]
    uv_deg[:, 23] = uv_deg[:, 24]
    assert r3d._suppress_noisy_shoulder_flips(uv_deg, np.full((40, NUM_ANAT35), 0.9), out_m, 0.45) == 0

    # Nearest high-conf frame > 30 frames away and degenerate nearest ref_v -> skip
    cf_far = np.full((45, NUM_ANAT35), 0.2, dtype=np.float64)
    uv_far = np.repeat(uv[:1, 0].astype(np.float64), 45, axis=0)
    cf_far[0:2, 9] = 0.9
    cf_far[0:2, 10] = 0.9
    uv_far[0, 9] = uv_far[0, 10] + np.array([2.0, 0.0])  # rn2 < 100 at nearest=1 if inverted
    uv_far[1, 9] = uv_far[1, 10] + np.array([2.0, 0.0])
    uv_far[40, 9], uv_far[40, 10] = uv_far[40, 10].copy(), uv_far[40, 9].copy()
    out_far = np.zeros((45, NUM_ANAT35), dtype=bool)
    assert r3d._suppress_noisy_shoulder_flips(uv_far, cf_far, out_far, 0.45) == 0

    # Trigger nearest <= 30 with small rn2 < 100 vs far > 30 using ref_med
    cf_far2 = np.full((45, NUM_ANAT35), 0.2, dtype=np.float64)
    uv_far2 = np.repeat(uv[:1, 0].astype(np.float64), 45, axis=0)
    cf_far2[0, 9:11] = 0.9
    cf_far2[2, 9:11] = 0.9
    cf_far2[10, 9:11] = 0.9
    uv_far2[10, 9] = uv_far2[10, 10]  # nearest at t=12 has rn2 == 0 < 100
    uv_far2[12, 9], uv_far2[12, 10] = uv_far2[12, 10].copy(), uv_far2[12, 9].copy()
    uv_far2[44, 9], uv_far2[44, 10] = uv_far2[44, 10].copy(), uv_far2[44, 9].copy()
    out_far2 = np.zeros((45, NUM_ANAT35), dtype=bool)
    sup_cnt = r3d._suppress_noisy_shoulder_flips(uv_far2, cf_far2, out_far2, 0.45)
    assert sup_cnt == 1 and out_far2[44, 9]


def test_gate_tiered_outliers_bone_bounds_and_distal_scramble_preservation() -> None:
    uv, conf = _make_clean_uv_conf(n_t=40, n_f=1)

    # 1. Core spike > 24 px/frame on nose (idx 0)
    uv[15, 0, 0] += np.array([95.0, -70.0], dtype=np.float32)

    # 2. Mid-limb spike > 36 px/frame on elbow_L (idx 11) (also stretches upperarm/forearm bounds)
    uv[20, 0, 11] += np.array([120.0, 90.0], dtype=np.float32)

    # 3. Bone-length violation without temporal spike: shrink forearm_R slowly or teleport one frame
    uv[25, 0, 18] = uv[25, 0, 12] + np.array([2.0, 2.0], dtype=np.float32)

    # 4. Genuine fast distal scramble on wrist_L (idx 17): 38 px/frame steady whip within Tier 3 (<= 52 px/f)
    for idx, dt in enumerate(range(28, 34)):
        uv[dt, 0, 17, 0] += float(idx * 34.0)
        # Adjust forearm length slightly only where needed? Keep bone length within 1.35 * nominal (~60px)
    # Instead oscillate smoothly in a circle of radius 25 px at ~38 px/frame around elbow_L so bone length stays ~1.0x!
    elbow_pos = uv[28:35, 0, 11].copy()
    angles = np.linspace(0.0, 2.5 * math.pi, 7)
    for idx, dt in enumerate(range(28, 35)):
        # Step between consecutive frames is ~38 px (radius 44, delta angle ~0.92 rad -> chord ~39 px)
        uv[dt, 0, 17, 0] = elbow_pos[idx, 0] + 44.0 * math.cos(angles[idx])
        uv[dt, 0, 17, 1] = elbow_pos[idx, 1] + 44.0 * math.sin(angles[idx])

    res = gate_2d_landmarks_kinematic(uv, conf)
    diag = res["diagnostics"]
    assert diag["pre_gate_high_conf_jumps_gt25px"]["core"] >= 2
    assert diag["post_gate_high_conf_jumps_gt25px"]["core"] == 0
    assert diag["post_gate_high_conf_jumps_gt25px"]["mid"] == 0
    assert diag["bone_bound_violations_gated"] >= 1
    assert diag["total_outlier_gated_points"] >= 3
    assert bool(res["outlier_gated_mask"][15, 0, 0]) is True
    assert bool(res["outlier_gated_mask"][20, 0, 11]) is True

    # Verify distal scramble frames stay high confidence and un-gated when within Tier 3 bounds
    uv_d, conf_d = _make_clean_uv_conf(n_t=30, n_f=1)
    # Start smoothly from resting forearm vector at t=9 and arc at ~42 px/frame along forearm circle
    delta0 = uv_d[9, 0, 18] - uv_d[9, 0, 12]
    r_fore = float(np.linalg.norm(delta0))
    ang0 = math.atan2(float(delta0[1]), float(delta0[0]))
    for idx, t_i in enumerate(range(10, 15), start=1):
        ang = ang0 + idx * (math.pi / 4.0)  # chord = 2 * r_fore * sin(pi/8) ~= 39 px/frame
        uv_d[t_i, 0, 18, 0] = uv_d[t_i, 0, 12, 0] + r_fore * math.cos(ang)
        uv_d[t_i, 0, 18, 1] = uv_d[t_i, 0, 12, 1] + r_fore * math.sin(ang)
    uv_d[15:, 0, 18] = uv_d[14, 0, 18]
    res_d = gate_2d_landmarks_kinematic(
        uv_d,
        conf_d,
        config=KinematicGateConfig(viterbi_swap_margin_px=500.0, mad_min_dev_px=60.0),
    )
    assert bool(np.all(res_d["conf_anat35"][10:15, 0, 18] >= 0.35))
    assert not bool(np.any(res_d["outlier_gated_mask"][10:15, 0, 18]))


def test_gate_edge_cases_and_post_spline_step_cleanup() -> None:
    # 1. Shape validation errors
    with pytest.raises(ValueError, match="Expected uv_anat35 shape"):
        gate_2d_landmarks_kinematic(np.zeros((10, 2, 17, 2)), np.zeros((10, 2, 17)))
    with pytest.raises(ValueError, match="does not match uv shape"):
        gate_2d_landmarks_kinematic(np.zeros((10, 2, 35, 2)), np.zeros((10, 1, 35)))
    with pytest.raises(ValueError, match="at least 1 frame"):
        gate_2d_landmarks_kinematic(np.zeros((0, 2, 35, 2)), np.zeros((0, 2, 35)))

    # 2. All-zero confidence frames
    uv_zero = np.zeros((12, 1, 35, 2), dtype=np.float32)
    cf_zero = np.zeros((12, 1, 35), dtype=np.float32)
    res_zero = gate_2d_landmarks_kinematic(uv_zero, cf_zero)
    assert np.all(np.isfinite(res_zero["uv_anat35"]))
    assert res_zero["diagnostics"]["total_outlier_gated_points"] == 0

    # 3. Short clips (T=1 and T=3 < 4)
    uv_1, cf_1 = _make_clean_uv_conf(n_t=1, n_f=1)
    res_1 = gate_2d_landmarks_kinematic(uv_1, cf_1)
    assert res_1["diagnostics"]["pre_gate_high_conf_jumps_gt25px"]["total"] == 0
    assert res_1["uv_anat35"].shape == (1, 1, 35, 2)

    uv_3, cf_3 = _make_clean_uv_conf(n_t=3, n_f=1)
    res_3 = gate_2d_landmarks_kinematic(uv_3, cf_3)
    assert res_3["uv_anat35"].shape == (3, 1, 35, 2)

    # 4. Trigger speed gate (when acc gate does not fire on a 2-frame gap) and post-spline core/mid check
    uv_step, cf_step = _make_clean_uv_conf(n_t=20, n_f=1)
    uv_step[10:, 0, 0, 0] += 80.0
    # One-sided neighbor check in _local_point_deviation
    dev_l, _ = r3d._local_point_deviation(uv_step[:, 0, 0].astype(np.float64), cf_step[:, 0, 0].astype(np.float64), 0)
    dev_r, _ = r3d._local_point_deviation(uv_step[:, 0, 0].astype(np.float64), cf_step[:, 0, 0].astype(np.float64), 19)
    assert dev_l >= 0.0 and dev_r >= 0.0

    # Force post-spline residual step > high_conf_jump_px by loosening pre-spline limits and tightening jump threshold
    cfg_tight_jump = KinematicGateConfig(
        core_max_speed_px=200.0,
        core_max_accel_px=400.0,
        mad_min_dev_px=500.0,
        high_conf_jump_px=4.0,
        infill_bspline_intervals=16,
        infill_reg=0.001,
    )
    res_tight = gate_2d_landmarks_kinematic(uv_step, cf_step, config=cfg_tight_jump)
    assert res_tight["diagnostics"]["kinematic_speed_accel_outliers_gated"] >= 1

    # Post-spline fallback resolves jump without marking outlier when heavy spline smoothing cures step_sp
    uv_soft, cf_soft = _make_clean_uv_conf(n_t=20, n_f=1)
    uv_soft[10:, 0, 0, 0] += 18.0
    res_soft = gate_2d_landmarks_kinematic(
        uv_soft,
        cf_soft,
        config=KinematicGateConfig(
            core_max_speed_px=200.0,
            core_max_accel_px=400.0,
            mad_min_dev_px=500.0,
            high_conf_jump_px=8.0,
            infill_bspline_intervals=2,
            infill_reg=1.0,
            smooth_blend_max_alpha=0.95,
        ),
    )
    assert res_soft["diagnostics"]["post_gate_high_conf_jumps_gt25px"]["core"] == 0

    # Also test speed-gate branch directly on sparse valid frames where acc loop skips (dt > 2)
    uv_gap, cf_gap = _make_clean_uv_conf(n_t=20, n_f=1)
    cf_gap[:, 0, 0] = 0.0
    cf_gap[4, 0, 0] = 0.9
    cf_gap[8, 0, 0] = 0.9
    cf_gap[12, 0, 0] = 0.9
    uv_gap[8, 0, 0, 0] += 220.0
    res_gap = gate_2d_landmarks_kinematic(
        uv_gap,
        cf_gap,
        config=KinematicGateConfig(mad_min_dev_px=500.0, core_max_speed_px=30.0),
    )
    assert res_gap["diagnostics"]["kinematic_speed_accel_outliers_gated"] >= 1


def test_gate_nan_inf_sanitization_and_athlete_boxes() -> None:
    uv, conf = _make_clean_uv_conf(n_t=16, n_f=2)
    # Partial NaN/Inf on nose (idx 0) and confidence NaN on eye_L (idx 1)
    uv[5, 0, 0, 0] = np.nan
    uv[8, 0, 0, 1] = np.inf
    conf[6, 0, 1] = np.nan
    # All-non-finite landmark across all frames for ear_R (idx 4) on fighter 1
    uv[:, 1, 4, :] = -np.inf
    conf[:, 1, 4] = 0.8

    boxes = np.broadcast_to(
        np.array([700.0, 300.0, 1100.0, 700.0], dtype=np.float32),
        (16, 2, 4),
    ).copy()

    res = gate_2d_landmarks_kinematic(uv, conf, athlete_boxes_30=boxes)
    assert np.all(np.isfinite(res["uv_anat35"]))
    assert np.all(np.isfinite(res["conf_anat35"]))
    assert bool(res["outlier_gated_mask"][5, 0, 0]) is True
    assert bool(res["outlier_gated_mask"][8, 0, 0]) is True
    assert bool(res["outlier_gated_mask"][6, 0, 1]) is True
    assert res["conf_anat35"][5, 0, 0] == 0.0
    assert res["conf_anat35"][6, 0, 1] == 0.0
    assert bool(np.all(res["outlier_gated_mask"][:, 1, 4])) is True
    assert float(np.max(res["conf_anat35"][:, 1, 4])) == 0.0
    assert float(np.max(np.abs(res["uv_anat35"][:, 1, 4]))) == 0.0


def test_geometry_and_projection_helpers() -> None:
    # Parallel segments (denom <= 1e-7)
    pa0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    pb0 = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    pa1 = np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0]])
    pb1 = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0]])
    dists = compute_segment_capsule_distances(pa0, pb0, pa1, pb1)
    np.testing.assert_allclose(dists, np.array([0.5, 0.0]), atol=1e-6)

    # Projection with non-zero roll and clamping behind camera
    calib = _default_calib()
    calib["roll_rad"] = 0.05
    pts_w = np.array([[0.0, 0.0, 1.0], [0.0, -20.0, 5.0]], dtype=np.float64)
    pts_cam, pts_uv = project_world_to_cam_and_px(pts_w, calib)
    assert pts_cam.shape == (2, 3) and pts_uv.shape == (2, 2)
    assert np.all(np.isfinite(pts_uv))

    # _rotmat_to_rotvec_np at identity and 45 deg
    rmats = np.stack([np.eye(3), _rot_x(45.0)], axis=0)
    rvecs = r3d._rotmat_to_rotvec_np(rmats)
    np.testing.assert_allclose(rvecs[0], np.zeros(3), atol=1e-8)
    np.testing.assert_allclose(rvecs[1], np.array([math.radians(45.0), 0.0, 0.0]), atol=1e-6)


def test_evaluate_clean_trajectory_passes_all_gates() -> None:
    traj = _build_clean_trajectory(n_t=24)
    metrics = evaluate_3d_reconstruction_metrics(
        traj,
        engaged_windows={"contact_window": (4, 20)},
    )
    assert metrics["gates"]["physics_grounded_pass"] is True
    assert metrics["gates"]["rom_pass"] is True
    assert metrics["gates"]["self_collision_pass"] is True
    assert metrics["gates"]["orientation_pass"] is True
    assert metrics["gates"]["stage1_core_mid_jump_pass"] is True
    assert metrics["gates"]["smoothness_pass"] is True
    assert metrics["gates"]["ray_reproj_pass"] is True
    assert metrics["gates"]["all_gates_pass"] is True

    assert metrics["physics"]["num_resets_after_t0"] == 0
    assert metrics["anatomy"]["rom_violation_frames"] == 0
    assert metrics["anatomy"]["intra_fighter_self_pen_gt_1p5cm_events"] == 0
    assert metrics["orientation"]["upside_down_flip_frames"] == 0
    assert metrics["orientation"]["supine_prone_torso_accuracy_pct"] == 100.0
    assert metrics["depth"]["mean_engaged_torso_dy_m"] < 0.20
    assert "contact_window" in metrics["depth"]["window_metrics"]
    assert metrics["depth"]["z_buffer_occlusion_order_acc_pct"] is not None
    assert metrics["depth"]["sam2_silhouette_iou_pct"] is not None
    assert metrics["smoothness"]["mean_3d_joint_jerk_m_s3"] < 180.0
    assert metrics["smoothness"]["mean_camera_ray_reproj_px"] < 14.0


@pytest.mark.parametrize(
    ("bad_physics", "expected_pass"),
    [
        ({"num_resets_after_t0": 1}, False),
        ({"max_state_teleport_mm": 0.5}, False),
        ({"max_abs_pelvis_root_force_n": 0.1}, False),
        ({"max_abs_pelvis_root_torque_nm": 0.1}, False),
        ({"max_abs_external_grip_momentum_leak": 1e-6}, False),
        ({"mean_tatami_normal_force_n": 1200.0}, False),
        ({"mean_tatami_normal_force_n": 1750.0}, False),
    ],
)
def test_evaluate_physics_grounding_gate_failures(
    bad_physics: dict[str, Any],
    expected_pass: bool,
) -> None:
    traj = _build_clean_trajectory(n_t=12)
    traj.pop("tatami_normal_force_30", None)
    metrics = evaluate_3d_reconstruction_metrics(traj, physics_stats=bad_physics)
    assert metrics["gates"]["physics_grounded_pass"] is expected_pass
    assert metrics["gates"]["all_gates_pass"] is False


def test_evaluate_anatomical_rom_and_self_collision_failures() -> None:
    # 1. Backward hyperextension and out-of-plane hinge violations on body_xmat_21
    traj = _build_clean_trajectory(n_t=12)
    xm = traj["body_xmat_21"].copy()
    # Lumbar backward extension (> 25 deg): r_lumb = xm_0^T @ xm_1 -> rotate abdomen -35 deg around X
    xm[2, 0, 1] = _rot_x(-35.0)
    # Thoracic backward extension (> 20 deg): rotate thorax -30 deg relative to identity abdomen
    xm[3, 0, 2] = _rot_x(-30.0)
    # Hip_L backward extension (> 25 deg): -xm_hip[:, 2] dot xm_pelvis[:, 1] > sin(25 deg) -> rotate thigh +40 deg X
    xm[4, 0, 13] = _rot_x(40.0)
    # Shoulder_L backward extension (> 55 deg): rotate upperarm_L +70 deg around X
    xm[5, 0, 7] = _rot_x(70.0)
    # Knee_L hyperextension (< 0 deg): rotate shin_L -12 deg around X
    xm[6, 0, 15] = _rot_x(-12.0)
    # Elbow_L hyperextension (< 0 deg): rotate forearm_L +10 deg around X
    xm[7, 0, 9] = _rot_x(10.0)
    # Knee_L out-of-plane Y twist (> 0.01 deg)
    xm[8, 0, 15] = _rot_y(15.0) @ _rot_x(20.0)
    traj["body_xmat_21"] = xm

    metrics = evaluate_3d_reconstruction_metrics(traj)
    anat = metrics["anatomy"]
    assert metrics["gates"]["rom_pass"] is False
    assert anat["hip_backward_ext_violation_frames"] >= 1
    assert anat["shoulder_backward_ext_violation_frames"] >= 1
    assert anat["lumbar_backward_ext_violation_frames"] >= 1
    assert anat["thoracic_backward_ext_violation_frames"] >= 1
    assert anat["knee_hyperextension_frames"] >= 1
    assert anat["elbow_hyperextension_frames"] >= 1
    assert anat["knee_elbow_hinge_oop_deg"] > 1.0
    assert anat["rom_violation_frames"] >= 6

    # 2. Fallback rotmat_75 and rotmat_85 ROM evaluation paths
    r75 = np.broadcast_to(np.eye(3, dtype=np.float64), (8, 2, 75, 3, 3)).copy()
    r75[:, :, r3d._R75_IDX["knee_L"]] = _rot_x(20.0)
    r75[:, :, r3d._R75_IDX["elbow_L"]] = _rot_x(-20.0)
    r75[1, 0, r3d._R75_IDX["hip_L"]] = _rot_x(40.0)
    m75 = evaluate_3d_reconstruction_metrics({"rotmat_75": r75})
    assert m75["anatomy"]["max_hip_backward_ext_deg"] > 25.0
    assert m75["gates"]["rom_pass"] is False

    r85 = np.broadcast_to(np.eye(3, dtype=np.float64), (8, 2, 85, 3, 3)).copy()
    r85[:, :, r3d._R85_IDX["knee_L"]] = _rot_x(20.0)
    r85[:, :, r3d._R85_IDX["knee_R"]] = _rot_x(20.0)
    r85[:, :, r3d._R85_IDX["elbow_L"]] = _rot_x(-20.0)
    r85[:, :, r3d._R85_IDX["elbow_R"]] = _rot_x(-20.0)
    m85 = evaluate_3d_reconstruction_metrics({"rotmat_85": r85})
    assert m85["anatomy"]["rom_violation_frames"] == 0

    # Empty anatomy returns zeroed dict
    m_empty = evaluate_3d_reconstruction_metrics({})
    assert m_empty["anatomy"]["rom_violation_frames"] == 0
    assert m_empty["anatomy"]["intra_fighter_self_pen_gt_1p5cm_events"] == 0

    # 3. Intra-fighter capsule self-penetration (> 0.0 / > 0.5 / > 1.5 cm) and exclusions
    traj_pen = _build_clean_trajectory(n_t=10)
    # Move Fighter 0 hand_L (idx 11) directly onto head (idx 4) -> non-parent-child heavy overlap
    traj_pen["body_xpos_21"][3:6, 0, 11] = traj_pen["body_xpos_21"][3:6, 0, 4]
    m_pen = evaluate_3d_reconstruction_metrics(traj_pen)
    assert m_pen["gates"]["self_collision_pass"] is False
    assert m_pen["anatomy"]["intra_fighter_self_pen_gt_0p0cm_events"] >= 3
    assert m_pen["anatomy"]["intra_fighter_self_pen_gt_0p5cm_events"] >= 3
    assert m_pen["anatomy"]["intra_fighter_self_pen_gt_1p5cm_events"] >= 3
    assert m_pen["anatomy"]["max_intra_fighter_self_pen_cm"] > 1.5

    # Excluding (4, 11) clears that collision, and custom capsule_specs branch executes
    custom_spec = (
        {
            "cap_from_loc_21": DEFAULT_CAP_FROM_LOC_21,
            "cap_to_loc_21": DEFAULT_CAP_TO_LOC_21,
            "cap_radius_21": DEFAULT_CAP_RADIUS_21,
        },
        {
            "cap_from_loc_21": DEFAULT_CAP_FROM_LOC_21,
            "cap_to_loc_21": DEFAULT_CAP_TO_LOC_21,
            "cap_radius_21": DEFAULT_CAP_RADIUS_21,
        },
    )
    m_excl = evaluate_3d_reconstruction_metrics(
        traj_pen,
        capsule_specs=custom_spec,
        excluded_self_collision_pairs={(4, 11)},
    )
    assert m_excl["gates"]["self_collision_pass"] is True


def test_evaluate_depth_zbuffer_orientation_and_smoothness_failures() -> None:
    # 1. Ghost-wrestling depth separation (|dY| > 0.40 m), Z-buffer mismatch, low IoU
    traj = _build_clean_trajectory(n_t=20)
    traj["body_xpos_21"][:, 1, :, 1] += 0.65  # push Fighter B 0.65 m deeper in world Y
    m_depth = evaluate_3d_reconstruction_metrics(traj)
    assert m_depth["depth"]["mean_engaged_torso_dy_m"] > 0.60

    # engaged_windows=None when fighters are > 1.35 m apart falls back to all frames,
    # and out-of-bounds engaged window slice is skipped cleanly
    traj_far = _build_clean_trajectory(n_t=10)
    traj_far["body_xpos_21"][:, 1, :, 0] += 3.0
    m_far = evaluate_3d_reconstruction_metrics(traj_far)
    assert m_far["depth"]["max_engaged_torso_dxy_m"] > 1.35
    m_empty_win = evaluate_3d_reconstruction_metrics(traj_far, engaged_windows={"out_of_range": (50, 60)})
    assert m_empty_win["depth"]["window_metrics"] == {}

    # Missing crop_boxes_30 falls back to None Z-buffer/IoU, and empty masks skip union==0 frames
    m_zb_none = evaluate_3d_reconstruction_metrics({}, masks_ab_256=np.zeros((2, 2, 32, 32), dtype=bool))
    assert m_zb_none["depth"]["z_buffer_occlusion_order_acc_pct"] is None
    traj_empty_mask = _build_clean_trajectory(n_t=2)
    traj_empty_mask["masks_ab_256"][:] = False
    traj_empty_mask["body_xpos_21"][:, :, :, 0] += 50.0  # outside crop box so pred union == 0
    m_empty_union = evaluate_3d_reconstruction_metrics(traj_empty_mask)
    assert m_empty_union["depth"]["sam2_silhouette_iou_pct"] is None

    # 2. Upside-down torso flip + intentional inverted guard exception + posture schedule checks
    traj_flip = _build_clean_trajectory(n_t=12)
    traj_flip["body_xmat_21"][4:7, 0, 2, 2, 2] = -0.5  # thorax_up_z < 0
    traj_flip["body_xmat_21"][8, 1, 0, 2, 2] = -0.4    # pelvis_up_z < -0.25
    traj_flip["postures_ab"][8][1] = "inverted_guard"  # intentional inversion not counted as flip
    traj_flip["postures_ab"][0][0] = "supine_on_back_legs_up"  # mismatch against downward chest normal
    traj_flip["postures_ab"][1][0] = "turtle_all_fours_prone"
    traj_flip["postures_ab"][2][0] = "kneeling_upright"
    traj_flip["postures_ab"][3][0] = "seated_butterfly"  # unrecognized posture skips check
    traj_flip["postures_ab"][4][0] = "standing"
    traj_flip["chest_normals_world"][1, 0] = [0.0, 0.0, -1.0]  # prone matches turtle
    traj_flip["chest_normals_world"][0, 0] = [0.0, 0.0, -0.5]  # fails supine check (ncz < 0.22)
    traj_flip["chest_normals_world"][4, 0] = [0.0, 0.0, 0.9]   # fails standing check (ncz > 0.38)
    traj_flip["joints19_world"][0, 0, 5:7, 2] = 0.0  # ensure j19 normal also < 0.22
    traj_flip["joints19_world"][4, 0, 5:7, 2] = 0.0  # fails sh_z >= 0.14

    # Inject a core high-conf jump > 25 px
    traj_flip["uv_anat35"][3, 0, 0, 0] += 40.0
    m_flip = evaluate_3d_reconstruction_metrics(traj_flip)
    assert m_flip["orientation"]["upside_down_flip_frames"] == 3
    assert m_flip["orientation"]["supine_prone_torso_accuracy_pct"] < 96.0
    assert m_flip["gates"]["orientation_pass"] is False
    assert m_flip["gates"]["stage1_core_mid_jump_pass"] is False

    # Fallback posture check when chest_normals_world and joints19_world are omitted, plus posture_ab=None
    traj_p_fb = _build_clean_trajectory(n_t=4)
    traj_p_fb.pop("chest_normals_world")
    traj_p_fb.pop("joints19_world")
    traj_p_fb["postures_ab"] = [
        ["standing", "kneeling_upright"],
        ["supine_on_back_legs_up", "turtle_all_fours_prone"],
        ["standing", "turtle_all_fours_prone"],
        ["supine_flat_pinned", "standing"],
    ]
    # Frame 1 supine_on_back passes when chest_normal_z >= 0.22 (thorax -y -> +z via -90 deg X)
    traj_p_fb["body_xmat_21"][1, 0, 2] = _rot_x(-90.0)
    # Frame 2 turtle fails when chest_normal_z > 0.18, and frame 0 standing fails when chest_normal_z > 0.38
    traj_p_fb["body_xmat_21"][2, 1, 2] = _rot_x(-90.0)
    traj_p_fb["body_xmat_21"][0, 0, 2] = _rot_x(-90.0)
    m_p_fb = evaluate_3d_reconstruction_metrics(traj_p_fb)
    assert 0.0 < m_p_fb["orientation"]["supine_prone_torso_accuracy_pct"] < 100.0
    traj_p_fb.pop("postures_ab")
    m_no_pst = evaluate_3d_reconstruction_metrics(traj_p_fb)
    assert m_no_pst["orientation"]["supine_prone_torso_accuracy_pct"] == 100.0

    # Excessive jerk (> 180 m/s^3) and high reproj error (> 14 px) trigger smoothness_pass and ray_reproj_pass gates
    traj_jerk = _build_clean_trajectory(n_t=16)
    for t in range(16):
        traj_jerk["joints19_world"][t, :, :, 0] += (0.15 if (t % 2 == 0) else -0.15)
        traj_jerk["joints19_world"][t, :, 5:, 2] = 0.06  # triggers fallback 0.075 grounded mask
    traj_jerk["reproj35_px"] = np.full((16, 2, 35), 22.5, dtype=np.float32)
    m_jerk = evaluate_3d_reconstruction_metrics(traj_jerk)
    assert m_jerk["smoothness"]["mean_3d_joint_jerk_m_s3"] > 180.0
    assert m_jerk["smoothness"]["mean_camera_ray_reproj_px"] == 22.5
    assert m_jerk["smoothness"]["grounded_mat_slip_cm_s"] > 0.0
    assert m_jerk["gates"]["smoothness_pass"] is False
    assert m_jerk["gates"]["ray_reproj_pass"] is False
    assert m_jerk["gates"]["all_gates_pass"] is False

    # Check v7 pipeline_version auto-excludes V7_SELF_COLLISION_EXCLUDE_PAIRS (e.g. clavicle_L <-> clavicle_R)
    traj_v7_excl = _build_clean_trajectory(n_t=16)
    traj_v7_excl["body_xpos_21"][:, 0, 5] = traj_v7_excl["body_xpos_21"][:, 0, 6]
    assert evaluate_3d_reconstruction_metrics(traj_v7_excl)["gates"]["self_collision_pass"] is False
    traj_v7_excl["pipeline_version"] = "v7"
    assert evaluate_3d_reconstruction_metrics(traj_v7_excl)["gates"]["self_collision_pass"] is True

    # Short < 4 frames and all-low-confidence landmarks smoothness fallback
    traj_short = _build_clean_trajectory(n_t=3)
    traj_short["conf_anat35"][:] = 0.1
    m_short = evaluate_3d_reconstruction_metrics(traj_short)
    assert m_short["smoothness"]["mean_3d_joint_jerk_m_s3"] == 0.0
    assert m_short["smoothness"]["mean_camera_ray_reproj_px"] == 0.0


def test_evaluate_zbuffer_projected_depths_256_fast_path() -> None:
    masks = np.zeros((4, 2, 32, 32), dtype=bool)
    masks[:, 0, 8:20, 8:20] = True
    masks[:, 1, 14:26, 14:26] = True
    masks[:, 1] &= ~masks[:, 0]
    depths_good = np.full((4, 2, 32, 32), np.inf, dtype=np.float64)
    depths_good[:, 0, 8:20, 8:20] = 4.0
    depths_good[:, 1, 14:26, 14:26] = 5.0

    m_zb_good = evaluate_3d_reconstruction_metrics(
        {},
        masks_ab_256=masks,
        projected_depths_256=depths_good,
    )
    assert m_zb_good["depth"]["z_buffer_occlusion_order_acc_pct"] == 100.0
    assert m_zb_good["depth"]["sam2_silhouette_iou_pct"] == 100.0

    depths_bad = depths_good.copy()
    depths_bad[:, 0, 8:20, 8:20] = 6.0
    m_zb_bad = evaluate_3d_reconstruction_metrics(
        {},
        masks_ab_256=masks,
        projected_depths_256=depths_bad,
    )
    assert m_zb_bad["depth"]["z_buffer_occlusion_order_acc_pct"] == 0.0

    depths_disj = np.full((4, 2, 32, 32), np.inf, dtype=np.float64)
    depths_disj[:, 0, 8:20, 8:20] = 4.0
    depths_disj[:, 1, 20:26, 20:26] = 5.0
    m_zb_disj = evaluate_3d_reconstruction_metrics({}, masks_ab_256=masks, projected_depths_256=depths_disj)
    assert m_zb_disj["depth"]["z_buffer_occlusion_order_acc_pct"] == 100.0


def test_load_solved_3d_trajectory_v6_v7_roundtrip_and_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Solved trajectory .npz not found"):
        load_solved_3d_trajectory(tmp_path / "does_not_exist.npz")

    # Empty archive and zero-frame archive must raise ValueError
    empty_npz = tmp_path / "empty.npz"
    np.savez(empty_npz, foo=np.zeros(2))
    with pytest.raises(ValueError, match="Empty or invalid solved trajectory"):
        load_solved_3d_trajectory(empty_npz)

    zero_frame_npz = tmp_path / "zero_frames.npz"
    np.savez(zero_frame_npz, v7_body_xpos_21=np.zeros((0, 2, 21, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="Empty or invalid solved trajectory"):
        load_solved_3d_trajectory(zero_frame_npz)

    traj = _build_clean_trajectory(n_t=6)

    # Save v7-prefixed archive (with bytes JSON fields)
    v7_path = tmp_path / "clip1_v7_solved.npz"
    np.savez(
        v7_path,
        clip_id=np.bytes_("clip1_match1"),
        match_id=np.array("fac_ibjjf_hud__M8m2YiHlGw_00524"),
        t_30fps=np.linspace(0.0, 0.2, 6),
        v7_rotmat_75=np.eye(3)[None, None, None, :, :],
        v7_body_xpos_21=traj["body_xpos_21"],
        v7_body_xmat_21=traj["body_xmat_21"],
        v7_joints19_world=traj["joints19_world"],
        v7_landmarks35_world=traj["landmarks35_world"],
        v7_chest_normals_world=traj["chest_normals_world"],
        v7_tatami_normal_force_30=traj["tatami_normal_force_30"],
        v7_reproj35_px=np.full((6, 2, 35), 4.2, dtype=np.float32),
        uv_anat35=traj["uv_anat35"],
        conf_anat35=traj["conf_anat35"],
        crop_boxes_30=traj["orig_crop_boxes_30"],
        masks_ab_256=traj["masks_ab_256"],
        calib_v3_json=np.bytes_(json.dumps(traj["calib_v3"])),
        v7_postures_ab_json=np.array(json.dumps(traj["postures_ab"])),
    )
    loaded_v7 = load_solved_3d_trajectory(v7_path)
    assert loaded_v7["prefix"] == "v7"
    assert loaded_v7["pipeline_version"] == "v7"
    assert loaded_v7["clip_id"] == "clip1_match1"
    assert loaded_v7["match_id"] == "fac_ibjjf_hud__M8m2YiHlGw_00524"
    assert loaded_v7["calib_v3"]["focal_px"] == 1150.0
    assert len(loaded_v7["postures_ab"]) == 6
    assert loaded_v7["body_xpos_21"].shape == (6, 2, 21, 3)

    # Save v6-prefixed archive (with numpy string scalar and omitted postures_ab_json)
    v6_path = tmp_path / "clip2_v6_solved.npz"
    np.savez(
        v6_path,
        v6_body_xpos_21=traj["body_xpos_21"],
        v6_body_xmat_21=traj["body_xmat_21"],
        orig_crop_boxes_30=traj["orig_crop_boxes_30"],
    )
    loaded_v6 = load_solved_3d_trajectory(v6_path)
    assert loaded_v6["prefix"] == "v6"
    assert loaded_v6["pipeline_version"] == "v6"
    assert loaded_v6["body_xpos_21"].shape == (6, 2, 21, 3)

    unprefixed_path = tmp_path / "unprefixed_solved.npz"
    np.savez(unprefixed_path, body_xpos_21=traj["body_xpos_21"])
    loaded_unp = load_solved_3d_trajectory(unprefixed_path)
    assert "prefix" not in loaded_unp and "pipeline_version" not in loaded_unp
    assert loaded_v6["orig_crop_boxes_30"].shape == (6, 4)
    assert "postures_ab" not in loaded_v6
    assert r3d._decode_bytes_field(b"hello") == "hello"
    assert r3d._decode_bytes_field(np.array(b"world")) == "world"
    assert r3d._decode_bytes_field(42) == "42"

    # Also test payload without extra_metadata
    minimal_m = evaluate_3d_reconstruction_metrics(_build_clean_trajectory(n_t=4))
    minimal_payload = export_3d_summary_payload({"clip_min": minimal_m})
    assert "metadata" not in minimal_payload


def test_export_3d_summary_payload_and_audit_schema_contract() -> None:
    with pytest.raises(ValueError, match="must contain at least one clip"):
        export_3d_summary_payload({})

    clean_m = evaluate_3d_reconstruction_metrics(_build_clean_trajectory(n_t=12))

    # Construct a second synthetic clip with missing masks so Z-buffer fields are None
    traj_no_masks = _build_clean_trajectory(n_t=12)
    traj_no_masks.pop("masks_ab_256")
    no_mask_m = evaluate_3d_reconstruction_metrics(traj_no_masks)

    payload = export_3d_summary_payload(
        {"clip1_match1": clean_m, "clip2_match2": no_mask_m},
        pipeline="v7_kinematic_prior",
        extra_metadata={"train_split": "Train-322", "dev_val_access": 0, "heldout_access": 0},
    )

    # Ensure valid JSON serialization and exact schema fields matching v6_baseline_audit / v7 report
    serialized = json.dumps(payload)
    parsed = json.loads(serialized)

    assert parsed["pipeline"] == "v7_kinematic_prior"
    assert parsed["new_gemini_api_spend_usd"] == 0.0
    assert parsed["metadata"]["train_split"] == "Train-322"

    expected_agg_keys = {
        "num_clips",
        "all_gates_pass",
        "total_resets_after_t0",
        "max_state_teleport_mm",
        "max_abs_pelvis_root_force_n",
        "max_abs_pelvis_root_torque_nm",
        "max_abs_external_grip_momentum_leak",
        "mean_tatami_normal_force_n",
        "total_rom_violation_frames",
        "max_hip_backward_ext_deg",
        "max_shoulder_backward_ext_deg",
        "max_lumbar_backward_ext_deg",
        "max_thoracic_backward_ext_deg",
        "min_knee_flex_deg",
        "min_elbow_flex_deg",
        "total_intra_fighter_self_pen_gt_0p0cm",
        "total_intra_fighter_self_pen_gt_0p5cm",
        "total_intra_fighter_self_pen_gt_1p5cm",
        "max_intra_fighter_self_pen_cm",
        "mean_engaged_torso_dy_m",
        "max_engaged_torso_dy_m",
        "z_buffer_occlusion_order_acc_pct",
        "sam2_silhouette_iou_pct",
        "total_upside_down_flip_frames",
        "mean_supine_prone_torso_accuracy_pct",
        "total_stage1_high_conf_jump_gt25px",
        "total_stage1_core_mid_jump_gt25px",
        "mean_3d_joint_jerk_m_s3",
        "mean_camera_ray_reproj_px",
    }
    assert expected_agg_keys.issubset(parsed["aggregate"].keys())
    assert parsed["aggregate"]["num_clips"] == 2
    assert parsed["aggregate"]["all_gates_pass"] is True

    for cid in ("clip1_match1", "clip2_match2"):
        clip_m = parsed["per_clip"][cid]
        assert {"physics", "anatomy", "depth", "orientation", "smoothness", "gates"}.issubset(clip_m.keys())

    # Also test _mean_numeric with all-None sequence
    assert r3d._mean_numeric([None, None]) is None


def _make_dummy_rig_spec() -> FighterRigSpecV7:
    """Create a valid 21-body FighterRigSpecV7 containing all 35 landmarks and grip sites."""
    pivots = np.zeros((NUM_BODIES_21, 3), dtype=np.float64)
    f_rest = np.broadcast_to(np.eye(3, dtype=np.float64), (NUM_BODIES_21, 3, 3)).copy()
    rel_pos = np.zeros((NUM_BODIES_21, 3), dtype=np.float64)
    rel_pos[1:, 2] = 0.15
    rel_rmat = np.broadcast_to(np.eye(3, dtype=np.float64), (NUM_BODIES_21, 3, 3)).copy()
    r_corr = np.broadcast_to(np.eye(3, dtype=np.float64), (NUM_BODIES_21, 3, 3)).copy()

    lm_body = np.array([i % NUM_BODIES_21 for i in range(NUM_ANAT35)], dtype=np.int64)
    lm_off = np.zeros((NUM_ANAT35, 3), dtype=np.float64)

    grip_names = {
        "grip_palm_L": 11,
        "grip_palm_R": 12,
        "grip_wrist_L": 9,
        "grip_wrist_R": 10,
        "grip_elbow_L": 7,
        "grip_elbow_R": 8,
        "grip_shoulder_L": 7,
        "grip_shoulder_R": 8,
        "grip_collar": 2,
        "grip_belt": 0,
        "grip_hip_L": 13,
        "grip_hip_R": 14,
        "grip_thigh_L": 13,
        "grip_thigh_R": 14,
        "grip_knee_L": 15,
        "grip_knee_R": 16,
        "grip_shin_L": 15,
        "grip_shin_R": 16,
        "grip_ankle_L": 17,
        "grip_ankle_R": 18,
        "grip_heel_L": 17,
        "grip_heel_R": 18,
        "grip_upperback": 2,
        "grip_backbelt": 0,
        "grip_hamstring_L": 13,
        "grip_hamstring_R": 14,
    }
    grip_sites = {nm: (bi, np.array([0.0, 0.01, 0.0], dtype=np.float64)) for nm, bi in grip_names.items()}

    return FighterRigSpecV7(
        pivots_rest_21=pivots,
        f_rest_21=f_rest,
        rel_pos_loc_21=rel_pos,
        rel_rmat_rest_21=rel_rmat,
        rel_rmat_mj_21=rel_rmat,
        r_corr_mj_to_rest_21=r_corr,
        knee_rest_deg=(11.9, 11.9),
        elbow_rest_deg=(44.3, 44.3),
        cap_from_loc_21=DEFAULT_CAP_FROM_LOC_21,
        cap_to_loc_21=DEFAULT_CAP_TO_LOC_21,
        cap_radius_21=DEFAULT_CAP_RADIUS_21,
        lm35_body_idx=lm_body,
        lm35_offset_loc=lm_off,
        grip_sites_loc=grip_sites,
    )


def test_v7_rig_constants_and_math_helpers() -> None:
    assert NUM_INTERNAL_ACTUATORS_V7 == 92
    assert NUM_INTERNAL_DOFS_PER_FIGHTER == 46
    assert len(HINGE3_JOINT_SPECS_10) == 10
    assert len(PRIMARY_HINGE_SPECS_6) == 6
    assert len(AUX_HINGE_SPECS_10) == 10
    assert len(V7_JOINT_LIMITS) == 46
    assert len(SEGMENT_MASS_KG_21) == 21
    assert len(V7_CLOSE_EXCLUDED_PAIR_NAMES) == 15
    assert len(V7_SELF_COLLISION_EXCLUDE_PAIRS) == 15
    assert len(V7_ALL_MJCF_EXCLUDE_NAMES) == 35
    assert isinstance(V7_JOINT_LIMITS["hip_L_0"], ClinicalJointSpec)
    assert V7_JOINT_LIMITS["hip_L_0"].lo_deg == -22.0
    assert V7_JOINT_LIMITS["hip_L_0"].hi_deg == 132.0
    assert V7_JOINT_LIMITS["lumbar_0"].stiffness > 0.0

    # Pure-NumPy rotation matrices & quaternion conversions across all 4 trace/diagonal branches
    for r in (
        np.eye(3),
        rot_x_np(math.pi),
        rot_y_np(math.pi),
        rot_z_np(math.pi),
        rot_z_np(0.7) @ rot_y_np(-0.4) @ rot_x_np(0.9),
    ):
        q = rotmat_to_wxyz_pure_np(r)
        assert q.shape == (4,)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-10

    r_l = build_shoulder_neutral_offset_np("L")
    r_r = build_shoulder_neutral_offset_np("R")
    assert r_l.shape == (3, 3) and r_r.shape == (3, 3)
    assert not np.allclose(r_l, r_r)

    # Branch continuity unwrapping
    ang = np.array([0.2, -0.3, 0.4], dtype=np.float64)
    np.testing.assert_allclose(unwrap_angles_np(ang, None), ang)
    wrapped = ang + 2.0 * math.pi
    np.testing.assert_allclose(unwrap_angles_np(wrapped, ang + 0.05), ang, atol=1e-10)

    # Gimbal-safe 3-axis Euler decomposition (exact early break + damped refinement steps)
    signs = (-1.0, -1.0, 1.0)
    lo = np.radians(np.array([-44.0, -54.0, -56.0]))
    hi = np.radians(np.array([160.0, 68.0, 72.0]))
    q_target = np.radians(np.array([35.0, -20.0, 18.0]))
    r_des = euler_3axis_to_rotmat_np(q_target, signs)
    q_rec = decompose_3axis_euler_safe_np(r_des, signs, lo, hi, prev_q=q_target * 0.9)
    np.testing.assert_allclose(q_rec, q_target, atol=1e-4)

    # Force damped refinement steps via high-abduction clamped range so initial error > 1e-5
    r_gimbal = rot_y_np(1.45) @ rot_x_np(0.5) @ rot_z_np(0.3)
    q_clamped = decompose_3axis_euler_safe_np(
        r_gimbal,
        (1.0, 1.0, 1.0),
        np.radians(np.array([-30.0, -30.0, -30.0])),
        np.radians(np.array([30.0, 30.0, 30.0])),
    )
    assert np.all(np.abs(q_clamped) <= math.radians(30.0) + 1e-12)


def test_build_v7_mjcf_xml_contracts() -> None:
    specs = (_make_dummy_rig_spec(), _make_dummy_rig_spec())
    xml_full = build_v7_mjcf_xml(specs)
    root = ET.fromstring(xml_full)

    # Zero isotropic ball joints, exact 92 scalar hinges, 2 freejoints
    joints = root.findall("./worldbody//joint")
    ball_joints = [j for j in joints if j.attrib.get("type") == "ball"]
    hinge_joints = [j for j in joints if j.attrib.get("type") == "hinge"]
    free_joints = root.findall("./worldbody//freejoint")
    assert len(ball_joints) == 0
    assert len(hinge_joints) == 92
    assert len(free_joints) == 2

    # Self-collision bitmasks & tatami plane
    geoms = {g.attrib["name"]: g.attrib for g in root.findall("./worldbody//geom")}
    assert geoms["tatami"]["contype"] == "4"
    assert geoms["tatami"]["conaffinity"] == "3"
    assert geoms["f0_g_pelvis"]["contype"] == "1"
    assert geoms["f0_g_pelvis"]["conaffinity"] == "7"
    assert geoms["f1_g_pelvis"]["contype"] == "2"
    assert geoms["f1_g_pelvis"]["conaffinity"] == "7"

    # Contact excludes: 2 fighters * 35 excluded pairs = 70
    excludes = root.findall("./contact/exclude")
    assert len(excludes) == 70

    # Actuators & tendons
    assert len(root.findall("./tendon/spatial")) == len(V7_CENTRAL_GRIP_CANDIDATE_PAIRS)
    assert len(root.findall("./actuator/position")) == 92
    assert len(root.findall("./actuator/general")) == len(V7_CENTRAL_GRIP_CANDIDATE_PAIRS)
    assert len(root.findall("./sensor/framepos")) == 70
    assert len(root.findall("./sensor/framequat")) == 4

    # Toggle optional sections off/partial
    xml_no_act = build_v7_mjcf_xml(specs, include_grip_tendons=False, include_internal_position_actuators=False)
    root_no_act = ET.fromstring(xml_no_act)
    assert root_no_act.find("./tendon") is None
    assert root_no_act.find("./actuator") is None

    xml_no_tendon = build_v7_mjcf_xml(specs, include_grip_tendons=False, include_internal_position_actuators=True)
    root_no_tendon = ET.fromstring(xml_no_tendon)
    assert root_no_tendon.find("./tendon") is None
    assert len(root_no_tendon.findall("./actuator/position")) == 92
    assert len(root_no_tendon.findall("./actuator/general")) == 0

    xml_only_tendon = build_v7_mjcf_xml(specs, include_grip_tendons=True, include_internal_position_actuators=False)
    root_only_tendon = ET.fromstring(xml_only_tendon)
    assert len(root_only_tendon.findall("./actuator/position")) == 0
    assert len(root_only_tendon.findall("./actuator/general")) == len(V7_CENTRAL_GRIP_CANDIDATE_PAIRS)


def test_pose_motor_prior_and_bspline_control_state() -> None:
    prior = PoseMotorPriorV7(dim=8, n_components=4, resid_std=0.2)
    with pytest.raises(RuntimeError, match="has not been fitted"):
        prior.stats_for("standing")
    with pytest.raises(ValueError, match="at least 1 sample"):
        prior.fit(np.zeros((0, 8)), [])
    with pytest.raises(ValueError, match="Expected 4 postures"):
        prior.fit(np.zeros((4, 8)), ["standing"])

    # Tiny < 3 samples fallback branch in _fit_block
    prior_tiny = PoseMotorPriorV7(dim=8, n_components=4)
    prior_tiny.fit(np.zeros((2, 8)), ["standing", "standing"])
    assert prior_tiny.stats_for("standing")["components"].shape == (1, 8)

    rng = np.random.default_rng(7)
    x_stand = rng.normal(0.1, 0.05, size=(12, 8))
    x_rare = rng.normal(-0.3, 0.02, size=(3, 8))
    x_all = np.concatenate([x_stand, x_rare], axis=0)
    postures = ["standing"] * 12 + ["turtle_all_fours_prone"] * 3
    prior.fit(x_all, postures)

    # Known frequent, known rare (< 6), and unseen fallback to global
    assert prior.stats_for("standing")["mean"].shape == (8,)
    assert prior.stats_for("turtle_all_fours_prone")["mean"].shape == (8,)
    assert prior.stats_for("unseen_posture")["mean"].shape == (8,)

    s_hi = prior.score(x_stand[:2], "standing")
    s_boost = prior.score(x_stand[:2], "standing", vis_conf=np.array([0.9, 0.05]))
    assert s_boost[0] == pytest.approx(s_hi[0])
    assert s_boost[1] > s_hi[1] * 3.0

    r_vec = prior.residual_vector(x_stand[0], "standing", weight=2.0)
    assert float(np.sum(r_vec ** 2)) == pytest.approx(4.0 * float(s_hi[0]), rel=1e-6)

    # BSplineControlState C^2 continuity across receding-horizon replanning
    ctrl = BSplineControlState(dim=3)
    assert ctrl.history.shape == (3, 3)
    ctrl_init = BSplineControlState(dim=3, init_val=np.array([0.2, -0.1, 0.4]))
    fk = np.array([[0.3, 0.0, 0.5], [0.5, 0.1, 0.4], [0.7, 0.2, 0.2]], dtype=np.float64)
    traj_a = ctrl_init.eval_horizon(fk, n_sub_per_interval=16)
    assert traj_a.shape == (48, 3)
    d2_res, d3_res = ctrl_init.smoothness_residuals(fk)
    assert d2_res.shape[0] == 4 and d3_res.shape[0] == 3

    ctrl_init.advance(fk[0])
    traj_b = ctrl_init.eval_horizon(fk[1:], n_sub_per_interval=16)
    # Last point of first interval vs first point of next interval share C^2 boundary
    np.testing.assert_allclose(traj_a[16], traj_b[0], atol=1e-12)
    step_a = traj_a[16] - traj_a[15]
    step_b = traj_b[1] - traj_b[0]
    np.testing.assert_allclose(step_a, step_b, atol=1e-2)


def test_contact_qp_admm_passive_feedforward_and_zbuffer_loss() -> None:
    # Lorentz cone projection: inside, zero region, and surface region
    lam_test = np.array([[10.0, 1.0, 1.0], [-5.0, 1.0, 1.0], [2.0, 6.0, 8.0]], dtype=np.float64)
    mu = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    proj = project_lorentz_friction_cones_vec(lam_test, mu)
    np.testing.assert_allclose(proj[0], lam_test[0])
    np.testing.assert_allclose(proj[1], np.zeros(3))
    assert math.hypot(float(proj[2, 1]), float(proj[2, 2])) <= 0.5 * float(proj[2, 0]) + 1e-8

    # All inside/zero (no surface points)
    proj_no_surf = project_lorentz_friction_cones_vec(lam_test[:2], mu[:2])
    assert proj_no_surf.shape == (2, 3)

    # ADMM Contact-QP: empty contacts + empty grips
    lam0, fg0 = solve_floating_base_contact_qp_admm(
        a_c_12=np.zeros((12, 0)),
        a_g_12=np.zeros((12, 0)),
        w_r_12=np.zeros(12),
        r_scale_12=np.ones(12),
        mu_con=np.zeros(0),
        fn_cap=np.zeros(0),
        fg_max=np.zeros(0),
    )
    assert lam0.size == 0 and fg0.size == 0

    # Active contacts hitting fn_cap + active grips
    ac = np.zeros((12, 3), dtype=np.float64)
    ac[2, 0] = 1.0
    ac[0, 1] = 1.0
    ac[1, 2] = 1.0
    ag = np.zeros((12, 2), dtype=np.float64)
    ag[0, 0] = 1.0
    ag[2, 1] = 1.0
    wr = np.array([25.0, 25.0, 500.0] + [0.0] * 9, dtype=np.float64)
    lam_s, fg_s = solve_floating_base_contact_qp_admm(
        a_c_12=ac,
        a_g_12=ag,
        w_r_12=wr,
        r_scale_12=np.ones(12),
        mu_con=np.array([0.8]),
        fn_cap=np.array([10.0]),
        fg_max=np.array([15.0, 15.0]),
    )
    assert lam_s[0] <= 10.0 + 1e-6
    assert np.all(fg_s >= 0.0) and np.all(fg_s <= 15.0 + 1e-6)

    # Contacts=0, grips>0
    lam_nog, fg_only = solve_floating_base_contact_qp_admm(
        a_c_12=np.zeros((12, 0)),
        a_g_12=ag,
        w_r_12=wr,
        r_scale_12=np.ones(12),
        mu_con=np.zeros(0),
        fn_cap=np.zeros(0),
        fg_max=np.array([12.0, 12.0]),
    )
    assert lam_nog.size == 0 and fg_only.shape == (2,)

    # compute_contact_qp_feedforward_with_passive with and without contacts
    n_dof = 16
    root_dofs = np.arange(12)
    act_dofs = np.arange(12, 16)
    m_full = np.eye(n_dof, dtype=np.float64)
    qacc_ref = np.zeros(n_dof, dtype=np.float64)
    qfrc_bias = np.ones(n_dof, dtype=np.float64) * 5.0
    qfrc_passive = np.ones(n_dof, dtype=np.float64) * 2.0
    jc_all = np.zeros((3, n_dof), dtype=np.float64)
    jc_all[0, 2] = 1.0
    jc_all[1, 0] = 1.0
    jc_all[2, 1] = 1.0
    jc_all[:, 12] = 0.5

    ctrl_c, off_c = compute_contact_qp_feedforward_with_passive(
        m_full=m_full,
        qacc_ref=qacc_ref,
        qfrc_bias=qfrc_bias,
        qfrc_passive=qfrc_passive,
        root_dofs=root_dofs,
        act_dofs=act_dofs,
        jc_all=jc_all,
        mu_con=np.array([0.8]),
        fn_cap=np.array([50.0]),
        r_scale_12=np.ones(12),
        kp_act=np.full(4, 100.0),
        kv_act=np.full(4, 10.0),
        actuator_length=np.zeros(4),
        actuator_velocity=np.zeros(4),
        ctrl_min=np.full(4, -2.0),
        ctrl_max=np.full(4, 2.0),
    )
    ctrl_nc, off_nc = compute_contact_qp_feedforward_with_passive(
        m_full=m_full,
        qacc_ref=qacc_ref,
        qfrc_bias=qfrc_bias,
        qfrc_passive=qfrc_passive,
        root_dofs=root_dofs,
        act_dofs=act_dofs,
        jc_all=None,
        mu_con=None,
        fn_cap=None,
        r_scale_12=np.ones(12),
        kp_act=np.full(4, 100.0),
        kv_act=np.full(4, 10.0),
        actuator_length=np.zeros(4),
        actuator_velocity=np.zeros(4),
        ctrl_min=np.full(4, -2.0),
        ctrl_max=np.full(4, 2.0),
    )
    assert ctrl_c.shape == (4,) and ctrl_nc.shape == (4,)
    np.testing.assert_allclose(off_nc, np.full(4, 0.03), atol=1e-6)
    assert not np.allclose(off_c[0], off_nc[0])

    # Z-buffer occlusion ordering loss: correct, inverted, and zero-seam
    za = np.full((8, 8), 3.0)
    zb = np.full((8, 8), 4.0)
    sa = np.ones((8, 8))
    sb = np.ones((8, 8))
    ma = np.zeros((8, 8), dtype=bool)
    mb = np.zeros((8, 8), dtype=bool)
    ma[:4, :] = True
    mb[4:, :] = True
    zb[4:, :] = 2.0  # Fighter B is closer on bottom half

    good_zb = compute_z_buffer_occlusion_loss_np(za, zb, sa, sb, ma, mb)
    assert good_zb["z_order_acc_pct"] == 100.0
    assert good_zb["seam_pixels"] == 64.0

    bad_zb = compute_z_buffer_occlusion_loss_np(zb, za, sa, sb, ma, mb)
    assert bad_zb["z_order_acc_pct"] == 0.0
    assert bad_zb["z_order_loss"] > good_zb["z_order_loss"]

    empty_zb = compute_z_buffer_occlusion_loss_np(za, zb, np.zeros((8, 8)), sb, ma, mb)
    assert empty_zb["z_order_loss"] == 0.0
    assert empty_zb["z_order_acc_pct"] == 100.0


def test_v7_rig_lazy_optional_imports_and_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    xml_str = build_v7_mjcf_xml((_make_dummy_rig_spec(), _make_dummy_rig_spec()))

    # 1. Missing mujoco raises typed RuntimeError
    monkeypatch.setitem(sys.modules, "mujoco", None)
    with pytest.raises(RuntimeError, match="mujoco"):
        build_v7_mujoco_model(xml_str)

    # 2. Mocked mujoco succeeds
    fake_mj = types.SimpleNamespace(
        MjModel=types.SimpleNamespace(from_xml_string=lambda xml: {"xml_len": len(xml)}),
        MjData=lambda model: {"model": model},
    )
    monkeypatch.setitem(sys.modules, "mujoco", fake_mj)
    model, data = build_v7_mujoco_model(xml_str)
    assert model["xml_len"] == len(xml_str)
    assert data["model"] is model

    # 3. Missing optional 3D stack raises RuntimeError listing missing packages
    for mod_nm in ("torch", "mujoco", "roma", "anny"):
        monkeypatch.setitem(sys.modules, mod_nm, None)
    with pytest.raises(RuntimeError, match="Optional 3D reconstruction dependencies missing"):
        run_v7_3d_reconstruction("clip1_match1")

    # 4. Mocked 3D stack validates dry_run and input error branches
    for mod_nm in ("torch", "mujoco", "roma", "anny"):
        monkeypatch.setitem(sys.modules, mod_nm, types.ModuleType(mod_nm))
    out1 = run_v7_3d_reconstruction("clip1_match1", dry_run=True)
    assert out1 == {"status": "ok", "clip_id": "clip1_match1", "dry_run": True}
    with pytest.raises(ValueError, match="stage1_v7_path and stage1_v4_path are required"):
        run_v7_3d_reconstruction("clip2_match2")
    with pytest.raises(FileNotFoundError, match="Missing input Stage 1 cache"):
        run_v7_3d_reconstruction(
            "clip2_match2",
            stage1_v7_path="/nonexistent/v7.npz",
            stage1_v4_path="/nonexistent/v4.npz",
        )


def test_cli_media_reconstruct_3d_all_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Validation errors
    assert cli_mod.main(["media", "reconstruct-3d"]) == 1
    assert "provide at least one" in capsys.readouterr().err

    assert cli_mod.main(["media", "reconstruct-3d", "--solve", "--output-npz", str(tmp_path / "o.npz")]) == 1
    assert "--output-npz requires --rays-npz" in capsys.readouterr().err

    assert (
        cli_mod.main(
            ["media", "reconstruct-3d", "--rays-npz", str(tmp_path / "missing.npz"), "--calib-json", str(tmp_path / "no_cal.json")]
        )
        == 1
    )
    assert "does not exist" in capsys.readouterr().err

    assert cli_mod.main(["media", "reconstruct-3d", "--rays-npz", str(tmp_path / "missing.npz")]) == 1
    assert "input rays file" in capsys.readouterr().err

    bad_rays = tmp_path / "bad_rays.npz"
    np.savez(bad_rays, foo=np.zeros(2))
    assert cli_mod.main(["media", "reconstruct-3d", "--rays-npz", str(bad_rays)]) == 1
    assert "must contain 'uv_anat35' and 'conf_anat35'" in capsys.readouterr().err

    assert cli_mod.main(["media", "reconstruct-3d", "--eval-solved-npz", str(tmp_path / "no_solved.npz")]) == 1
    assert "solved trajectory file" in capsys.readouterr().err

    # Corrupt JSON and non-dict JSON for calib_json
    corrupt_cal = tmp_path / "corrupt_cal.json"
    corrupt_cal.write_text("{not valid json", encoding="utf-8")
    assert (
        cli_mod.main(
            ["media", "reconstruct-3d", "--eval-solved-npz", str(tmp_path / "no_solved.npz"), "--calib-json", str(corrupt_cal)]
        )
        == 1
    )
    assert "failed to read calibration JSON" in capsys.readouterr().err

    list_cal = tmp_path / "list_cal.json"
    list_cal.write_text("[1, 2, 3]", encoding="utf-8")
    assert (
        cli_mod.main(
            ["media", "reconstruct-3d", "--eval-solved-npz", str(tmp_path / "no_solved.npz"), "--calib-json", str(list_cal)]
        )
        == 1
    )
    assert "calibration JSON must be an object" in capsys.readouterr().err

    # Corrupt zip, T=0 rays, empty solved, and T=0 solved archives all exit 1 with stderr
    corrupt_npz = tmp_path / "corrupt.npz"
    corrupt_npz.write_bytes(b"not a zip archive")
    assert cli_mod.main(["media", "reconstruct-3d", "--rays-npz", str(corrupt_npz)]) == 1
    assert "failed to process rays .npz" in capsys.readouterr().err
    assert cli_mod.main(["media", "reconstruct-3d", "--eval-solved-npz", str(corrupt_npz)]) == 1
    assert "failed to evaluate trajectory" in capsys.readouterr().err

    zero_rays = tmp_path / "zero_rays.npz"
    np.savez(zero_rays, uv_anat35=np.zeros((0, 2, 35, 2)), conf_anat35=np.zeros((0, 2, 35)))
    assert cli_mod.main(["media", "reconstruct-3d", "--rays-npz", str(zero_rays)]) == 1
    assert "failed to process rays .npz" in capsys.readouterr().err

    assert cli_mod.main(["media", "reconstruct-3d", "--eval-solved-npz", str(bad_rays)]) == 1
    assert "failed to evaluate trajectory" in capsys.readouterr().err

    zero_solved = tmp_path / "zero_solved.npz"
    np.savez(zero_solved, v7_body_xpos_21=np.zeros((0, 2, 21, 3)))
    assert cli_mod.main(["media", "reconstruct-3d", "--eval-solved-npz", str(zero_solved)]) == 1
    assert "failed to evaluate trajectory" in capsys.readouterr().err

    # 2. Gating with rays_npz, output_npz, and summary_json preserving extra keys
    uv, conf = _make_clean_uv_conf(n_t=16, n_f=2)
    uv[6, 0, 0] += np.array([90.0, -70.0], dtype=np.float32)
    rays_in = tmp_path / "stage1_v6_rays.npz"
    rays_out = tmp_path / "nested/stage1_v7_rays.npz"
    sum_json = tmp_path / "summary.json"
    np.savez(
        rays_in,
        uv_anat35=uv,
        conf_anat35=conf,
        athlete_boxes_30=np.zeros((16, 2, 4), dtype=np.float32),
        t_30fps=np.linspace(0.0, 0.5, 16, dtype=np.float32),
    )
    rc = cli_mod.main(
        [
            "media",
            "reconstruct-3d",
            "--rays-npz",
            str(rays_in),
            "--output-npz",
            str(rays_out),
            "--summary-json",
            str(sum_json),
        ]
    )
    assert rc == 0
    assert rays_out.is_file() and sum_json.is_file()
    summary_data = json.loads(sum_json.read_text(encoding="utf-8"))
    assert summary_data["gating"]["post_gate_high_conf_jumps_gt25px"]["core"] == 0
    with np.load(rays_out, allow_pickle=False) as z:
        assert {
            "uv_anat35",
            "conf_anat35",
            "uv_anat35_v6_raw",
            "conf_anat35_v6_raw",
            "swap_gated_mask",
            "outlier_gated_mask",
            "t_30fps",
        }.issubset(set(z.files))

    # Gating without output_npz prints JSON to stdout
    capsys.readouterr()
    assert cli_mod.main(["media", "reconstruct-3d", "--rays-npz", str(rays_in)]) == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert "gating" in stdout_payload and "output_npz" not in stdout_payload

    # 3. Evaluation with eval_solved_npz, calib_json, and clip_id (with and without embedded clip_id)
    traj = _build_clean_trajectory(n_t=16)
    # Place clavicle_L on clavicle_R to confirm CLI applies V7_SELF_COLLISION_EXCLUDE_PAIRS for v7 archives
    traj["body_xpos_21"][:, 0, 5] = traj["body_xpos_21"][:, 0, 6]
    cal_path = tmp_path / "calib.json"
    cal_path.write_text(json.dumps(traj["calib_v3"]), encoding="utf-8")

    solved_with_id = tmp_path / "solved_with_id.npz"
    np.savez(
        solved_with_id,
        clip_id="clip1_match1",
        v7_body_xpos_21=traj["body_xpos_21"],
        v7_body_xmat_21=traj["body_xmat_21"],
        v7_joints19_world=traj["joints19_world"],
        v7_landmarks35_world=traj["landmarks35_world"],
        uv_anat35=traj["uv_anat35"],
        conf_anat35=traj["conf_anat35"],
        masks_ab_256=traj["masks_ab_256"],
        orig_crop_boxes_30=traj["orig_crop_boxes_30"],
        v7_chest_normals_world=traj["chest_normals_world"],
        v7_postures_ab_json=json.dumps(traj["postures_ab"]),
        v7_tatami_normal_force_30=traj["tatami_normal_force_30"],
    )
    capsys.readouterr()
    assert (
        cli_mod.main(
            [
                "media",
                "reconstruct-3d",
                "--eval-solved-npz",
                str(solved_with_id),
                "--calib-json",
                str(cal_path),
            ]
        )
        == 0
    )
    eval_out = json.loads(capsys.readouterr().out)
    assert "clip1_match1" in eval_out["evaluation"]["per_clip"]
    assert eval_out["evaluation"]["aggregate"]["all_gates_pass"] is True

    # Fallback to explicit clip_id and stem when clip_id is absent in .npz
    solved_no_id = tmp_path / "custom_stem_clip.npz"
    np.savez(solved_no_id, v7_body_xpos_21=traj["body_xpos_21"], v7_body_xmat_21=traj["body_xmat_21"])
    capsys.readouterr()
    assert (
        cli_mod.main(
            [
                "media",
                "reconstruct-3d",
                "--eval-solved-npz",
                str(solved_no_id),
                "--clip-id",
                "explicit_clip",
            ]
        )
        == 0
    )
    assert "explicit_clip" in json.loads(capsys.readouterr().out)["evaluation"]["per_clip"]

    capsys.readouterr()
    assert cli_mod.main(["media", "reconstruct-3d", "--eval-solved-npz", str(solved_no_id)]) == 0
    assert "custom_stem_clip" in json.loads(capsys.readouterr().out)["evaluation"]["per_clip"]

    # 4. Solve failure (RuntimeError -> exit 1) and success (monkeypatched)
    def _fail_solve(clip_id: str) -> dict[str, Any]:
        raise RuntimeError(f"missing extras for {clip_id}")

    monkeypatch.setattr(r3d_rig, "run_v7_3d_reconstruction", _fail_solve)
    capsys.readouterr()
    assert cli_mod.main(["media", "reconstruct-3d", "--solve", "--clip-id", "c1"]) == 1
    assert "missing extras for c1" in capsys.readouterr().err

    monkeypatch.setattr(
        r3d_rig,
        "run_v7_3d_reconstruction",
        lambda clip_id: {"status": "solved", "clip_id": clip_id},
    )
    capsys.readouterr()
    assert cli_mod.main(["media", "reconstruct-3d", "--solve", "--clip-id", "c2"]) == 0
    assert json.loads(capsys.readouterr().out)["solve"] == {"status": "solved", "clip_id": "c2"}


def _make_fake_anny_geometry(
    straight_knee: bool = False,
    knee_y_override: float | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 163 Anny bone labels, rest poses, J19, and 13,718 template vertices."""
    # Indices with useful_list == 1: 0..6 (7), 21..26 (6), 41..44 (4), 47..104 (58) -> total 75
    bone_labels = [f"unused_{i}" for i in range(163)]
    needed_useful = [
        (0, "root"),
        (1, "spine05"),
        (2, "spine04"),
        (3, "spine03"),
        (4, "spine02"),
        (5, "spine01"),
        (6, "neck01"),
        (21, "neck02"),
        (22, "neck03"),
        (23, "head"),
        (24, "jaw"),
        (25, "clavicle.L"),
        (26, "clavicle.R"),
        (41, "shoulder01.L"),
        (42, "shoulder01.R"),
        (43, "upperarm01.L"),
        (44, "upperarm01.R"),
        (47, "upperarm02.L"),
        (48, "upperarm02.R"),
        (49, "lowerarm01.L"),
        (50, "lowerarm01.R"),
        (51, "lowerarm02.L"),
        (52, "lowerarm02.R"),
        (53, "wrist.L"),
        (54, "wrist.R"),
        (55, "upperleg01.L"),
        (56, "upperleg01.R"),
        (57, "upperleg02.L"),
        (58, "upperleg02.R"),
        (59, "lowerleg01.L"),
        (60, "lowerleg01.R"),
        (61, "lowerleg02.L"),
        (62, "lowerleg02.R"),
        (63, "foot.L"),
        (64, "foot.R"),
        (65, "finger1-1.L"),
        (66, "finger1-2.L"),
        (67, "finger5-1.L"),
        (68, "finger5-2.L"),
        (69, "finger1-1.R"),
        (70, "finger1-2.R"),
        (71, "finger5-1.R"),
        (72, "finger5-2.R"),
        (73, "metacarpal1.L"),
        (74, "metacarpal1.R"),
    ]
    for idx, nm in needed_useful:
        bone_labels[idx] = nm

    # Put the 10 toe{1..5}-1.{L,R} bones in the 0-mask slots (7..20) so active_bone_indices_85 has 85 bones
    toe_slots = [
        (7, "toe1-1.L"),
        (8, "toe2-1.L"),
        (9, "toe3-1.L"),
        (10, "toe4-1.L"),
        (11, "toe5-1.L"),
        (12, "toe1-1.R"),
        (13, "toe2-1.R"),
        (14, "toe3-1.R"),
        (15, "toe4-1.R"),
        (16, "toe5-1.R"),
    ]
    for idx, nm in toe_slots:
        bone_labels[idx] = nm

    b_idx = {nm: i for i, nm in enumerate(bone_labels)}
    rp = np.zeros((163, 3), dtype=np.float64)
    knee_y = knee_y_override if knee_y_override is not None else (0.0 if straight_knee else -0.055)
    coords: dict[str, list[float]] = {
        "root": [0.0, 0.0, 0.0],
        "spine05": [0.0, 0.0, 0.09],
        "spine03": [0.0, 0.0, 0.27],
        "neck01": [0.0, 0.0, 0.50],
        "head": [0.0, 0.0, 0.62],
        "clavicle.L": [0.05, 0.0, 0.45],
        "clavicle.R": [-0.05, 0.0, 0.45],
        "upperarm01.L": [0.22, 0.0, 0.44],
        "upperarm01.R": [-0.22, 0.0, 0.44],
        "lowerarm01.L": [0.42, 0.0, 0.24],
        "lowerarm01.R": [-0.42, 0.0, 0.24],
        "wrist.L": [0.54, -0.14, 0.08],
        "wrist.R": [-0.54, -0.14, 0.08],
        "finger1-1.L": [0.56, -0.16, 0.05],
        "finger1-2.L": [0.57, -0.17, 0.04],
        "finger5-1.L": [0.56, -0.14, 0.04],
        "finger5-2.L": [0.57, -0.15, 0.03],
        "finger1-1.R": [-0.56, -0.16, 0.05],
        "finger1-2.R": [-0.57, -0.17, 0.04],
        "finger5-1.R": [-0.56, -0.14, 0.04],
        "finger5-2.R": [-0.57, -0.15, 0.03],
        "upperleg01.L": [0.11, 0.0, -0.04],
        "upperleg01.R": [-0.11, 0.0, -0.04],
        "lowerleg01.L": [0.12, knee_y, -0.43],
        "lowerleg01.R": [-0.12, knee_y, -0.43],
        "foot.L": [0.13, 0.0, -0.82],
        "foot.R": [-0.13, 0.0, -0.82],
        "toe1-1.L": [0.10, -0.10, -0.86],
        "toe5-1.L": [0.16, -0.09, -0.86],
        "toe1-1.R": [-0.10, -0.10, -0.86],
        "toe5-1.R": [-0.16, -0.09, -0.86],
    }
    for nm, pt in coords.items():
        rp[b_idx[nm]] = pt

    j19 = np.zeros((19, 3), dtype=np.float64)
    j19[0] = [0.0, -0.10, 0.65]
    j19[1] = [0.03, -0.09, 0.68]
    j19[2] = [-0.03, -0.09, 0.68]
    j19[3] = [0.07, 0.0, 0.66]
    j19[4] = [-0.07, 0.0, 0.66]
    j19[5] = [0.22, 0.0, 0.44]
    j19[6] = [-0.22, 0.0, 0.44]
    j19[11] = [0.11, 0.0, -0.04]
    j19[12] = [-0.11, 0.0, -0.04]
    j19[13] = [0.12, knee_y, -0.43]
    j19[14] = [-0.12, knee_y, -0.43]
    j19[15] = [0.13, 0.0, -0.82]
    j19[16] = [-0.13, 0.0, -0.82]
    j19[17] = [0.13, -0.10, -0.86]
    j19[18] = [-0.13, -0.10, -0.86]

    # Build 13,718 vertices covering torso, head, chin, acromion, and foot bands cleanly
    rng = np.random.default_rng(123)
    verts = np.zeros((13718, 3), dtype=np.float64)
    # Torso bands (-0.09..0.45)
    verts[:3000, 0] = rng.uniform(-0.14, 0.14, size=3000)
    verts[:3000, 1] = rng.uniform(-0.08, 0.08, size=3000)
    verts[:3000, 2] = rng.uniform(-0.08, 0.44, size=3000)
    # Head band (>= 0.56) & chin
    verts[3000:4500, 0] = rng.uniform(-0.08, 0.08, size=1500)
    verts[3000:4500, 1] = rng.uniform(-0.09, 0.09, size=1500)
    verts[3000:4500, 2] = rng.uniform(0.57, 0.72, size=1500)
    verts[4500] = [0.0, -0.18, 0.57]
    # Acromion L
    verts[4501] = [0.18, 0.0, 0.50]
    # Foot bands (< -0.73) for L and R
    verts[4502:5500, 0] = rng.uniform(0.08, 0.18, size=998)
    verts[4502:5500, 1] = rng.uniform(-0.14, 0.06, size=998)
    verts[4502:5500, 2] = rng.uniform(-0.88, -0.75, size=998)
    verts[5500:6500, 0] = rng.uniform(-0.18, -0.08, size=1000)
    verts[5500:6500, 1] = rng.uniform(-0.14, 0.06, size=1000)
    verts[5500:6500, 2] = rng.uniform(-0.88, -0.75, size=1000)
    # Remaining body vertices
    verts[6500:, 0] = rng.uniform(-0.20, 0.20, size=13718 - 6500)
    verts[6500:, 1] = rng.uniform(-0.08, 0.08, size=13718 - 6500)
    verts[6500:, 2] = rng.uniform(-0.70, 0.55, size=13718 - 6500)

    faces = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
    return bone_labels, rp, j19, verts, faces


def _build_fake_ml_modules() -> tuple[Any, Any, Any, Any]:
    """Build lightweight NumPy-backed stubs for torch, mujoco (+rollout), roma, and anny."""

    class _FakeTensor:
        def __init__(self, data: Any, requires_grad: bool = False) -> None:
            self.data = np.asarray(data)
            self.requires_grad = requires_grad
            self.grad: _FakeTensor | None = None

        @property
        def shape(self) -> tuple[int, ...]:
            return self.data.shape

        @property
        def ndim(self) -> int:
            return self.data.ndim

        @property
        def dtype(self) -> Any:
            return self.data.dtype

        @property
        def device(self) -> str:
            return "cpu"

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return self.data.astype(dtype) if dtype is not None else self.data

        def __float__(self) -> float:
            return float(self.data)

        def __int__(self) -> int:
            return int(self.data)

        def __len__(self) -> int:
            return len(self.data)

        def __getitem__(self, item: Any) -> _FakeTensor:
            if isinstance(item, _FakeTensor):
                item = item.data
            if isinstance(item, tuple):
                parts: list[Any] = []
                for x in item:
                    parts.append(x.data if isinstance(x, _FakeTensor) else x)
                if any(x is Ellipsis for x in parts):
                    e_pos = next(i for i, x in enumerate(parts) if x is Ellipsis)
                    n_idx = sum(1 for x in parts if x is not None and x is not Ellipsis)
                    n_fill = max(0, self.data.ndim - n_idx)
                    parts = parts[:e_pos] + [slice(None)] * n_fill + parts[e_pos + 1 :]
                has_seq = any(isinstance(x, (list, np.ndarray, tuple)) for x in parts)
                has_int = any(
                    isinstance(x, (int, np.integer)) and not isinstance(x, bool)
                    for x in parts
                )
                if has_seq and has_int:
                    new_parts: list[Any] = []
                    squeeze_axes: list[int] = []
                    ax = 0
                    for x in parts:
                        if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
                            xi = int(x)
                            new_parts.append(slice(xi, None) if xi == -1 else slice(xi, xi + 1))
                            squeeze_axes.append(ax)
                            ax += 1
                        elif isinstance(x, (list, tuple, np.ndarray)):
                            arr_x = np.asarray(x)
                            new_parts.append(arr_x)
                            ax += max(1, arr_x.ndim)
                        else:
                            new_parts.append(x)
                            ax += 1
                    res = self.data[tuple(new_parts)]
                    return _FakeTensor(np.squeeze(res, axis=tuple(squeeze_axes)))
                item = tuple(parts)
            return _FakeTensor(self.data[item])

        def __setitem__(self, key: Any, val: Any) -> None:
            if isinstance(key, _FakeTensor):
                key = key.data
            elif isinstance(key, tuple):
                key = tuple(x.data if isinstance(x, _FakeTensor) else x for x in key)
            self.data[key] = _np(val)

        def __add__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data + _np(other))

        def __radd__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(_np(other) + self.data)

        def __sub__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data - _np(other))

        def __rsub__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(_np(other) - self.data)

        def __mul__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data * _np(other))

        def __rmul__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(_np(other) * self.data)

        def __truediv__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data / _np(other))

        def __rtruediv__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(_np(other) / self.data)

        def __pow__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data ** _np(other))

        def __neg__(self) -> _FakeTensor:
            return _FakeTensor(-self.data)

        def __matmul__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data @ _np(other))

        def __gt__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data > _np(other))

        def __ge__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data >= _np(other))

        def __lt__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data < _np(other))

        def __le__(self, other: Any) -> _FakeTensor:
            return _FakeTensor(self.data <= _np(other))

        def view(self, *shape: int) -> _FakeTensor:
            sh = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
            return _FakeTensor(self.data.reshape(sh))

        def reshape(self, *shape: int) -> _FakeTensor:
            sh = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
            return _FakeTensor(self.data.reshape(sh))

        def expand(self, *shape: int) -> _FakeTensor:
            sh = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
            return _FakeTensor(np.broadcast_to(self.data, sh).copy())

        def repeat(self, *reps: int) -> _FakeTensor:
            return _FakeTensor(np.tile(self.data, reps))

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self.data, axis=dim))

        def squeeze(self, dim: int | None = None) -> _FakeTensor:
            return _FakeTensor(np.squeeze(self.data, axis=dim) if dim is not None else np.squeeze(self.data))

        def transpose(self, d0: int, d1: int) -> _FakeTensor:
            return _FakeTensor(np.swapaxes(self.data, d0, d1))

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self.data.copy(), requires_grad=self.requires_grad)

        def detach(self) -> _FakeTensor:
            return _FakeTensor(self.data.copy())

        def cpu(self) -> _FakeTensor:
            return self

        def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
            dt = kwargs.get("dtype")
            if dt is not None:
                return _FakeTensor(self.data.astype(dt), requires_grad=self.requires_grad)
            return self

        def numpy(self) -> np.ndarray:
            return self.data

        def sum(self, dim: Any = None, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(np.sum(self.data, axis=dim, keepdims=keepdim))

        def mean(self, dim: Any = None, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(np.mean(self.data, axis=dim, keepdims=keepdim))

        def amin(self, dim: Any = None, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(np.min(self.data, axis=dim, keepdims=keepdim))

        def amax(self, dim: Any = None, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(np.max(self.data, axis=dim, keepdims=keepdim))

        def backward(self) -> None:
            return None

    def _np(x: Any) -> np.ndarray:
        return x.data if isinstance(x, _FakeTensor) else np.asarray(x)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: object) -> None:
            return None

    class _FakeParameter(_FakeTensor):
        def __init__(self, data: Any) -> None:
            super().__init__(_np(data).copy(), requires_grad=True)

    class _FakeAdam:
        def __init__(self, param_groups: list[dict[str, Any]]) -> None:
            self.param_groups = param_groups

        def zero_grad(self) -> None:
            return None

        def step(self) -> None:
            for pg in self.param_groups:
                lr = float(pg.get("lr", 0.01))
                for p in pg["params"]:
                    p.data = p.data - lr * 1e-4

    class _FakeScheduler:
        def __init__(self, opt: Any, T_max: int, eta_min: float = 0.0) -> None:
            self.opt = opt

        def step(self) -> None:
            return None

    def _fake_topk(x: Any, k: int, dim: int = -1, largest: bool = True) -> tuple[_FakeTensor, _FakeTensor]:
        arr = _np(x)
        idx = np.argsort(arr, axis=dim)
        if largest:
            idx = np.flip(idx, axis=dim)
        sl = [slice(None)] * arr.ndim
        sl[dim] = slice(0, k)
        idx_k = idx[tuple(sl)]
        vals = np.take_along_axis(arr, idx_k, axis=dim)
        return _FakeTensor(vals), _FakeTensor(idx_k)

    def _fake_softmax(x: Any, dim: int = -1) -> _FakeTensor:
        arr = _np(x).astype(np.float64)
        mx = np.max(arr, axis=dim, keepdims=True)
        e = np.exp(arr - mx)
        return _FakeTensor((e / np.maximum(1e-12, np.sum(e, axis=dim, keepdims=True))).astype(np.float32))

    def _fake_huber(inp: Any, tgt: Any, reduction: str = "none", delta: float = 1.0) -> _FakeTensor:
        d = np.abs(_np(inp) - _np(tgt))
        out = np.where(d <= delta, 0.5 * (d ** 2), delta * (d - 0.5 * delta))
        if reduction == "mean":
            out = np.mean(out)
        return _FakeTensor(out)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.long = np.int64  # type: ignore[attr-defined]
    fake_torch.device = lambda d="cpu": str(d)  # type: ignore[attr-defined]
    fake_torch.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
    fake_torch.tensor = lambda v, dtype=None, device=None: _FakeTensor(np.asarray(v, dtype=dtype or np.float32))  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda a: _FakeTensor(np.asarray(a))  # type: ignore[attr-defined]
    fake_torch.zeros = lambda shape, dtype=np.float32, device=None: _FakeTensor(np.zeros(shape, dtype=dtype))  # type: ignore[attr-defined]
    fake_torch.zeros_like = lambda x: _FakeTensor(np.zeros_like(_np(x)))  # type: ignore[attr-defined]
    fake_torch.ones_like = lambda x: _FakeTensor(np.ones_like(_np(x)))  # type: ignore[attr-defined]
    fake_torch.eye = lambda n, dtype=np.float32, device=None: _FakeTensor(np.eye(n, dtype=dtype))  # type: ignore[attr-defined]
    fake_torch.cat = lambda ts, dim=0: _FakeTensor(np.concatenate([_np(t) for t in ts], axis=dim))  # type: ignore[attr-defined]
    fake_torch.stack = lambda ts, dim=0: _FakeTensor(np.stack([_np(t) for t in ts], axis=dim))  # type: ignore[attr-defined]
    fake_torch.einsum = lambda eq, *ops: _FakeTensor(np.einsum(eq, *[_np(o) for o in ops]))  # type: ignore[attr-defined]
    fake_torch.matmul = lambda a, b: _FakeTensor(np.matmul(_np(a), _np(b)))  # type: ignore[attr-defined]
    fake_torch.clamp = lambda x, min=None, max=None: _FakeTensor(np.clip(_np(x), min, max))  # type: ignore[attr-defined]
    fake_torch.sqrt = lambda x: _FakeTensor(np.sqrt(_np(x)))  # type: ignore[attr-defined]
    fake_torch.abs = lambda x: _FakeTensor(np.abs(_np(x)))  # type: ignore[attr-defined]
    fake_torch.sum = lambda x, dim=None, keepdim=False: _FakeTensor(np.sum(_np(x), axis=dim, keepdims=keepdim))  # type: ignore[attr-defined]
    fake_torch.mean = lambda x, dim=None, keepdim=False: _FakeTensor(np.mean(_np(x), axis=dim, keepdims=keepdim))  # type: ignore[attr-defined]
    fake_torch.cos = lambda x: _FakeTensor(np.cos(_np(x)))  # type: ignore[attr-defined]
    fake_torch.sin = lambda x: _FakeTensor(np.sin(_np(x)))  # type: ignore[attr-defined]
    fake_torch.atan2 = lambda y, x: _FakeTensor(np.arctan2(_np(y), _np(x)))  # type: ignore[attr-defined]
    fake_torch.exp = lambda x: _FakeTensor(np.exp(_np(x)))  # type: ignore[attr-defined]
    fake_torch.log = lambda x: _FakeTensor(np.log(_np(x)))  # type: ignore[attr-defined]
    fake_torch.sigmoid = lambda x: _FakeTensor(1.0 / (1.0 + np.exp(-np.clip(_np(x), -40.0, 40.0))))  # type: ignore[attr-defined]
    fake_torch.tanh = lambda x: _FakeTensor(np.tanh(_np(x)))  # type: ignore[attr-defined]
    fake_torch.minimum = lambda a, b: _FakeTensor(np.minimum(_np(a), _np(b)))  # type: ignore[attr-defined]
    fake_torch.maximum = lambda a, b: _FakeTensor(np.maximum(_np(a), _np(b)))  # type: ignore[attr-defined]
    fake_torch.where = lambda c, a, b: _FakeTensor(np.where(_np(c), _np(a), _np(b)))  # type: ignore[attr-defined]
    fake_torch.topk = _fake_topk  # type: ignore[attr-defined]
    fake_torch.softmax = _fake_softmax  # type: ignore[attr-defined]
    fake_torch.linspace = lambda a, b, n, device=None, dtype=np.float32: _FakeTensor(np.linspace(a, b, n, dtype=dtype))  # type: ignore[attr-defined]
    fake_torch.arange = lambda n, device=None, dtype=np.float32: _FakeTensor(np.arange(n, dtype=dtype))  # type: ignore[attr-defined]
    fake_torch.meshgrid = lambda *ts, indexing="ij": tuple(_FakeTensor(a) for a in np.meshgrid(*[_np(t) for t in ts], indexing=indexing))  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))  # type: ignore[attr-defined]
    fake_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        Parameter=_FakeParameter,
        functional=types.SimpleNamespace(
            huber_loss=_fake_huber,
            softplus=lambda x: _FakeTensor(np.log1p(np.exp(np.clip(_np(x), -40.0, 40.0)))),
            relu=lambda x: _FakeTensor(np.maximum(0.0, _np(x))),
        ),
        utils=types.SimpleNamespace(clip_grad_norm_=lambda *_a, **_kw: None),
    )
    fake_torch.optim = types.SimpleNamespace(  # type: ignore[attr-defined]
        Adam=_FakeAdam,
        lr_scheduler=types.SimpleNamespace(CosineAnnealingLR=_FakeScheduler),
    )

    def _rotvec_to_rotmat(rv: Any) -> _FakeTensor:
        v = _np(rv).astype(np.float64)
        ang = np.linalg.norm(v, axis=-1, keepdims=True)
        k = np.where(ang > 1e-8, v / np.maximum(ang, 1e-8), 0.0)
        kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
        z = np.zeros_like(kx)
        skew = np.stack(
            [
                np.stack([z, -kz, ky], axis=-1),
                np.stack([kz, z, -kx], axis=-1),
                np.stack([-ky, kx, z], axis=-1),
            ],
            axis=-2,
        )
        eye = np.broadcast_to(np.eye(3), (*v.shape[:-1], 3, 3))
        sa = np.sin(ang)[..., None]
        ca = (1.0 - np.cos(ang))[..., None]
        return _FakeTensor((eye + sa * skew + ca * (skew @ skew)).astype(np.float32))

    def _special_gramschmidt(r6: Any) -> _FakeTensor:
        m = _np(r6).astype(np.float64)
        c0 = m[..., :, 0]
        c0 = c0 / np.maximum(1e-8, np.linalg.norm(c0, axis=-1, keepdims=True))
        c1 = m[..., :, 1] - np.sum(c0 * m[..., :, 1], axis=-1, keepdims=True) * c0
        c1 = c1 / np.maximum(1e-8, np.linalg.norm(c1, axis=-1, keepdims=True))
        c2 = np.cross(c0, c1)
        return _FakeTensor(np.stack([c0, c1, c2], axis=-1).astype(np.float32))

    def _rotmat_slerp(r0: Any, r1: Any, t: Any) -> _FakeTensor:
        w = float(_np(t))
        m = (1.0 - w) * _np(r0).astype(np.float64) + w * _np(r1).astype(np.float64)
        u, _, vt = np.linalg.svd(m)
        return _FakeTensor((u @ vt).astype(np.float32))

    fake_roma = types.ModuleType("roma")
    fake_roma.rotvec_to_rotmat = _rotvec_to_rotmat  # type: ignore[attr-defined]
    fake_roma.euler_to_rotmat = lambda _seq, angs, degrees=True: _FakeTensor(  # type: ignore[attr-defined]
        rot_x_np(math.radians(float(angs[0])) if degrees else float(angs[0])).astype(np.float32)[None]
    )
    fake_roma.special_gramschmidt = _special_gramschmidt  # type: ignore[attr-defined]
    fake_roma.rotmat_slerp = _rotmat_slerp  # type: ignore[attr-defined]

    bone_labels, rp_np, j19_np, verts_np, faces_np = _make_fake_anny_geometry()
    rest_poses = np.broadcast_to(np.eye(4, dtype=np.float32), (163, 4, 4)).copy()
    rest_poses[:, :3, 3] = rp_np.astype(np.float32)

    class _FakeAnnyModel:
        def __init__(self) -> None:
            self.faces = _FakeTensor(faces_np)
            self.bone_labels = bone_labels
            self.phenotype_labels = list(PHENOTYPE_ACTIVE_KEYS)
            self.template_vertices = _FakeTensor(verts_np.astype(np.float32))

        def to(self, **_kw: Any) -> _FakeAnnyModel:
            return self

        def __call__(self, pose_parameters: Any, phenotype_kwargs: dict[str, Any]) -> dict[str, Any]:
            _ = phenotype_kwargs
            b_sz = pose_parameters.shape[0]
            rp_b = np.broadcast_to(rest_poses[None], (b_sz, 163, 4, 4)).copy()
            bp_b = rp_b.copy()
            bp_b[:, :, :3, :3] = _np(pose_parameters)[:, :, :3, :3]
            return {
                "vertices": _FakeTensor(np.broadcast_to(verts_np[None].astype(np.float32), (b_sz, 13718, 3)).copy()),
                "bone_poses": _FakeTensor(bp_b),
                "rest_bone_poses": _FakeTensor(rp_b),
            }

        def get_pose_parameterization(self, pose_dict: dict[str, Any], _mode: str) -> _FakeTensor:
            bp = _np(pose_dict["bone_poses"])
            b_sz = bp.shape[0]
            return _FakeTensor(np.broadcast_to(np.eye(4, dtype=np.float32)[None, None], (b_sz, 163, 4, 4)).copy())

    class _FakeCocoRegressor:
        def to(self, **_kw: Any) -> _FakeCocoRegressor:
            return self

        def __call__(self, kw: dict[str, Any]) -> _FakeTensor:
            b_sz = kw["vertices"].shape[0]
            c21 = np.zeros((b_sz, 21, 3), dtype=np.float32)
            c21[:, :17] = j19_np[:17].astype(np.float32)[None]
            c21[:, 17:19] = j19_np[17].astype(np.float32)[None]
            c21[:, 19:21] = j19_np[18].astype(np.float32)[None]
            return _FakeTensor(c21)

    fake_anny = types.ModuleType("anny")
    fake_anny.create_fullbody_model = lambda **_kw: _FakeAnnyModel()  # type: ignore[attr-defined]
    fake_anny.KeypointsRegressor = types.SimpleNamespace(coco=lambda _bm: _FakeCocoRegressor())  # type: ignore[attr-defined]

    def _axis_rot(ax: np.ndarray, ang: float) -> np.ndarray:
        n = float(np.linalg.norm(ax))
        u = ax / max(1e-12, n)
        c, s = math.cos(ang), math.sin(ang)
        ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
        k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
        return np.eye(3) + s * k + (1.0 - c) * (k @ k)

    class _FakeMjModel:
        def __init__(self, xml_string: str) -> None:
            root = ET.fromstring(xml_string)
            self.body_names: list[str] = ["world"]
            self.body_parent: list[int] = [-1]
            self.body_pos: list[np.ndarray] = [np.zeros(3)]
            self.body_quat: list[np.ndarray] = [np.array([1.0, 0.0, 0.0, 0.0])]
            self.body_joints: list[list[int]] = [[]]

            self.jnt_names: list[str] = []
            self.jnt_type_list: list[int] = []
            self.jnt_limited_list: list[bool] = []
            self.jnt_range_list: list[tuple[float, float]] = []
            self.jnt_axis_list: list[np.ndarray] = []
            self.jnt_qposadr_list: list[int] = []
            self.jnt_dofadr_list: list[int] = []

            self.geom_names: list[str] = []
            self.geom_bodyid_list: list[int] = []
            self.site_names: list[str] = []
            self.site_bodyid_list: list[int] = []
            self.site_pos_list: list[np.ndarray] = []

            q_adr, d_adr = 0, 0

            def _walk(elem: ET.Element, par_bid: int) -> None:
                nonlocal q_adr, d_adr
                for ch in elem:
                    if ch.tag == "geom":
                        self.geom_names.append(ch.attrib["name"])
                        self.geom_bodyid_list.append(par_bid)
                    elif ch.tag == "site":
                        self.site_names.append(ch.attrib["name"])
                        self.site_bodyid_list.append(par_bid)
                        self.site_pos_list.append(np.fromstring(ch.attrib["pos"], sep=" "))
                    elif ch.tag == "body":
                        bid = len(self.body_names)
                        self.body_names.append(ch.attrib["name"])
                        self.body_parent.append(par_bid)
                        self.body_pos.append(np.fromstring(ch.attrib["pos"], sep=" "))
                        self.body_quat.append(np.fromstring(ch.attrib["quat"], sep=" "))
                        self.body_joints.append([])
                        for b_ch in ch:
                            if b_ch.tag == "freejoint":
                                jid = len(self.jnt_names)
                                self.jnt_names.append(b_ch.attrib["name"])
                                self.jnt_type_list.append(0)
                                self.jnt_limited_list.append(False)
                                self.jnt_range_list.append((0.0, 0.0))
                                self.jnt_axis_list.append(np.zeros(3))
                                self.jnt_qposadr_list.append(q_adr)
                                self.jnt_dofadr_list.append(d_adr)
                                self.body_joints[bid].append(jid)
                                q_adr += 7
                                d_adr += 6
                            elif b_ch.tag == "joint":
                                jid = len(self.jnt_names)
                                self.jnt_names.append(b_ch.attrib["name"])
                                self.jnt_type_list.append(3)
                                lo_d, hi_d = [float(x) for x in b_ch.attrib["range"].split()]
                                self.jnt_limited_list.append(True)
                                self.jnt_range_list.append((math.radians(lo_d), math.radians(hi_d)))
                                self.jnt_axis_list.append(np.fromstring(b_ch.attrib["axis"], sep=" "))
                                self.jnt_qposadr_list.append(q_adr)
                                self.jnt_dofadr_list.append(d_adr)
                                self.body_joints[bid].append(jid)
                                q_adr += 1
                                d_adr += 1
                        _walk(ch, bid)

            wb = root.find("worldbody")
            assert wb is not None
            _walk(wb, 0)

            self.nq = q_adr
            self.nv = d_adr
            self.nbody = len(self.body_names)
            self.njnt = len(self.jnt_names)
            self.nsite = len(self.site_names)
            self.ngeom = len(self.geom_names)
            self.jnt_qposadr = np.array(self.jnt_qposadr_list, dtype=np.int64)
            self.jnt_dofadr = np.array(self.jnt_dofadr_list, dtype=np.int64)
            self.jnt_type = np.array(self.jnt_type_list, dtype=np.int64)
            self.jnt_limited = np.array(self.jnt_limited_list, dtype=bool)
            self.jnt_range = np.array(self.jnt_range_list, dtype=np.float64)
            self.geom_bodyid = np.array(self.geom_bodyid_list, dtype=np.int64)
            self.body_subtreemass = np.array([2.0 * sum(SEGMENT_MASS_KG_21)], dtype=np.float64)

            self.act_names: list[str] = []
            trnid: list[list[int]] = []
            gainprm: list[list[float]] = []
            biasprm: list[list[float]] = []
            act_el = root.find("actuator")
            if act_el is not None:
                for a_ch in act_el:
                    self.act_names.append(a_ch.attrib["name"])
                    if a_ch.tag == "position":
                        jid = self.jnt_names.index(a_ch.attrib["joint"])
                        trnid.append([jid, -1])
                        kp = float(a_ch.attrib["kp"])
                        kv = float(a_ch.attrib["kv"])
                        gainprm.append([kp, 0.0, 0.0])
                        biasprm.append([0.0, -kp, -kv])
                    else:
                        trnid.append([0, -1])
                        gainprm.append([1.0, 0.0, 0.0])
                        biasprm.append([0.0, 0.0, 0.0])
            self.nu = len(self.act_names)
            self.actuator_trnid = np.array(trnid, dtype=np.int64)
            self.actuator_gainprm = np.array(gainprm, dtype=np.float64)
            self.actuator_biasprm = np.array(biasprm, dtype=np.float64)

            self.nsensordata = 2 * NUM_ANAT35 * 3 + 16
            self.lm_site_ids = [self.site_names.index(f"f{fi}_lm_{nm}") for fi in range(2) for nm in ANAT35_NAMES]
            self.quat_body_ids = [
                self.body_names.index("f0_pelvis"),
                self.body_names.index("f0_thorax"),
                self.body_names.index("f1_pelvis"),
                self.body_names.index("f1_thorax"),
            ]

    class _FakeMjData:
        def __init__(self, model: _FakeMjModel) -> None:
            self.model = model
            self.qpos = np.zeros(model.nq, dtype=np.float64)
            self.qvel = np.zeros(model.nv, dtype=np.float64)
            self.qacc_warmstart = np.zeros(model.nv, dtype=np.float64)
            self.ctrl = np.zeros(model.nu, dtype=np.float64)
            self.qfrc_applied = np.zeros(model.nv, dtype=np.float64)
            self.xfrc_applied = np.zeros((model.nbody, 6), dtype=np.float64)
            self.qfrc_bias = np.zeros(model.nv, dtype=np.float64)
            self.qfrc_passive = np.zeros(model.nv, dtype=np.float64)
            self.qfrc_actuator = np.zeros(model.nv, dtype=np.float64)
            self.xpos = np.zeros((model.nbody, 3), dtype=np.float64)
            self.xmat = np.broadcast_to(np.eye(3).reshape(9), (model.nbody, 9)).copy()
            self.site_xpos = np.zeros((model.nsite, 3), dtype=np.float64)
            self.actuator_length = np.zeros(model.nu, dtype=np.float64)
            self.actuator_velocity = np.zeros(model.nu, dtype=np.float64)
            self.sensordata = np.zeros(model.nsensordata, dtype=np.float64)
            self.actuator_moment = np.zeros(0)
            self.moment_rownnz = np.zeros(0)
            self.moment_rowadr = np.zeros(0)
            self.moment_colind = np.zeros(0)

            tat_id = model.geom_names.index("tatami")
            f0_ft = model.geom_names.index("f0_g_foot_L")
            f1_ft = model.geom_names.index("f1_g_foot_L")
            self.contact = [
                types.SimpleNamespace(geom1=tat_id, geom2=f0_ft, dist=-0.005, pos=np.array([-0.3, 0.0, 0.0]), frame=np.eye(3).reshape(9)),
                types.SimpleNamespace(geom1=tat_id, geom2=f1_ft, dist=0.0, pos=np.array([0.3, 0.0, 0.0]), frame=np.eye(3).reshape(9)),
                types.SimpleNamespace(geom1=f0_ft, geom2=f1_ft, dist=0.01, pos=np.array([0.0, 0.0, 0.1]), frame=np.eye(3).reshape(9)),
                types.SimpleNamespace(geom1=tat_id, geom2=f1_ft, dist=0.05, pos=np.array([0.3, 0.0, 0.0]), frame=np.eye(3).reshape(9)),
                types.SimpleNamespace(geom1=f0_ft, geom2=f0_ft, dist=0.0, pos=np.array([-0.3, 0.0, 0.0]), frame=np.eye(3).reshape(9)),
                types.SimpleNamespace(geom1=f0_ft, geom2=tat_id, dist=0.0, pos=np.array([-0.3, 0.0, 0.0]), frame=np.eye(3).reshape(9)),
                types.SimpleNamespace(geom1=tat_id, geom2=tat_id, dist=0.0, pos=np.array([0.0, 0.0, 0.0]), frame=np.eye(3).reshape(9)),
            ]
            self.ncon = len(self.contact)

    def _mj_forward(model: _FakeMjModel, data: _FakeMjData) -> None:
        r_world = [np.eye(3, dtype=np.float64) for _ in range(model.nbody)]
        for bid in range(1, model.nbody):
            pid = model.body_parent[bid]
            if model.body_joints[bid] and model.jnt_type_list[model.body_joints[bid][0]] == 0:
                qadr = model.jnt_qposadr_list[model.body_joints[bid][0]]
                data.xpos[bid] = data.qpos[qadr : qadr + 3]
                r_b = wxyz_to_rotmat_np(data.qpos[qadr + 3 : qadr + 7])
            else:
                data.xpos[bid] = data.xpos[pid] + r_world[pid] @ model.body_pos[bid]
                r_b = r_world[pid] @ wxyz_to_rotmat_np(model.body_quat[bid])
                for jid in model.body_joints[bid]:
                    qadr = model.jnt_qposadr_list[jid]
                    r_b = r_b @ _axis_rot(model.jnt_axis_list[jid], float(data.qpos[qadr]))
            r_world[bid] = r_b
            data.xmat[bid] = r_b.reshape(9)
        for sid in range(model.nsite):
            bid = model.site_bodyid_list[sid]
            data.site_xpos[sid] = data.xpos[bid] + r_world[bid] @ model.site_pos_list[sid]
        data.sensordata[: 2 * NUM_ANAT35 * 3] = data.site_xpos[model.lm_site_ids].reshape(-1)
        for qi, bid in enumerate(model.quat_body_ids):
            off = 2 * NUM_ANAT35 * 3 + 4 * qi
            data.sensordata[off : off + 4] = rotmat_to_wxyz_pure_np(r_world[bid])
        for ai in range(min(NUM_INTERNAL_ACTUATORS_V7, model.nu)):
            jid = int(model.actuator_trnid[ai, 0])
            data.actuator_length[ai] = float(data.qpos[model.jnt_qposadr_list[jid]])
            data.actuator_velocity[ai] = float(data.qvel[model.jnt_dofadr_list[jid]])

    def _mj_reset(model: _FakeMjModel, data: _FakeMjData) -> None:
        data.qpos.fill(0.0)
        data.qvel.fill(0.0)
        for jid in range(model.njnt):
            if model.jnt_type_list[jid] == 0:
                data.qpos[model.jnt_qposadr_list[jid] + 3] = 1.0

    def _mj_step(model: _FakeMjModel, data: _FakeMjData) -> None:
        for ai in range(min(NUM_INTERNAL_ACTUATORS_V7, model.nu)):
            jid = int(model.actuator_trnid[ai, 0])
            qadr = model.jnt_qposadr_list[jid]
            lo, hi = model.jnt_range_list[jid]
            data.qpos[qadr] = float(np.clip(0.9 * data.qpos[qadr] + 0.1 * data.ctrl[ai], lo, hi))
        _mj_forward(model, data)

    def _mj_sparse2dense(mat: np.ndarray, *_a: Any) -> None:
        mat.fill(0.0)
        for ai in range(min(NUM_INTERNAL_ACTUATORS_V7, mat.shape[0])):
            mat[ai, 12 + ai] = 1.0

    def _mj_set_state(model: _FakeMjModel, data: _FakeMjData, state: np.ndarray, _spec: int) -> None:
        data.qpos[:] = state[: model.nq]
        data.qvel[:] = state[model.nq :]
        _mj_forward(model, data)

    def _mj_get_state(model: _FakeMjModel, data: _FakeMjData, state: np.ndarray, _spec: int) -> None:
        state[: model.nq] = data.qpos
        state[model.nq :] = data.qvel

    def _mj_jac(model: _FakeMjModel, _data: _FakeMjData, jacp: np.ndarray, _jacr: Any, _pos: Any, bid: int) -> None:
        jacp[:, :] = 0.0
        if bid > 0:
            r_start = 0 if bid <= 21 else 6
            jacp[0, r_start] = 1.0
            jacp[1, r_start + 1] = 1.0
            jacp[2, r_start + 2] = 1.0
            jacp[:, 12 + (bid % NUM_INTERNAL_ACTUATORS_V7)] = 0.05

    def _mj_jac_site(model: _FakeMjModel, _data: _FakeMjData, jacp: np.ndarray, _jacr: Any, sid: int) -> None:
        bid = model.site_bodyid_list[sid]
        _mj_jac(model, _data, jacp, None, None, bid)

    def _mj_contact_force(_m: Any, _d: Any, ci: int, out: np.ndarray) -> None:
        fn_tbl = (764.0, 5.0, 25.0, 0.0, 0.0, 5.0, 50.0)
        val = fn_tbl[ci] if ci < len(fn_tbl) else 0.0
        out[:] = np.array([val, 0.0, 0.0, 0.0, 0.0, 0.0])

    def _mj_rollout(model: _FakeMjModel, _pool: Any, init_state: np.ndarray, ctrl: np.ndarray, **_kw: Any) -> tuple[np.ndarray, np.ndarray]:
        b_sz, t_sub, _ = ctrl.shape
        d_tmp = _FakeMjData(model)
        _mj_set_state(model, d_tmp, init_state[0], 0)
        base_s = d_tmp.sensordata.copy()
        sens = np.broadcast_to(base_s[None, None, :], (b_sz, t_sub, model.nsensordata)).copy()
        # Inject tiny linear sensitivity to internal actuators so Gauss-Newton Jacobian is non-zero
        c_mean = np.mean(ctrl[:, :, :NUM_INTERNAL_ACTUATORS_V7], axis=-1, keepdims=True)
        sens[:, :, : 2 * NUM_ANAT35 * 3] += 0.05 * c_mean
        return np.zeros((b_sz, t_sub, model.nq + model.nv), dtype=np.float64), sens

    fake_mj = types.ModuleType("mujoco")
    fake_mj.MjModel = types.SimpleNamespace(from_xml_string=lambda xml: _FakeMjModel(xml))  # type: ignore[attr-defined]
    fake_mj.MjData = lambda m: _FakeMjData(m)  # type: ignore[attr-defined]
    fake_mj.mj_forward = _mj_forward  # type: ignore[attr-defined]
    fake_mj.mj_resetData = _mj_reset  # type: ignore[attr-defined]
    fake_mj.mj_step = _mj_step  # type: ignore[attr-defined]
    fake_mj.mju_sparse2dense = _mj_sparse2dense  # type: ignore[attr-defined]
    fake_mj.mj_setState = _mj_set_state  # type: ignore[attr-defined]
    fake_mj.mj_getState = _mj_get_state  # type: ignore[attr-defined]
    fake_mj.mj_stateSize = lambda m, spec: (m.nq + m.nv) if spec == 1 else m.nu  # type: ignore[attr-defined]
    fake_mj.mj_differentiatePos = lambda _m, qv, _dt, q0, q1: qv.__setitem__(slice(None), np.zeros(len(qv)))  # type: ignore[attr-defined]
    fake_mj.mj_integratePos = lambda _m, qp, dv, _dt: qp.__setitem__(slice(7, 7 + len(dv) - 6), qp[7 : 7 + len(dv) - 6] + 0.01 * dv[6 : len(dv)])  # type: ignore[attr-defined]
    fake_mj.mj_fullM = lambda _m, _d, m_full: m_full.__setitem__((np.arange(len(m_full)), np.arange(len(m_full))), 10.0)  # type: ignore[attr-defined]
    fake_mj.mj_jac = _mj_jac  # type: ignore[attr-defined]
    fake_mj.mj_jacSite = _mj_jac_site  # type: ignore[attr-defined]
    fake_mj.mj_contactForce = _mj_contact_force  # type: ignore[attr-defined]
    def _mj_name2id(m: _FakeMjModel, obj_t: int, nm: str) -> int:
        tbl = (
            m.body_names
            if obj_t == 1
            else m.jnt_names
            if obj_t == 3
            else m.geom_names
            if obj_t == 5
            else m.site_names
            if obj_t == 6
            else m.act_names
        )
        return tbl.index(nm) if nm in tbl else -1

    fake_mj.mj_id2name = lambda m, obj_t, idx: (  # type: ignore[attr-defined]
        m.jnt_names[idx]
        if obj_t == 3
        else m.body_names[idx]
        if obj_t == 1
        else m.geom_names[idx]
        if obj_t == 5
        else m.site_names[idx]
        if obj_t == 6
        else m.act_names[idx]
    )
    fake_mj.mj_name2id = _mj_name2id  # type: ignore[attr-defined]
    fake_mj.mjtObj = types.SimpleNamespace(  # type: ignore[attr-defined]
        mjOBJ_BODY=1, mjOBJ_JOINT=3, mjOBJ_GEOM=5, mjOBJ_SITE=6, mjOBJ_ACTUATOR=18
    )
    fake_mj.mjtJoint = types.SimpleNamespace(mjJNT_HINGE=3)  # type: ignore[attr-defined]
    fake_mj.mjtState = types.SimpleNamespace(  # type: ignore[attr-defined]
        mjSTATE_FULLPHYSICS=types.SimpleNamespace(value=1),
        mjSTATE_CTRL=types.SimpleNamespace(value=2),
    )

    fake_rollout = types.ModuleType("mujoco.rollout")
    fake_rollout.rollout = _mj_rollout  # type: ignore[attr-defined]
    fake_mj.rollout = fake_rollout  # type: ignore[attr-defined]

    return fake_torch, fake_mj, fake_roma, fake_anny


def test_v7_rig_pure_numpy_math_schedules_and_costs() -> None:
    # Quaternion -> rotmat (identity, zero norm, rotated)
    np.testing.assert_allclose(wxyz_to_rotmat_np(np.array([1.0, 0.0, 0.0, 0.0])), np.eye(3))
    np.testing.assert_allclose(wxyz_to_rotmat_np(np.zeros(4)), np.eye(3))
    r_from_q = wxyz_to_rotmat_np(rotmat_to_wxyz_pure_np(rot_x_np(0.6) @ rot_y_np(-0.3)))
    np.testing.assert_allclose(r_from_q, rot_x_np(0.6) @ rot_y_np(-0.3), atol=1e-6)

    # Lowpass, 1D median filter, chamfer EDT, B-spline basis
    assert zero_phase_lowpass_np(np.ones(3), 2.0).shape == (3,)
    lp = zero_phase_lowpass_np(np.sin(np.linspace(0.0, 4.0, 20)), cutoff_hz=3.0)
    assert lp.shape == (20,)
    assert median_filter_1d_np(np.array([3.0]), size=5).tolist() == [3.0]
    med = median_filter_1d_np(np.array([1.0, 99.0, 2.0, 3.0, 4.0]), size=3)
    assert med[1] == 2.0
    np.testing.assert_allclose(chamfer_edt_2d_np(np.zeros((6, 6), dtype=bool)), np.zeros((6, 6)))
    edt = chamfer_edt_2d_np(np.pad(np.ones((2, 2), dtype=bool), 3))
    assert edt[3, 3] == 0.0 and edt[0, 0] > 3.0
    assert build_uniform_cubic_bspline_basis_v7(12).shape == (12, N_BSPLINE_KNOTS_V7)

    # MatLineCameraCalibration round-trip & unproject branches
    cal_dict = {**_default_calib(), "frame_w": 1920, "frame_h": 1080, "mat_line_inliers": 12, "horizon_y_px": 210.0}
    cal = MatLineCameraCalibration.from_dict(cal_dict)
    rt_dict = cal.to_dict()
    assert rt_dict["frame_w"] == 1920 and "pitch_deg" in rt_dict
    pw = np.array([[0.2, 0.5, 0.4]], dtype=np.float64)
    np.testing.assert_allclose(cal.cam_to_world_np(cal.world_to_cam_np(pw)), pw, atol=1e-6)
    assert cal.project_world_to_px_np(pw).shape == (1, 2)
    assert cal.unproject_px_to_tatami_world_np(960.0, 620.0).shape == (3,)
    # Near-horizontal ray (abs(denom) < 1e-4)
    cal_flat = MatLineCameraCalibration.from_dict({**cal_dict, "pitch_rad": 0.0, "roll_rad": 0.0})
    assert cal_flat.unproject_px_to_tatami_world_np(960.0, 540.0).shape == (3,)

    # Gauss linking & 30 fps posture schedules + hybrid 24-state decoder
    j19_pair = np.zeros((16, 2, 19, 3), dtype=np.float64)
    j19_pair[:, 0, :, 0] = -0.2
    j19_pair[:, 1, :, 0] = 0.2
    j19_pair[:, 0, 15:17, 2] = 0.30
    assert abs(compute_gauss_linking_number(j19_pair[0])) <= 1.5

    neon_clip = {
        "rows_1hz": [
            {"t_sec": 0.0, "fighter_a_posture": "supine_on_back_legs_up", "fighter_b_posture": "kneeling_upright", "top_or_back_attacker": "B", "fine_position_24": "closed_guard", "active_welds": ["guard"]},
            {"t_sec": 1.0, "fighter_a_posture": "supine_flat_pinned", "fighter_b_posture": "standing", "top_or_back_attacker": "A", "fine_position_24": "side_control_crossface"},
            {"t_sec": 2.0, "fighter_a_posture": "side_lying_left", "fighter_b_posture": "turtle_all_fours_prone", "top_or_back_attacker": "", "fine_position_24": "single_leg_x_ashi"},
            {"t_sec": 2.5, "fighter_a_posture": "unlisted_posture", "fighter_b_posture": "standing", "top_or_back_attacker": "B", "fine_position_24": "single_leg_x_ashi"},
            {"t_sec": 3.0, "fighter_a_posture": "seated_butt", "fighter_b_posture": "turtle_all_fours_prone", "top_or_back_attacker": "A", "fine_position_24": "turtle_top"},
        ]
    }
    t_30 = np.linspace(0.0, 3.0, 16, dtype=np.float32)
    sched = build_30fps_posture_schedules(t_30, neon_clip)
    assert len(sched["posture_ab"]) == 16
    assert np.any(sched["legs_up_flag"][:, 0] > 0.0)

    # Exercise decode_hybrid_24state_30fps across clip1_match1, clip2_match2, and generic clip
    t_long = np.linspace(0.0, 5.5, 405, dtype=np.float32)
    sched_long = build_30fps_posture_schedules(t_long, neon_clip)
    sched_b_all = build_30fps_posture_schedules(
        t_long,
        {
            "rows_1hz": [
                {"t_sec": 0.0, "fighter_a_posture": "supine_on_back_legs_up", "fighter_b_posture": "kneeling_upright", "top_or_back_attacker": "B", "fine_position_24": "single_leg_x_ashi"},
                {"t_sec": 10.2, "fighter_a_posture": "turtle_all_fours_prone", "fighter_b_posture": "turtle_all_fours_prone", "top_or_back_attacker": "A", "fine_position_24": "turtle_top"},
            ]
        },
    )
    j19_long = np.zeros((405, 2, 19, 3), dtype=np.float64)
    j19_long[250:290, 0, 15, 2] = 0.05
    j19_long[:250, 0, 15, 2] = 0.30
    st1, dom1, lk1 = decode_hybrid_24state_30fps("clip1_match1", j19_long, sched_b_all)
    assert len(st1) == 405 and dom1.shape == (405,) and lk1.shape == (405,)
    assert "knee_cut_pass" in st1 and "side_control_crossface" in st1
    st2, _, _ = decode_hybrid_24state_30fps("clip2_match2", j19_long, sched_b_all)
    assert "open_butterfly_seated_guard" in st2
    st3, _, _ = decode_hybrid_24state_30fps("custom_clip", j19_long[:16], sched)
    assert len(st3) == 16

    # extract_fighter_spec_np with flexed knee, straight knee, and backward-bent knee
    lbls, rp_a, j19_a, verts_a, _ = _make_fake_anny_geometry(straight_knee=False)
    b_idx = {nm: i for i, nm in enumerate(lbls)}
    sp_flex = extract_fighter_spec_np(rp_a, j19_a, verts_a, b_idx)
    assert isinstance(sp_flex, FighterRigSpecV7) and sp_flex.lm35_offset_loc.shape == (35, 3)
    _, rp_str, j19_str, verts_str, _ = _make_fake_anny_geometry(straight_knee=True)
    sp_str = extract_fighter_spec_np(rp_str, j19_str, verts_str, b_idx)
    assert sp_str.knee_rest_deg[0] < 5.0
    _, rp_bk, j19_bk, verts_bk, _ = _make_fake_anny_geometry(knee_y_override=0.055)
    sp_bk = extract_fighter_spec_np(rp_bk, j19_bk, verts_bk, b_idx)
    assert isinstance(sp_bk, FighterRigSpecV7)

    # posture_prototype_46_np & build_state_conditioned_pose_priors_np
    for pst in ("supine_on_back_legs_up", "supine_flat_pinned", "turtle_all_fours_prone", "kneeling_upright", "side_lying_left", "standing"):
        assert posture_prototype_46_np(pst).shape == (46,)
    uv_c, cf_c = _make_clean_uv_conf(n_t=16, n_f=2)
    uv_c[:, 0, 27:35, 1] = uv_c[:, 0, 9:10, 1] + 50.0  # crouched standing (< 145 px)
    uv_c[:, 1, 27:35, 1] = uv_c[:, 1, 9:10, 1] + 220.0  # tall standing (>= 145 px)
    p_cond = build_state_conditioned_pose_priors_np([["standing", "standing"] for _ in range(16)], uv_anat35=uv_c)
    assert p_cond["angles46_tgt"].shape == (16, 2, 46)

    # build_train322_pose_motor_prior_v7 with v6_trajectories (matching & mismatched lengths + valid/invalid poses)
    xm_ok = np.broadcast_to(np.eye(3, dtype=np.float64), (16, 2, 21, 3, 3)).copy()
    xm_ok[0, 0, 2, 2, 2] = -0.5  # triggers upside-down continue
    xm_ok[3, 0, 1] = _rot_x(30.0)  # triggers backward lumbar continue
    prior = build_train322_pose_motor_prior_v7(
        {"clips": {"c_only": {"rows_1hz": [{"t_sec": 0.0, "fighter_a_posture": "standing", "fighter_b_posture": "standing", "top_or_back_attacker": "", "fine_position_24": "standing"}]}}},
        v6_trajectories=[
            (xm_ok[:4], t_30, []),
            (xm_ok, t_30, []),
        ],
    )
    assert prior.stats_for("standing")["mean"].shape == (46,)

    # init_gravity_grounded_21body_from_rays_v7 covering occlusion, separation, collinear vectors, sign flip, and horizontal ray
    uv_init = uv_c.copy()
    cf_init = cf_c.copy()
    cf_init[:, 0, 0] = 0.0  # 0 valid frames -> core_cent fallback
    cf_init[1:, 0, 1] = 0.0  # 1 valid frame -> single-point fill
    cf_init[2, 0, :] = 0.25  # < 0.35 fallback to >= 0.20
    cf_init[:, 0, 34] = 0.0  # 0 valid frames across entire clip for ki=34 -> line 2061
    cf_init[3, 0, :] = 0.05  # < 0.20 fallback to previous core_cent
    cf_init[4, :] = 0.05  # good < 6 -> zc_pair_raw fallback
    uv_init[8:, 1, :, 0] += 600.0  # separated in second half -> hits both touch_sm > 0.45 and <= 0.45
    # Force collinear neck/hip XY for turtle & side_lying frames and swap shoulders on side_lying t=12
    uv_init[:, :, 6] = 0.5 * (uv_init[:, :, 23] + uv_init[:, :, 24])
    uv_init[5:16, :, 9] = uv_init[5:16, :, 10]
    cf_init[12, 0, 9:11] = 0.9
    uv_init[12, 0, 9] = np.array([1060.0, 360.0])
    uv_init[12, 0, 10] = np.array([860.0, 660.0])
    sched_edge = build_30fps_posture_schedules(
        np.linspace(0.0, 3.0, 16, dtype=np.float32),
        {
            "rows_1hz": [
                {"t_sec": 0.0, "fighter_a_posture": "supine_flat_pinned", "fighter_b_posture": "standing", "top_or_back_attacker": "B", "fine_position_24": "closed_guard"},
                {"t_sec": 1.0, "fighter_a_posture": "turtle_all_fours_prone", "fighter_b_posture": "kneeling_upright", "top_or_back_attacker": "A", "fine_position_24": "turtle_top"},
                {"t_sec": 2.0, "fighter_a_posture": "side_lying_left", "fighter_b_posture": "side_lying_right", "top_or_back_attacker": "B", "fine_position_24": "side_control_crossface"},
            ]
        },
    )
    q_init, touch_sm = init_gravity_grounded_21body_from_rays_v7(
        uv_init,
        cf_init,
        cal,
        sched_edge,
        np.stack([j19_a, j19_a], axis=0),
        np.stack([sp_flex.pivots_rest_21, sp_flex.pivots_rest_21], axis=0),
    )
    assert q_init.shape == (16, 2, ANAT_DIM_PER_FIGHTER) and touch_sm.shape == (16,)
    # All-separated 4-frame call to hit touch_sm <= 0.45 and s_ray in [0.72, 1.32]
    uv_sep = uv_c[:4].copy()
    uv_sep[:, 1, :, 0] += 700.0
    q_sep, ts_sep = init_gravity_grounded_21body_from_rays_v7(
        uv_sep,
        cf_c[:4],
        cal,
        sched_edge,
        np.stack([j19_a, j19_a], axis=0),
        np.stack([sp_flex.pivots_rest_21, sp_flex.pivots_rest_21], axis=0),
    )
    assert q_sep.shape == (4, 2, ANAT_DIM_PER_FIGHTER) and float(ts_sep.mean()) <= 0.45
    # Horizontal ray fallback (cam_o[2] == p_hip_w[2] -> abs(ray_d[2]) <= 1e-4)
    cam_zero = MatLineCameraCalibration.from_dict({**cal_dict, "pitch_rad": 0.0, "roll_rad": 0.0, "tx_m": 0.0, "ty_m": 0.0, "tz_m": 0.115})
    uv_horiz = uv_c[:4].copy()
    uv_horiz[:, 0, 23:25, 1] = cam_zero.cy_px
    uv_horiz[:, 1, :, 0] += 900.0
    q_h, _ = init_gravity_grounded_21body_from_rays_v7(
        uv_horiz,
        cf_c[:4],
        cam_zero,
        build_30fps_posture_schedules(np.linspace(0.0, 0.3, 4, dtype=np.float32), neon_clip),
        np.stack([j19_a, j19_a], axis=0),
        np.stack([sp_flex.pivots_rest_21, sp_flex.pivots_rest_21], axis=0),
    )
    assert q_h.shape == (4, 2, ANAT_DIM_PER_FIGHTER)
    # Remove unused sched_long lint reference check
    _ = sched_long

    basis = build_uniform_cubic_bspline_basis_v7(16)
    knots = fit_bspline_knots_v7(basis, q_init)
    assert knots.shape == (N_BSPLINE_KNOTS_V7, 2, ANAT_DIM_PER_FIGHTER)
    assert robust_capped_huber_px_np(np.array([2.0, 20.0, 500.0])).shape == (3,)
    b_s1, g_s1, reg_s1 = build_sub1_actuation_basis_np({nm: i for i, nm in enumerate(V7_JOINT_LIMITS.keys()) for _ in [0]} if False else {f"f{fi}_{nm}": fi * 46 + i for fi in range(2) for i, nm in enumerate(V7_JOINT_LIMITS.keys())})
    assert b_s1.shape == (92, 48) and g_s1.shape == (8, 48) and reg_s1.shape == (48,)

    # eval_batch_fighter_costs_np across core9 vs non-core9, H>=4 vs H<4, posture_scale<=0 vs >0, return_huber=True/False
    n_sens = 2 * 35 * 3 + 16
    q_tile = np.tile([1.0, 0.0, 0.0, 0.0], 4)
    sens_b = np.zeros((2, 3 * 16, n_sens), dtype=np.float64)
    sens_b[:, :, 2 * 35 * 3 :] = q_tile
    pts4 = cal.world_to_cam_np(np.vstack([np.zeros((1, 3)), np.eye(3)]))
    t_cw, r_cw = pts4[0], (pts4[1:] - pts4[0][None, :]).T
    c_out = eval_batch_fighter_costs_np(
        sens_b, 2, 3, r_cw, t_cw, cal.focal_px, cal.cx_px, cal.cy_px,
        uv_c[None, :3], np.ones((3, 2, 35)), np.ones(2),
        (6, 9, 10, 23, 24, 25, 26, 27, 28), np.zeros((1, 3, 2, 9, 3)), 100.0,
        np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (1, 3, 2, 2, 4)), 50.0,
        np.zeros((1, 2, 35, 3)), np.ones(35), 1.0,
        np.ones((1, 3, 2)), np.full((1, 3, 2), -1.0), np.full((1, 3, 2), 1.0),
        np.zeros((1, 3, 2)), np.zeros((1, 3, 2)), np.zeros((1, 3, 2)), np.ones((1, 3)),
        np.ones(9) / 9.0, 0.0,
    )
    assert isinstance(c_out, np.ndarray) and c_out.shape == (2, 2)

    sens_b4 = np.zeros((2, 4 * 16, n_sens), dtype=np.float64)
    sens_b4[:, :, 2 * 35 * 3 :] = q_tile
    c_tup = eval_batch_fighter_costs_np(
        sens_b4, 2, 4, r_cw, t_cw, cal.focal_px, cal.cx_px, cal.cy_px,
        uv_c[None, :4], np.ones((4, 2, 35)), np.ones(2),
        (6, 9, 10), np.zeros((1, 4, 2, 3, 3)), 100.0,
        np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (1, 4, 2, 2, 4)), 50.0,
        np.zeros((1, 2, 35, 3)), np.ones(35), 1.0,
        np.ones((1, 4, 2)), np.full((1, 4, 2), -1.0), np.full((1, 4, 2), 1.0),
        np.ones((1, 4, 2)), np.ones((1, 4, 2)), np.ones((1, 4, 2)), np.ones((1, 4)),
        np.ones(9) / 9.0, 1.0, return_huber=True,
    )
    assert isinstance(c_tup, tuple) and len(c_tup) == 3


def test_v7_rig_stage2_and_run_v7_end_to_end_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch, fake_mj, fake_roma, fake_anny = _build_fake_ml_modules()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "mujoco", fake_mj)
    monkeypatch.setitem(sys.modules, "mujoco.rollout", fake_mj.rollout)
    monkeypatch.setitem(sys.modules, "roma", fake_roma)
    monkeypatch.setitem(sys.modules, "anny", fake_anny)

    locked_shape = np.zeros((2, 11), dtype=np.float32)
    sk_rig = AnnySkinnedSilhouetteRig(device="cpu")
    bridge = build_v7_rig(locked_shape_11=locked_shape, device="cpu", rig=sk_rig)
    assert isinstance(bridge, AnnyMuJoCoRigV7)
    bridge2 = build_v7_rig(locked_shape_11=locked_shape, device="cpu")
    assert len(bridge2.active_bone_indices_85) == 85

    # Exercise empty Voronoi cluster branch in AnnySkinnedSilhouetteRig and return_body_xmat=True in FK
    small_rig_model = fake_anny.create_fullbody_model()
    small_rig_model.template_vertices = fake_torch.from_numpy(np.array([[0.0, 0.0, 0.15], [0.0, 0.0, 0.15], [0.0, 0.0, 0.15], [0.1, 0.0, 0.15]], dtype=np.float32))
    orig_create = fake_anny.create_fullbody_model
    monkeypatch.setattr(fake_anny, "create_fullbody_model", lambda **_kw: small_rig_model)
    sk_small = AnnySkinnedSilhouetteRig(device="cpu", n_collision_spheres=12)
    assert sk_small.sphere_weights.shape == (12, 4)
    monkeypatch.setattr(fake_anny, "create_fullbody_model", orig_create)

    # Exercise quaternion sign continuity across frames in anatomical_traj_to_mujoco_qpos_np
    q_flip = np.zeros((2, 2, ANAT_DIM_PER_FIGHTER), dtype=np.float32)
    q_flip[0, :, 3:9] = rot_x_np(math.radians(100.0))[:, :2].reshape(6)
    q_flip[1, :, 3:9] = rot_x_np(math.radians(-100.0))[:, :2].reshape(6)
    fake_mj_tmp = fake_mj.MjModel.from_xml_string(bridge.build_mjcf_v7_xml())
    jqa_tmp = {
        nm: int(fake_mj_tmp.jnt_qposadr[j_id])
        for j_id in range(fake_mj_tmp.njnt)
        if (nm := fake_mj.mj_id2name(fake_mj_tmp, fake_mj.mjtObj.mjOBJ_JOINT, j_id))
    }
    qp_flip = bridge.anatomical_traj_to_mujoco_qpos_np(q_flip, fake_mj_tmp.nq, jqa_tmp)
    assert qp_flip.shape == (2, fake_mj_tmp.nq)

    # Exercise direct_mujoco_to_anny_v7 when a toe bone (toe2-1.L) is missing from model
    no_toe_model = fake_anny.create_fullbody_model()
    no_toe_model.bone_labels = [nm if nm != "toe2-1.L" else "unused_toe2_l" for nm in no_toe_model.bone_labels]
    monkeypatch.setattr(fake_anny, "create_fullbody_model", lambda **_kw: no_toe_model)
    bridge_notoe = build_v7_rig(locked_shape_11=locked_shape, device="cpu")
    res_nt = bridge_notoe.direct_mujoco_to_anny_v7(
        np.zeros((2, 2, 21, 3)),
        np.broadcast_to(np.eye(3, dtype=np.float32), (2, 2, 21, 3, 3)).copy(),
    )
    assert res_nt["rotmat_85"].shape[0] == 2
    monkeypatch.setattr(fake_anny, "create_fullbody_model", orig_create)

    # Prepare minimal Stage 1 v7, Stage 1 v4, and Sapiens normals caches for n_f = 6 frames
    n_f = 6
    t_30 = np.linspace(0.0, 0.20, n_f, dtype=np.float32)
    cal_dict = {**_default_calib(), "frame_w": 1920, "frame_h": 1080, "mat_line_inliers": 10, "horizon_y_px": 200.0}
    uv_35, cf_35 = _make_clean_uv_conf(n_t=n_f, n_f=2)
    # Put fighters close together so grip sites are within active proximity (< 0.28 m), zero one lm, and mark frame 1 low-conf
    uv_35[:, 1] = uv_35[:, 0] + np.array([10.0, 4.0], dtype=np.float32)
    uv_35[:, 1, 27:35, 1] = uv_35[:, 1, 9:10, 1] + 180.0
    cf_35[:, 0, 34] = 0.0
    cf_35[1, :, :] = 0.10
    masks_256 = np.zeros((n_f, 2, 256, 256), dtype=np.uint8)
    masks_256[:, 0, 60:140, 60:140] = 1
    masks_256[:, 1, 80:160, 80:160] = 1
    masks_256[:, 1] &= (1 - masks_256[:, 0])
    cboxes = np.broadcast_to(np.array([720.0, 320.0, 1180.0, 780.0], dtype=np.float32), (n_f, 4)).copy()

    s1_v7_p = tmp_path / "clip1_stage1_v7_rays.npz"
    np.savez(
        s1_v7_p,
        t_30fps=t_30,
        uv_anat35=uv_35,
        conf_anat35=cf_35,
        locked_shape_11=locked_shape,
        calib_v3_json=np.bytes_(json.dumps(cal_dict).encode("utf-8")),
        mean_normal_cam=np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n_f, 2, 3)).copy(),
    )
    s1_v4_p = tmp_path / "clip1_stage1_v4_30fps.npz"
    np.savez(
        s1_v4_p,
        masks_ab_256=masks_256,
        crop_boxes_30=cboxes,
        uv_19=np.zeros((n_f, 2, 19, 2), dtype=np.float32),
        sc_19=np.ones((n_f, 2, 19), dtype=np.float32),
    )
    sap_p = tmp_path / "clip1_sapiens_normals.npz"
    np.savez(
        sap_p,
        mean_normal_cam=np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n_f, 2, 3)).copy(),
    )

    neon_clip = {
        "rows_1hz": [
            {"t_sec": 0.0, "fighter_a_posture": "supine_on_back_legs_up", "fighter_b_posture": "supine_flat_pinned", "top_or_back_attacker": "B", "fine_position_24": "closed_guard", "active_welds": ["collar_tie", "sleeve_grip"]},
            {"t_sec": 0.1, "fighter_a_posture": "turtle_all_fours_prone", "fighter_b_posture": "standing", "top_or_back_attacker": "A", "fine_position_24": "turtle_top", "active_welds": ["collar_tie", "body_lock"]},
        ]
    }
    neon_doc = {"clips": {"clip1_match1": neon_clip}}

    with pytest.raises(ValueError, match="neon_clip_doc or neon_doc"):
        run_v7_3d_reconstruction("missing_clip", stage1_v7_path=s1_v7_p, stage1_v4_path=s1_v4_p)

    # Run with embedded normals in s1_v7 (sapiens_normals_path=None) and output_npz_path=None
    res_mem = run_v7_3d_reconstruction(
        "clip1_match1",
        stage1_v7_path=s1_v7_p,
        stage1_v4_path=s1_v4_p,
        neon_doc=neon_doc,
        n_prior_iters=2,
        n_cem_samples=16,
        n_cem_iters=1,
    )
    assert res_mem["runtime"]["unbroken_480hz_steps"] == n_f * MUJOCO_SUBSTEPS_PER_FRAME
    assert res_mem["runtime"]["sapiens_normals_used"] is True
    assert res_mem["physics"]["num_resets_after_t0"] == 0
    assert res_mem["physics"]["max_state_teleport_mm"] == 0.0

    # Also test sapiens_normals_path file loading, output_npz_path atomic write, and n_iters=65 print branch
    out_npz = tmp_path / "out" / "clip1_v7_solved.npz"
    res_disk = run_v7_3d_reconstruction(
        "clip1_match1",
        stage1_v7_path=s1_v7_p,
        stage1_v4_path=s1_v4_p,
        neon_clip_doc=neon_clip,
        sapiens_normals_path=sap_p,
        output_npz_path=out_npz,
        n_prior_iters=65,
        n_cem_samples=16,
        n_cem_iters=1,
    )
    assert out_npz.is_file()
    assert res_disk["runtime"]["sapiens_normals_used"] is True
    loaded = load_solved_3d_trajectory(out_npz)
    assert loaded["prefix"] == "v7" and loaded["body_xpos_21"].shape == (n_f, 2, 21, 3)

    # Also exercise solve_v7_spacetime_ray_prior with missing mean_normal_cam and all-zero normals, plus GN non-finite break and negated q_l
    s1_v7_nonorm = tmp_path / "clip_nonorm_v7.npz"
    np.savez(
        s1_v7_nonorm,
        t_30fps=t_30[:4],
        uv_anat35=uv_35[:4],
        conf_anat35=cf_35[:4],
        locked_shape_11=locked_shape,
        calib_v3_json=np.bytes_(json.dumps(cal_dict).encode("utf-8")),
        mean_normal_cam=np.zeros((4, 2, 3), dtype=np.float32),
    )
    sap_empty_p = tmp_path / "empty_normals.npz"
    np.savez(sap_empty_p, dummy=np.array([1.0], dtype=np.float32))
    s1_v4_short = tmp_path / "clip_nonorm_v4.npz"
    np.savez(
        s1_v4_short,
        masks_ab_256=masks_256[:4],
        crop_boxes_30=cboxes[:4],
        uv_19=np.zeros((4, 2, 19, 2), dtype=np.float32),
        sc_19=np.ones((4, 2, 19), dtype=np.float32),
    )
    prior_obj = build_train322_pose_motor_prior_v7(neon_doc)
    ref_short = solve_v7_spacetime_ray_prior(
        spec={"clip_id": "clip_short", "stationary_crop_xyxy": (0.0, 0.0, 1920.0, 1080.0)},
        neon_clip_doc=neon_clip,
        bridge=bridge,
        motor_prior=prior_obj,
        stage1_v7_path=s1_v7_nonorm,
        stage1_v4_path=s1_v4_short,
        sapiens_normals_path=sap_empty_p,
        n_iters=1,
    )
    assert ref_short["sap_normals"] is None
    ref_z = solve_v7_spacetime_ray_prior(
        spec={"clip_id": "clip_zero", "stationary_crop_xyxy": (0.0, 0.0, 1920.0, 1080.0)},
        neon_clip_doc=neon_clip,
        bridge=bridge,
        motor_prior=prior_obj,
        stage1_v7_path=s1_v7_nonorm,
        stage1_v4_path=s1_v4_short,
        sapiens_normals_path=None,
        n_iters=1,
    )
    assert ref_z["sap_normals"] is None

    sim_short = Underactuated480HzSpacetimeSimulatorV7(bridge=bridge, motor_prior=prior_obj)
    ctrl_short = sim_short._precompute_contact_qp_feedforward_ctrl(
        np.zeros((5, sim_short.model.nq)),
        np.zeros((5, sim_short.model.nv)),
        np.zeros((4, sim_short.model.nv)),
    )
    assert ctrl_short.shape == (4, NUM_INTERNAL_ACTUATORS_V7)

    # Negated live pelvis quaternion dot product branch in _compute_world_orient_retarget_knots
    d_neg = fake_mj.MjData(sim_short.model)
    d_neg.qpos[sim_short.jnt_qpos_adr["f0_root"] + 3] = -1.0
    d_neg.qpos[sim_short.jnt_qpos_adr["f1_root"] + 3] = -1.0
    q_pos_pad = np.broadcast_to(d_neg.qpos.copy()[None], (48, sim_short.model.nq)).copy()
    q_pos_pad[:, sim_short.jnt_qpos_adr["f0_root"] + 3] = 1.0
    q_pos_pad[:, sim_short.jnt_qpos_adr["f1_root"] + 3] = 1.0
    knots_wret = sim_short._compute_world_orient_retarget_knots(d_neg, q_pos_pad, 0, 2, 12)
    assert knots_wret.shape == (2, NUM_INTERNAL_ACTUATORS_V7)

    # Non-finite GN residual early-break check on a 2-frame slice
    orig_rollout = fake_mj.rollout.rollout

    def _nan_gn_rollout(model: Any, pool: Any, init_state: np.ndarray, ctrl: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        st, sens = orig_rollout(model, pool, init_state, ctrl, **kw)
        if ctrl.shape[0] > 100:
            sens[:, :, :6] = np.nan
        return st, sens

    monkeypatch.setattr(fake_mj.rollout, "rollout", _nan_gn_rollout)
    ref_2 = {
        **ref_short,
        "t_30": ref_short["t_30"][:2],
        "uv_anat35": ref_short["uv_anat35"][:2],
        "conf_anat35": ref_short["conf_anat35"][:2],
        "q_ref_30": ref_short["q_ref_30"][:2],
        "lm35_ref_30": ref_short["lm35_ref_30"][:2],
        "q_ref_480": ref_short["q_ref_480"][: 2 * MUJOCO_SUBSTEPS_PER_FRAME + 2],
        "posture_sched": {
            k: (v[:2] if isinstance(v, (list, np.ndarray)) else v)
            for k, v in ref_short["posture_sched"].items()
        },
    }
    res_nan = sim_short.solve_and_verify_unbroken_480hz(ref_2, n_cem_samples=8, n_cem_iters=1)
    assert res_nan["unbroken_480hz_steps"] == 2 * MUJOCO_SUBSTEPS_PER_FRAME
